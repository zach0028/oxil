//! In-command-buffer GPU row pruning: `cxx` bridge and the candidate lists it returns.
//!
//! Three plain-ALU kernels (row max, 64-bin histogram, gather; one source for Metal 3 and Metal 4)
//! keep the candidates a sampler can reach, so a sampled step needs no second command buffer and no
//! dense row on the CPU.

use crate::{MetalError, Qwen4LayerCacheDesc, Qwen4PlanDesc, Qwen4StepOut, RawBuf, ple_args};

#[allow(unsafe_code, clippy::too_many_arguments)]
#[cxx::bridge(namespace = "oxil::metal")]
mod ffi {
    unsafe extern "C++" {
        include!("oxil-metal/src/ffi.rs.h");
        include!("oxil_row_prune.hpp");

        type Qwen4PlanDesc = crate::ffi::raw::Qwen4PlanDesc;
        type Qwen4LayerCacheDesc = crate::ffi::raw::Qwen4LayerCacheDesc;
        type Qwen4StepOut = crate::ffi::raw::Qwen4StepOut;

        fn oxil_metal_qwen4_forward_batch_pruned(
            plan: &Qwen4PlanDesc,
            stream_ids: &[u64],
            caches_flat: &[Qwen4LayerCacheDesc],
            tok_ids: &[u32],
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
            ple_emb_inline: &[u16],
            logits_out_buf: u64,
            logits_out_off: u64,
            compute_argmax: bool,
            prefer_metal4: bool,
            cutoffs: &[f32],
            top_ks: &[u32],
            pruned: &mut Vec<u64>,
        ) -> Result<Qwen4StepOut>;

        fn oxil_metal_row_prune_dense(
            logits: &[u8],
            vocab: u32,
            dtype: u32,
            cutoffs: &[f32],
            top_ks: &[u32],
            prefer_metal4: bool,
        ) -> Result<Vec<u64>>;
    }
}

/// One entry per row: `Some` holds `(token_id, logit)` candidates in ascending id order (empty for a
/// skipped row), `None` marks a row with more than `4096` candidates that needs its full logits.
pub type PrunedRows = Vec<Option<Vec<(u32, f32)>>>;

/// Per-row pruning request: keep what `top_k` candidates within `cutoff` of the row maximum can
/// reach (`top_k = 0`: everything within `cutoff`). A negative cutoff skips the row.
#[derive(Clone, Copy, Debug)]
pub struct RowPrune<'a> {
    /// One logit window per row.
    pub cutoffs: &'a [f32],
    /// One `top_k` per row.
    pub top_ks: &'a [u32],
}

/// [`crate::qwen4_forward_batch_step`] that also prunes every row of the dense logits it writes to
/// `logits_out` per `request`, inside the same command buffer.
///
/// # Errors
/// Fails unless `request` holds one plan per stream, or on a Metal execution error.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_batch_step_pruned(
    plan: &Qwen4PlanDesc,
    stream_ids: &[u64],
    caches_flat: &[Qwen4LayerCacheDesc],
    tok_ids: &[u32],
    ple_emb: Option<(RawBuf, bool)>,
    ple_inline: Option<(&[u16], bool)>,
    logits_out: RawBuf,
    compute_argmax: bool,
    prefer_metal4: bool,
    request: RowPrune<'_>,
) -> Result<(Qwen4StepOut, PrunedRows), MetalError> {
    let (pe_b, pe_o, pe_f16, pe_in) = ple_args(ple_emb, ple_inline);
    let mut words = Vec::new();
    let step = ffi::oxil_metal_qwen4_forward_batch_pruned(
        plan,
        stream_ids,
        caches_flat,
        tok_ids,
        pe_b,
        pe_o,
        pe_f16,
        pe_in,
        logits_out.mtl_buf,
        logits_out.offset,
        compute_argmax,
        prefer_metal4,
        request.cutoffs,
        request.top_ks,
        &mut words,
    )?;
    Ok((step, unpack(&words, tok_ids.len())?))
}

/// Runs the kernels over caller-provided little-endian `[rows, vocab]` logits of `dtype`
/// ([`crate::ffi_sampling::DTYPE_BF16`] and friends), in a command buffer of their own (exactness
/// tests and diagnostics; decoding prunes inside the step).
///
/// # Errors
/// Fails on a shape mismatch or a Metal execution error.
pub fn prune_dense(
    logits: &[u8],
    vocab: u32,
    dtype: u32,
    request: RowPrune<'_>,
    prefer_metal4: bool,
) -> Result<PrunedRows, MetalError> {
    let words = ffi::oxil_metal_row_prune_dense(
        logits,
        vocab,
        dtype,
        request.cutoffs,
        request.top_ks,
        prefer_metal4,
    )?;
    unpack(&words, request.cutoffs.len())
}

/// Splits the packed words: per row a count (`u64::MAX`: overflowed) and that many
/// `id << 32 | f32 bits` candidates.
fn unpack(words: &[u64], rows: usize) -> Result<PrunedRows, MetalError> {
    let truncated = || MetalError::Runtime("truncated row pruner output".into());
    let mut out = Vec::with_capacity(rows);
    let mut at = 0usize;
    for _ in 0..rows {
        let count = *words.get(at).ok_or_else(truncated)?;
        at += 1;
        if count == u64::MAX {
            out.push(None);
            continue;
        }
        let count = usize::try_from(count).map_err(|_| truncated())?;
        let row = words.get(at..at + count).ok_or_else(truncated)?;
        at += count;
        #[allow(clippy::cast_possible_truncation)]
        let row = row
            .iter()
            .map(|&w| ((w >> 32) as u32, f32::from_bits(w as u32)))
            .collect();
        out.push(Some(row));
    }
    Ok(out)
}
