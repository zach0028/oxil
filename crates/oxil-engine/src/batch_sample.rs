//! Batch row sampling and per-stream token application for continuous batching.

use oxil_backend::{MlxBackend, TokenId};
use oxil_models::{BatchDecodeOut, Qwen4Tokenizer};

use crate::batch_slot::ActiveSlot;
use crate::grammar::{ConstrainedDecoder, ThinkStep};
use crate::sampler::BatchPrunePlan;
use crate::types::EngineError;

/// Samples one next token per active stream using a 3-tier zero-copy pipeline:
/// - Tier 0: Pure GPU `argmax_tokens[b]` for fast-greedy rows (`0` GPU pruner work).
/// - Tier 1: Single batched `logits_tail_pruned_per_row` call for all sampled/grammar rows.
/// - Tier 2: Single-row `backend.slice` fallback only for rows that overflow Tier 1 or fail
///   grammar exactness proof (never penalizing sibling rows).
pub(crate) fn sample_batch_rows(
    backend: &MlxBackend,
    tokenizer: &Qwen4Tokenizer,
    slots: &mut [ActiveSlot],
    out: &BatchDecodeOut,
) -> Result<Vec<TokenId>, EngineError> {
    let batch_size = slots.len();
    let vocab_len = tokenizer.vocab_size();
    let mut plans = Vec::with_capacity(batch_size);
    let mut cutoffs = Vec::with_capacity(batch_size);
    let mut top_ks = Vec::with_capacity(batch_size);
    let mut any_gpu_prune = false;

    for slot in slots.iter() {
        let plan = slot.batch_prune_plan(vocab_len);
        match plan {
            BatchPrunePlan::GpuPrune { cutoff, top_k } => {
                any_gpu_prune = true;
                cutoffs.push(cutoff);
                top_ks.push(top_k);
            }
            BatchPrunePlan::UseGpuArgmax | BatchPrunePlan::FullRowFallback => {
                cutoffs.push(-1.0);
                top_ks.push(0);
            }
        }
        plans.push(plan);
    }

    let mut pruned_rows = if any_gpu_prune {
        let logits = out.logits.as_ref().ok_or_else(|| {
            EngineError::Model(oxil_models::ModelError::InvalidShape(
                "missing batch logits for GPU tail pruning".into(),
            ))
        })?;
        Some(backend.logits_tail_pruned_per_row(logits, &cutoffs, &top_ks)?)
    } else {
        None
    };

    let mut results = Vec::with_capacity(batch_size);
    for (b, slot) in slots.iter_mut().enumerate() {
        // Defer `seen_tokens` recording for Phase A constrained slots until `preview_think_token`
        // accepts the token (preventing `RejectAndForceClose` from poisoning `presence_penalty`).
        let is_phase_a = slot
            .constrained
            .as_ref()
            .is_some_and(ConstrainedDecoder::is_think_phase);
        let is_phase_b = slot
            .constrained
            .as_ref()
            .is_some_and(|d| !d.is_think_phase());
        let tok = match plans[b] {
            BatchPrunePlan::UseGpuArgmax => {
                let t = *out.argmax_tokens.get(b).ok_or_else(|| {
                    EngineError::Model(oxil_models::ModelError::InvalidShape(
                        "missing GPU argmax token for batch row".into(),
                    ))
                })?;
                if !is_phase_a && slot.sampler.params().has_presence_penalty() {
                    slot.sampler.record_external_token(t);
                }
                t
            }
            BatchPrunePlan::GpuPrune { cutoff, top_k } => {
                let row_opt = pruned_rows
                    .as_mut()
                    .and_then(|v| v.get_mut(b))
                    .and_then(Option::take);
                let tier1 = match (row_opt, is_phase_b) {
                    (Some(row), true) => slot.constrained.as_ref().and_then(|dec| {
                        dec.try_sample_from_pruned_row(
                            &row,
                            cutoff,
                            top_k,
                            &mut slot.sampler,
                            tokenizer,
                        )
                    }),
                    (Some(row), false) => slot
                        .sampler
                        .sample_from_pruned_row_opt_record(row, !is_phase_a),
                    (None, _) => None,
                };
                match tier1 {
                    Some(t) => t,
                    None => sample_single_row_tier2(
                        backend,
                        tokenizer,
                        slot,
                        out,
                        b,
                        is_phase_b,
                        !is_phase_a,
                    )?,
                }
            }
            BatchPrunePlan::FullRowFallback => {
                sample_single_row_tier2(backend, tokenizer, slot, out, b, is_phase_b, !is_phase_a)?
            }
        };
        results.push(tok);
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn sample_single_row_tier2(
    backend: &MlxBackend,
    tokenizer: &Qwen4Tokenizer,
    slot: &mut ActiveSlot,
    out: &BatchDecodeOut,
    row_idx: usize,
    is_phase_b: bool,
    record_seen: bool,
) -> Result<TokenId, EngineError> {
    let logits = out.logits.as_ref().ok_or_else(|| {
        EngineError::Model(oxil_models::ModelError::InvalidShape(
            "missing batch logits for Tier 2 row fallback".into(),
        ))
    })?;
    let shape = logits.shape();
    let row_i32 = i32::try_from(row_idx).map_err(|_| {
        EngineError::Model(oxil_models::ModelError::InvalidShape(
            "batch row index overflows i32".into(),
        ))
    })?;
    let vocab_i32 = i32::try_from(*shape.last().unwrap_or(&0)).map_err(|_| {
        EngineError::Model(oxil_models::ModelError::InvalidShape(
            "vocab overflows i32".into(),
        ))
    })?;
    let row_slice = if shape.len() == 2 {
        backend.slice(logits, &[row_i32, 0], &[row_i32 + 1, vocab_i32])?
    } else {
        backend.slice(logits, &[0, row_i32, 0], &[1, row_i32 + 1, vocab_i32])?
    };
    let mut vals = row_slice.to_vec_f32()?;
    if slot.exclude_eos_next_step {
        slot.exclude_eos_next_step = false;
        for &eos in tokenizer.eos_ids() {
            if let Some(v) = vals.get_mut(eos.0 as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    if is_phase_b && let Some(dec) = slot.constrained.as_ref() {
        return Ok(dec.sample_from_full_row(&vals, &mut slot.sampler, tokenizer));
    }
    Ok(slot
        .sampler
        .sample_from_slice_opt_record(&vals, record_seen))
}

/// Applies `sampled` to `slot` (including grammar Phase A/B transition without KV rollback) and
/// returns `true` if `slot` should remain active for the next decode step.
pub(crate) fn apply_sampled_token(
    tokenizer: &Qwen4Tokenizer,
    slot: &mut ActiveSlot,
    sampled: TokenId,
) -> bool {
    if let Some(ref mut dec) = slot.constrained {
        if dec.is_think_phase() {
            let emit_tok = match dec.preview_think_token(tokenizer, sampled) {
                ThinkStep::Allow | ThinkStep::TransitionClean => {
                    let _ = dec.advance_token(tokenizer, sampled);
                    sampled
                }
                ThinkStep::RejectAndForceClose => {
                    // `sampled` has NOT been fed into `slot.cache` yet, so substituting `</think>`
                    // requires zero KV/GDN rollback!
                    if let Some(close_tok) = tokenizer.think_close_id() {
                        let _ = dec.advance_token(tokenizer, close_tok);
                        close_tok
                    } else {
                        let _ = dec.advance_token(tokenizer, sampled);
                        sampled
                    }
                }
            };
            slot.sampler.record_external_token(emit_tok);
            slot.next_input_token = emit_tok;
            let keep = slot.emitter.push_token(tokenizer, emit_tok);
            return keep && slot.remaining_tokens() > 0;
        }
        slot.constrained_steps += 1;
        let _ = dec.advance_token(tokenizer, sampled);
        slot.next_input_token = sampled;
        let keep = slot.emitter.push_token(tokenizer, sampled);
        return keep && slot.remaining_tokens() > 0;
    }

    if !slot.job.req.tools.is_empty()
        && tokenizer.is_eos(sampled)
        && !slot.emitter.has_visible_output_or_tool()
        && !slot.did_empty_eos_recovery
        && slot.remaining_tokens() > 1
    {
        slot.did_empty_eos_recovery = true;
        slot.sampler.unrecord_token(sampled);
        let bridge = if slot.emitter.is_in_think() {
            tokenizer.think_close_id()
        } else {
            tokenizer.encode_segment("\n", false).first().copied()
        };
        if let Some(emit_tok) = bridge {
            slot.exclude_eos_next_step = true;
            tracing::warn!(
                req_id = slot.job.req.id.0,
                was_in_think = slot.emitter.is_in_think(),
                "recovered from premature empty EOS on batched tool-enabled turn"
            );
            slot.sampler.record_external_token(emit_tok);
            slot.next_input_token = emit_tok;
            let keep = slot.emitter.push_token(tokenizer, emit_tok);
            return keep && slot.remaining_tokens() > 0;
        }
    }

    slot.next_input_token = sampled;
    let keep = slot.emitter.push_token(tokenizer, sampled);
    keep && slot.remaining_tokens() > 0
}
