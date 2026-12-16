//! Zero-MLX 1-Command-Buffer direct Metal 3/4 execution for [`DFlash2DraftModel`].
//!
//! Executes optional context KV scatter (`n_ctx <= 8`) + anchor/MASK embedding + all 5 causal
//! sliding-window layers + single-pass narrow-vocab `lm_head` + GPU Top-16 + bilinear selector
//! inside ONE Metal Command Buffer, emitting only 8 KB to shared memory.

use std::sync::OnceLock;

use oxil_backend::oxil_metal::{
    self, DFlashConvDesc, DFlashLayerDesc, DFlashLinearDesc, DFlashPlanDesc, RawBuf,
};
use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::{DFlashGroupedConv, to_i32};
use crate::qwen4::dflash_selector::{SelectedDraftPath, walk_lattice};
use crate::weights::{EmbeddingWeights, LinearWeights};

#[must_use]
pub(super) fn direct_dflash_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("OXIL_NO_DIRECT_DFLASH").as_deref(),
            Ok("1" | "true" | "TRUE")
        )
    })
}

#[must_use]
pub(super) fn prefer_metal4_queue() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if matches!(
            std::env::var("OXIL_NO_METAL4").as_deref(),
            Ok("1" | "true" | "TRUE")
        ) {
            return false;
        }
        if matches!(
            std::env::var("OXIL_FORCE_METAL4").as_deref(),
            Ok("1" | "true" | "TRUE")
        ) {
            return true;
        }
        // Use Metal 4 queues natively on Apple10+ (M5/M6 with hardware NAX); keep native
        // Metal 3 queues on Apple7/8/9 (M1..M4) to avoid macOS 27 MTL4 emulation p95 jitter.
        oxil_metal::probe_caps().has_metal4_nax
    })
}

/// Cached pinned `MTLBuffer` descriptor plan for a specific `(DFlash2, target)` pair.
pub(super) struct DFlashDirectCache {
    embed_key: (u64, u64),
    lm_head_key: (u64, u64),
    plan: DFlashPlanDesc,
}

pub(super) fn inspect_tensor_aligned(
    backend: &MlxBackend,
    t: &Tensor,
) -> Result<Option<(RawBuf, u32)>, ModelError> {
    let info = backend.inspect_metal_buf(t)?;
    if !info.is_contiguous || !info.raw.offset.is_multiple_of(16) {
        return Ok(None);
    }
    Ok(Some((info.raw, info.dtype)))
}

pub(super) fn inspect_linear(
    backend: &MlxBackend,
    lin: &LinearWeights,
) -> Result<Option<DFlashLinearDesc>, ModelError> {
    if let Some(w) = lin.as_dense() {
        let shape = w.shape();
        if shape.len() != 2 || !shape[1].is_multiple_of(64) {
            return Ok(None);
        }
        let Some((wb, dt)) = inspect_tensor_aligned(backend, w)? else {
            return Ok(None);
        };
        if dt != 0 && dt != 1 {
            return Ok(None);
        }
        return Ok(Some(DFlashLinearDesc {
            w_buf: wb.mtl_buf,
            w_off: wb.offset,
            s_buf: wb.mtl_buf,
            s_off: wb.offset,
            b_buf: wb.mtl_buf,
            b_off: wb.offset,
            out_features: u32::try_from(shape[0]).unwrap_or(0),
            in_features: u32::try_from(shape[1]).unwrap_or(0),
            bits: 0,
            group_size: 64,
            is_f16: dt == 1,
        }));
    }
    if let Some((w, s, b, bits, gs)) = lin.as_quantized_affine() {
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(gs, 32 | 64 | 128) {
            return Ok(None);
        }
        let w_shape = w.shape();
        let s_shape = s.shape();
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Ok(None);
        }
        let out_f = w_shape[0];
        let in_f = s_shape[1].saturating_mul(usize::try_from(gs).unwrap_or(0));
        if in_f == 0 || !in_f.is_multiple_of(64) {
            return Ok(None);
        }
        let (Some((wb, _)), Some((sb, s_dt)), Some((bb, b_dt))) = (
            inspect_tensor_aligned(backend, w)?,
            inspect_tensor_aligned(backend, s)?,
            inspect_tensor_aligned(backend, b)?,
        ) else {
            return Ok(None);
        };
        if s_dt != b_dt || (s_dt != 0 && s_dt != 1) {
            return Ok(None);
        }
        return Ok(Some(DFlashLinearDesc {
            w_buf: wb.mtl_buf,
            w_off: wb.offset,
            s_buf: sb.mtl_buf,
            s_off: sb.offset,
            b_buf: bb.mtl_buf,
            b_off: bb.offset,
            out_features: u32::try_from(out_f).unwrap_or(0),
            in_features: u32::try_from(in_f).unwrap_or(0),
            bits: u32::try_from(bits).unwrap_or(0),
            group_size: u32::try_from(gs).unwrap_or(64),
            is_f16: s_dt == 1,
        }));
    }
    Ok(None)
}

pub(super) fn inspect_embedding(
    backend: &MlxBackend,
    emb: &EmbeddingWeights,
    hidden_size: usize,
) -> Result<Option<DFlashLinearDesc>, ModelError> {
    match emb {
        EmbeddingWeights::Dense(w) => {
            let shape = w.shape();
            if shape.len() != 2 || shape[1] != hidden_size {
                return Ok(None);
            }
            let Some((wb, dt)) = inspect_tensor_aligned(backend, w)? else {
                return Ok(None);
            };
            if dt != 0 && dt != 1 {
                return Ok(None);
            }
            Ok(Some(DFlashLinearDesc {
                w_buf: wb.mtl_buf,
                w_off: wb.offset,
                s_buf: wb.mtl_buf,
                s_off: wb.offset,
                b_buf: wb.mtl_buf,
                b_off: wb.offset,
                out_features: u32::try_from(shape[0]).unwrap_or(0),
                in_features: u32::try_from(shape[1]).unwrap_or(0),
                bits: 0,
                group_size: 64,
                is_f16: dt == 1,
            }))
        }
        EmbeddingWeights::Quantized {
            weight,
            scales,
            biases: Some(b),
            bits,
            group_size,
            mode,
        } if mode == "affine"
            && matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
            && matches!(group_size, 32 | 64 | 128) =>
        {
            let w_shape = weight.shape();
            let s_shape = scales.shape();
            let in_f = s_shape
                .get(1)
                .copied()
                .unwrap_or(0)
                .saturating_mul(usize::try_from(*group_size).unwrap_or(0));
            if w_shape.len() != 2 || in_f != hidden_size {
                return Ok(None);
            }
            let (Some((wb, _)), Some((sb, s_dt)), Some((bb, b_dt))) = (
                inspect_tensor_aligned(backend, weight)?,
                inspect_tensor_aligned(backend, scales)?,
                inspect_tensor_aligned(backend, b)?,
            ) else {
                return Ok(None);
            };
            if s_dt != b_dt || (s_dt != 0 && s_dt != 1) {
                return Ok(None);
            }
            Ok(Some(DFlashLinearDesc {
                w_buf: wb.mtl_buf,
                w_off: wb.offset,
                s_buf: sb.mtl_buf,
                s_off: sb.offset,
                b_buf: bb.mtl_buf,
                b_off: bb.offset,
                out_features: u32::try_from(w_shape[0]).unwrap_or(0),
                in_features: u32::try_from(in_f).unwrap_or(0),
                bits: u32::try_from(*bits).unwrap_or(0),
                group_size: u32::try_from(*group_size).unwrap_or(64),
                is_f16: s_dt == 1,
            }))
        }
        _ => Ok(None),
    }
}

pub(super) fn empty_linear_desc() -> DFlashLinearDesc {
    DFlashLinearDesc {
        w_buf: 0,
        w_off: 0,
        s_buf: 0,
        s_off: 0,
        b_buf: 0,
        b_off: 0,
        out_features: 0,
        in_features: 0,
        bits: 0,
        group_size: 64,
        is_f16: false,
    }
}

fn inspect_conv(
    backend: &MlxBackend,
    conv_opt: Option<&DFlashGroupedConv>,
) -> Result<Option<DFlashConvDesc>, ModelError> {
    let Some(conv) = conv_opt else {
        return Ok(Some(DFlashConvDesc {
            present: false,
            taps: 0,
            num_groups: 0,
            group_size: 0,
            base_s0_buf: 0,
            base_s0_off: 0,
            base_s1_buf: 0,
            base_s1_off: 0,
            kernel_proj: empty_linear_desc(),
        }));
    };
    let (Some((b0, _)), Some((b1, _)), Some(kp)) = (
        inspect_tensor_aligned(backend, &conv.base_side0_f32)?,
        inspect_tensor_aligned(backend, &conv.base_side1_f32)?,
        inspect_linear(backend, &conv.kernel_projection)?,
    ) else {
        return Ok(None);
    };
    Ok(Some(DFlashConvDesc {
        present: true,
        taps: u32::try_from(conv.taps).unwrap_or(0),
        num_groups: u32::try_from(conv.num_groups).unwrap_or(0),
        group_size: u32::try_from(conv.group_size).unwrap_or(0),
        base_s0_buf: b0.mtl_buf,
        base_s0_off: b0.offset,
        base_s1_buf: b1.mtl_buf,
        base_s1_off: b1.offset,
        kernel_proj: kp,
    }))
}

impl DFlash2DraftModel {
    fn resolve_direct_plan(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
    ) -> Result<Option<DFlashPlanDesc>, ModelError> {
        let cfg = &self.config;
        if !direct_dflash_enabled()
            || cfg.head_dim != 128
            || cfg.num_attention_heads != cfg.num_key_value_heads * 8
            || cfg.selector_top_k != 16
            || !(2..=8).contains(&cfg.block_size)
            || cfg.vocab_size > 262_144
        {
            return Ok(None);
        }
        let Some(embed_tokens) = inspect_embedding(backend, &target.embed_tokens, cfg.hidden_size)?
        else {
            return Ok(None);
        };
        let Some(lm_head) = inspect_linear(backend, &target.lm_head)? else {
            return Ok(None);
        };
        let embed_key = (embed_tokens.w_buf, embed_tokens.w_off);
        let lm_head_key = (lm_head.w_buf, lm_head.w_off);

        if let Ok(guard) = self.direct_plan.lock()
            && let Some(cached) = guard.as_ref()
            && cached.embed_key == embed_key
            && cached.lm_head_key == lm_head_key
        {
            return Ok(Some(cached.plan.clone()));
        }

        let (
            Some(fc),
            Some((h_norm, 0)),
            Some((norm, 0)),
            Some(sel_hp),
            Some((pred_cb, 0)),
            Some((succ_cb, 0)),
        ) = (
            inspect_linear(backend, &self.fc)?,
            inspect_tensor_aligned(backend, &self.hidden_norm)?,
            inspect_tensor_aligned(backend, &self.norm)?,
            inspect_linear(backend, &self.selector.hidden_projection)?,
            inspect_tensor_aligned(backend, &self.selector.predecessor_codebook)?,
            inspect_tensor_aligned(backend, &self.selector.successor_codebook)?,
        )
        else {
            return Ok(None);
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (
                Some((iln, 0)),
                Some((pln, 0)),
                Some((qn, 0)),
                Some((kn, 0)),
                Some(ac),
                Some(mc),
                Some(qkv),
                Some(kv),
                Some(op),
                Some(gu),
                Some(dn),
            ) = (
                inspect_tensor_aligned(backend, &layer.input_layernorm)?,
                inspect_tensor_aligned(backend, &layer.post_attention_layernorm)?,
                inspect_tensor_aligned(backend, &layer.q_norm)?,
                inspect_tensor_aligned(backend, &layer.k_norm)?,
                inspect_conv(backend, layer.attention_conv.as_ref())?,
                inspect_conv(backend, layer.mlp_conv.as_ref())?,
                inspect_linear(backend, &layer.qkv_proj)?,
                inspect_linear(backend, &layer.kv_proj)?,
                inspect_linear(backend, &layer.o_proj)?,
                inspect_linear(backend, &layer.gate_up_proj)?,
                inspect_linear(backend, &layer.down_proj)?,
            )
            else {
                return Ok(None);
            };
            layers.push(DFlashLayerDesc {
                input_ln_buf: iln.mtl_buf,
                input_ln_off: iln.offset,
                post_attn_ln_buf: pln.mtl_buf,
                post_attn_ln_off: pln.offset,
                q_norm_buf: qn.mtl_buf,
                q_norm_off: qn.offset,
                k_norm_buf: kn.mtl_buf,
                k_norm_off: kn.offset,
                attn_conv: ac,
                mlp_conv: mc,
                qkv_proj: qkv,
                kv_proj: kv,
                o_proj: op,
                gate_up_proj: gu,
                down_proj: dn,
            });
        }

        let plan = DFlashPlanDesc {
            hidden_size: u32::try_from(cfg.hidden_size).unwrap_or(0),
            vocab_size: u32::try_from(cfg.vocab_size).unwrap_or(0),
            intermediate_size: u32::try_from(cfg.intermediate_size).unwrap_or(0),
            num_heads: u32::try_from(cfg.num_attention_heads).unwrap_or(0),
            num_kv_heads: u32::try_from(cfg.num_key_value_heads).unwrap_or(0),
            head_dim: u32::try_from(cfg.head_dim).unwrap_or(0),
            block_size: u32::try_from(cfg.block_size).unwrap_or(0),
            mask_token_id: cfg.mask_token_id,
            selector_rank: u32::try_from(cfg.selector_rank).unwrap_or(0),
            selector_top_k: u32::try_from(cfg.selector_top_k).unwrap_or(0),
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
            output_multiplier: cfg.output_multiplier,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            is_causal: cfg.is_causal,
            embed_tokens,
            lm_head,
            fc,
            hidden_norm_buf: h_norm.mtl_buf,
            hidden_norm_off: h_norm.offset,
            norm_buf: norm.mtl_buf,
            norm_off: norm.offset,
            sel_hidden_proj: sel_hp,
            sel_pred_cb_buf: pred_cb.mtl_buf,
            sel_pred_cb_off: pred_cb.offset,
            sel_succ_cb_buf: succ_cb.mtl_buf,
            sel_succ_cb_off: succ_cb.offset,
            layers,
        };
        if let Ok(mut guard) = self.direct_plan.lock() {
            *guard = Some(DFlashDirectCache {
                embed_key,
                lm_head_key,
                plan: plan.clone(),
            });
        }
        Ok(Some(plan))
    }

    /// Runs optional context KV scatter + full 5-layer `DFlash2` draft + single-pass narrow
    /// `lm_head` + selector inside ONE Metal 3/4 CB, falling back cleanly to MLX when needed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_block_fused(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        pending_ctx_hidden: Option<&Tensor>,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<SelectedDraftPath, ModelError> {
        if let Some(path) = self.try_propose_block_direct(
            target,
            backend,
            anchor,
            ring,
            pending_ctx_hidden,
            temperature,
            uniforms,
        )? {
            return Ok(path);
        }
        if let Some(taps) = pending_ctx_hidden {
            self.append_context_hidden_lazy(backend, taps, ring)?;
        }
        self.propose_block(target, backend, anchor, ring, temperature, uniforms)
    }

    /// Runs optional raw-buffer context KV scatter + full 5-layer `DFlash2` draft inside ONE Metal
    /// 3/4 CB (`0` MLX ops when consuming taps straight from direct `Qwen4`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_propose_block_direct_raw(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        pending_raw: Option<(RawBuf, bool, usize)>,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<Option<SelectedDraftPath>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok(None);
        };
        let (ctx_raw, ctx_is_f16, n_ctx) = match pending_raw {
            Some((buf, f16, n)) if n > 0 && n <= 8 => (Some(buf), f16, n),
            Some((_, _, 0)) | None => (None, false, 0),
            Some(_) => return Ok(None),
        };
        self.exec_direct_dflash_core(
            &plan,
            backend,
            anchor,
            ring,
            ctx_raw,
            ctx_is_f16,
            n_ctx,
            temperature,
            uniforms,
        )
    }

    /// Scatters `n_ctx <= 8` raw direct-Metal taps into `ring` (`anchor_id = u32::MAX` early exit)
    /// at end-of-turn so `HotSession` Turn 2 keeps a 100% up-to-date `DFlashKvRing`.
    pub(super) fn append_context_raw_direct(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        raw: RawBuf,
        is_f16: bool,
        n_ctx: usize,
        ring: &mut DFlashKvRing,
    ) -> Result<bool, ModelError> {
        if n_ctx == 0 || n_ctx > 8 {
            return Ok(n_ctx == 0);
        }
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok(false);
        };
        let _ = self.exec_direct_dflash_core(
            &plan,
            backend,
            TokenId(u32::MAX),
            ring,
            Some(raw),
            is_f16,
            n_ctx,
            0.0,
            &[],
        )?;
        Ok(true)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn try_propose_block_direct(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        pending_ctx_hidden: Option<&Tensor>,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<Option<SelectedDraftPath>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok(None);
        };

        // Validate optional context hidden `[1, n_ctx, K * H]` (`n_ctx <= 8`).
        let mut owned_ctx: Option<Tensor> = None;
        let (ctx_raw, ctx_is_f16, n_ctx) = if let Some(taps) = pending_ctx_hidden {
            let shape = taps.shape();
            let n = shape.get(1).copied().unwrap_or(0);
            let width = shape.get(2).copied().unwrap_or(0);
            let expected_w = self.config.target_layer_ids.len() * self.config.hidden_size;
            if n == 0 {
                (None, false, 0usize)
            } else if n > 8 || width != expected_w {
                return Ok(None);
            } else {
                let info = backend.inspect_metal_buf(taps)?;
                if info.dtype != 0 && info.dtype != 1 {
                    return Ok(None);
                }
                if info.is_contiguous && info.raw.offset.is_multiple_of(16) {
                    (Some(info.raw), info.dtype == 1, n)
                } else {
                    let mut c = taps.clone();
                    let ci = backend.ensure_mutable_metal_buf(&mut c)?;
                    if !ci.is_contiguous || !ci.raw.offset.is_multiple_of(16) {
                        return Ok(None);
                    }
                    owned_ctx = Some(c);
                    (Some(ci.raw), ci.dtype == 1, n)
                }
            }
        } else {
            (None, false, 0usize)
        };
        let out = self.exec_direct_dflash_core(
            &plan,
            backend,
            anchor,
            ring,
            ctx_raw,
            ctx_is_f16,
            n_ctx,
            temperature,
            uniforms,
        )?;
        drop(owned_ctx);
        Ok(out)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn exec_direct_dflash_core(
        &self,
        plan: &DFlashPlanDesc,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        ctx_raw: Option<RawBuf>,
        ctx_is_f16: bool,
        n_ctx: usize,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<Option<SelectedDraftPath>, ModelError> {
        let max_ctx = ring.max_ctx_tokens;
        let n_kv = to_i32(self.config.num_key_value_heads)?;
        let max_ctx_i32 = to_i32(max_ctx)?;
        let n_layers = self.layers.len();
        let mut ring_k_bufs = Vec::with_capacity(n_layers);
        let mut ring_k_offs = Vec::with_capacity(n_layers);
        let mut ring_v_bufs = Vec::with_capacity(n_layers);
        let mut ring_v_offs = Vec::with_capacity(n_layers);
        let mut ring_dtype: Option<u32> = None;

        for slot in &mut ring.layers {
            if n_ctx > 0 {
                if slot.keys.is_none() {
                    let z = backend.zeros_bf16(&[1, n_kv, max_ctx_i32, 128])?;
                    backend.eval(&z)?;
                    slot.keys = Some(z);
                }
                if slot.values.is_none() {
                    let z = backend.zeros_bf16(&[1, n_kv, max_ctx_i32, 128])?;
                    backend.eval(&z)?;
                    slot.values = Some(z);
                }
                // Mandatory CoW detach gate: protects `DFlashKvSnap` against in-place scatter!
                let k_info =
                    backend.ensure_mutable_metal_buf(slot.keys.as_mut().ok_or_else(|| {
                        ModelError::InvalidShape("missing ring key slot".into())
                    })?)?;
                let v_info =
                    backend.ensure_mutable_metal_buf(slot.values.as_mut().ok_or_else(|| {
                        ModelError::InvalidShape("missing ring val slot".into())
                    })?)?;
                if k_info.dtype != v_info.dtype || (k_info.dtype != 0 && k_info.dtype != 1) {
                    return Ok(None);
                }
                if ring_dtype.is_some_and(|d| d != k_info.dtype) {
                    return Ok(None);
                }
                ring_dtype = Some(k_info.dtype);
                ring_k_bufs.push(k_info.raw.mtl_buf);
                ring_k_offs.push(k_info.raw.offset);
                ring_v_bufs.push(v_info.raw.mtl_buf);
                ring_v_offs.push(v_info.raw.offset);
            } else if let (Some(k), Some(v)) = (slot.keys.as_ref(), slot.values.as_ref()) {
                let ki = backend.inspect_metal_buf(k)?;
                let vi = backend.inspect_metal_buf(v)?;
                if !ki.is_contiguous
                    || !vi.is_contiguous
                    || ki.dtype != vi.dtype
                    || (ki.dtype != 0 && ki.dtype != 1)
                {
                    return Ok(None);
                }
                if ring_dtype.is_some_and(|d| d != ki.dtype) {
                    return Ok(None);
                }
                ring_dtype = Some(ki.dtype);
                ring_k_bufs.push(ki.raw.mtl_buf);
                ring_k_offs.push(ki.raw.offset);
                ring_v_bufs.push(vi.raw.mtl_buf);
                ring_v_offs.push(vi.raw.offset);
            } else {
                ring_k_bufs.push(0);
                ring_k_offs.push(0);
                ring_v_bufs.push(0);
                ring_v_offs.push(0);
            }
        }
        let ring_is_f16 = ring_dtype == Some(1);

        let start_pos = to_i32(ring.seq_pos)?;
        let write_head = u32::try_from(ring.write_head).unwrap_or(0);
        let new_ctx_len = (ring.ctx_len + n_ctx).min(max_ctx);
        let pos_offset = to_i32(ring.seq_pos + n_ctx)?;

        let (vocab_prefix, vocab_tail_start, vocab_sub_n) = if plan.lm_head.bits > 0
            && let Some((pre, tail_start, tail_rows)) =
                ring.draft_vocab_subset(self.config.vocab_size, anchor)
            && usize::try_from(tail_start + tail_rows)
                .is_ok_and(|end| usize::try_from(plan.lm_head.out_features).unwrap_or(0) >= end)
        {
            (
                u32::try_from(pre).unwrap_or(0),
                u32::try_from(tail_start).unwrap_or(0),
                u32::try_from(pre + tail_rows).unwrap_or(0),
            )
        } else {
            (0, 0, plan.vocab_size)
        };

        // Synchronize pending MLX writes (e.g. `pending_ctx_hidden`) and commit residency once.
        backend.sync_for_metal();

        let step_out = oxil_metal::dflash_step(
            plan,
            ctx_raw,
            ctx_is_f16,
            u32::try_from(n_ctx).unwrap_or(0),
            write_head,
            start_pos,
            &ring_k_bufs,
            &ring_k_offs,
            &ring_v_bufs,
            &ring_v_offs,
            ring_is_f16,
            u32::try_from(max_ctx).unwrap_or(1),
            u32::try_from(new_ctx_len).unwrap_or(0),
            anchor.0,
            pos_offset,
            vocab_prefix,
            vocab_tail_start,
            vocab_sub_n,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;

        if n_ctx > 0 {
            ring.seq_pos += n_ctx;
            ring.ctx_len = new_ctx_len;
            ring.write_head = (ring.write_head + n_ctx) % max_ctx;
        }
        if anchor.0 == u32::MAX {
            return Ok(None);
        }

        let slots = self.config.num_proposals();
        let mut cand_ids = Vec::with_capacity(slots);
        let mut unary_logits = Vec::with_capacity(slots);
        for s in 0..slots {
            let base = s * 16;
            cand_ids.push(step_out.cand_ids[base..base + 16].to_vec());
            unary_logits.push(step_out.unary_logits[base..base + 16].to_vec());
        }
        Ok(Some(walk_lattice(
            anchor,
            &cand_ids,
            &unary_logits,
            &step_out.pair_scores,
            temperature,
            uniforms,
        )))
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::unwrap_used
)]
#[path = "dflash_direct_tests.rs"]
mod tests;
