//! Qwen4 `GatedDeltaNet` (`linear_attention`) block with fused 4-in-1 QMV & Metal decode prep.

use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::TrellisWarmupSig;
use crate::qwen4::cache::GdnLayerCache;
use crate::qwen4::hypic_probe::{PendingGdnCapture, PendingGdnSeam, concat_axis};
use crate::weights::{LinearWeights, WeightStore};
use crate::weights_fuse::fuse_linears_along_rows;

pub(super) struct PreparedGdnInputs {
    pub(super) batch: i32,
    pub(super) seq_len: i32,
    pub(super) q_norm: Tensor,
    pub(super) k_norm: Tensor,
    pub(super) values: Tensor,
    pub(super) decay: Tensor,
    pub(super) beta: Tensor,
    pub(super) out_gate: Tensor,
    pub(super) fused_qkv: Tensor,
    pub(super) conv_state_end: Tensor,
}

/// Linear-attention `GatedDeltaNet` layer (`O(1)` recurrent state per head).
pub struct GatedDeltaNetLayer {
    pub(super) num_k_heads: usize,
    pub(super) num_v_heads: usize,
    pub(super) head_k_dim: usize,
    pub(super) head_v_dim: usize,
    pub(super) conv_kernel_size: usize,
    eps: f32,
    pub(super) use_sigmoid_gate: bool,
    /// `llama.cpp` `qwen4exp` GGUFs store all GDN V-head tensors in `[v_per_k, HK]` order
    /// (`kh = hv % HK`), whereas HF/MLX uses `[HK, v_per_k]` (`kh = hv / (HV / HK)`).
    pub(super) v_head_mod_hk: bool,
    /// Fused `[in_proj_qkv ; in_proj_z ; in_proj_b ; in_proj_a]` (`[12352, 2048]` Q8).
    pub(super) in_proj_all: LinearWeights,
    pub(super) conv1d_weight: Tensor,
    pub(super) a_log: Tensor,
    pub(super) dt_bias: Tensor,
    pub(super) norm_weight: Tensor,
    pub(super) out_proj: LinearWeights,
}

impl GatedDeltaNetLayer {
    /// Loads `linear_attn.*` weights and fuses `in_proj_{qkv,z,b,a}` into one projection.
    pub fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
    ) -> Result<Self, ModelError> {
        let qkv = store.take_linear(&format!("{prefix}.in_proj_qkv"), quant)?;
        let z = store.take_linear(&format!("{prefix}.in_proj_z"), quant)?;
        let b = store.take_linear(&format!("{prefix}.in_proj_b"), quant)?;
        let a = store.take_linear(&format!("{prefix}.in_proj_a"), quant)?;
        let in_proj_all = fuse_linears_along_rows(backend, vec![qkv, z, b, a])?;

        let raw_conv1d = store.take_tensor(&format!("{prefix}.conv1d.weight"))?;
        let conv1d_weight = match raw_conv1d.shape().as_slice() {
            [_, 1, k] if *k > 1 => backend.transpose(&raw_conv1d, &[0, 2, 1])?,
            _ => raw_conv1d,
        };
        let a_log = store.take_tensor(&format!("{prefix}.A_log"))?;
        let dt_bias = store.take_tensor(&format!("{prefix}.dt_bias"))?;
        let norm_weight = store.take_tensor(&format!("{prefix}.norm.weight"))?;
        let out_proj = store.take_linear(&format!("{prefix}.out_proj"), quant)?;
        let mut ev = backend.eval_batch();
        ev.push(&conv1d_weight);
        ev.push(&a_log);
        ev.push(&dt_bias);
        ev.push(&norm_weight);
        out_proj.push_eval(&mut ev);
        ev.eval()?;

        Ok(Self {
            num_k_heads: config.linear_num_key_heads,
            num_v_heads: config.linear_num_value_heads,
            head_k_dim: config.linear_key_head_dim,
            head_v_dim: config.linear_value_head_dim,
            conv_kernel_size: config.linear_conv_kernel_dim,
            eps: config.rms_norm_eps,
            use_sigmoid_gate: config.output_gate_type == "sigmoid",
            v_head_mod_hk: false,
            in_proj_all,
            conv1d_weight,
            a_log,
            dt_bias,
            norm_weight,
            out_proj,
        })
    }

    pub(super) fn from_gguf_parts(
        config: &Qwen4MoeTextConfig,
        in_proj_all: LinearWeights,
        conv1d_weight: Tensor,
        a_log: Tensor,
        dt_bias: Tensor,
        norm_weight: Tensor,
        out_proj: LinearWeights,
    ) -> Self {
        Self {
            num_k_heads: config.linear_num_key_heads,
            num_v_heads: config.linear_num_value_heads,
            head_k_dim: config.linear_key_head_dim,
            head_v_dim: config.linear_value_head_dim,
            conv_kernel_size: config.linear_conv_kernel_dim,
            eps: config.rms_norm_eps,
            use_sigmoid_gate: config.output_gate_type == "sigmoid",
            v_head_mod_hk: true,
            in_proj_all,
            conv1d_weight,
            a_log,
            dt_bias,
            norm_weight,
            out_proj,
        }
    }

    /// Executes one prefill or fused Metal decode step and updates `cache` in place.
    pub fn forward(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut GdnLayerCache,
    ) -> Result<Tensor, ModelError> {
        let prep = self.prepare_inputs(backend, input, cache)?;
        let step = backend.gated_delta_update(
            &prep.q_norm,
            &prep.k_norm,
            &prep.values,
            &prep.decay,
            &prep.beta,
            cache.recurrent_state.as_ref(),
        )?;
        cache.recurrent_state = Some(step.next_state);
        self.finalize_output(
            backend,
            &step.output,
            &prep.out_gate,
            prep.batch,
            prep.seq_len,
        )
    }

    /// Runs `GatedDeltaNet` across `B` ragged streams packed into `input` (`[1, sum(T_b), H]`).
    ///
    /// Shares ONE `in_proj_all`, ONE batched `rms_norm_gated_fused_metal`, and ONE `out_proj`
    /// across all packed tokens while running causal `conv1d` and FP32 recurrence per stream.
    pub(super) fn forward_packed_batch(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        lengths: &[usize],
        caches: &mut [&mut GdnLayerCache],
    ) -> Result<Tensor, ModelError> {
        if lengths.is_empty() || lengths.len() != caches.len() {
            return Err(ModelError::InvalidShape(format!(
                "GDN packed batch mismatch: lengths={}, caches={}",
                lengths.len(),
                caches.len()
            )));
        }
        let fused = self.in_proj_all.forward(backend, input)?;
        let total_t = to_i32(lengths.iter().sum::<usize>())?;
        let fused_w = to_i32(fused.shape().last().copied().unwrap_or(0))?;
        let key_dim = to_i32(self.num_k_heads * self.head_k_dim)?;
        let value_dim = to_i32(self.num_v_heads * self.head_v_dim)?;
        let conv_dim = key_dim * 2 + value_dim;
        let can_fused = self.conv_kernel_size == 4
            && self.head_k_dim == self.head_v_dim
            && matches!(self.head_k_dim, 32 | 64 | 96 | 128);

        let mut rec_outs = Vec::with_capacity(lengths.len());
        let mut off = 0usize;
        for (&len_b, cache) in lengths.iter().zip(caches.iter_mut()) {
            let s0 = to_i32(off)?;
            let s1 = to_i32(off + len_b)?;
            let l_b = to_i32(len_b)?;
            let fused_b = backend.slice(&fused, &[0, s0, 0], &[1, s1, fused_w])?;
            let prep = if can_fused {
                self.prepare_inputs_fused(backend, &fused_b, cache, l_b)?
            } else {
                self.prepare_inputs_unfused(backend, &fused_b, cache, 1, l_b)?
            };
            let step = backend.gated_delta_update(
                &prep.q_norm,
                &prep.k_norm,
                &prep.values,
                &prep.decay,
                &prep.beta,
                cache.recurrent_state.as_ref(),
            )?;
            cache.recurrent_state = Some(step.next_state);
            rec_outs.push(step.output);
            off += len_b;
        }
        let rec_all = concat_axis(backend, &rec_outs, 1)?;
        self.finalize_output_fused(backend, &rec_all, &fused, conv_dim, 1, total_t)
    }

    /// Executes one chunk forward pass and returns lazy capture handles for batched affine extraction.
    pub(super) fn forward_capturing(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut GdnLayerCache,
        seam_tokens: usize,
    ) -> Result<(Tensor, PendingGdnCapture), ModelError> {
        let prep = self.prepare_inputs(backend, input, cache)?;
        let s_start = match cache.recurrent_state.as_ref() {
            Some(st) => st.clone(),
            None => backend.zeros_f32(&[
                prep.batch,
                to_i32(self.num_v_heads)?,
                to_i32(self.head_v_dim)?,
                to_i32(self.head_k_dim)?,
            ])?,
        };
        let gamma_full = backend.gdn_gamma_tensor(&prep.decay)?;
        let seq_usize = usize::try_from(prep.seq_len).unwrap_or(0);

        let pending = if seam_tokens > 0 && seq_usize > seam_tokens {
            let sw = to_i32(seam_tokens)?;
            let hk = to_i32(
                prep.k_norm
                    .shape()
                    .get(2)
                    .copied()
                    .unwrap_or(self.num_k_heads),
            )?;
            let dk = to_i32(self.head_k_dim)?;
            let hv = to_i32(self.num_v_heads)?;
            let dv = to_i32(self.head_v_dim)?;
            let b = prep.batch;
            let l = prep.seq_len;

            let q0 = backend.slice(&prep.q_norm, &[0, 0, 0, 0], &[b, sw, hk, dk])?;
            let k0 = backend.slice(&prep.k_norm, &[0, 0, 0, 0], &[b, sw, hk, dk])?;
            let v0 = backend.slice(&prep.values, &[0, 0, 0, 0], &[b, sw, hv, dv])?;
            let g0 = backend.slice(&prep.decay, &[0, 0, 0], &[b, sw, hv])?;
            let b0 = backend.slice(&prep.beta, &[0, 0, 0], &[b, sw, hv])?;
            let step0 = backend.gated_delta_update(&q0, &k0, &v0, &g0, &b0, Some(&s_start))?;

            let q1 = backend.slice(&prep.q_norm, &[0, sw, 0, 0], &[b, l, hk, dk])?;
            let k1 = backend.slice(&prep.k_norm, &[0, sw, 0, 0], &[b, l, hk, dk])?;
            let v1 = backend.slice(&prep.values, &[0, sw, 0, 0], &[b, l, hv, dv])?;
            let g1 = backend.slice(&prep.decay, &[0, sw, 0], &[b, l, hv])?;
            let b1 = backend.slice(&prep.beta, &[0, sw, 0], &[b, l, hv])?;
            let step1 =
                backend.gated_delta_update(&q1, &k1, &v1, &g1, &b1, Some(&step0.next_state))?;

            let out = backend.concat2(&step0.output, &step1.output, 1)?;
            let gamma_body = backend.gdn_gamma_tensor(&g1)?;
            cache.recurrent_state = Some(step1.next_state.clone());
            let projected =
                self.finalize_output(backend, &out, &prep.out_gate, prep.batch, prep.seq_len)?;
            (
                projected,
                PendingGdnCapture {
                    seam: Some(PendingGdnSeam {
                        k_seam: k0,
                        g_seam: g0,
                        beta_seam: b0,
                        k_body: k1,
                        g_body: g1,
                        beta_body: b1,
                        s_seam: step0.next_state,
                        gamma_body,
                        seam_tokens,
                    }),
                    k_full: prep.k_norm,
                    g_full: prep.decay,
                    beta_full: prep.beta,
                    s_start,
                    s_end: step1.next_state,
                    conv_state_end: prep.conv_state_end,
                    gamma_full,
                },
            )
        } else {
            let step = backend.gated_delta_update(
                &prep.q_norm,
                &prep.k_norm,
                &prep.values,
                &prep.decay,
                &prep.beta,
                Some(&s_start),
            )?;
            cache.recurrent_state = Some(step.next_state.clone());
            let projected = self.finalize_output(
                backend,
                &step.output,
                &prep.out_gate,
                prep.batch,
                prep.seq_len,
            )?;
            (
                projected,
                PendingGdnCapture {
                    seam: None,
                    k_full: prep.k_norm,
                    g_full: prep.decay,
                    beta_full: prep.beta,
                    s_start,
                    s_end: step.next_state,
                    conv_state_end: prep.conv_state_end,
                    gamma_full,
                },
            )
        };
        Ok(pending)
    }

    pub(super) fn prepare_inputs(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut GdnLayerCache,
    ) -> Result<PreparedGdnInputs, ModelError> {
        let shape = input.shape();
        let batch = to_i32(shape.first().copied().unwrap_or(1))?;
        let seq_len = to_i32(shape.get(1).copied().unwrap_or(1))?;

        let fused = self.in_proj_all.forward(backend, input)?;
        if batch == 1
            && self.conv_kernel_size == 4
            && self.head_k_dim == self.head_v_dim
            && matches!(self.head_k_dim, 32 | 64 | 96 | 128)
        {
            return self.prepare_inputs_fused(backend, &fused, cache, seq_len);
        }
        self.prepare_inputs_unfused(backend, &fused, cache, batch, seq_len)
    }

    fn prepare_inputs_unfused(
        &self,
        backend: &MlxBackend,
        fused: &Tensor,
        cache: &mut GdnLayerCache,
        batch: i32,
        seq_len: i32,
    ) -> Result<PreparedGdnInputs, ModelError> {
        let key_dim = to_i32(self.num_k_heads * self.head_k_dim)?;
        let value_dim = to_i32(self.num_v_heads * self.head_v_dim)?;
        let conv_dim = key_dim * 2 + value_dim;
        let hk = to_i32(self.num_k_heads)?;
        let hv = to_i32(self.num_v_heads)?;
        let dk = to_i32(self.head_k_dim)?;
        let dv = to_i32(self.head_v_dim)?;
        let state_len = to_i32(self.conv_kernel_size - 1)?;

        let mixed_qkv = backend.slice(fused, &[0, 0, 0], &[batch, seq_len, conv_dim])?;
        let raw_out_gate = backend.slice(
            fused,
            &[0, 0, conv_dim],
            &[batch, seq_len, conv_dim + value_dim],
        )?;
        let beta_proj = backend.slice(
            fused,
            &[0, 0, conv_dim + value_dim],
            &[batch, seq_len, conv_dim + value_dim + hv],
        )?;
        let decay_proj = backend.slice(
            fused,
            &[0, 0, conv_dim + value_dim + hv],
            &[batch, seq_len, conv_dim + value_dim + 2 * hv],
        )?;
        let out_gate = backend.reshape(&raw_out_gate, &[batch, seq_len, hv, dv])?;

        let conv_state = match cache.conv_state.take() {
            Some(st) => st,
            None => backend.zeros_like_dtype(&[batch, state_len, conv_dim], &mixed_qkv)?,
        };
        let conv_input = backend.concat2(&conv_state, &mixed_qkv, 1)?;
        let total_len = state_len + seq_len;
        let conv_state_end = backend.slice(
            &conv_input,
            &[0, total_len - state_len, 0],
            &[batch, total_len, conv_dim],
        )?;
        cache.conv_state = Some(conv_state_end.clone());

        let conv_out = backend.silu(&backend.conv1d(
            &conv_input,
            &self.conv1d_weight,
            1,
            0,
            1,
            conv_dim,
        )?)?;

        let q_raw = backend.slice(&conv_out, &[0, 0, 0], &[batch, seq_len, key_dim])?;
        let k_raw = backend.slice(&conv_out, &[0, 0, key_dim], &[batch, seq_len, key_dim * 2])?;
        let v_raw = backend.slice(&conv_out, &[0, 0, key_dim * 2], &[batch, seq_len, conv_dim])?;

        let queries = backend.reshape(&q_raw, &[batch, seq_len, hk, dk])?;
        let keys = backend.reshape(&k_raw, &[batch, seq_len, hk, dk])?;
        let values = backend.reshape(&v_raw, &[batch, seq_len, hv, dv])?;

        let (q_norm, k_norm) = backend.gdn_normalize_qk(&queries, &keys)?;
        let (q_norm, k_norm) = self.adapt_qk_for_v_layout(backend, q_norm, k_norm)?;
        let (decay, beta) =
            backend.gdn_compute_g_beta(&self.a_log, &decay_proj, &beta_proj, &self.dt_bias)?;

        Ok(PreparedGdnInputs {
            batch,
            seq_len,
            q_norm,
            k_norm,
            values,
            decay,
            beta,
            out_gate,
            fused_qkv: mixed_qkv,
            conv_state_end,
        })
    }

    fn prepare_inputs_fused(
        &self,
        backend: &MlxBackend,
        fused: &Tensor,
        cache: &mut GdnLayerCache,
        seq_len: i32,
    ) -> Result<PreparedGdnInputs, ModelError> {
        let key_dim = to_i32(self.num_k_heads * self.head_k_dim)?;
        let value_dim = to_i32(self.num_v_heads * self.head_v_dim)?;
        let conv_dim = key_dim * 2 + value_dim;
        let hk = to_i32(self.num_k_heads)?;
        let hv = to_i32(self.num_v_heads)?;
        let dk = to_i32(self.head_k_dim)?;
        let dv = to_i32(self.head_v_dim)?;
        let state_len = to_i32(self.conv_kernel_size - 1)?;
        let prev_conv = match cache.conv_state.take() {
            Some(st) => st,
            None => backend.zeros_like_dtype(&[1, state_len, conv_dim], fused)?,
        };
        let prep = backend.gdn_decode_prep(
            &prev_conv,
            fused,
            &self.conv1d_weight,
            &self.a_log,
            &self.dt_bias,
            hk,
            hv,
            dk,
            value_dim,
        )?;
        let raw_out_gate = backend.slice(
            fused,
            &[0, 0, conv_dim],
            &[1, seq_len, conv_dim + value_dim],
        )?;
        let out_gate = backend.reshape(&raw_out_gate, &[1, seq_len, hv, dv])?;
        cache.conv_state = Some(prep.conv_state.clone());
        let (q_norm, k_norm) = self.adapt_qk_for_v_layout(backend, prep.q_norm, prep.k_norm)?;
        Ok(PreparedGdnInputs {
            batch: 1,
            seq_len,
            q_norm,
            k_norm,
            values: prep.values,
            decay: prep.decay,
            beta: prep.beta,
            out_gate,
            fused_qkv: fused.clone(),
            conv_state_end: prep.conv_state,
        })
    }

    pub(super) fn finalize_output(
        &self,
        backend: &MlxBackend,
        recurrence_out: &Tensor,
        out_gate: &Tensor,
        batch: i32,
        seq_len: i32,
    ) -> Result<Tensor, ModelError> {
        let value_dim = to_i32(self.num_v_heads * self.head_v_dim)?;
        let normed = backend.rms_norm_gated_metal(
            recurrence_out,
            &self.norm_weight,
            out_gate,
            self.eps,
            self.use_sigmoid_gate,
        )?;
        let flat = backend.reshape(&normed, &[batch, seq_len, value_dim])?;
        self.out_proj.forward(backend, &flat)
    }

    pub(super) fn finalize_output_fused(
        &self,
        backend: &MlxBackend,
        recurrence_out: &Tensor,
        fused: &Tensor,
        z_offset: i32,
        batch: i32,
        seq_len: i32,
    ) -> Result<Tensor, ModelError> {
        let value_dim = to_i32(self.num_v_heads * self.head_v_dim)?;
        let normed = backend.rms_norm_gated_fused_metal(
            recurrence_out,
            &self.norm_weight,
            fused,
            z_offset,
            self.eps,
            self.use_sigmoid_gate,
        )?;
        let flat = backend.reshape(&normed, &[batch, seq_len, value_dim])?;
        self.out_proj.forward(backend, &flat)
    }

    pub(super) fn adapt_k_for_v_layout(
        &self,
        backend: &MlxBackend,
        k_norm: Tensor,
    ) -> Result<Tensor, ModelError> {
        if self.v_head_mod_hk
            && self.num_v_heads > self.num_k_heads
            && self.num_v_heads.is_multiple_of(self.num_k_heads)
        {
            let rep = to_i32(self.num_v_heads / self.num_k_heads)?;
            return Ok(backend.tile(&k_norm, &[1, 1, rep, 1])?);
        }
        Ok(k_norm)
    }

    pub(super) fn adapt_qk_for_v_layout(
        &self,
        backend: &MlxBackend,
        q_norm: Tensor,
        k_norm: Tensor,
    ) -> Result<(Tensor, Tensor), ModelError> {
        if self.v_head_mod_hk
            && self.num_v_heads > self.num_k_heads
            && self.num_v_heads.is_multiple_of(self.num_k_heads)
        {
            let rep = to_i32(self.num_v_heads / self.num_k_heads)?;
            let q = backend.tile(&q_norm, &[1, 1, rep, 1])?;
            let k = backend.tile(&k_norm, &[1, 1, rep, 1])?;
            return Ok((q, k));
        }
        Ok((q_norm, k_norm))
    }

    pub(super) fn register_resident(&self, backend: &MlxBackend) {
        self.in_proj_all.register_resident(backend);
        self.out_proj.register_resident(backend);
    }

    pub(super) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        self.in_proj_all.collect_trellis_signatures(out);
        self.out_proj.collect_trellis_signatures(out);
    }
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use oxil_backend::{ComputeBackend, TensorShape, require_metal_backend};

    fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let mut x = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(i as u64);
                x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let low = u16::try_from((x ^ (x >> 31)) & 0xFFFF).unwrap_or(0);
                ((f32::from(low) / 32767.5) - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn gguf_v_head_mod_hk_matches_canonical_hf_gdn_layout() -> Result<(), Box<dyn std::error::Error>>
    {
        let backend = require_metal_backend!();
        let (h, hk, hv, d) = (128usize, 2usize, 6usize, 128usize);
        let v_per_k = hv / hk;
        let key_dim = hk * d;
        let val_dim = hv * d;
        let conv_dim = 2 * key_dim + val_dim;
        let fused_rows = conv_dim + val_dim + 2 * hv;

        // Permutation `gguf_idx = g * HK + kh` <- `hf_idx = kh * v_per_k + g`.
        let perm: Vec<usize> = (0..hv)
            .map(|hv_g| (hv_g % hk) * v_per_k + (hv_g / hk))
            .collect();

        let in_hf = det_vec(fused_rows * h, 11, 0.08);
        let mut in_gguf = in_hf.clone();
        for (hv_g, &hv_hf) in perm.iter().enumerate() {
            // V rows, Z rows, beta row, alpha row
            for base in [2 * key_dim, conv_dim] {
                let src = (base + hv_hf * d) * h;
                let dst = (base + hv_g * d) * h;
                in_gguf[dst..dst + d * h].copy_from_slice(&in_hf[src..src + d * h]);
            }
            for base in [conv_dim + val_dim, conv_dim + val_dim + hv] {
                let src = (base + hv_hf) * h;
                let dst = (base + hv_g) * h;
                in_gguf[dst..dst + h].copy_from_slice(&in_hf[src..src + h]);
            }
        }

        let conv_hf = det_vec(conv_dim * 4, 22, 0.12);
        let mut conv_gguf = conv_hf.clone();
        for (hv_g, &hv_hf) in perm.iter().enumerate() {
            let src = (2 * key_dim + hv_hf * d) * 4;
            let dst = (2 * key_dim + hv_g * d) * 4;
            conv_gguf[dst..dst + d * 4].copy_from_slice(&conv_hf[src..src + d * 4]);
        }

        let a_hf = det_vec(hv, 33, 0.4);
        let a_gguf: Vec<f32> = perm.iter().map(|&i| a_hf[i]).collect();
        let dt_hf = det_vec(hv, 44, 0.25);
        let dt_gguf: Vec<f32> = perm.iter().map(|&i| dt_hf[i]).collect();
        let norm_w = det_vec(d, 55, 0.1)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect::<Vec<_>>();

        let out_hf = det_vec(h * val_dim, 66, 0.08);
        let mut out_gguf = vec![0.0f32; h * val_dim];
        for r in 0..h {
            for (hv_g, &hv_hf) in perm.iter().enumerate() {
                let src = r * val_dim + hv_hf * d;
                let dst = r * val_dim + hv_g * d;
                out_gguf[dst..dst + d].copy_from_slice(&out_hf[src..src + d]);
            }
        }

        let mk_layer = |in_w: &[f32],
                        conv_w: &[f32],
                        a_w: &[f32],
                        dt_w: &[f32],
                        out_w: &[f32],
                        v_mod: bool|
         -> Result<GatedDeltaNetLayer, ModelError> {
            let mk_bf16 = |v: &[f32], sh: Vec<usize>| -> Result<Tensor, ModelError> {
                Ok(backend.cast_bf16(&backend.tensor_from_f32(v, &TensorShape::new(sh))?)?)
            };
            Ok(GatedDeltaNetLayer {
                num_k_heads: hk,
                num_v_heads: hv,
                head_k_dim: d,
                head_v_dim: d,
                conv_kernel_size: 4,
                eps: 1e-6,
                use_sigmoid_gate: false,
                v_head_mod_hk: v_mod,
                in_proj_all: LinearWeights::Dense(mk_bf16(in_w, vec![fused_rows, h])?),
                conv1d_weight: mk_bf16(conv_w, vec![conv_dim, 4, 1])?,
                a_log: backend.tensor_from_f32(a_w, &TensorShape::new(vec![hv]))?,
                dt_bias: mk_bf16(dt_w, vec![hv])?,
                norm_weight: mk_bf16(&norm_w, vec![d])?,
                out_proj: LinearWeights::Dense(mk_bf16(out_w, vec![h, val_dim])?),
            })
        };

        let layer_hf = mk_layer(&in_hf, &conv_hf, &a_hf, &dt_hf, &out_hf, false)?;
        let layer_gguf = mk_layer(&in_gguf, &conv_gguf, &a_gguf, &dt_gguf, &out_gguf, true)?;
        let layer_bug = mk_layer(&in_gguf, &conv_gguf, &a_gguf, &dt_gguf, &out_gguf, false)?;

        let x_pre = backend.cast_bf16(
            &backend.tensor_from_f32(&det_vec(5 * h, 77, 0.5), &TensorShape::new(vec![1, 5, h]))?,
        )?;
        let x_dec = backend.cast_bf16(
            &backend.tensor_from_f32(&det_vec(h, 88, 0.5), &TensorShape::new(vec![1, 1, h]))?,
        )?;

        let (mut c_hf, mut c_gguf, mut c_bug) = (
            GdnLayerCache::default(),
            GdnLayerCache::default(),
            GdnLayerCache::default(),
        );
        let (y_hf_p, _) = layer_hf.forward_capturing(&backend, &x_pre, &mut c_hf, 2)?;
        let (y_gguf_p, _) = layer_gguf.forward_capturing(&backend, &x_pre, &mut c_gguf, 2)?;
        let y_bug_p = layer_bug.forward(&backend, &x_pre, &mut c_bug)?;

        let y_hf_d = layer_hf.forward(&backend, &x_dec, &mut c_hf)?;
        let y_gguf_d = layer_gguf.forward(&backend, &x_dec, &mut c_gguf)?;
        let y_bug_d = layer_bug.forward(&backend, &x_dec, &mut c_bug)?;

        let rel_diff = |a: &Tensor, b: &Tensor| -> Result<f64, Box<dyn std::error::Error>> {
            let va = a.to_vec_f32()?;
            let vb = b.to_vec_f32()?;
            let mut e2 = 0.0f64;
            let mut r2 = 0.0f64;
            for (&x, &y) in va.iter().zip(&vb) {
                e2 += f64::from(x - y).powi(2);
                r2 += f64::from(x).powi(2);
            }
            Ok((e2 / r2.max(1e-12)).sqrt())
        };

        let pre_err = rel_diff(&y_hf_p, &y_gguf_p)?;
        let dec_err = rel_diff(&y_hf_d, &y_gguf_d)?;
        let bug_err = rel_diff(&y_hf_p, &y_bug_p)?.max(rel_diff(&y_hf_d, &y_bug_d)?);
        assert!(
            pre_err < 1e-2 && dec_err < 1e-2,
            "GGUF v_head_mod_hk diverged from HF canonical layout: pre={pre_err}, dec={dec_err}"
        );
        assert!(
            bug_err > 0.15,
            "expected unfixed layout to diverge strongly, got {bug_err}"
        );
        Ok(())
    }
}
