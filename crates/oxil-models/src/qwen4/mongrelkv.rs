//! Qwen4 `MHSP` v1/v2 hybrid recurrent-state hydration and zero-scrubbing for [`Qwen4Cache`].

use oxil_backend::{ComputeBackend, MlxBackend, RawDType, Tensor, TensorShape, TokenId};
use oxil_mongrelkv::{
    HydrationDType, Qwen4LayerKind, Qwen4MhspHydration, Qwen4TargetGeometry,
    extract_mhsp_raw_index_tail, f32_to_act_bytes_checked, trailing_ple_token_history,
};

use crate::ModelError;
use crate::config::{LayerKind, Qwen4MoeTextConfig};
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::hypic_ops::empty_report;
use crate::qwen4::serving::ServingPrefillOutput;

/// Builds a canonical [`Qwen4TargetGeometry`] from an OXIL [`Qwen4MoeTextConfig`].
#[must_use]
pub fn qwen4_target_geometry(cfg: &Qwen4MoeTextConfig) -> Qwen4TargetGeometry {
    let layer_types: Vec<Qwen4LayerKind> = cfg
        .layer_types
        .iter()
        .map(|&k| match k {
            LayerKind::LinearAttention => Qwen4LayerKind::Gdn,
            LayerKind::FullAttention => Qwen4LayerKind::Qsa,
        })
        .collect();
    let n_qsa = u32::try_from(cfg.full_attention_layer_count()).unwrap_or(0);
    let n_gdn = u32::try_from(cfg.linear_layer_count()).unwrap_or(0);
    let ple_index = cfg.ple_layer_ids.first().map_or(0, |&one_based| {
        u32::try_from(one_based.saturating_sub(1)).unwrap_or(0)
    });
    Qwen4TargetGeometry {
        hidden: u32::try_from(cfg.hidden_size).unwrap_or(0),
        n_layers: u32::try_from(cfg.num_hidden_layers).unwrap_or(0),
        n_qsa,
        n_gdn,
        n_kv_heads: u32::try_from(cfg.num_key_value_heads).unwrap_or(0),
        head_dim: u32::try_from(cfg.head_dim).unwrap_or(0),
        idx_hd: u32::try_from(cfg.indexer_head_dim).unwrap_or(0),
        idx_kpool: u32::try_from(cfg.indexer_compress_ratio).unwrap_or(0),
        ple_index,
        hc: u32::try_from(cfg.hc_count).unwrap_or(0),
        gdn_nk: u32::try_from(cfg.linear_num_key_heads).unwrap_or(0),
        gdn_nv: u32::try_from(cfg.linear_num_value_heads).unwrap_or(0),
        gdn_dk: u32::try_from(cfg.linear_key_head_dim).unwrap_or(0),
        gdn_dv: u32::try_from(cfg.linear_value_head_dim).unwrap_or(0),
        gdn_dconv: u32::try_from(cfg.linear_conv_kernel_dim).unwrap_or(0),
        ple_conv_k: u32::try_from(cfg.ple_conv_kernel_size).unwrap_or(0),
        ple_ngram: u32::try_from(cfg.ngram_size).unwrap_or(0),
        vocab: u32::try_from(cfg.vocab_size).unwrap_or(0),
        layer_types,
        max_context_tokens: cfg.max_position_embeddings,
    }
}

/// Hydrates a fresh isolated [`Qwen4Cache`] from a validated [`Qwen4MhspHydration`] plan.
///
/// Restores v1/v2 GDN recurrent state directly into FP32 (`[1, Hv, Dv, Dk]`), restores GDN/PLE
/// conv states and QSA K/V + indexer state into the model's activation dtype (`Bf16`/`F16`),
/// and configures exact 1-stage QSA indexer selection (`qsa_quest_pages_override = Some(0)`).
/// Fails closed when `kv_mode == KvQuantMode::TurboQuant4` so quantized KV is never corrupted.
pub fn hydrate_qwen4_cache_from_mhsp(
    backend: &MlxBackend,
    cfg: &Qwen4MoeTextConfig,
    plan: &Qwen4MhspHydration,
    kv_mode: KvQuantMode,
    act_is_f16: bool,
) -> Result<Qwen4Cache, ModelError> {
    if kv_mode != KvQuantMode::Bf16 {
        return Err(ModelError::UnsupportedFormat(
            "MongrelKV MHSP hydration requires BF16/F16 KV mode (--kv-quant bf16); \
             TurboQuant4 direct injection is not supported"
                .into(),
        ));
    }
    let expected = qwen4_target_geometry(cfg);
    if plan.gdn_dconv == 0
        || plan.n_kv_heads != expected.n_kv_heads
        || plan.head_dim != expected.head_dim
        || plan.idx_hd != expected.idx_hd
        || plan.gdn_nv != expected.gdn_nv
        || plan.gdn_dv != expected.gdn_dv
        || plan.gdn_dk != expected.gdn_dk
        || plan.hidden != expected.hidden
        || plan.hc != expected.hc
    {
        return Err(ModelError::UnsupportedArchitecture(
            "MHSP hydration plan geometry does not match loaded Qwen4MoeTextConfig".into(),
        ));
    }
    let mut cache = Qwen4Cache::new_with_kv_mode(cfg, KvQuantMode::Bf16);
    let n_pos = plan.n_pos as usize;
    let n_kv = plan.n_kv_heads as usize;
    let hd = plan.head_dim as usize;
    let idx_hd = plan.idx_hd as usize;

    for g in &plan.gdn_layers {
        let idx = usize::from(g.layer_id);
        let Some(LayerCache::Gdn(slot)) = cache.layers.get_mut(idx) else {
            return Err(ModelError::InvalidShape(format!(
                "MHSP GDN layer {} does not match Qwen4Cache layout",
                g.layer_id
            )));
        };
        if n_pos > 0 && (g.conv_state.is_none() || g.recurrent_state.is_none()) {
            return Err(ModelError::InvalidShape(format!(
                "MHSP GDN layer {} missing required conv_state/recurrent_state for n_pos={n_pos}",
                g.layer_id
            )));
        }
        if let Some(conv) = g.conv_state.as_deref() {
            let conv_t = f32_slice_to_act_tensor(
                backend,
                conv,
                &[1, (plan.gdn_dconv - 1) as usize, plan.gdn_c as usize],
                act_is_f16,
            )?;
            slot.conv_state = Some(conv_t);
        }
        if let Some(rec) = g.recurrent_state.as_deref() {
            if rec.iter().any(|v| !v.is_finite()) {
                return Err(ModelError::InvalidShape(format!(
                    "MHSP GDN layer {} recurrent_state contains non-finite values",
                    g.layer_id
                )));
            }
            let shape = TensorShape::new(vec![
                1,
                plan.gdn_nv as usize,
                plan.gdn_dv as usize,
                plan.gdn_dk as usize,
            ]);
            slot.recurrent_state = Some(backend.tensor_from_f32(rec, &shape)?);
        }
        if u32::from(g.layer_id) == plan.ple_index {
            if !plan.ple_conv.is_empty() {
                let ple_len =
                    (plan.ple_conv_k.saturating_sub(1) as usize) * (plan.ple_ngram as usize);
                let hc_hidden = (plan.hc as usize) * (plan.hidden as usize);
                slot.ple_conv_state = Some(f32_slice_to_act_tensor(
                    backend,
                    &plan.ple_conv,
                    &[1, ple_len, hc_hidden],
                    act_is_f16,
                )?);
            }
            slot.ple_token_history = trailing_ple_token_history(
                &plan.ple_token_history,
                cfg.ngram_size,
                cfg.primary_eos_token_id(),
            );
        }
    }

    for q in &plan.qsa_layers {
        if q.is_mtp {
            continue;
        }
        let idx = usize::from(q.layer_id);
        let Some(LayerCache::Attention(attn)) = cache.layers.get_mut(idx) else {
            return Err(ModelError::InvalidShape(format!(
                "MHSP QSA layer {} does not match Qwen4Cache layout",
                q.layer_id
            )));
        };
        if n_pos > 0 {
            let expected_dtype = HydrationDType::from_act_is_f16(act_is_f16);
            let (k_t, v_t) = match q.kv_dtype {
                HydrationDType::F32 => (
                    f32_slice_to_act_tensor(
                        backend,
                        &q.k_h_t_d,
                        &[1, n_kv, n_pos, hd],
                        act_is_f16,
                    )?,
                    f32_slice_to_act_tensor(
                        backend,
                        &q.v_h_t_d,
                        &[1, n_kv, n_pos, hd],
                        act_is_f16,
                    )?,
                ),
                other if other == expected_dtype => {
                    let expected_bytes = n_kv
                        .checked_mul(n_pos)
                        .and_then(|v| v.checked_mul(hd))
                        .and_then(|v| v.checked_mul(2))
                        .ok_or_else(|| {
                            ModelError::InvalidShape("MHSP QSA KV byte size overflow".into())
                        })?;
                    let (Some(k_raw), Some(v_raw)) =
                        (q.k_act_bytes.as_deref(), q.v_act_bytes.as_deref())
                    else {
                        return Err(ModelError::InvalidShape(format!(
                            "MHSP QSA layer {} missing compact {:?} KV buffers",
                            q.layer_id, other
                        )));
                    };
                    if k_raw.len() != expected_bytes || v_raw.len() != expected_bytes {
                        return Err(ModelError::InvalidShape(format!(
                            "MHSP QSA layer {} compact KV byte length ({}/{}) != expected {expected_bytes}",
                            q.layer_id,
                            k_raw.len(),
                            v_raw.len()
                        )));
                    }
                    let shape = TensorShape::new(vec![1, n_kv, n_pos, hd]);
                    let raw_dtype = if act_is_f16 {
                        RawDType::F16
                    } else {
                        RawDType::Bf16
                    };
                    (
                        backend.tensor_from_raw_bytes(k_raw, &shape, raw_dtype)?,
                        backend.tensor_from_raw_bytes(v_raw, &shape, raw_dtype)?,
                    )
                }
                other => {
                    return Err(ModelError::InvalidShape(format!(
                        "MHSP QSA layer {} hydrated dtype {other:?} does not match model activation dtype {expected_dtype:?}",
                        q.layer_id
                    )));
                }
            };
            let _ = attn.append_kv(backend, &k_t, &v_t)?;
        }
        if n_pos > 0
            && (q.indexer_ring.is_none() || (q.n_pool > 0 && q.pooled_index_keys.is_none()))
        {
            return Err(ModelError::InvalidShape(format!(
                "MHSP QSA layer {} missing required indexer state for n_pos={n_pos}",
                q.layer_id
            )));
        }
        if let Some(pooled) = q.pooled_index_keys.as_deref()
            && q.n_pool > 0
        {
            let p_t = f32_slice_to_act_tensor(
                backend,
                pooled,
                &[1, 1, q.n_pool as usize, idx_hd],
                act_is_f16,
            )?;
            let _ = attn.append_pooled_index_keys(backend, &p_t)?;
            attn.qsa_quest_pages_override = Some(0);
        }
        let stride = (q.pool_stride as usize).max(1);
        let rem = n_pos % stride;
        let mut tail_buf = vec![0.0_f32; stride * idx_hd];
        if let Some(ring) = q.indexer_ring.as_deref() {
            let extracted = extract_mhsp_raw_index_tail(ring, n_pos, stride, idx_hd)
                .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            tail_buf[..extracted.len()].copy_from_slice(&extracted);
        }
        attn.raw_index_tail = Some(f32_slice_to_act_tensor(
            backend,
            &tail_buf,
            &[1, stride, idx_hd],
            act_is_f16,
        )?);
        attn.raw_index_tail_len = rem;
        attn.raw_index_len = n_pos;
    }

    cache.materialize(backend)?;
    Ok(cache)
}

/// Drops and resets every GDN, PLE, and QSA tensor inside `cache` on turn end or error.
pub fn scrub_qwen4_cache(cache: &mut Qwen4Cache) {
    for slot in &mut cache.layers {
        match slot {
            LayerCache::Gdn(gdn) => {
                gdn.conv_state = None;
                gdn.recurrent_state = None;
                gdn.ple_conv_state = None;
                gdn.ple_token_history.clear();
            }
            LayerCache::Attention(attn) => {
                attn.keys = None;
                attn.values = None;
                attn.k_tq4 = None;
                attn.v_tq4 = None;
                attn.raw_index_tail = None;
                attn.raw_index_tail_len = 0;
                attn.pooled_index_keys = None;
                attn.quest_bounds = None;
                attn.offset = 0;
                attn.raw_index_len = 0;
                attn.pooled_blocks = 0;
                attn.quest_pages = 0;
            }
        }
    }
}

/// Hydrates an isolated [`Qwen4Cache`] from `plan` and prefills `suffix_tokens` without
/// reading from or writing into `HypicStore` or `HotSessionPool`.
pub fn prefill_qwen4_from_mhsp(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    plan: &Qwen4MhspHydration,
    kv_mode: KvQuantMode,
    suffix_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<ServingPrefillOutput, ModelError> {
    if suffix_tokens.is_empty() {
        return Err(ModelError::InvalidShape(
            "MongrelKV suffix_tokens must not be empty".into(),
        ));
    }
    let act_is_f16 = model.act_is_f16(backend);
    let mut cache =
        hydrate_qwen4_cache_from_mhsp(backend, &model.config, plan, kv_mode, act_is_f16)?;
    let reserve_total = (plan.n_pos as usize)
        .saturating_add(suffix_tokens.len())
        .saturating_add(max_tokens.min(4_096));
    cache.reserve_tokens_typed(backend, &model.config, reserve_total, act_is_f16)?;

    let (hidden, _) = model.forward_hidden(backend, suffix_tokens, &mut cache, 0)?;
    let logits = model.logits_for_last_token(backend, &hidden)?;
    let h_shape = hidden.shape();
    let seq_len = i32::try_from(h_shape.get(1).copied().unwrap_or(1))
        .map_err(|_| ModelError::InvalidShape("hidden seq_len overflows i32".into()))?;
    let width = i32::try_from(h_shape.get(2).copied().unwrap_or(1))
        .map_err(|_| ModelError::InvalidShape("hidden width overflows i32".into()))?;
    let last_hidden = if seq_len > 1 {
        backend.slice(&hidden, &[0, seq_len - 1, 0], &[1, seq_len, width])?
    } else {
        hidden
    };

    let mut report = empty_report((plan.n_pos as usize).saturating_add(suffix_tokens.len()));
    report.prefix_reused_tokens = plan.n_pos as usize;
    report.recomputed_tokens = suffix_tokens.len();

    Ok(ServingPrefillOutput {
        logits,
        last_hidden,
        cache,
        mtp_state: None,
        dflash_ring: None,
        mid_checkpoints: Vec::new(),
        report,
        ssd_hydrated_chunks: 0,
        ssd_recorded_chunks: 0,
        ssd_hydrate_ms: 0.0,
    })
}

impl Qwen4MoeModel {
    /// Returns this model's canonical [`Qwen4TargetGeometry`] for `MHSP` validation.
    #[must_use]
    pub fn mongrelkv_geometry(&self) -> Qwen4TargetGeometry {
        qwen4_target_geometry(&self.config)
    }
}

fn f32_slice_to_act_tensor(
    backend: &MlxBackend,
    values: &[f32],
    dims: &[usize],
    act_is_f16: bool,
) -> Result<Tensor, ModelError> {
    let shape = TensorShape::new(dims.to_vec());
    let raw = f32_to_act_bytes_checked(values, act_is_f16)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let dtype = if act_is_f16 {
        RawDType::F16
    } else {
        RawDType::Bf16
    };
    Ok(backend.tensor_from_raw_bytes(&raw, &shape, dtype)?)
}
