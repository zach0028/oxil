//! Qwen4 `MHSP` v1/v2 hybrid recurrent-state hydration, bounded MLX hydrated-cache LRU,
//! startup op warmup, and zero-scrubbing for [`Qwen4Cache`].

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};

use oxil_backend::{ComputeBackend, MlxBackend, RawDType, Tensor, TensorShape, TokenId};
use oxil_mongrelkv::{
    HydrationDType, Qwen4LayerKind, Qwen4MhspHydration, Qwen4TargetGeometry,
    extract_mhsp_raw_index_tail, f32_to_act_bytes_checked, permute_qwen4_gdn_conv_v_head_mod_hk,
    permute_qwen4_gdn_recurrent_v_head_mod_hk, trailing_ple_token_history,
};

use crate::ModelError;
use crate::config::{LayerKind, Qwen4MoeTextConfig};
use crate::qwen4::cache::{AttentionLayerCache, GdnLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::hypic_ops::empty_report;
use crate::qwen4::serving::ServingPrefillOutput;
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

/// Default maximum hydrated MLX [`Qwen4Cache`] templates retained in [`HydratedQwen4CacheLru`].
pub const DEFAULT_HYDRATED_QWEN4_CACHE_ENTRIES: usize = 4;
/// Default device byte ceiling for [`HydratedQwen4CacheLru`] (`512 MiB`).
pub const DEFAULT_HYDRATED_QWEN4_CACHE_BYTES: u64 = 512 * 1024 * 1024;

/// Isolation key for [`HydratedQwen4CacheLru`] binding tenant, page digest, prompt/base
/// provenance (`isolation_salt`), weight checkpoint namespace, activation dtype, KV mode, and
/// prefix length (`n_pos`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HydratedQwen4CacheKey {
    /// Cryptographic `mongrelkv:<sha256>` isolation salt from the verified plan.
    pub isolation_salt: String,
    /// Checkpoint-digest-qualified weight namespace (`<model_id>@w:<blake3>`).
    pub cache_namespace: String,
    /// Activation precision (`true` = `F16`, `false` = `BF16`).
    pub act_is_f16: bool,
    /// GDN V-head layout (`true` = GGUF `[v_per_k, HK]`, `false` = canonical HF `[HK, v_per_k]`).
    pub v_head_mod_hk: bool,
    /// Live KV cache quantization mode.
    pub kv_mode: KvQuantMode,
    /// Hydrated prefix token length.
    pub n_pos: u32,
}

/// Bounded true-LRU device cache holding immutable, materialized [`Qwen4Cache`] templates
/// hydrated from verified `MHSP` pages so repeated requests skip 63+ MB host-to-MLX uploads.
///
/// Returned clones share immutable backing `mx::array` buffers via MLX reference counting
/// (refcount >= 2) and automatically CoW-detach on first write inside MLX `slice_update` or
/// Direct Metal `ensure_mutable_metal_buf_batch`, guaranteeing zero cross-request mutation.
pub struct HydratedQwen4CacheLru {
    max_entries: usize,
    max_bytes: u64,
    total_bytes: u64,
    entries: HashMap<HydratedQwen4CacheKey, (Qwen4Cache, u64)>,
    order: VecDeque<HydratedQwen4CacheKey>,
}

impl Default for HydratedQwen4CacheLru {
    fn default() -> Self {
        Self::new()
    }
}

impl HydratedQwen4CacheLru {
    /// Creates a bounded hydrated MLX cache with default limits (`4` entries, `512 MiB`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_HYDRATED_QWEN4_CACHE_ENTRIES,
            DEFAULT_HYDRATED_QWEN4_CACHE_BYTES,
        )
    }

    /// Creates a bounded hydrated MLX cache with explicit entry and device byte ceilings.
    #[must_use]
    pub fn with_limits(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Returns the number of currently cached hydrated templates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no hydrated templates are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns total device bytes accounted across all cached hydrated templates.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Looks up `key`, promotes it to MRU on hit, and returns a CoW-isolated clone of the
    /// materialized [`Qwen4Cache`] template.
    pub fn get_cloned(&mut self, key: &HydratedQwen4CacheKey) -> Option<Qwen4Cache> {
        let cloned = self
            .entries
            .get(key)
            .map(|(cache, _)| clone_qwen4_cache(cache))?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
        Some(cloned)
    }

    /// Caches a materialized, immutable [`Qwen4Cache`] template under `key`, evicting oldest
    /// LRU entries as needed to stay within `(max_entries, max_bytes)`.
    pub fn insert(&mut self, key: HydratedQwen4CacheKey, cache: &Qwen4Cache) {
        let nbytes = cache
            .kv_nbytes()
            .saturating_add(cache.indexer_nbytes())
            .saturating_add(cache.gdn_nbytes());
        if self.max_entries == 0 || self.max_bytes == 0 || nbytes > self.max_bytes {
            return;
        }
        if let Some((_, prev_bytes)) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
            self.order.retain(|k| k != &key);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(nbytes) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
            }
        }
        self.entries
            .insert(key.clone(), (clone_qwen4_cache(cache), nbytes));
        self.order.push_back(key);
        self.total_bytes = self.total_bytes.saturating_add(nbytes);
    }

    /// Drops every cached hydrated template (used under memory pressure reclamation), returning
    /// the number of entries released.
    pub fn clear(&mut self) -> usize {
        let dropped = self.entries.len();
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
        dropped
    }
}

fn clone_qwen4_cache(src: &Qwen4Cache) -> Qwen4Cache {
    let layers = src
        .layers
        .iter()
        .map(|slot| match slot {
            LayerCache::Gdn(g) => LayerCache::Gdn(GdnLayerCache {
                conv_state: g.conv_state.clone(),
                recurrent_state: g.recurrent_state.clone(),
                ple_conv_state: g.ple_conv_state.clone(),
                ple_token_history: g.ple_token_history.clone(),
            }),
            LayerCache::Attention(a) => LayerCache::Attention(AttentionLayerCache {
                kv_mode: a.kv_mode,
                keys: a.keys.clone(),
                values: a.values.clone(),
                k_tq4: a.k_tq4.clone(),
                v_tq4: a.v_tq4.clone(),
                raw_index_tail: a.raw_index_tail.clone(),
                raw_index_tail_len: a.raw_index_tail_len,
                pooled_index_keys: a.pooled_index_keys.clone(),
                quest_bounds: a.quest_bounds.clone(),
                offset: a.offset,
                mrope_position_delta: a.mrope_position_delta,
                raw_index_len: a.raw_index_len,
                pooled_blocks: a.pooled_blocks,
                quest_pages: a.quest_pages,
                qsa_quest_pages_override: a.qsa_quest_pages_override,
                probe_quest_recall: a.probe_quest_recall,
                last_quest_recall: a.last_quest_recall,
            }),
        })
        .collect();
    Qwen4Cache { layers }
}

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

/// Hydrates a fresh isolated [`Qwen4Cache`] from a validated [`Qwen4MhspHydration`] plan using
/// canonical HF `[HK, v_per_k]` GDN V-head ordering (`v_head_mod_hk = false`).
pub fn hydrate_qwen4_cache_from_mhsp(
    backend: &MlxBackend,
    cfg: &Qwen4MoeTextConfig,
    plan: &Qwen4MhspHydration,
    kv_mode: KvQuantMode,
    act_is_f16: bool,
) -> Result<Qwen4Cache, ModelError> {
    hydrate_qwen4_cache_from_mhsp_with_layout(backend, cfg, plan, kv_mode, act_is_f16, false)
}

/// Hydrates a fresh isolated [`Qwen4Cache`] from a validated [`Qwen4MhspHydration`] plan with
/// explicit GDN V-head layout handling.
///
/// Restores v1/v2 GDN recurrent state directly into FP32 (`[1, Hv, Dv, Dk]`), restores GDN/PLE
/// conv states and QSA K/V + indexer state into the model's activation dtype (`Bf16`/`F16`),
/// permutes GDN V-heads from canonical HF `[HK, v_per_k]` into `llama.cpp` GGUF `[v_per_k, HK]`
/// order when `v_head_mod_hk` is `true`, and configures exact 1-stage QSA indexer selection
/// (`qsa_quest_pages_override = Some(0)`). Fails closed when `kv_mode == KvQuantMode::TurboQuant4`
/// so quantized KV is never corrupted.
pub fn hydrate_qwen4_cache_from_mhsp_with_layout(
    backend: &MlxBackend,
    cfg: &Qwen4MoeTextConfig,
    plan: &Qwen4MhspHydration,
    kv_mode: KvQuantMode,
    act_is_f16: bool,
    v_head_mod_hk: bool,
) -> Result<Qwen4Cache, ModelError> {
    if kv_mode != KvQuantMode::Bf16 {
        return Err(ModelError::UnsupportedFormat(
            "MongrelKV MHSP hydration requires BF16/F16 KV mode (--kv-quant bf16); \
             TurboQuant4 direct injection is not supported"
                .into(),
        ));
    }
    let expected = qwen4_target_geometry(cfg);
    let expected_gdn_c = expected
        .gdn_nk
        .checked_mul(expected.gdn_dk)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_add(expected.gdn_nv.checked_mul(expected.gdn_dv)?));
    if plan.gdn_dconv == 0
        || expected_gdn_c != Some(plan.gdn_c)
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
            let conv_buf: Cow<'_, [f32]> = if v_head_mod_hk {
                Cow::Owned(
                    permute_qwen4_gdn_conv_v_head_mod_hk(
                        conv,
                        (plan.gdn_dconv - 1) as usize,
                        expected.gdn_nk as usize,
                        plan.gdn_nv as usize,
                        plan.gdn_dk as usize,
                        plan.gdn_dv as usize,
                    )
                    .map_err(|e| ModelError::InvalidShape(e.to_string()))?,
                )
            } else {
                Cow::Borrowed(conv)
            };
            let conv_t = f32_slice_to_act_tensor(
                backend,
                &conv_buf,
                &[1, (plan.gdn_dconv - 1) as usize, plan.gdn_c as usize],
                act_is_f16,
            )?;
            slot.conv_state = Some(conv_t);
        }
        if let Some(rec) = g.recurrent_state.as_deref() {
            // Finiteness and canonical Int8Group32 invariants are already enforced in parallel
            // by `oxil_mongrelkv::decode_recurrent_state_checked` before reaching MLX upload;
            // skip the redundant 63 MB single-threaded host rescan here.
            let rec_buf: Cow<'_, [f32]> = if v_head_mod_hk {
                Cow::Owned(
                    permute_qwen4_gdn_recurrent_v_head_mod_hk(
                        rec,
                        expected.gdn_nk as usize,
                        plan.gdn_nv as usize,
                        plan.gdn_dv as usize,
                        plan.gdn_dk as usize,
                    )
                    .map_err(|e| ModelError::InvalidShape(e.to_string()))?,
                )
            } else {
                Cow::Borrowed(rec)
            };
            let shape = TensorShape::new(vec![
                1,
                plan.gdn_nv as usize,
                plan.gdn_dv as usize,
                plan.gdn_dk as usize,
            ]);
            slot.recurrent_state = Some(backend.tensor_from_f32(&rec_buf, &shape)?);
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
    prefill_qwen4_from_mhsp_inner(
        backend,
        model,
        plan,
        kv_mode,
        None,
        suffix_tokens,
        max_tokens,
    )
}

/// Same as [`prefill_qwen4_from_mhsp`], backed by a bounded [`HydratedQwen4CacheLru`] so repeated
/// requests for the same verified `MHSP` page skip 63+ MB host-to-MLX uploads while preserving
/// strict per-request CoW isolation.
#[allow(clippy::too_many_arguments)]
pub fn prefill_qwen4_from_mhsp_cached(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    plan: &Qwen4MhspHydration,
    kv_mode: KvQuantMode,
    cache_namespace: &str,
    hydrated_lru: &mut HydratedQwen4CacheLru,
    suffix_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<ServingPrefillOutput, ModelError> {
    prefill_qwen4_from_mhsp_inner(
        backend,
        model,
        plan,
        kv_mode,
        Some((cache_namespace, hydrated_lru)),
        suffix_tokens,
        max_tokens,
    )
}

fn prefill_qwen4_from_mhsp_inner(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    plan: &Qwen4MhspHydration,
    kv_mode: KvQuantMode,
    lru_ctx: Option<(&str, &mut HydratedQwen4CacheLru)>,
    suffix_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<ServingPrefillOutput, ModelError> {
    if suffix_tokens.is_empty() {
        return Err(ModelError::InvalidShape(
            "MongrelKV suffix_tokens must not be empty".into(),
        ));
    }
    let act_is_f16 = model.act_is_f16(backend);
    let v_head_mod_hk = model.has_gdn_v_head_mod_hk();
    let mut cache = if let Some((ns, lru)) = lru_ctx {
        let key = HydratedQwen4CacheKey {
            isolation_salt: plan.isolation.salt.clone(),
            cache_namespace: ns.to_owned(),
            act_is_f16,
            v_head_mod_hk,
            kv_mode,
            n_pos: plan.n_pos,
        };
        if let Some(hit) = lru.get_cloned(&key) {
            hit
        } else {
            let fresh = hydrate_qwen4_cache_from_mhsp_with_layout(
                backend,
                &model.config,
                plan,
                kv_mode,
                act_is_f16,
                v_head_mod_hk,
            )?;
            lru.insert(key, &fresh);
            fresh
        }
    } else {
        hydrate_qwen4_cache_from_mhsp_with_layout(
            backend,
            &model.config,
            plan,
            kv_mode,
            act_is_f16,
            v_head_mod_hk,
        )?
    };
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

    /// Returns `true` when loaded GatedDeltaNet layers use `llama.cpp` GGUF `[v_per_k, HK]`
    /// V-head ordering (`v_head_mod_hk = true`) instead of canonical HF `[HK, v_per_k]`.
    #[must_use]
    pub fn has_gdn_v_head_mod_hk(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(&layer.attn_branch, AttentionBranch::Gdn(g) if g.v_head_mod_hk))
    }

    /// Startup warmup hook pre-compiling MLX/Metal operations exercised during MongrelKV `MHSP`
    /// hydration and CoW-isolated cache reserve (`tensor_from_raw_bytes`, `tensor_from_f32`,
    /// `slice_update_inplace`, `slice`, batched CoW detach, and sparse QSA PSOs) on tiny synthetic
    /// shapes so Request 0 avoids cold MLX/Metal JIT latency.
    pub fn warmup_mongrelkv_ops(
        &self,
        backend: &MlxBackend,
        kv_mode: KvQuantMode,
    ) -> Result<(), ModelError> {
        if kv_mode != KvQuantMode::Bf16 {
            return Ok(());
        }
        let act_is_f16 = self.act_is_f16(backend);
        let raw_dtype = if act_is_f16 {
            RawDType::F16
        } else {
            RawDType::Bf16
        };
        let n_kv = self.config.num_key_value_heads.max(1);
        let hd = self.config.head_dim.max(1);
        let idx_hd = self.config.indexer_head_dim.max(1);
        let stride = self.config.indexer_compress_ratio.max(1);
        let tiny_t = stride.min(4);

        let kv_bytes = vec![
            0_u8;
            n_kv.saturating_mul(tiny_t)
                .saturating_mul(hd)
                .saturating_mul(2)
        ];
        let kv_shape = TensorShape::new(vec![1, n_kv, tiny_t, hd]);
        let k_t = backend.tensor_from_raw_bytes(&kv_bytes, &kv_shape, raw_dtype)?;
        let v_t = backend.tensor_from_raw_bytes(&kv_bytes, &kv_shape, raw_dtype)?;

        let mut attn = AttentionLayerCache {
            kv_mode: KvQuantMode::Bf16,
            ..AttentionLayerCache::default()
        };
        let _ = attn.append_kv(backend, &k_t, &v_t)?;
        let pooled_bytes = vec![0_u8; idx_hd.saturating_mul(2)];
        let p_t = backend.tensor_from_raw_bytes(
            &pooled_bytes,
            &TensorShape::new(vec![1, 1, 1, idx_hd]),
            raw_dtype,
        )?;
        let _ = attn.append_pooled_index_keys(backend, &p_t)?;

        let gdn_tiny =
            backend.tensor_from_f32(&[0.0_f32; 16], &TensorShape::new(vec![1, 1, 4, 4]))?;
        let mut ev = backend.eval_batch();
        if let Some(k) = attn.keys.as_ref() {
            ev.push(k);
        }
        if let Some(v) = attn.values.as_ref() {
            ev.push(v);
        }
        if let Some(p) = attn.pooled_index_keys.as_ref() {
            ev.push(p);
        }
        ev.push(&gdn_tiny);
        ev.eval()?;

        // Exercise CoW-detached grow path used on hydrated cache template hits.
        let mut cloned_k = attn.keys.clone();
        let mut cloned_v = attn.values.clone();
        if let (Some(ck), Some(cv)) = (cloned_k.as_mut(), cloned_v.as_mut()) {
            let _ = backend.ensure_mutable_metal_buf_batch(&mut [ck, cv])?;
        }
        oxil_backend::oxil_metal::qwen4_warmup_sparse(act_is_f16);
        drop(cloned_k);
        drop(cloned_v);
        drop(attn);
        drop(gdn_tiny);
        backend.clear_cache();
        Ok(())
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
