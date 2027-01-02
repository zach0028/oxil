//! Reference CPU execution pools, atomic two-phase injection, zero-scrub eviction, and
//! prefix-cache isolation guards mirroring OXIL's `Qwen4Cache`, `Universal` KV, and `HotSessionPool`.

use std::collections::{BTreeMap, HashMap};

use crate::OxilMongrelKvError;
use crate::arch::{LayerAttentionKind, UniversalTargetGeometry};
use crate::hydrate::{
    CacheIsolationToken, CascadeChspHydration, HydrationDType, Qwen4MhspHydration,
    SparseMkkvHydration, escape_standard_cache_key, extract_mhsp_raw_index_tail,
    trailing_ple_token_history,
};

/// Per-layer KV storage inside [`SparseKvCpuPool`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseKvCpuLayer {
    /// True for global full-attention layers, false for local SWA layers.
    pub is_global: bool,
    /// Number of valid populated tokens (`0` on untouched SWA layers).
    pub populated_tokens: u32,
    /// Keys buffer `[n_kv_heads, populated_tokens, head_dim]`.
    pub k: Vec<f32>,
    /// Values buffer `[n_kv_heads, populated_tokens, head_dim]`.
    pub v: Vec<f32>,
}

/// Reference hybrid Global+SWA KV pool verifying sparse global-only injection and strict
/// SWA non-pollution with atomic two-phase staging and zero-scrub eviction.
#[derive(Debug, Clone)]
pub struct SparseKvCpuPool {
    /// Per-layer KV buffers indexed by decoder layer ID.
    pub layers: Vec<SparseKvCpuLayer>,
    /// Current logical sequence offset (`start_pos + total_tokens`).
    pub logical_pos: u32,
    /// Prefix positions over which SWA layers are intentionally empty.
    pub swa_skip_tokens: u32,
    /// Active prefix-cache isolation token (if hydrated from MongrelKV).
    pub isolation: Option<CacheIsolationToken>,
}

impl SparseKvCpuPool {
    /// Allocates an empty pool matching `target`.
    #[must_use]
    pub fn new(target: &UniversalTargetGeometry) -> Self {
        let layers = target
            .layer_kinds
            .iter()
            .map(|&kind| SparseKvCpuLayer {
                is_global: matches!(kind, LayerAttentionKind::Global),
                populated_tokens: 0,
                k: Vec::new(),
                v: Vec::new(),
            })
            .collect();
        Self {
            layers,
            logical_pos: 0,
            swa_skip_tokens: 0,
            isolation: None,
        }
    }

    /// Atomically injects a validated [`SparseMkkvHydration`] plan into the pool.
    ///
    /// Performs full two-phase validation before mutating any layer so a bad layer never
    /// leaves the pool partially populated. SWA layers omitted from `plan` remain strictly
    /// empty (`populated_tokens == 0`, empty buffers).
    pub fn inject_sparse(&mut self, plan: &SparseMkkvHydration) -> Result<(), OxilMongrelKvError> {
        let mut staged: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(plan.layers.len());
        let mut seen = std::collections::BTreeSet::new();
        let mut covered_global = 0usize;
        for layer in &plan.layers {
            let idx = usize::from(layer.layer_id);
            if !seen.insert(idx) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "duplicate layer_id {} in SparseMkkvHydration plan",
                    layer.layer_id
                )));
            }
            let Some(slot) = self.layers.get(idx) else {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "layer_id {} exceeds pool layer count {}",
                    layer.layer_id,
                    self.layers.len()
                )));
            };
            if slot.is_global != layer.is_global {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "layer {} is_global={} does not match pool slot is_global={}",
                    layer.layer_id, layer.is_global, slot.is_global
                )));
            }
            if layer.is_global {
                covered_global += 1;
            }
            if layer.kv_dtype != HydrationDType::F32 {
                return Err(OxilMongrelKvError::Validation(format!(
                    "SparseKvCpuPool requires FP32 hydration plan (layer {} has {:?})",
                    layer.layer_id, layer.kv_dtype
                )));
            }
            if layer.k_h_t_d.iter().any(|v| !v.is_finite())
                || layer.v_h_t_d.iter().any(|v| !v.is_finite())
            {
                return Err(OxilMongrelKvError::Validation(format!(
                    "non-finite value detected while staging layer {}",
                    layer.layer_id
                )));
            }
            staged.push((idx, layer.k_h_t_d.clone(), layer.v_h_t_d.clone()));
        }
        let expected_global = self.layers.iter().filter(|l| l.is_global).count();
        if covered_global != expected_global {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "SparseMkkvHydration plan covers {covered_global}/{expected_global} global layers (complete global coverage required)"
            )));
        }
        // Phase 2: commit atomically; untouched SWA layers remain strictly zero-length.
        for (idx, k, v) in staged {
            self.layers[idx].k = k;
            self.layers[idx].v = v;
            self.layers[idx].populated_tokens = plan.total_tokens;
        }
        self.logical_pos = plan.start_pos.saturating_add(plan.total_tokens);
        self.swa_skip_tokens = plan.swa_skip_tokens;
        self.isolation = Some(plan.isolation.clone());
        Ok(())
    }

    /// Zeroes and releases all injected KV buffers on eviction/drop.
    pub fn scrub(&mut self) {
        for layer in &mut self.layers {
            layer.k.fill(0.0);
            layer.v.fill(0.0);
            layer.k.clear();
            layer.v.clear();
            layer.populated_tokens = 0;
        }
        self.logical_pos = 0;
        self.swa_skip_tokens = 0;
        self.isolation = None;
    }
}

/// One GDN recurrent layer slot inside [`Qwen4CpuCache`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Qwen4CpuGdnSlot {
    /// Trailing causal depthwise conv frames `[gdn_dconv - 1, gdn_c]`.
    pub conv_state: Option<Vec<f32>>,
    /// FP32 recurrent delta-rule state `[gdn_nv, gdn_dv, gdn_dk]`.
    pub recurrent_state: Option<Vec<f32>>,
}

/// CPU mirror of OXIL's `Qwen4Cache` (`GdnLayerCache` + `AttentionLayerCache` + PLE + QSA indexer).
#[derive(Debug, Clone, Default)]
pub struct Qwen4CpuCache {
    /// Current token offset (`n_pos`).
    pub offset: u32,
    /// Per-layer GDN state keyed by `layer_id`.
    pub gdn_states: BTreeMap<u16, Qwen4CpuGdnSlot>,
    /// Per-layer QSA `(k_h_t_d, v_h_t_d, raw_index_tail, pooled_index_keys, n_pool)` keyed by `layer_id`.
    pub qsa_states: BTreeMap<u16, Qwen4CpuQsaSlot>,
    /// PLE dilated conv state (`ple_index` layer).
    pub ple_conv_state: Vec<f32>,
    /// Trailing PLE token history (`i64`).
    pub ple_token_history: Vec<i64>,
    /// Final hidden state for MTP seeding.
    pub last_h_nextn: Vec<f32>,
    /// Active prefix-cache isolation token.
    pub isolation: Option<CacheIsolationToken>,
}

/// One QSA attention slot inside [`Qwen4CpuCache`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Qwen4CpuQsaSlot {
    /// True if auxiliary MTP attention layer.
    pub is_mtp: bool,
    /// Keys `[1, n_kv_heads, n_pos, head_dim]`.
    pub keys: Vec<f32>,
    /// Values `[1, n_kv_heads, n_pos, head_dim]`.
    pub values: Vec<f32>,
    /// Unpooled trailing raw indexer tail (`0..pool_stride` entries).
    pub raw_index_tail: Vec<f32>,
    /// Valid unpooled tail count (`n_pos % pool_stride`).
    pub raw_index_tail_len: usize,
    /// Pooled block keys `[n_pool, idx_hd]`.
    pub pooled_index_keys: Vec<f32>,
    /// Complete pooled block count.
    pub pooled_blocks: usize,
}

impl Qwen4CpuCache {
    /// Atomically hydrates this cache from a verified [`Qwen4MhspHydration`] plan using
    /// `eos_token_id = 0` for left-padding short PLE token histories.
    pub fn hydrate_from_mhsp(
        &mut self,
        plan: &Qwen4MhspHydration,
    ) -> Result<(), OxilMongrelKvError> {
        self.hydrate_from_mhsp_with_eos(plan, 0)
    }

    /// Atomically hydrates this cache from a verified [`Qwen4MhspHydration`] plan with an
    /// explicit `eos_token_id` for PLE n-gram history padding (`len == ple_ngram - 1`).
    pub fn hydrate_from_mhsp_with_eos(
        &mut self,
        plan: &Qwen4MhspHydration,
        eos_token_id: i64,
    ) -> Result<(), OxilMongrelKvError> {
        let mut next = Self {
            offset: plan.n_pos,
            ple_conv_state: plan.ple_conv.clone(),
            ple_token_history: trailing_ple_token_history(
                &plan.ple_token_history,
                plan.ple_ngram as usize,
                eos_token_id,
            ),
            last_h_nextn: plan.last_h_nextn.clone(),
            isolation: Some(plan.isolation.clone()),
            ..Self::default()
        };
        for g in &plan.gdn_layers {
            if plan.n_pos > 0 && (g.conv_state.is_none() || g.recurrent_state.is_none()) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "GDN layer {} missing required conv_state/recurrent_state for n_pos={}",
                    g.layer_id, plan.n_pos
                )));
            }
            if let Some(ref st) = g.recurrent_state
                && st.iter().any(|v| !v.is_finite())
            {
                return Err(OxilMongrelKvError::Validation(format!(
                    "non-finite GDN recurrent state in layer {}",
                    g.layer_id
                )));
            }
            next.gdn_states.insert(
                g.layer_id,
                Qwen4CpuGdnSlot {
                    conv_state: g.conv_state.clone(),
                    recurrent_state: g.recurrent_state.clone(),
                },
            );
        }
        for q in &plan.qsa_layers {
            if q.kv_dtype != HydrationDType::F32 {
                return Err(OxilMongrelKvError::Validation(format!(
                    "Qwen4CpuCache requires FP32 hydration plan (layer {} has {:?})",
                    q.layer_id, q.kv_dtype
                )));
            }
            let stride = (q.pool_stride as usize).max(1);
            let rem = (plan.n_pos as usize) % stride;
            let idx_hd = plan.idx_hd as usize;
            let raw_index_tail = match q.indexer_ring.as_ref() {
                Some(ring) => {
                    extract_mhsp_raw_index_tail(ring, plan.n_pos as usize, stride, idx_hd)?
                }
                None if !q.is_mtp && (plan.n_pos > 0 || q.n_pool > 0) => {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "QSA layer {} missing required indexer_ring for n_pos={}",
                        q.layer_id, plan.n_pos
                    )));
                }
                None => Vec::new(),
            };
            next.qsa_states.insert(
                q.layer_id,
                Qwen4CpuQsaSlot {
                    is_mtp: q.is_mtp,
                    keys: q.k_h_t_d.clone(),
                    values: q.v_h_t_d.clone(),
                    raw_index_tail,
                    raw_index_tail_len: rem,
                    pooled_index_keys: q.pooled_index_keys.clone().unwrap_or_default(),
                    pooled_blocks: q.n_pool as usize,
                },
            );
        }
        *self = next;
        Ok(())
    }

    /// Zeroes and releases every recurrent, PLE, and QSA tensor on eviction/drop.
    pub fn scrub(&mut self) {
        for slot in self.gdn_states.values_mut() {
            if let Some(c) = slot.conv_state.as_mut() {
                c.fill(0.0);
                c.clear();
            }
            if let Some(r) = slot.recurrent_state.as_mut() {
                r.fill(0.0);
                r.clear();
            }
        }
        self.gdn_states.clear();
        for slot in self.qsa_states.values_mut() {
            slot.keys.fill(0.0);
            slot.values.fill(0.0);
            slot.raw_index_tail.fill(0.0);
            slot.pooled_index_keys.fill(0.0);
        }
        self.qsa_states.clear();
        self.ple_conv_state.fill(0.0);
        self.ple_conv_state.clear();
        self.ple_token_history.clear();
        self.last_h_nextn.fill(0.0);
        self.last_h_nextn.clear();
        self.offset = 0;
        self.isolation = None;
    }
}

/// CPU mirror of a Cascade 3 hybrid Mamba-2 + NoPE/attention cache (`CHSP` v1/v2).
#[derive(Debug, Clone, Default)]
pub struct CascadeCpuCache {
    /// Current token offset (`n_pos`).
    pub offset: u32,
    /// Rotated RoPE dims (`0` = pure NoPE).
    pub rope_dim: u32,
    /// Per-Mamba-2-layer `(conv_state, ssm_state)`.
    pub mamba_states: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per-attention-layer `(k_h_t_d, v_h_t_d)`.
    pub attn_kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// Final hidden state `[hidden]`.
    pub last_hidden: Vec<f32>,
    /// Active prefix-cache isolation token.
    pub isolation: Option<CacheIsolationToken>,
}

impl CascadeCpuCache {
    /// Atomically hydrates this cache from a verified [`CascadeChspHydration`] plan.
    pub fn hydrate_from_chsp(
        &mut self,
        plan: &CascadeChspHydration,
    ) -> Result<(), OxilMongrelKvError> {
        for m in &plan.mamba_layers {
            if m.ssm_state.iter().any(|v| !v.is_finite())
                || m.conv_state.iter().any(|v| !v.is_finite())
            {
                return Err(OxilMongrelKvError::Validation(format!(
                    "non-finite Cascade Mamba-2 state in layer {}",
                    m.mamba_idx
                )));
            }
        }
        for a in &plan.attn_layers {
            if a.kv_dtype != HydrationDType::F32 {
                return Err(OxilMongrelKvError::Validation(format!(
                    "CascadeCpuCache requires FP32 hydration plan (layer {} has {:?})",
                    a.attn_idx, a.kv_dtype
                )));
            }
        }
        self.offset = plan.n_pos;
        self.rope_dim = plan.rope_dim;
        self.mamba_states = plan
            .mamba_layers
            .iter()
            .map(|m| (m.conv_state.clone(), m.ssm_state.clone()))
            .collect();
        self.attn_kv = plan
            .attn_layers
            .iter()
            .map(|a| (a.k_h_t_d.clone(), a.v_h_t_d.clone()))
            .collect();
        self.last_hidden.clone_from(&plan.last_hidden);
        self.isolation = Some(plan.isolation.clone());
        Ok(())
    }

    /// Zeroes and releases every Mamba-2 and attention KV tensor on eviction/drop.
    pub fn scrub(&mut self) {
        for (conv, ssm) in &mut self.mamba_states {
            conv.fill(0.0);
            ssm.fill(0.0);
        }
        self.mamba_states.clear();
        for (k, v) in &mut self.attn_kv {
            k.fill(0.0);
            v.fill(0.0);
        }
        self.attn_kv.clear();
        self.last_hidden.fill(0.0);
        self.last_hidden.clear();
        self.offset = 0;
        self.isolation = None;
    }
}

/// Prefix-cache isolation guard demonstrating OXIL `HotSessionPool` / `HypicStore` /
/// `UnivSessionManager` non-collision guarantees.
#[derive(Debug, Default)]
pub struct IsolatedPrefixCache {
    standard_entries: HashMap<(String, Vec<u32>), String>,
    mongrelkv_entries: HashMap<(String, Vec<u32>), String>,
}

impl IsolatedPrefixCache {
    /// Stores a standard text-prefix session under an escaped salt (cannot spoof `mongrelkv:`).
    pub fn insert_standard(&mut self, cache_salt: &str, tokens: Vec<u32>, tag: String) {
        let safe_salt = escape_standard_cache_key(cache_salt);
        self.standard_entries.insert((safe_salt, tokens), tag);
    }

    /// Looks up a standard text-prefix session (never sees MongrelKV entries).
    #[must_use]
    pub fn lookup_standard(&self, cache_salt: &str, tokens: &[u32]) -> Option<&str> {
        let safe_salt = escape_standard_cache_key(cache_salt);
        self.standard_entries
            .get(&(safe_salt, tokens.to_vec()))
            .map(String::as_str)
    }

    /// Looks up a MongrelKV session strictly under its cryptographic isolation salt.
    ///
    /// Returns `None` whenever `token.bypass_prefix_cache` is set (default fail-closed policy)
    /// and NEVER reads from `standard_entries`.
    #[must_use]
    pub fn lookup_mongrelkv(&self, token: &CacheIsolationToken, tokens: &[u32]) -> Option<&str> {
        if token.bypass_prefix_cache {
            return None;
        }
        self.mongrelkv_entries
            .get(&(token.salt.clone(), tokens.to_vec()))
            .map(String::as_str)
    }

    /// Inserts a MongrelKV entry only if `skip_cache_insert` is explicitly disabled;
    /// by default it is a guaranteed no-op that never touches `standard_entries`.
    pub fn insert_mongrelkv(&mut self, token: &CacheIsolationToken, tokens: Vec<u32>, tag: String) {
        if token.skip_cache_insert {
            return;
        }
        self.mongrelkv_entries
            .insert((token.salt.clone(), tokens), tag);
    }

    /// Count of standard prefix-cache entries.
    #[must_use]
    pub fn standard_len(&self) -> usize {
        self.standard_entries.len()
    }

    /// Count of MongrelKV-namespaced entries.
    #[must_use]
    pub fn mongrelkv_len(&self) -> usize {
        self.mongrelkv_entries.len()
    }
}
