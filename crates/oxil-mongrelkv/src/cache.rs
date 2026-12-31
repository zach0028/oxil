//! Bounded true-LRU digest cache and opt-in immutable path cache for MongrelKV hydration.
//!
//! Security model (`vllm` Issue 6):
//! - **Default (`immutable_page_cache = false`, TOCTOU-safe):** Every request still performs a
//!   single-`dirfd` `O_NOFOLLOW` bundle read and hashes the freshly read bytes (SHA-256 + IEEE
//!   CRC32 + manifest/raw SHA-256) before consulting [`HydrationCaches::get_by_digest`]. Overwriting
//!   a mutable file in place produces a new digest and never hits a stale cache entry.
//! - **Opt-in (`immutable_page_cache = true`):** Content-addressed / immutable snapshot directories
//!   may skip repeated disk reads via [`HydrationCaches::get_immutable_path`], still re-checking
//!   every per-request security constraint (`expected_crc32`, `expected_sha256`,
//!   `system_prompt_sha256`, `base_fingerprint`, live wall-clock manifest validity window, and
//!   per-tenant isolation salt derivation) on every hit.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use mongrelkv::{
    MemoryPageManifest, PageFormat, constant_time_eq, sha256_hex,
    try_compute_prefix_cache_isolation_salt,
};

use crate::OxilMongrelKvError;
use crate::arch::{LayerAttentionKind, OxilTargetArchitecture, Qwen4LayerKind};
use crate::hydrate::{HydratedPrefixPlan, HydrationDType};
use crate::hydrate_io::check_request_sys_expectation;
use crate::policy::{MongrelKvServerConfig, eq_hex_ct};
use crate::request::MongrelKvPageSpec;

/// Default maximum hydrated plans retained in the TOCTOU-safe digest-keyed LRU cache.
pub const DEFAULT_DIGEST_CACHE_MAX_ENTRIES: usize = 64;
/// Default expanded-memory byte budget for the digest-keyed hydrated LRU cache (`512 MiB`).
pub const DEFAULT_DIGEST_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Default maximum path-to-digest mappings retained in the opt-in immutable path LRU cache.
pub const DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES: usize = 256;
/// Default metadata byte budget for the opt-in immutable path LRU cache (`64 MiB`).
pub const DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Hit/miss counters for [`MongrelKvServerConfig`] digest and opt-in immutable path caches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MongrelKvCacheStats {
    /// Successful lookups in the TOCTOU-safe digest-keyed cache (skipped parse & CPU dequant).
    pub digest_hits: u64,
    /// Misses in the TOCTOU-safe digest-keyed cache.
    pub digest_misses: u64,
    /// Successful lookups in the opt-in immutable path cache (skipped disk read & hashing).
    pub immutable_path_hits: u64,
    /// Misses in the opt-in immutable path cache (only incremented when `immutable_page_cache = true`).
    pub immutable_path_misses: u64,
    /// Current number of entries in the digest cache.
    pub digest_entries: usize,
    /// Current tracked bytes in the digest cache.
    pub digest_bytes: usize,
    /// Current number of entries in the immutable path cache.
    pub immutable_path_entries: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DigestBundleKey {
    pub(crate) blob_sha256: String,
    pub(crate) blob_crc32: u32,
    pub(crate) manifest_sha256: Option<String>,
    pub(crate) raw_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DigestCacheKey {
    pub(crate) format: PageFormat,
    pub(crate) bundles: Vec<DigestBundleKey>,
    pub(crate) target_signature: String,
    pub(crate) target_dtype: HydrationDType,
    pub(crate) strict_bolt_geometry: bool,
    pub(crate) pos_offsets: Vec<Option<u32>>,
    pub(crate) policy_static_digest: String,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedHydratedEntry {
    pub(crate) plan: HydratedPrefixPlan,
    pub(crate) page_digests: Vec<(String, u32)>,
    pub(crate) manifests: Vec<Option<MemoryPageManifest>>,
    pub(crate) bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ImmutablePathSpecKey {
    pub(crate) path: String,
    pub(crate) manifest_path: Option<String>,
    pub(crate) raw_path: Option<String>,
    pub(crate) pos_offset: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ImmutablePathKey {
    pub(crate) tenant_id: String,
    pub(crate) allowed_dirs_digest: String,
    pub(crate) generation: u64,
    pub(crate) specs: Vec<ImmutablePathSpecKey>,
    pub(crate) target_signature: String,
    pub(crate) target_dtype: HydrationDType,
    pub(crate) strict_bolt_geometry: bool,
    pub(crate) policy_static_digest: String,
}

#[derive(Debug)]
struct BoundedLru<K, V> {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    entries: HashMap<K, (V, usize)>,
    order: VecDeque<K>,
}

impl<K, V> BoundedLru<K, V>
where
    K: Eq + std::hash::Hash + Clone,
{
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get_cloned(&mut self, key: &K) -> Option<V>
    where
        V: Clone,
    {
        let val = self.entries.get(key).map(|(v, _)| v.clone())?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
        Some(val)
    }

    fn insert(&mut self, key: K, val: V, bytes: usize) {
        if self.max_entries == 0 || self.max_bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some((_, prev_bytes)) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
            self.order.retain(|k| k != &key);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
            }
        }
        self.entries.insert(key.clone(), (val, bytes));
        self.order.push_back(key);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Thread-safe bounded LRU hydration caches shared across cloned [`MongrelKvServerConfig`] handles.
#[derive(Debug)]
pub(crate) struct HydrationCaches {
    digest: Mutex<BoundedLru<DigestCacheKey, CachedHydratedEntry>>,
    immutable_paths: Mutex<BoundedLru<ImmutablePathKey, DigestCacheKey>>,
    immutable_generation: AtomicU64,
    digest_hits: AtomicU64,
    digest_misses: AtomicU64,
    immutable_path_hits: AtomicU64,
    immutable_path_misses: AtomicU64,
}

impl Default for HydrationCaches {
    fn default() -> Self {
        Self::new(
            DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
            DEFAULT_DIGEST_CACHE_MAX_BYTES,
            DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES,
            DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES,
        )
    }
}

impl HydrationCaches {
    pub(crate) fn new(
        digest_max_entries: usize,
        digest_max_bytes: usize,
        immutable_max_entries: usize,
        immutable_max_bytes: usize,
    ) -> Self {
        Self {
            digest: Mutex::new(BoundedLru::new(digest_max_entries, digest_max_bytes)),
            immutable_paths: Mutex::new(BoundedLru::new(
                immutable_max_entries,
                immutable_max_bytes,
            )),
            immutable_generation: AtomicU64::new(1),
            digest_hits: AtomicU64::new(0),
            digest_misses: AtomicU64::new(0),
            immutable_path_hits: AtomicU64::new(0),
            immutable_path_misses: AtomicU64::new(0),
        }
    }

    pub(crate) fn immutable_generation(&self) -> u64 {
        self.immutable_generation.load(Ordering::Acquire)
    }

    pub(crate) fn invalidate_immutable_paths(&self) {
        self.immutable_generation.fetch_add(1, Ordering::AcqRel);
        let mut guard = self
            .immutable_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    pub(crate) fn invalidate_digest_cache(&self) {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    pub(crate) fn get_by_digest(&self, key: &DigestCacheKey) -> Option<CachedHydratedEntry> {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard.get_cloned(key);
        drop(guard);
        if hit.is_some() {
            self.digest_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.digest_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn insert_digest(&self, key: DigestCacheKey, entry: CachedHydratedEntry) {
        let bytes = entry.bytes;
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, entry, bytes);
    }

    pub(crate) fn get_immutable_path(&self, key: &ImmutablePathKey) -> Option<CachedHydratedEntry> {
        let digest_key = {
            let mut guard = self
                .immutable_paths
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get_cloned(key)
        };
        let Some(dkey) = digest_key else {
            self.immutable_path_misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let entry = {
            let mut guard = self
                .digest
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get_cloned(&dkey)
        };
        if entry.is_some() {
            self.immutable_path_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.immutable_path_misses.fetch_add(1, Ordering::Relaxed);
        }
        entry
    }

    pub(crate) fn insert_immutable_path(&self, key: ImmutablePathKey, digest_key: DigestCacheKey) {
        let est_bytes = 512
            + key
                .specs
                .iter()
                .map(|s| {
                    s.path.len()
                        + s.manifest_path.as_ref().map_or(0, String::len)
                        + s.raw_path.as_ref().map_or(0, String::len)
                        + 32
                })
                .sum::<usize>();
        let mut guard = self
            .immutable_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, digest_key, est_bytes);
    }

    pub(crate) fn stats(&self) -> MongrelKvCacheStats {
        let (digest_entries, digest_bytes) = {
            let guard = self
                .digest
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.len(), guard.total_bytes)
        };
        let immutable_path_entries = {
            let guard = self
                .immutable_paths
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.len()
        };
        MongrelKvCacheStats {
            digest_hits: self.digest_hits.load(Ordering::Relaxed),
            digest_misses: self.digest_misses.load(Ordering::Relaxed),
            immutable_path_hits: self.immutable_path_hits.load(Ordering::Relaxed),
            immutable_path_misses: self.immutable_path_misses.load(Ordering::Relaxed),
            digest_entries,
            digest_bytes,
            immutable_path_entries,
        }
    }
}

/// Computes a deterministic SHA-256 signature over `target` geometry so cache entries are
/// strictly isolated by model architecture and context/RoPE configuration.
pub(crate) fn target_architecture_signature(target: &OxilTargetArchitecture) -> String {
    let mut buf = Vec::with_capacity(256);
    match target {
        OxilTargetArchitecture::Universal(u) => {
            buf.extend_from_slice(b"univ\0");
            buf.extend_from_slice(u.family.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&u.num_layers.to_le_bytes());
            buf.extend_from_slice(&u.num_kv_heads.to_le_bytes());
            buf.extend_from_slice(&u.global_head_dim.to_le_bytes());
            buf.extend_from_slice(&u.local_head_dim.to_le_bytes());
            buf.extend_from_slice(&(u.global_rope_dim as u64).to_le_bytes());
            buf.extend_from_slice(&u.global_rope_base.to_bits().to_le_bytes());
            buf.push(match u.rope_style {
                mongrelkv::RopeStyle::Gemma4Proportional => 1,
                mongrelkv::RopeStyle::NeoX => 2,
                mongrelkv::RopeStyle::Norm => 3,
            });
            buf.push(u8::from(u.has_k_norm_after_rope));
            buf.extend_from_slice(&(u.max_context_tokens as u64).to_le_bytes());
            buf.extend_from_slice(&(u.layer_kinds.len() as u64).to_le_bytes());
            for kind in &u.layer_kinds {
                match kind {
                    LayerAttentionKind::Global => {
                        buf.push(1);
                        buf.extend_from_slice(&0u64.to_le_bytes());
                    }
                    LayerAttentionKind::SlidingWindow { window } => {
                        buf.push(2);
                        buf.extend_from_slice(&u64::from(*window).to_le_bytes());
                    }
                }
            }
        }
        OxilTargetArchitecture::Qwen4Moe(q) => {
            buf.extend_from_slice(b"qwen4\0");
            for field in [
                q.hidden,
                q.n_layers,
                q.n_qsa,
                q.n_gdn,
                q.n_kv_heads,
                q.head_dim,
                q.idx_hd,
                q.idx_kpool,
                q.ple_index,
                q.hc,
                q.gdn_nk,
                q.gdn_nv,
                q.gdn_dk,
                q.gdn_dv,
                q.gdn_dconv,
                q.ple_conv_k,
                q.ple_ngram,
                q.vocab,
            ] {
                buf.extend_from_slice(&field.to_le_bytes());
            }
            buf.extend_from_slice(&(q.max_context_tokens as u64).to_le_bytes());
            for &lt in &q.layer_types {
                buf.push(match lt {
                    Qwen4LayerKind::Gdn => 1,
                    Qwen4LayerKind::Qsa => 2,
                });
            }
        }
        OxilTargetArchitecture::Cascade3(c) => {
            buf.extend_from_slice(b"cascade3\0");
            for field in [
                c.hidden,
                c.n_mamba,
                c.n_attn,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                c.rope_dim,
                c.ssm_conv_kernel,
                c.ssm_inner_size,
                c.ssm_n_groups,
                c.ssm_state_size,
                c.ssm_n_heads,
                c.ssm_head_dim,
            ] {
                buf.extend_from_slice(&field.to_le_bytes());
            }
            buf.extend_from_slice(&(c.max_context_tokens as u64).to_le_bytes());
            buf.extend_from_slice(&(c.layer_pattern.len() as u64).to_le_bytes());
            buf.extend_from_slice(&c.layer_pattern);
        }
        OxilTargetArchitecture::Mistral5 { model_id } => {
            buf.extend_from_slice(b"mistral5\0");
            buf.extend_from_slice(model_id.as_bytes());
        }
    }
    sha256_hex(&buf)
}

/// Estimates expanded host memory bytes held by `plan` for accurate LRU budget accounting.
pub(crate) fn estimate_plan_bytes(plan: &HydratedPrefixPlan) -> usize {
    let mut total = 1024usize;
    match plan {
        HydratedPrefixPlan::SparseMkkv(m) => {
            total = total.saturating_add(m.unpopulated_swa_layers.len() * 2);
            for l in &m.layers {
                total = total
                    .saturating_add(l.k_h_t_d.len() * 4)
                    .saturating_add(l.v_h_t_d.len() * 4)
                    .saturating_add(l.k_act_bytes.as_ref().map_or(0, Vec::len))
                    .saturating_add(l.v_act_bytes.as_ref().map_or(0, Vec::len));
            }
        }
        HydratedPrefixPlan::Qwen4Mhsp(q) => {
            total = total
                .saturating_add(q.ple_conv.len() * 4)
                .saturating_add(q.ple_token_history.len() * 8)
                .saturating_add(q.last_h_nextn.len() * 4);
            for l in &q.qsa_layers {
                total = total
                    .saturating_add(l.k_h_t_d.len() * 4)
                    .saturating_add(l.v_h_t_d.len() * 4)
                    .saturating_add(l.k_act_bytes.as_ref().map_or(0, Vec::len))
                    .saturating_add(l.v_act_bytes.as_ref().map_or(0, Vec::len))
                    .saturating_add(l.indexer_ring.as_ref().map_or(0, |v| v.len() * 4))
                    .saturating_add(l.pooled_index_keys.as_ref().map_or(0, |v| v.len() * 4));
            }
            for g in &q.gdn_layers {
                total = total
                    .saturating_add(g.conv_state.as_ref().map_or(0, |v| v.len() * 4))
                    .saturating_add(g.recurrent_state.as_ref().map_or(0, |v| v.len() * 4));
            }
        }
        HydratedPrefixPlan::CascadeChsp(c) => {
            total = total.saturating_add(c.last_hidden.len() * 4);
            for m in &c.mamba_layers {
                total = total
                    .saturating_add(m.conv_state.len() * 4)
                    .saturating_add(m.ssm_state.len() * 4);
            }
            for a in &c.attn_layers {
                total = total
                    .saturating_add(a.k_h_t_d.len() * 4)
                    .saturating_add(a.v_h_t_d.len() * 4)
                    .saturating_add(a.k_act_bytes.as_ref().map_or(0, Vec::len))
                    .saturating_add(a.v_act_bytes.as_ref().map_or(0, Vec::len));
            }
        }
    }
    total
}

/// Re-enforces every per-request security invariant on a cached hydrated entry and recomputes
/// a fresh tenant-scoped `CacheIsolationToken` so cached entries never bypass live policy checks
/// or alias across tenants.
pub(crate) fn materialize_verified_cached_plan(
    config: &MongrelKvServerConfig,
    specs: &[MongrelKvPageSpec],
    entry: CachedHydratedEntry,
    request_system_prompt_sha256: Option<&str>,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    if specs.len() != entry.page_digests.len() || specs.len() != entry.manifests.len() {
        return Err(OxilMongrelKvError::Security(
            "cached MongrelKV entry cardinality mismatch".into(),
        ));
    }
    let expected_tenant = specs[0].tenant_id();
    for (idx, ((spec, (actual_sha, actual_crc)), manifest)) in specs
        .iter()
        .zip(entry.page_digests.iter())
        .zip(entry.manifests.iter())
        .enumerate()
    {
        if spec.tenant_id() != expected_tenant {
            return Err(OxilMongrelKvError::Security(format!(
                "composed MKKV page[{idx}] tenant_id disagrees with page[0]; cross-tenant page composition is forbidden"
            )));
        }
        check_request_sys_expectation(spec, request_system_prompt_sha256)?;
        let policy = config.build_page_policy(spec)?;

        if let Some(exp_crc) = policy.expected_crc32
            && *actual_crc != exp_crc
        {
            return Err(OxilMongrelKvError::Security(format!(
                "page CRC32 mismatch: actual 0x{actual_crc:08x} != expected 0x{exp_crc:08x}"
            )));
        }
        if let Some(ref exp_sha) = policy.expected_sha256
            && !eq_hex_ct(actual_sha, exp_sha)
        {
            return Err(OxilMongrelKvError::Security(
                "page SHA-256 digest mismatch".into(),
            ));
        }

        if let Some(m) = manifest.as_ref()
            && let Some(now_ts) = policy.current_unix_ts
            && (now_ts < m.valid_from_ts || (m.valid_to_ts > 0 && now_ts > m.valid_to_ts))
        {
            return Err(OxilMongrelKvError::Security(format!(
                "manifest validity window [{}, {}] excludes timestamp {now_ts}",
                m.valid_from_ts, m.valid_to_ts
            )));
        }

        // Re-check system_prompt_sha256 provenance and binding.
        let need_sys =
            policy.require_system_prompt_sha256 || policy.expected_system_prompt_sha256.is_some();
        let manifest_sys = manifest
            .as_ref()
            .and_then(|m| m.system_prompt_sha256.as_deref());
        if need_sys {
            let Some(m_sys) = manifest_sys else {
                return Err(OxilMongrelKvError::Security(
                    "system_prompt_sha256 verification requires page manifest provenance".into(),
                ));
            };
            if let Some(ref exp) = policy.expected_system_prompt_sha256
                && !eq_hex_ct(m_sys, exp)
            {
                return Err(OxilMongrelKvError::Security(
                    "manifest system_prompt_sha256 does not match policy".into(),
                ));
            }
            if let Some(req_sys) = request_system_prompt_sha256
                && !eq_hex_ct(req_sys, m_sys)
            {
                return Err(OxilMongrelKvError::Security(
                    "request system_prompt_sha256 does not match manifest".into(),
                ));
            }
        } else if let (Some(req_sys), Some(m_sys)) = (request_system_prompt_sha256, manifest_sys)
            && !eq_hex_ct(req_sys, m_sys)
        {
            return Err(OxilMongrelKvError::Security(
                "request system_prompt_sha256 does not match manifest".into(),
            ));
        }

        // Re-check base_fingerprint provenance and binding.
        let need_bfp = policy.require_base_fingerprint
            || policy.expected_base_fingerprint.is_some()
            || policy.expected_is_oscar_rv_folded.is_some();
        let manifest_bfp = manifest.as_ref().and_then(|m| m.base_fingerprint.as_ref());
        let req_bfp = spec.expected_base_fingerprint();
        if need_bfp {
            let Some(bfp) = manifest_bfp else {
                return Err(OxilMongrelKvError::Security(
                    "base_fingerprint verification requires page manifest provenance".into(),
                ));
            };
            if policy.require_base_fingerprint || policy.expected_base_fingerprint.is_some() {
                let Some(ref vo) = bfp.vo_basis_sha256 else {
                    return Err(OxilMongrelKvError::Security(
                        "page manifest base_fingerprint missing vo_basis_sha256".into(),
                    ));
                };
                if let Some(ref exp) = policy.expected_base_fingerprint
                    && !eq_hex_ct(vo, exp)
                {
                    return Err(OxilMongrelKvError::Security(
                        "manifest vo_basis_sha256 does not match policy base_fingerprint".into(),
                    ));
                }
                if let Some(req_b) = req_bfp
                    && !eq_hex_ct(req_b, vo)
                {
                    return Err(OxilMongrelKvError::Security(
                        "request base_fingerprint does not match manifest vo_basis_sha256".into(),
                    ));
                }
            }
            if let Some(exp_folded) = policy.expected_is_oscar_rv_folded
                && bfp.is_oscar_rv_folded != Some(exp_folded)
            {
                return Err(OxilMongrelKvError::Security(format!(
                    "manifest is_oscar_rv_folded ({:?}) != expected Some({exp_folded})",
                    bfp.is_oscar_rv_folded
                )));
            }
        } else if let (Some(req_b), Some(vo)) = (
            req_bfp,
            manifest_bfp.and_then(|b| b.vo_basis_sha256.as_deref()),
        ) && !constant_time_eq(
            req_b.trim().to_ascii_lowercase().as_bytes(),
            vo.trim().to_ascii_lowercase().as_bytes(),
        ) {
            return Err(OxilMongrelKvError::Security(
                "request base_fingerprint does not match manifest vo_basis_sha256".into(),
            ));
        }
    }

    let page_shas: Vec<&str> = entry.page_digests.iter().map(|(s, _)| s.as_str()).collect();
    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            entry.manifests.iter().find_map(|m| {
                m.as_ref()
                    .and_then(|mm| mm.system_prompt_sha256.as_deref())
                    .filter(|s| !s.is_empty())
            })
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| specs[0].expected_base_fingerprint())
        .or_else(|| {
            entry.manifests.iter().find_map(|m| {
                m.as_ref()
                    .and_then(|mm| mm.base_fingerprint.as_ref())
                    .and_then(|bf| bf.vo_basis_sha256.as_deref())
                    .filter(|s| !s.is_empty())
            })
        });
    let mut plan = entry.plan;
    let start_pos = match &plan {
        HydratedPrefixPlan::SparseMkkv(m) => m.start_pos,
        HydratedPrefixPlan::Qwen4Mhsp(_) | HydratedPrefixPlan::CascadeChsp(_) => 0,
    };
    let fresh_salt = try_compute_prefix_cache_isolation_salt(
        expected_tenant,
        &page_shas,
        effective_sys_sha,
        effective_base_fp,
        start_pos,
    )?;
    match &mut plan {
        HydratedPrefixPlan::SparseMkkv(m) => m.isolation.salt = fresh_salt,
        HydratedPrefixPlan::Qwen4Mhsp(q) => q.isolation.salt = fresh_salt,
        HydratedPrefixPlan::CascadeChsp(c) => c.isolation.salt = fresh_salt,
    }
    Ok(plan)
}
