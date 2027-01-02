//! Top-level MongrelKV page loader and hydrated plan types.

use mongrelkv::{
    HybridRecurrentQuant, MHSP_INDEXER_RING_ENTRIES, MongrelKvScope, PageFormat,
    escape_standard_cache_salt,
};

use crate::OxilMongrelKvError;
use crate::arch::OxilTargetArchitecture;
use crate::cache::{
    CachedHydratedEntry, DigestCacheKey, ImmutablePathKey, ImmutablePathSpecKey,
    estimate_plan_bytes, materialize_verified_cached_plan, target_architecture_signature,
};
use crate::fast_codec::f32_to_act_bytes_checked_fast;
use crate::hydrate_hybrid::{hydrate_chsp_page, hydrate_mhsp_page};
use crate::hydrate_io::{LoadedFileBundle, load_file_bundle};
use crate::hydrate_mkkv::hydrate_mkkv_pages;
use crate::policy::MongrelKvServerConfig;
use crate::request::MongrelKvPageSpec;

/// Target element storage dtype for hydrated attention KV tensors (`[n_kv_heads, n_pos, head_dim]`).
///
/// Choosing [`Self::F16`] or [`Self::Bf16`] enables single-pass fused dequantization + transpose
/// directly into compact little-endian activation bytes (with zero intermediate FP32 buffers and
/// zero-roundtrip `F16 -> F16` / `BF16 -> BF16` validated transpose).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum HydrationDType {
    /// Materialize FP32 `k_h_t_d` / `v_h_t_d` vectors (default for CPU reference pools & tests).
    #[default]
    F32,
    /// Materialize compact little-endian IEEE-754 FP16 bytes in `k_act_bytes` / `v_act_bytes`.
    F16,
    /// Materialize compact little-endian IEEE-754 BF16 bytes in `k_act_bytes` / `v_act_bytes`.
    Bf16,
}

impl HydrationDType {
    /// Returns [`Self::F16`] when `act_is_f16` is true, otherwise [`Self::Bf16`].
    #[must_use]
    pub const fn from_act_is_f16(act_is_f16: bool) -> Self {
        if act_is_f16 { Self::F16 } else { Self::Bf16 }
    }
}

/// Cryptographic prefix-cache isolation token attached to every hydrated MongrelKV session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheIsolationToken {
    /// Canonical `mongrelkv:<sha256>` salt computed via [`mongrelkv::compute_prefix_cache_isolation_salt`].
    pub salt: String,
    /// Must bypass all standard prefix-cache lookups.
    pub bypass_prefix_cache: bool,
    /// Must skip inserting the resulting live session into standard prefix caches.
    pub skip_cache_insert: bool,
    /// Must skip recording chunks into persistent NVMe `HypicStore`.
    pub skip_ssd_hypic: bool,
}

/// Escapes any standard request `cache_salt` attempting to spoof the reserved `mongrelkv:` prefix.
#[must_use]
pub fn escape_standard_cache_key(salt: &str) -> String {
    escape_standard_cache_salt(salt)
}

/// Hydrated K/V tensors for one populated attention layer of a sparse `MKKV` prefix.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMkkvLayerHydration {
    /// Zero-based decoder layer index.
    pub layer_id: u16,
    /// Per-head dimension.
    pub head_dim: u16,
    /// True for global full-attention layers, false for local SWA layers.
    pub is_global: bool,
    /// Target dtype populated for this layer (`F32` -> `k_h_t_d`/`v_h_t_d`; `F16`/`Bf16` -> `k_act_bytes`/`v_act_bytes`).
    pub kv_dtype: HydrationDType,
    /// Dequantized (and RoPE-rebased when `pos_offset > 0`) keys in `[n_kv_heads, total_tokens, head_dim]` order (`F32` mode).
    pub k_h_t_d: Vec<f32>,
    /// Dequantized values in `[n_kv_heads, total_tokens, head_dim]` order (`F32` mode).
    pub v_h_t_d: Vec<f32>,
    /// Compact little-endian `F16`/`BF16` keys in `[n_kv_heads, total_tokens, head_dim]` order (direct-dtype mode).
    pub k_act_bytes: Option<Vec<u8>>,
    /// Compact little-endian `F16`/`BF16` values in `[n_kv_heads, total_tokens, head_dim]` order (direct-dtype mode).
    pub v_act_bytes: Option<Vec<u8>>,
}

/// Complete hydrated plan for one or more sparse `MKKV` v1/v2 pages targeting a `Universal` model.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMkkvHydration {
    /// Canonical `MKKV` legacy scope (`0..=7`), or `None` for `scope_id = 8` (`"generic_global"`).
    pub scope: Option<MongrelKvScope>,
    /// Raw canonical wire scope ID (`0..=7` legacy, `8 = generic_global`).
    pub scope_id: u8,
    /// Number of KV heads per layer.
    pub n_kv_heads: u16,
    /// Starting token position of the first page (`0` for standard prefix injection).
    pub start_pos: u32,
    /// Total tokens across all composed pages (`end_pos = start_pos + total_tokens`).
    pub total_tokens: u32,
    /// Populated layers (for `fa_5_11_17_23`, strictly `{5, 11, 17, 23}`).
    pub layers: Vec<SparseMkkvLayerHydration>,
    /// Sliding-window layers intentionally left completely empty / unpolluted.
    pub unpopulated_swa_layers: Vec<u16>,
    /// Number of prefix positions over which SWA layers must remain unpopulated (empty-SWA semantics).
    pub swa_skip_tokens: u32,
    /// Prefix-cache isolation token.
    pub isolation: CacheIsolationToken,
}

/// Hydrated QSA full-attention layer state from a Qwen4 `MHSP` v1/v2 page.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4QsaHydration {
    /// Zero-based decoder layer index.
    pub layer_id: u16,
    /// True if this row is the auxiliary MTP attention layer (`layer_type == 3`).
    pub is_mtp: bool,
    /// Target dtype populated for this layer (`F32` -> `k_h_t_d`/`v_h_t_d`; `F16`/`Bf16` -> `k_act_bytes`/`v_act_bytes`).
    pub kv_dtype: HydrationDType,
    /// Dequantized FP32 keys in OXIL's `[n_kv_heads, n_pos, head_dim]` layout (`F32` mode).
    pub k_h_t_d: Vec<f32>,
    /// Dequantized FP32 values in OXIL's `[n_kv_heads, n_pos, head_dim]` layout (`F32` mode).
    pub v_h_t_d: Vec<f32>,
    /// Compact little-endian `F16`/`BF16` keys in OXIL's `[n_kv_heads, n_pos, head_dim]` layout (direct-dtype mode).
    pub k_act_bytes: Option<Vec<u8>>,
    /// Compact little-endian `F16`/`BF16` values in OXIL's `[n_kv_heads, n_pos, head_dim]` layout (direct-dtype mode).
    pub v_act_bytes: Option<Vec<u8>>,
    /// 64-entry raw QSA indexer ring `[64, idx_hd]` (if present in page).
    pub indexer_ring: Option<Vec<f32>>,
    /// Pooled QSA indexer keys `[n_pool, idx_hd]` (if present in page).
    pub pooled_index_keys: Option<Vec<f32>>,
    /// Pool compression stride (`idx_kpool`).
    pub pool_stride: u32,
    /// Complete pooled block count (`n_pos / pool_stride`).
    pub n_pool: u32,
}

/// Hydrated GDN linear-attention layer state from a Qwen4 `MHSP` v1/v2 page.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4GdnHydration {
    /// Zero-based decoder layer index.
    pub layer_id: u16,
    /// Trailing `gdn_dconv - 1` causal conv frames `[gdn_dconv - 1, gdn_c]` (FP32).
    pub conv_state: Option<Vec<f32>>,
    /// FP32 recurrent delta-rule state `[gdn_nv, gdn_dv, gdn_dk]` (restored once from v2 disk-quant).
    pub recurrent_state: Option<Vec<f32>>,
}

/// Complete hydrated state for a Qwen4 `MHSP` v1/v2 page ready for `Qwen4Cache` injection.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MhspHydration {
    /// Wire version (`1` = FP32, `2` = disk-quantized recurrent state restored to FP32).
    pub version: u16,
    /// Disk recurrent quantization kind (`Fp32`, `Int8Group32`, or `Bf16`).
    pub recurrent_quant: HybridRecurrentQuant,
    /// Number of prefix tokens captured in this state page.
    pub n_pos: u32,
    /// Maximum context length recorded in the page envelope.
    pub tmax: u32,
    /// Number of QSA KV heads.
    pub n_kv_heads: u32,
    /// Per-head QSA dimension.
    pub head_dim: u32,
    /// QSA indexer head dimension.
    pub idx_hd: u32,
    /// Layer index owning the PLE dilated conv state.
    pub ple_index: u32,
    /// Hyper-connection stream count.
    pub hc: u32,
    /// Hidden width.
    pub hidden: u32,
    /// GDN conv dimension `2 * nk * dk + nv * dv`.
    pub gdn_c: u32,
    /// GDN causal conv kernel width.
    pub gdn_dconv: u32,
    /// GDN value head count.
    pub gdn_nv: u32,
    /// GDN value head dim.
    pub gdn_dv: u32,
    /// GDN key head dim.
    pub gdn_dk: u32,
    /// PLE conv kernel size.
    pub ple_conv_k: u32,
    /// PLE n-gram order.
    pub ple_ngram: u32,
    /// Hydrated QSA (and optional MTP) attention layers.
    pub qsa_layers: Vec<Qwen4QsaHydration>,
    /// Hydrated GDN recurrent layers.
    pub gdn_layers: Vec<Qwen4GdnHydration>,
    /// PLE dilated conv state `[(ple_conv_k - 1) * ple_ngram, hc * hidden]` (FP32).
    pub ple_conv: Vec<f32>,
    /// Trailing token history converted to `i64` for OXIL's `GdnLayerCache.ple_token_history`.
    pub ple_token_history: Vec<i64>,
    /// Final hidden state `[hc, hidden]` for MTP next-token seeding.
    pub last_h_nextn: Vec<f32>,
    /// Prefix-cache isolation token.
    pub isolation: CacheIsolationToken,
}

/// Hydrated Mamba-2 SSM layer state from a Cascade 3 `CHSP` v1/v2 page.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeMambaHydration {
    /// Zero-based Mamba-2 layer ordinal.
    pub mamba_idx: usize,
    /// Causal conv state `[ssm_conv_kernel - 1, conv_dim]` (FP32).
    pub conv_state: Vec<f32>,
    /// FP32 SSM recurrent state `[ssm_n_heads, ssm_head_dim, ssm_state_size]` (restored once from v2).
    pub ssm_state: Vec<f32>,
}

/// Hydrated attention layer KV from a Cascade 3 `CHSP` v1/v2 page.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeAttnHydration {
    /// Zero-based attention layer ordinal.
    pub attn_idx: usize,
    /// Target dtype populated for this layer (`F32` -> `k_h_t_d`/`v_h_t_d`; `F16`/`Bf16` -> `k_act_bytes`/`v_act_bytes`).
    pub kv_dtype: HydrationDType,
    /// Dequantized FP32 keys in `[n_kv_heads, n_pos, head_dim]` order (`F32` mode).
    pub k_h_t_d: Vec<f32>,
    /// Dequantized FP32 values in `[n_kv_heads, n_pos, head_dim]` order (`F32` mode).
    pub v_h_t_d: Vec<f32>,
    /// Compact little-endian `F16`/`BF16` keys in `[n_kv_heads, n_pos, head_dim]` order (direct-dtype mode).
    pub k_act_bytes: Option<Vec<u8>>,
    /// Compact little-endian `F16`/`BF16` values in `[n_kv_heads, n_pos, head_dim]` order (direct-dtype mode).
    pub v_act_bytes: Option<Vec<u8>>,
}

/// Complete hydrated state for a Cascade 3 `CHSP` v1/v2 page.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeChspHydration {
    /// Wire version (`1` = FP32, `2` = disk-quantized SSM restored to FP32).
    pub version: u16,
    /// Disk recurrent quantization kind (`Fp32`, `Int8Group32`, or `Bf16`).
    pub recurrent_quant: HybridRecurrentQuant,
    /// Number of prefix tokens captured in this state page.
    pub n_pos: u32,
    /// Maximum context length recorded in the page envelope.
    pub tmax: u32,
    /// Number of attention KV heads.
    pub n_kv_heads: u32,
    /// Attention per-head dimension.
    pub head_dim: u32,
    /// Rotated RoPE dims (`0` = pure NoPE, preserved verbatim).
    pub rope_dim: u32,
    /// Mamba-2 layers with FP32-restored SSM states.
    pub mamba_layers: Vec<CascadeMambaHydration>,
    /// Attention layers with FP32 dequantized KV.
    pub attn_layers: Vec<CascadeAttnHydration>,
    /// Final hidden state `[hidden]` (FP32).
    pub last_hidden: Vec<f32>,
    /// Prefix-cache isolation token.
    pub isolation: CacheIsolationToken,
}

/// Unified hydrated prefix plan returned after all security, provenance, and geometry checks pass.
#[derive(Debug, Clone, PartialEq)]
pub enum HydratedPrefixPlan {
    /// Sparse (or multi-scope) `MKKV` v1/v2 attention KV hydration for `Universal` models.
    SparseMkkv(SparseMkkvHydration),
    /// Qwen4 `MHSP` v1/v2 hybrid recurrent + QSA hydration for `Qwen4` models.
    Qwen4Mhsp(Box<Qwen4MhspHydration>),
    /// Cascade 3 `CHSP` v1/v2 hybrid Mamba-2 + NoPE/attention hydration for `Cascade 3` models.
    CascadeChsp(Box<CascadeChspHydration>),
}

impl HydratedPrefixPlan {
    /// Returns the prefix-cache isolation token for this plan.
    #[must_use]
    pub const fn isolation(&self) -> &CacheIsolationToken {
        match self {
            Self::SparseMkkv(p) => &p.isolation,
            Self::Qwen4Mhsp(p) => &p.isolation,
            Self::CascadeChsp(p) => &p.isolation,
        }
    }

    /// Number of prefix tokens injected by this plan.
    #[must_use]
    pub const fn prefix_tokens(&self) -> u32 {
        match self {
            Self::SparseMkkv(p) => p.total_tokens,
            Self::Qwen4Mhsp(p) => p.n_pos,
            Self::CascadeChsp(p) => p.n_pos,
        }
    }
}

/// Loads, confines, verifies, decodes, dequantizes, and (when needed) RoPE-rebases `specs`
/// against `config` and `target`, materializing attention KV in FP32.
pub fn load_and_hydrate_pages(
    config: &MongrelKvServerConfig,
    target: &OxilTargetArchitecture,
    specs: &[MongrelKvPageSpec],
    request_system_prompt_sha256: Option<&str>,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    load_and_hydrate_pages_with_dtype(
        config,
        target,
        specs,
        request_system_prompt_sha256,
        HydrationDType::F32,
    )
}

/// Loads, confines, verifies, and hydrates `specs` against `config` and `target` directly into
/// `target_dtype` (`F32`, `F16`, or `Bf16`) via single-pass parallel fused dequant+transpose.
pub fn load_and_hydrate_pages_with_dtype(
    config: &MongrelKvServerConfig,
    target: &OxilTargetArchitecture,
    specs: &[MongrelKvPageSpec],
    request_system_prompt_sha256: Option<&str>,
    target_dtype: HydrationDType,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    if specs.is_empty() {
        return Err(OxilMongrelKvError::InvalidRequest(
            "at least one MongrelKV page spec is required".into(),
        ));
    }
    if specs.len() > config.max_pages_per_request {
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "requested {} pages exceeds max_pages_per_request ({})",
            specs.len(),
            config.max_pages_per_request
        )));
    }
    let target_signature = target_architecture_signature(target);
    let policy_static_digest = config.policy_static_digest();
    let all_file_backed = specs.iter().all(|s| s.page_handle().is_none());

    // Opt-in immutable path cache (`immutable_page_cache = true`, default `false`).
    // Still enforces every per-request security constraint and live manifest validity window.
    let immutable_key = if config.immutable_page_cache && all_file_backed {
        let key = ImmutablePathKey {
            tenant_id: specs[0].tenant_id().to_owned(),
            allowed_dirs_digest: config.allowed_dirs_digest(),
            generation: config.hydration_caches().immutable_generation(),
            specs: specs
                .iter()
                .map(|s| ImmutablePathSpecKey {
                    path: s.path().to_owned(),
                    manifest_path: s.manifest_path().map(str::to_owned),
                    raw_path: s.raw_path().map(str::to_owned),
                    pos_offset: s.pos_offset(),
                })
                .collect(),
            target_signature: target_signature.clone(),
            target_dtype,
            strict_bolt_geometry: config.strict_bolt_geometry,
            policy_static_digest: policy_static_digest.clone(),
        };
        if let Some(cached) = config.hydration_caches().get_immutable_path(&key) {
            return materialize_verified_cached_plan(
                config,
                specs,
                cached,
                request_system_prompt_sha256,
            );
        }
        Some(key)
    } else {
        None
    };

    let first = load_file_bundle(config, &specs[0])?;
    let format = PageFormat::detect(&first.blob)?;
    let bundles = match format {
        PageFormat::Mkkv => {
            if !matches!(target, OxilTargetArchitecture::Universal(_)) {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV pages are unsupported on '{}' target (only Universal hybrid/attention models support MKKV)",
                    target.label()
                )));
            }
            let mut bundles = Vec::with_capacity(specs.len());
            bundles.push(first);
            for spec in &specs[1..] {
                let b = load_file_bundle(config, spec)?;
                let f = PageFormat::detect(&b.blob)?;
                if f != PageFormat::Mkkv {
                    return Err(OxilMongrelKvError::InvalidRequest(format!(
                        "cannot mix {} page with MKKV in `mongrel_kv_pages`",
                        f.as_str()
                    )));
                }
                bundles.push(b);
            }
            bundles
        }
        PageFormat::Mhsp => {
            if !matches!(target, OxilTargetArchitecture::Qwen4Moe(_)) {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MHSP Qwen4 hybrid-state pages are unsupported on '{}' target",
                    target.label()
                )));
            }
            validate_single_hybrid_spec(specs, "MHSP")?;
            vec![first]
        }
        PageFormat::Chsp => {
            if !matches!(target, OxilTargetArchitecture::Cascade3(_)) {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "CHSP Cascade 3 Mamba-2 hybrid-state pages are unsupported on '{}' target",
                    target.label()
                )));
            }
            validate_single_hybrid_spec(specs, "CHSP")?;
            vec![first]
        }
    };

    // TOCTOU-safe digest cache lookup over freshly read + hashed bytes.
    let digest_key = DigestCacheKey {
        format,
        bundles: bundles.iter().map(LoadedFileBundle::digest_key).collect(),
        target_signature,
        target_dtype,
        strict_bolt_geometry: config.strict_bolt_geometry,
        pos_offsets: specs.iter().map(MongrelKvPageSpec::pos_offset).collect(),
        policy_static_digest,
    };
    if let Some(cached) = config.hydration_caches().get_by_digest(&digest_key) {
        let verified =
            materialize_verified_cached_plan(config, specs, cached, request_system_prompt_sha256)?;
        if let Some(imm_key) = immutable_key {
            config
                .hydration_caches()
                .insert_immutable_path(imm_key, digest_key);
        }
        return Ok(verified);
    }

    let plan = match (format, target) {
        (PageFormat::Mkkv, OxilTargetArchitecture::Universal(univ)) => hydrate_mkkv_pages(
            config,
            univ,
            specs,
            &bundles,
            request_system_prompt_sha256,
            target_dtype,
        )?,
        (PageFormat::Mhsp, OxilTargetArchitecture::Qwen4Moe(q4)) => hydrate_mhsp_page(
            config,
            q4,
            &specs[0],
            &bundles[0],
            request_system_prompt_sha256,
            target_dtype,
        )?,
        (PageFormat::Chsp, OxilTargetArchitecture::Cascade3(c3)) => hydrate_chsp_page(
            config,
            c3,
            &specs[0],
            &bundles[0],
            request_system_prompt_sha256,
            target_dtype,
        )?,
        _ => {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "{} pages are unsupported on '{}' target",
                format.as_str(),
                target.label()
            )));
        }
    };

    let entry = CachedHydratedEntry {
        bytes: estimate_plan_bytes(&plan),
        page_digests: bundles
            .iter()
            .map(|b| (b.sha256().to_owned(), b.crc32()))
            .collect(),
        manifests: bundles.iter().map(|b| b.manifest.clone()).collect(),
        plan: plan.clone(),
    };
    config
        .hydration_caches()
        .insert_digest(digest_key.clone(), entry);
    if let Some(imm_key) = immutable_key {
        config
            .hydration_caches()
            .insert_immutable_path(imm_key, digest_key);
    }
    Ok(plan)
}

fn validate_single_hybrid_spec(
    specs: &[MongrelKvPageSpec],
    label: &str,
) -> Result<(), OxilMongrelKvError> {
    if specs.len() > 1 {
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "{label} hybrid recurrent-state pages cannot be composed in multi-page `mongrel_kv_pages`"
        )));
    }
    if let Some(off) = specs[0].pos_offset()
        && off != 0
    {
        return Err(OxilMongrelKvError::Validation(format!(
            "{label} hybrid recurrent-state pages require pos_offset=0 (got {off})"
        )));
    }
    Ok(())
}

/// Extracts the `rem = n_pos % stride.max(1)` unpooled trailing raw indexer keys from a
/// canonical 64-entry circular `MHSP` `indexer_ring` (`slot = (n_pos - rem + m) & 63`).
pub fn extract_mhsp_raw_index_tail(
    ring: &[f32],
    n_pos: usize,
    stride: usize,
    idx_hd: usize,
) -> Result<Vec<f32>, OxilMongrelKvError> {
    let expected_ring = MHSP_INDEXER_RING_ENTRIES
        .checked_mul(idx_hd)
        .ok_or_else(|| OxilMongrelKvError::Validation("MHSP indexer ring size overflow".into()))?;
    if ring.len() != expected_ring {
        return Err(OxilMongrelKvError::Validation(format!(
            "MHSP indexer ring length {} != expected {} ({MHSP_INDEXER_RING_ENTRIES} * {idx_hd})",
            ring.len(),
            expected_ring
        )));
    }
    let eff_stride = stride.max(1);
    let rem = n_pos % eff_stride;
    let mut tail = vec![0.0_f32; rem.saturating_mul(idx_hd)];
    let base_pos = n_pos - rem;
    for m in 0..rem {
        let slot = (base_pos + m) & (MHSP_INDEXER_RING_ENTRIES - 1);
        let src = slot * idx_hd;
        let dst = m * idx_hd;
        tail[dst..dst + idx_hd].copy_from_slice(&ring[src..src + idx_hd]);
    }
    Ok(tail)
}

/// Returns the exact trailing `context_len = ngram_size.saturating_sub(1)` PLE token history
/// expected by `PleLayer::compute_ngram_ids`, left-padded with `eos_token_id` when
/// `tok_hist.len() < context_len`.
#[must_use]
pub fn trailing_ple_token_history(
    tok_hist: &[i64],
    ngram_size: usize,
    eos_token_id: i64,
) -> Vec<i64> {
    let context_len = ngram_size.saturating_sub(1);
    if context_len == 0 {
        return Vec::new();
    }
    if tok_hist.len() >= context_len {
        return tok_hist[tok_hist.len() - context_len..].to_vec();
    }
    let pad = context_len - tok_hist.len();
    let mut out = Vec::with_capacity(context_len);
    out.resize(pad, eos_token_id);
    out.extend_from_slice(tok_hist);
    out
}

/// Resolves the effective generation token budget for a MongrelKV-hydrated turn given the
/// hydrated prefix length (`n_pos`), suffix prompt length (`suffix_tokens`), requested
/// `max_tokens`, and model context limit (`max_context_tokens`).
///
/// Fails closed with `Err(total_input)` when `n_pos + suffix_tokens >= max_context_tokens`
/// (leaving zero tokens available for generation); otherwise clamps
/// `requested_max_tokens.max(1)` to `max_context_tokens - total_input` so default or large
/// client `max_tokens` (such as OpenAI's `32_768` default) never trigger spurious context
/// overflows while strictly bounding decode within `max_context_tokens`.
pub const fn resolve_mongrelkv_max_tokens(
    n_pos: usize,
    suffix_tokens: usize,
    requested_max_tokens: usize,
    max_context_tokens: usize,
) -> Result<usize, usize> {
    let total_input = n_pos.saturating_add(suffix_tokens);
    if total_input >= max_context_tokens {
        return Err(total_input);
    }
    let remaining = max_context_tokens - total_input;
    let floor = if requested_max_tokens > 1 {
        requested_max_tokens
    } else {
        1
    };
    if floor < remaining {
        Ok(floor)
    } else {
        Ok(remaining)
    }
}

/// Converts finite FP32 values into little-endian `F16` (`act_is_f16 == true`) or `BF16`
/// bytes, failing closed on any non-finite input OR narrowing overflow into `±Inf`/`NaN`.
pub fn f32_to_act_bytes_checked(
    values: &[f32],
    act_is_f16: bool,
) -> Result<Vec<u8>, OxilMongrelKvError> {
    f32_to_act_bytes_checked_fast(values, act_is_f16)
}

/// Permutes a canonical HF-order `[dconv - 1, 2 * hk * dk + hv * dv]` `MHSP` GDN `conv_state`
/// into `llama.cpp` GGUF `[v_per_k, HK]` V-head order (`hv_g <- hv_hf = (hv_g % hk) * (hv / hk) + (hv_g / hk)`).
///
/// The leading Q/K channels (`[0 .. 2 * hk * dk]`) are preserved identically on every row.
pub fn permute_qwen4_gdn_conv_v_head_mod_hk(
    src: &[f32],
    dconv_minus_1: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
) -> Result<Vec<f32>, OxilMongrelKvError> {
    if hk == 0 || hv == 0 || hv < hk || !hv.is_multiple_of(hk) {
        return Err(OxilMongrelKvError::Validation(format!(
            "cannot permute Qwen4 GDN conv_state for invalid head ratio hk={hk}, hv={hv}"
        )));
    }
    let qk_dim = hk
        .checked_mul(dk)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| OxilMongrelKvError::Validation("GDN Q/K conv width overflow".into()))?;
    let v_dim = hv
        .checked_mul(dv)
        .ok_or_else(|| OxilMongrelKvError::Validation("GDN V conv width overflow".into()))?;
    let conv_dim = qk_dim
        .checked_add(v_dim)
        .ok_or_else(|| OxilMongrelKvError::Validation("GDN conv_dim overflow".into()))?;
    let expected = dconv_minus_1
        .checked_mul(conv_dim)
        .ok_or_else(|| OxilMongrelKvError::Validation("GDN conv_state length overflow".into()))?;
    if src.len() != expected {
        return Err(OxilMongrelKvError::Validation(format!(
            "GDN conv_state length {} != expected {expected} ({dconv_minus_1} * {conv_dim})",
            src.len()
        )));
    }
    if hv == hk || dconv_minus_1 == 0 || dv == 0 {
        return Ok(src.to_vec());
    }
    let v_per_k = hv / hk;
    let mut dst = vec![0.0_f32; expected];
    for row in 0..dconv_minus_1 {
        let row_off = row * conv_dim;
        dst[row_off..row_off + qk_dim].copy_from_slice(&src[row_off..row_off + qk_dim]);
        let v_off = row_off + qk_dim;
        for hv_g in 0..hv {
            let hv_hf = (hv_g % hk) * v_per_k + (hv_g / hk);
            let s = v_off + hv_hf * dv;
            let d = v_off + hv_g * dv;
            dst[d..d + dv].copy_from_slice(&src[s..s + dv]);
        }
    }
    Ok(dst)
}

/// Permutes a canonical HF-order `[hv, dv, dk]` `MHSP` GDN `recurrent_state` into `llama.cpp`
/// GGUF `[v_per_k, HK]` V-head order (`hv_g <- hv_hf = (hv_g % hk) * (hv / hk) + (hv_g / hk)`).
pub fn permute_qwen4_gdn_recurrent_v_head_mod_hk(
    src: &[f32],
    hk: usize,
    hv: usize,
    dv: usize,
    dk: usize,
) -> Result<Vec<f32>, OxilMongrelKvError> {
    if hk == 0 || hv == 0 || hv < hk || !hv.is_multiple_of(hk) {
        return Err(OxilMongrelKvError::Validation(format!(
            "cannot permute Qwen4 GDN recurrent_state for invalid head ratio hk={hk}, hv={hv}"
        )));
    }
    let head_elems = dv
        .checked_mul(dk)
        .ok_or_else(|| OxilMongrelKvError::Validation("GDN recurrent head size overflow".into()))?;
    let expected = hv.checked_mul(head_elems).ok_or_else(|| {
        OxilMongrelKvError::Validation("GDN recurrent_state length overflow".into())
    })?;
    if src.len() != expected {
        return Err(OxilMongrelKvError::Validation(format!(
            "GDN recurrent_state length {} != expected {expected} ({hv} * {dv} * {dk})",
            src.len()
        )));
    }
    if hv == hk || head_elems == 0 {
        return Ok(src.to_vec());
    }
    let v_per_k = hv / hk;
    let mut dst = vec![0.0_f32; expected];
    for hv_g in 0..hv {
        let hv_hf = (hv_g % hk) * v_per_k + (hv_g / hk);
        let s = hv_hf * head_elems;
        let d = hv_g * head_elems;
        dst[d..d + head_elems].copy_from_slice(&src[s..s + head_elems]);
    }
    Ok(dst)
}
