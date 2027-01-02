//! Fail-closed **MongrelKV** integration layer for `oxil`.
//!
//! Consumes the canonical [`mongrelkv`] crate directly (zero duplicated wire codec code)
//! to provide:
//! - Opt-in directory-confined page loading and cryptographic provenance policy ([`policy`]).
//! - OpenAI / Anthropic / Responses request DTOs and server-side `system_prompt_sha256`
//!   derivation ([`request`]).
//! - Architecture capability validation for OXIL's `Qwen4` (`MHSP`), `Universal` hybrid
//!   Global+SWA (`MKKV`), `Cascade 3` (`CHSP`), and `Mistral 5` (fail-closed) targets ([`arch`]).
//! - Atomic hydration of sparse global-only `MKKV` v1/v2 (including Bolt `fa_5_11_17_23`,
//!   mixed `l23q8_restq4`, FP64 RoPE rebasing, and empty-SWA isolation), `Qwen4` `MHSP` v1/v2
//!   (`3.22x` disk-quant FP32 restore), and `Cascade 3` `CHSP` v1/v2 (`3.42x` disk-quant FP32
//!   restore, pure-NoPE `rope_dim = 0`) ([`hydrate`]).
//! - Reference CPU pools with zero-scrub eviction and prefix-cache isolation guards ([`pool`]).
//! - Deterministic HTTP 400 validation helpers for `oxil-server` ([`http`]).

pub mod arch;
mod arch_hybrid;
mod cache;
mod fast_codec;
pub mod http;
pub mod hydrate;
mod hydrate_hybrid;
mod hydrate_io;
mod hydrate_mkkv;
pub mod page_store;
pub mod policy;
pub mod pool;
pub mod request;

use axum::http::StatusCode;
use thiserror::Error;

pub use arch::{
    CascadeTargetGeometry, LayerAttentionKind, OxilTargetArchitecture, Qwen4LayerKind,
    Qwen4TargetGeometry, UniversalTargetGeometry,
};
pub use cache::MongrelKvCacheStats;
pub use http::{
    mongrel_kv_error_response, resolve_anthropic_mongrel_kv, resolve_openai_mongrel_kv,
};
pub use hydrate::{
    CacheIsolationToken, CascadeAttnHydration, CascadeChspHydration, CascadeMambaHydration,
    HydratedPrefixPlan, HydrationDType, Qwen4GdnHydration, Qwen4MhspHydration, Qwen4QsaHydration,
    SparseMkkvHydration, SparseMkkvLayerHydration, escape_standard_cache_key,
    extract_mhsp_raw_index_tail, f32_to_act_bytes_checked, load_and_hydrate_pages,
    load_and_hydrate_pages_with_dtype, permute_qwen4_gdn_conv_v_head_mod_hk,
    permute_qwen4_gdn_recurrent_v_head_mod_hk, resolve_mongrelkv_max_tokens,
    trailing_ple_token_history,
};
pub use mongrelkv::{
    BaseFingerprint, BoltKvGeometry, CascadeStatePage, HybridRecurrentQuant, KvQuantKind,
    MemoryPageManifest, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy, Qwen4StatePage,
    RopeStyle,
};
pub use page_store::{
    CachedPageSummary, MongrelKvPageStore, MongrelKvProps, decode_base64_strict,
    handle_delete_page, handle_put_page,
};
pub use policy::MongrelKvServerConfig;
pub use pool::{
    CascadeCpuCache, IsolatedPrefixCache, Qwen4CpuCache, Qwen4CpuGdnSlot, Qwen4CpuQsaSlot,
    SparseKvCpuLayer, SparseKvCpuPool,
};
pub use request::{
    MongrelKvPageObject, MongrelKvPageSpec, MongrelKvRequestInput,
    compute_system_prompt_sha256_from_anthropic_json,
    compute_system_prompt_sha256_from_openai_json, compute_system_prompt_sha256_from_texts,
};

/// Unified fail-closed error type for OXIL MongrelKV validation, security, and hydration.
#[derive(Debug, Error)]
pub enum OxilMongrelKvError {
    /// MongrelKV disk page loading is disabled (`--enable-mongrel-kv-dir` not configured).
    #[error(
        "MongrelKV page loading is disabled; restart oxil-server with --enable-mongrel-kv-dir <DIR>"
    )]
    Disabled,

    /// Malformed or mutually incompatible client request fields.
    #[error("invalid MongrelKV request: {0}")]
    InvalidRequest(String),

    /// Path confinement, `O_NOFOLLOW`, digest, HMAC, or provenance check failed.
    #[error("MongrelKV security check failed: {0}")]
    Security(String),

    /// Binary page header, CRC32, tensor bounds, finiteness, or quantization check failed.
    #[error("invalid MongrelKV binary page: {0}")]
    Validation(String),

    /// Page format or layer geometry is unsupported by the loaded model architecture.
    #[error("unsupported MongrelKV architecture: {0}")]
    UnsupportedArchitecture(String),

    /// Active execution backend does not yet support host-to-GPU KV buffer injection.
    #[error("unsupported MongrelKV runtime operation: {0}")]
    UnsupportedRuntime(String),

    /// Underlying bounded I/O failure.
    #[error("MongrelKV I/O error: {0}")]
    Io(String),
}

impl OxilMongrelKvError {
    /// Maps every fail-closed MongrelKV client/page/architecture/security rejection to HTTP 400.
    #[must_use]
    pub const fn http_status(&self) -> StatusCode {
        StatusCode::BAD_REQUEST
    }

    /// Stable machine-readable error code for JSON error envelopes.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::Disabled => "mongrel_kv_disabled",
            Self::InvalidRequest(_) => "invalid_mongrel_kv_request",
            Self::Security(_) => "mongrel_kv_security_error",
            Self::Validation(_) => "invalid_mongrel_kv_page",
            Self::UnsupportedArchitecture(_) => "unsupported_mongrel_kv_architecture",
            Self::UnsupportedRuntime(_) => "unsupported_mongrel_kv_runtime",
            Self::Io(_) => "mongrel_kv_io_error",
        }
    }
}

impl From<mongrelkv::Error> for OxilMongrelKvError {
    fn from(err: mongrelkv::Error) -> Self {
        match err {
            mongrelkv::Error::Validation(msg) => Self::Validation(msg),
            mongrelkv::Error::Security(msg) => Self::Security(msg),
            mongrelkv::Error::Io(e) => Self::Io(e.to_string()),
            mongrelkv::Error::Json(e) => Self::Validation(format!("invalid manifest JSON: {e}")),
        }
    }
}
