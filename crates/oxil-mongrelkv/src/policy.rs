//! Opt-in server allowlist and fail-closed security policy for MongrelKV disk page loading.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use mongrelkv::{
    BASE_FINGERPRINT_FILENAME, BaseFingerprint, PageSecurityPolicy, constant_time_eq,
    read_base_fingerprint_file, sha256_hex,
};

use crate::OxilMongrelKvError;
use crate::cache::{HydrationCaches, MongrelKvCacheStats};
use crate::page_store::MongrelKvPageStore;
use crate::request::MongrelKvPageSpec;

/// Default maximum pages composed in a single HTTP request.
pub const DEFAULT_MAX_PAGES_PER_REQUEST: usize = 8;
/// Default maximum cumulative tokens hydrated from MongrelKV pages in a single request.
pub const DEFAULT_MAX_TOTAL_TOKENS: usize = 1_048_576;

/// Server-wide opt-in configuration governing MongrelKV page loading and verification.
///
/// Constructing this type requires at least one existing directory supplied via
/// `--enable-mongrel-kv-dir`. When absent (`Option::None` on server state), any request
/// carrying `mongrel_kv_page` or `mongrel_kv_pages` fails closed with HTTP 400 without
/// touching the filesystem.
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct MongrelKvServerConfig {
    /// Canonicalized allowlisted root directories from `--enable-mongrel-kv-dir`.
    allowed_dirs: Vec<PathBuf>,
    /// Optional server-enforced `vo_basis_sha256` base-model fingerprint.
    pub expected_base_fingerprint: Option<String>,
    /// Optional server-enforced OSCAR/RV-folded flag from `mindfall_base_fingerprint.json`.
    pub expected_is_oscar_rv_folded: Option<bool>,
    /// Optional server-enforced `system_prompt_sha256` digest.
    pub expected_system_prompt_sha256: Option<String>,
    /// Optional server-enforced hybrid/manifest `model_fingerprint`.
    pub expected_model_fingerprint: Option<String>,
    /// Optional server-enforced hybrid/manifest `tokenizer_fingerprint`.
    pub expected_tokenizer_fingerprint: Option<String>,
    /// Optional server-enforced hybrid/manifest `adapter_fingerprint`.
    pub expected_adapter_fingerprint: Option<String>,
    /// Optional RFC 2104 HMAC-SHA256 signing key for mandatory manifest authentication.
    manifest_hmac_key: Option<Vec<u8>>,
    /// Require an adjacent or explicit `.manifest.json` sidecar for every page.
    pub require_manifest: bool,
    /// Require a verified combined `.raw` + page SHA-256 manifest checksum.
    pub require_checksum: bool,
    /// Require manifest `system_prompt_sha256` provenance on every page.
    pub require_system_prompt_sha256: bool,
    /// Require manifest `base_fingerprint.vo_basis_sha256` provenance on every page.
    pub require_base_fingerprint: bool,
    /// Enforce strict Bolt E4B layer/head-dim geometry when decoding `MKKV` pages.
    pub strict_bolt_geometry: bool,
    /// Require the complete hybrid model/tokenizer/adapter/prefix contract on manifests.
    pub require_complete_hybrid_contract: bool,
    /// Optional expected `(tenant_id, principal_id)` numeric scope enforced on manifests.
    pub expected_principal_scope: Option<(i64, i64)>,
    /// Optional minimum manifest policy generation epoch.
    pub min_policy_generation: Option<u64>,
    /// Optional minimum manifest transaction generation epoch.
    pub min_transaction_generation: Option<u64>,
    /// Enforce manifest `not_before` / `expires_at` UTC validity windows against wall clock.
    pub enforce_validity_window: bool,
    /// Upper bound on pages composed in one request.
    pub max_pages_per_request: usize,
    /// Upper bound on cumulative tokens across composed pages.
    pub max_total_tokens: usize,
    /// Opt-in immutable snapshot path cache (`false` by default = TOCTOU-safe re-read + hash on
    /// every disk request). Enable only when allowlisted directories contain immutable /
    /// content-addressed pages, or call [`Self::invalidate_immutable_page_cache`] on rotation.
    pub immutable_page_cache: bool,
    /// Bounded tenant-scoped in-memory page cache for `/v1/mongrelkv/pages`.
    page_store: Arc<MongrelKvPageStore>,
    /// Bounded true-LRU digest cache (always TOCTOU-safe) and opt-in immutable path cache.
    hydration_caches: Arc<HydrationCaches>,
}

impl fmt::Debug for MongrelKvServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongrelKvServerConfig")
            .field("allowed_dirs", &self.allowed_dirs)
            .field("expected_base_fingerprint", &self.expected_base_fingerprint)
            .field(
                "expected_is_oscar_rv_folded",
                &self.expected_is_oscar_rv_folded,
            )
            .field(
                "expected_system_prompt_sha256",
                &self.expected_system_prompt_sha256,
            )
            .field(
                "expected_model_fingerprint",
                &self.expected_model_fingerprint,
            )
            .field(
                "expected_tokenizer_fingerprint",
                &self.expected_tokenizer_fingerprint,
            )
            .field(
                "expected_adapter_fingerprint",
                &self.expected_adapter_fingerprint,
            )
            .field(
                "manifest_hmac_key",
                &self.manifest_hmac_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("require_manifest", &self.require_manifest)
            .field("require_checksum", &self.require_checksum)
            .field(
                "require_system_prompt_sha256",
                &self.require_system_prompt_sha256,
            )
            .field("require_base_fingerprint", &self.require_base_fingerprint)
            .field("strict_bolt_geometry", &self.strict_bolt_geometry)
            .field(
                "require_complete_hybrid_contract",
                &self.require_complete_hybrid_contract,
            )
            .field("expected_principal_scope", &self.expected_principal_scope)
            .field("min_policy_generation", &self.min_policy_generation)
            .field(
                "min_transaction_generation",
                &self.min_transaction_generation,
            )
            .field("enforce_validity_window", &self.enforce_validity_window)
            .field("max_pages_per_request", &self.max_pages_per_request)
            .field("max_total_tokens", &self.max_total_tokens)
            .field("immutable_page_cache", &self.immutable_page_cache)
            .field("cached_pages", &self.page_store.len())
            .field("cache_stats", &self.hydration_caches.stats())
            .finish()
    }
}

impl MongrelKvServerConfig {
    /// Creates an opt-in server configuration after verifying every allowlisted directory
    /// exists, is not a broken path, and canonicalizes to a real directory.
    pub fn from_allowed_dirs(dirs: Vec<PathBuf>) -> Result<Self, OxilMongrelKvError> {
        if dirs.is_empty() {
            return Err(OxilMongrelKvError::Disabled);
        }
        let mut canonical = Vec::with_capacity(dirs.len());
        for dir in dirs {
            let meta = fs::metadata(&dir).map_err(|e| {
                OxilMongrelKvError::Security(format!(
                    "MongrelKV allowlist dir '{}' is inaccessible: {e}",
                    dir.display()
                ))
            })?;
            if !meta.is_dir() {
                return Err(OxilMongrelKvError::Security(format!(
                    "MongrelKV allowlist path '{}' is not a directory",
                    dir.display()
                )));
            }
            let canon = fs::canonicalize(&dir).map_err(|e| {
                OxilMongrelKvError::Security(format!(
                    "failed to canonicalize MongrelKV allowlist dir '{}': {e}",
                    dir.display()
                ))
            })?;
            if !canonical.contains(&canon) {
                canonical.push(canon);
            }
        }
        Ok(Self {
            allowed_dirs: canonical,
            expected_base_fingerprint: None,
            expected_is_oscar_rv_folded: None,
            expected_system_prompt_sha256: None,
            expected_model_fingerprint: None,
            expected_tokenizer_fingerprint: None,
            expected_adapter_fingerprint: None,
            manifest_hmac_key: None,
            require_manifest: false,
            require_checksum: false,
            require_system_prompt_sha256: false,
            require_base_fingerprint: false,
            strict_bolt_geometry: false,
            require_complete_hybrid_contract: false,
            expected_principal_scope: None,
            min_policy_generation: None,
            min_transaction_generation: None,
            enforce_validity_window: true,
            max_pages_per_request: DEFAULT_MAX_PAGES_PER_REQUEST,
            max_total_tokens: DEFAULT_MAX_TOTAL_TOKENS,
            immutable_page_cache: false,
            page_store: Arc::new(MongrelKvPageStore::new()),
            hydration_caches: Arc::new(HydrationCaches::default()),
        })
    }

    /// Returns the bounded tenant-scoped in-memory page store associated with this config.
    #[must_use]
    pub fn page_store(&self) -> &MongrelKvPageStore {
        &self.page_store
    }

    /// Atomically bumps the immutable path cache generation and clears all cached path entries.
    pub fn invalidate_immutable_page_cache(&self) {
        self.hydration_caches.invalidate_immutable_paths();
    }

    /// Clears all entries in the TOCTOU-safe digest-keyed hydrated plan cache.
    pub fn invalidate_digest_cache(&self) {
        self.hydration_caches.invalidate_digest_cache();
    }

    /// Returns live hit/miss counters and occupancy for digest and immutable path caches.
    #[must_use]
    pub fn cache_stats(&self) -> MongrelKvCacheStats {
        self.hydration_caches.stats()
    }

    pub(crate) fn hydration_caches(&self) -> &HydrationCaches {
        &self.hydration_caches
    }

    pub(crate) fn allowed_dirs_digest(&self) -> String {
        let mut buf = Vec::new();
        for dir in &self.allowed_dirs {
            buf.extend_from_slice(dir.to_string_lossy().as_bytes());
            buf.push(0);
        }
        sha256_hex(&buf)
    }

    /// Deterministic SHA-256 over all static server-level policy knobs (including a digest of the
    /// optional HMAC key) so cloned configs with altered policy never share stale cache entries.
    pub(crate) fn policy_static_digest(&self) -> String {
        let mut buf = Vec::with_capacity(256);
        let push_opt_str = |b: &mut Vec<u8>, s: Option<&str>| match s {
            Some(v) => {
                b.push(1);
                b.extend_from_slice(v.trim().to_ascii_lowercase().as_bytes());
                b.push(0);
            }
            None => b.push(0),
        };
        push_opt_str(&mut buf, self.expected_base_fingerprint.as_deref());
        buf.push(match self.expected_is_oscar_rv_folded {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
        push_opt_str(&mut buf, self.expected_system_prompt_sha256.as_deref());
        push_opt_str(&mut buf, self.expected_model_fingerprint.as_deref());
        push_opt_str(&mut buf, self.expected_tokenizer_fingerprint.as_deref());
        push_opt_str(&mut buf, self.expected_adapter_fingerprint.as_deref());
        match self.manifest_hmac_key.as_deref() {
            Some(k) => {
                buf.push(1);
                buf.extend_from_slice(sha256_hex(k).as_bytes());
                buf.push(0);
            }
            None => buf.push(0),
        }
        for flag in [
            self.require_manifest,
            self.require_checksum,
            self.require_system_prompt_sha256,
            self.require_base_fingerprint,
            self.strict_bolt_geometry,
            self.require_complete_hybrid_contract,
            self.enforce_validity_window,
        ] {
            buf.push(u8::from(flag));
        }
        match self.expected_principal_scope {
            Some((t, p)) => {
                buf.push(1);
                buf.extend_from_slice(&t.to_le_bytes());
                buf.extend_from_slice(&p.to_le_bytes());
            }
            None => buf.push(0),
        }
        for opt_u64 in [self.min_policy_generation, self.min_transaction_generation] {
            match opt_u64 {
                Some(v) => {
                    buf.push(1);
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                None => buf.push(0),
            }
        }
        buf.extend_from_slice(&(self.max_pages_per_request as u64).to_le_bytes());
        buf.extend_from_slice(&(self.max_total_tokens as u64).to_le_bytes());
        sha256_hex(&buf)
    }

    /// Returns the canonical allowlisted directories.
    #[must_use]
    pub fn allowed_dirs(&self) -> &[PathBuf] {
        &self.allowed_dirs
    }

    /// Configures an RFC 2104 HMAC-SHA256 verification key (rejecting empty keys).
    pub fn set_manifest_hmac_key(&mut self, key: Vec<u8>) -> Result<(), OxilMongrelKvError> {
        if key.is_empty() {
            return Err(OxilMongrelKvError::Security(
                "MongrelKV manifest HMAC key must not be empty".into(),
            ));
        }
        self.manifest_hmac_key = Some(key);
        self.require_manifest = true;
        Ok(())
    }

    /// Returns whether manifest HMAC verification is configured.
    #[must_use]
    pub const fn has_manifest_hmac_key(&self) -> bool {
        self.manifest_hmac_key.is_some()
    }

    /// Auto-loads `<model_dir>/mindfall_base_fingerprint.json` if present via `O_NOFOLLOW`
    /// bounded regular-file read and binds `vo_basis_sha256` / `is_oscar_rv_folded` onto policy.
    ///
    /// When `model_dir` points to a direct checkpoint file (for example a `.gguf` or `.fitq`
    /// file), probes the file's parent directory for the sibling fingerprint manifest.
    /// If the file does not exist, returns `Ok(None)`. If it exists (including as a symlink)
    /// and is unreadable, malformed, or conflicts with an already-configured server fingerprint,
    /// fails closed.
    pub fn load_model_dir_base_fingerprint(
        &mut self,
        model_dir: &Path,
    ) -> Result<Option<BaseFingerprint>, OxilMongrelKvError> {
        let base_dir = if model_dir.is_file() {
            model_dir.parent().unwrap_or(model_dir)
        } else {
            model_dir
        };
        let candidate = base_dir.join(BASE_FINGERPRINT_FILENAME);
        if fs::symlink_metadata(&candidate).is_err() {
            return Ok(None);
        }
        let fp = read_base_fingerprint_file(&candidate)?;
        if let Some(ref vo) = fp.vo_basis_sha256 {
            validate_hex64(vo, "model_dir mindfall_base_fingerprint.vo_basis_sha256")?;
            if let Some(ref existing) = self.expected_base_fingerprint {
                if !eq_hex_ct(existing, vo) {
                    return Err(OxilMongrelKvError::Security(
                        "explicit expected_base_fingerprint conflicts with model_dir mindfall_base_fingerprint.json"
                            .into(),
                    ));
                }
            } else {
                self.expected_base_fingerprint = Some(vo.trim().to_ascii_lowercase());
            }
        }
        if let Some(folded) = fp.is_oscar_rv_folded {
            if let Some(existing) = self.expected_is_oscar_rv_folded {
                if existing != folded {
                    return Err(OxilMongrelKvError::Security(
                        "explicit expected_is_oscar_rv_folded conflicts with model_dir mindfall_base_fingerprint.json"
                            .into(),
                    ));
                }
            } else {
                self.expected_is_oscar_rv_folded = Some(folded);
            }
        }
        Ok(Some(fp))
    }

    /// Builds a canonical [`PageSecurityPolicy`] combining immutable server policy with
    /// optional per-request tightening expectations from `spec`.
    ///
    /// Per-request fields can tighten checks but can NEVER weaken or override a server policy.
    pub fn build_page_policy(
        &self,
        spec: &MongrelKvPageSpec,
    ) -> Result<PageSecurityPolicy, OxilMongrelKvError> {
        let expected_sha256 = spec
            .expected_sha256()
            .map(|s| validate_hex64(s, "expected_sha256"))
            .transpose()?;
        let expected_system_prompt_sha256 = merge_hex64_expectation(
            self.expected_system_prompt_sha256.as_deref(),
            spec.expected_system_prompt_sha256(),
            "expected_system_prompt_sha256",
        )?;
        let expected_base_fingerprint = merge_hex64_expectation(
            self.expected_base_fingerprint.as_deref(),
            spec.expected_base_fingerprint(),
            "expected_base_fingerprint",
        )?;
        let current_unix_ts = if self.enforce_validity_window {
            Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .ok()
                    .and_then(|d| i64::try_from(d.as_secs()).ok())
                    .unwrap_or(0),
            )
        } else {
            None
        };
        Ok(PageSecurityPolicy {
            expected_crc32: spec.expected_crc32(),
            expected_sha256,
            expected_system_prompt_sha256,
            expected_base_fingerprint,
            expected_is_oscar_rv_folded: self.expected_is_oscar_rv_folded,
            expected_model_fingerprint: self.expected_model_fingerprint.clone(),
            expected_tokenizer_fingerprint: self.expected_tokenizer_fingerprint.clone(),
            expected_adapter_fingerprint: self.expected_adapter_fingerprint.clone(),
            expected_prefix_token_sha256: None,
            manifest_hmac_key: self.manifest_hmac_key.clone(),
            require_manifest: self.require_manifest,
            require_system_prompt_sha256: self.require_system_prompt_sha256
                || spec.expected_system_prompt_sha256().is_some(),
            require_base_fingerprint: self.require_base_fingerprint
                || spec.expected_base_fingerprint().is_some(),
            require_checksum: self.require_checksum,
            require_complete_hybrid_contract: self.require_complete_hybrid_contract,
            expected_principal_scope: self.expected_principal_scope,
            min_policy_generation: self.min_policy_generation,
            min_transaction_generation: self.min_transaction_generation,
            current_unix_ts,
        })
    }
}

/// Validates and normalizes a 64-character lowercase SHA-256 hex digest.
pub(crate) fn validate_hex64(raw: &str, label: &str) -> Result<String, OxilMongrelKvError> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "{label} must be a 64-character hexadecimal SHA-256 digest"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Constant-time case-insensitive hex equality check.
#[must_use]
pub(crate) fn eq_hex_ct(a: &str, b: &str) -> bool {
    let na = a.trim().to_ascii_lowercase();
    let nb = b.trim().to_ascii_lowercase();
    constant_time_eq(na.as_bytes(), nb.as_bytes())
}

fn merge_hex64_expectation(
    server: Option<&str>,
    req: Option<&str>,
    label: &str,
) -> Result<Option<String>, OxilMongrelKvError> {
    match (server, req) {
        (Some(s), Some(r)) => {
            let ns = validate_hex64(s, label)?;
            let nr = validate_hex64(r, label)?;
            if !constant_time_eq(ns.as_bytes(), nr.as_bytes()) {
                return Err(OxilMongrelKvError::Security(format!(
                    "request {label} conflicts with server-enforced policy"
                )));
            }
            Ok(Some(ns))
        }
        (Some(s), None) => Ok(Some(validate_hex64(s, label)?)),
        (None, Some(r)) => Ok(Some(validate_hex64(r, label)?)),
        (None, None) => Ok(None),
    }
}
