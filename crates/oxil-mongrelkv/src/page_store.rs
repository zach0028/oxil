//! Bounded tenant-scoped in-memory page cache, strict base64 decoding, and `/props` +
//! `/v1/mongrelkv/pages` HTTP helpers for `oxil`.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::body::Bytes;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use mongrelkv::{MAX_HYBRID_PAGE_BYTES, MAX_MKKV_BLOB_BYTES, PageFormat, crc32_ieee, sha256_hex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::OxilMongrelKvError;
use crate::arch::OxilTargetArchitecture;
use crate::fast_codec::{ParsedChspView, ParsedMhspView, ParsedMkkvView};
use crate::http::mongrel_kv_error_response;
use crate::policy::MongrelKvServerConfig;

/// Default maximum number of pages retained in the in-memory page cache.
pub const DEFAULT_PAGE_STORE_MAX_ENTRIES: usize = 64;
/// Default aggregate byte budget for the in-memory page cache (`512 MiB`).
pub const DEFAULT_PAGE_STORE_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Maximum allowed length for a caller-supplied page handle or tenant identifier.
pub const MAX_HANDLE_LEN: usize = 128;

/// Immutable verified metadata returned by `POST /v1/mongrelkv/pages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedPageSummary {
    /// Always `true` on successful storage.
    pub stored: bool,
    /// Stable handle referencing this cached page under the caller's tenant scope.
    pub page_handle: String,
    /// Lowercase hex SHA-256 over the raw wire page bytes.
    pub sha256: String,
    /// Canonical wire format (`"mkkv"`, `"mhsp"`, or `"chsp"`).
    pub format: String,
    /// Number of tokens captured in the page.
    pub n_tokens: u32,
    /// Number of populated layers in the page.
    pub n_layers: usize,
    /// Raw wire byte length.
    pub bytes: usize,
}

/// Server capability advertisement returned by `GET /props`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct MongrelKvProps {
    /// Active loaded model identifier (when available).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Active target architecture label.
    pub architecture: String,
    /// True when `--enable-mongrel-kv-dir` is enabled and the target accepts MongrelKV pages.
    pub supports_mongrel_kv: bool,
    /// True when `MKKV` v2 / hybrid v2 binary pages are supported.
    pub supports_mongrel_kv_v2: bool,
    /// True when hybrid recurrent-state (`MHSP` or `CHSP`) pages are supported by the target.
    pub supports_mongrel_kv_hybrid: bool,
    /// True when `POST` / `DELETE /v1/mongrelkv/pages` page caching is active.
    pub supports_mongrel_kv_page_cache: bool,
    /// True when `Content-Type: application/octet-stream` binary PUT is accepted.
    pub supports_mongrel_kv_binary_put: bool,
    /// True when sparse empty-SWA minimum-position masking is supported.
    pub supports_mongrel_kv_kv_min_pos: bool,
    /// Primary supported wire format label (`"mkkv"`, `"mhsp"`, `"chsp"`, or `"none"`).
    pub mongrel_kv_format: &'static str,
    /// Current number of cached pages in the in-memory page store.
    pub cached_pages: usize,
}

impl MongrelKvProps {
    /// Builds `/props` capability flags for `target` and optional server config.
    #[must_use]
    pub fn for_target(
        model_id: Option<String>,
        target: Option<&OxilTargetArchitecture>,
        config: Option<&MongrelKvServerConfig>,
    ) -> Self {
        let enabled = config.is_some();
        let cached_pages = config.map_or(0, |c| c.page_store().len());
        let (arch, fmt, supports_arch, supports_hybrid, supports_min_pos) = match target {
            Some(OxilTargetArchitecture::Universal(u)) => {
                (u.family.clone(), "mkkv", true, false, true)
            }
            Some(OxilTargetArchitecture::Qwen4Moe(_)) => {
                ("qwen4_moe".to_owned(), "mhsp", true, true, false)
            }
            Some(OxilTargetArchitecture::Cascade3(_)) => {
                ("cascade3".to_owned(), "chsp", true, true, false)
            }
            Some(OxilTargetArchitecture::Mistral5 { .. }) => {
                ("mistral5".to_owned(), "none", false, false, false)
            }
            None => ("unloaded".to_owned(), "none", false, false, false),
        };
        let active = enabled && supports_arch;
        Self {
            model_id,
            architecture: arch,
            supports_mongrel_kv: active,
            supports_mongrel_kv_v2: active,
            supports_mongrel_kv_hybrid: active && supports_hybrid,
            supports_mongrel_kv_page_cache: active,
            supports_mongrel_kv_binary_put: active,
            supports_mongrel_kv_kv_min_pos: active && supports_min_pos,
            mongrel_kv_format: if active { fmt } else { "none" },
            cached_pages,
        }
    }
}

#[derive(Debug, Clone)]
struct StoredPage {
    blob: Arc<[u8]>,
    sha256: String,
    crc32: u32,
    explicit: bool,
}

#[derive(Debug, Default)]
struct StoreInner {
    entries: HashMap<(String, String), StoredPage>,
    order: VecDeque<(String, String)>,
    total_bytes: usize,
    generation: u64,
}

/// Thread-safe, bounded, tenant-scoped in-memory MongrelKV page cache.
#[derive(Debug)]
pub struct MongrelKvPageStore {
    max_entries: usize,
    max_total_bytes: usize,
    inner: Mutex<StoreInner>,
}

impl Default for MongrelKvPageStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MongrelKvPageStore {
    /// Creates a page store with default bounds (`64` entries, `512 MiB`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_PAGE_STORE_MAX_ENTRIES, DEFAULT_PAGE_STORE_MAX_BYTES)
    }

    /// Creates a page store with explicit entry and aggregate byte limits.
    #[must_use]
    pub fn with_limits(max_entries: usize, max_total_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_total_bytes: max_total_bytes.max(1),
            inner: Mutex::new(StoreInner::default()),
        }
    }

    /// Returns the number of cached pages across all tenants.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Returns `true` when no pages are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns aggregate raw wire bytes currently held in the cache.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_bytes
    }

    /// Monotonically increasing mutation counter incremented on every put or delete.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .generation
    }

    /// Validates `blob` against wire format + `target` geometry and stores it under
    /// `(tenant_id, handle)` as an immutable `Arc<[u8]>` so subsequent `get()` lookups are O(1)
    /// zero-copy under the store lock.
    pub fn put_validated(
        &self,
        tenant_id: &str,
        requested_handle: Option<&str>,
        blob: impl Into<Arc<[u8]>>,
        target: Option<&OxilTargetArchitecture>,
        strict_bolt_geometry: bool,
    ) -> Result<CachedPageSummary, OxilMongrelKvError> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let blob: Arc<[u8]> = blob.into();
        let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
        if blob.is_empty() || blob.len() > max_blob {
            return Err(OxilMongrelKvError::Validation(format!(
                "MongrelKV page byte length {} outside allowed range [1, {max_blob}]",
                blob.len()
            )));
        }
        if blob.len() > self.max_total_bytes {
            return Err(OxilMongrelKvError::InvalidRequest(format!(
                "MongrelKV page size {} exceeds page cache budget {}",
                blob.len(),
                self.max_total_bytes
            )));
        }
        let (fmt_label, n_tokens, n_layers) =
            validate_blob_for_cache(&blob, target, strict_bolt_geometry)?;
        let sha = sha256_hex(&blob);
        let crc = crc32_ieee(&blob);
        let explicit_handle = match requested_handle {
            Some(h) if !h.trim().is_empty() => Some(normalize_label(h, "page_handle", false)?),
            _ => None,
        };
        let byte_len = blob.len();

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (handle, explicit) = if let Some(h) = explicit_handle {
            (h, true)
        } else {
            let base = format!("mk_{}", &sha[..24]);
            let mut cand = base.clone();
            let mut suffix = 1u64;
            loop {
                let probe = (tenant.clone(), cand.clone());
                match guard.entries.get(&probe) {
                    None => break (cand, false),
                    Some(prev)
                        if !prev.explicit
                            && prev.sha256 == sha
                            && prev.blob.as_ref() == blob.as_ref() =>
                    {
                        break (cand, false);
                    }
                    Some(_) => {
                        cand = format!("{base}_{suffix}");
                        suffix = suffix.saturating_add(1);
                    }
                }
            }
        };
        let key = (tenant, handle.clone());
        if let Some(prev) = guard.entries.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.blob.len());
            guard.order.retain(|k| k != &key);
        }
        while guard.entries.len() >= self.max_entries
            || guard.total_bytes.saturating_add(byte_len) > self.max_total_bytes
        {
            let Some(oldest) = guard.order.pop_front() else {
                break;
            };
            if let Some(removed) = guard.entries.remove(&oldest) {
                guard.total_bytes = guard.total_bytes.saturating_sub(removed.blob.len());
            }
        }
        guard.entries.insert(
            key.clone(),
            StoredPage {
                blob,
                sha256: sha.clone(),
                crc32: crc,
                explicit,
            },
        );
        guard.order.push_back(key);
        guard.total_bytes = guard.total_bytes.saturating_add(byte_len);
        guard.generation = guard.generation.saturating_add(1);
        drop(guard);

        Ok(CachedPageSummary {
            stored: true,
            page_handle: handle,
            sha256: sha,
            format: fmt_label.to_owned(),
            n_tokens,
            n_layers,
            bytes: byte_len,
        })
    }

    /// Retrieves a zero-copy `Arc<[u8]>` handle to the cached `(blob, sha256)` strictly scoped
    /// to `(tenant_id, handle)` and promotes the entry to MRU (true LRU).
    pub fn get(
        &self,
        tenant_id: &str,
        handle: &str,
    ) -> Result<(Arc<[u8]>, String), OxilMongrelKvError> {
        let (blob, sha, _) = self.get_with_digests(tenant_id, handle)?;
        Ok((blob, sha))
    }

    /// Retrieves `(blob, sha256, crc32)` scoped to `(tenant_id, handle)` and promotes it to MRU.
    pub(crate) fn get_with_digests(
        &self,
        tenant_id: &str,
        handle: &str,
    ) -> Result<(Arc<[u8]>, String, u32), OxilMongrelKvError> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let clean_handle = normalize_label(handle, "page_handle", false)?;
        let key = (tenant, clean_handle);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard
            .entries
            .get(&key)
            .map(|entry| (Arc::clone(&entry.blob), entry.sha256.clone(), entry.crc32));
        if let Some(found) = hit {
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
            guard.order.push_back(key);
            Ok(found)
        } else {
            Err(OxilMongrelKvError::InvalidRequest(format!(
                "MongrelKV page handle '{}' not found in tenant scope",
                key.1
            )))
        }
    }

    /// Evicts `(tenant_id, handle)` from the page cache, returning `true` if removed.
    pub fn delete(&self, tenant_id: &str, handle: &str) -> Result<bool, OxilMongrelKvError> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let clean_handle = normalize_label(handle, "page_handle", false)?;
        let key = (tenant, clean_handle);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(removed) = guard.entries.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.blob.len());
            guard.order.retain(|k| k != &key);
            guard.generation = guard.generation.saturating_add(1);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

fn normalize_label(
    raw: &str,
    field: &str,
    allow_empty_anonymous: bool,
) -> Result<String, OxilMongrelKvError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        if allow_empty_anonymous {
            return Ok(String::new());
        }
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "{field} must not be empty"
        )));
    }
    if trimmed.len() > MAX_HANDLE_LEN
        || trimmed.bytes().any(|b| b == 0 || b.is_ascii_control())
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed == ".."
        || trimmed == "."
    {
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "{field} contains forbidden characters or exceeds {MAX_HANDLE_LEN} bytes"
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_blob_for_cache(
    blob: &[u8],
    target: Option<&OxilTargetArchitecture>,
    strict_bolt_geometry: bool,
) -> Result<(&'static str, u32, usize), OxilMongrelKvError> {
    match PageFormat::detect(blob)? {
        PageFormat::Mkkv => {
            let view = ParsedMkkvView::parse(blob, strict_bolt_geometry)?;
            if view.n_tokens == 0 {
                return Err(OxilMongrelKvError::Validation(
                    "MKKV page has n_tokens == 0".into(),
                ));
            }
            if let Some(tgt) = target {
                match tgt {
                    OxilTargetArchitecture::Universal(u) => {
                        let meta: Vec<(u16, u16, bool)> = view
                            .layers
                            .iter()
                            .map(|l| (l.layer_id, l.head_dim, l.is_global))
                            .collect();
                        let _ = u.validate_mkkv_meta(view.scope, view.n_kv_heads, &meta, 0)?;
                    }
                    other => {
                        return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                            "MKKV pages are unsupported on '{}' target",
                            other.label()
                        )));
                    }
                }
            }
            view.validate_all_numerics_parallel()?;
            Ok(("mkkv", view.n_tokens, view.layers.len()))
        }
        PageFormat::Mhsp => {
            let view = ParsedMhspView::parse(blob)?;
            if let Some(tgt) = target {
                match tgt {
                    OxilTargetArchitecture::Qwen4Moe(q4) => {
                        let rows: Vec<_> = view.layers.iter().map(|l| l.row).collect();
                        q4.validate_mhsp_parts(
                            &view.header,
                            view.envelope.n_pos,
                            &rows,
                            &view.tok_hist,
                        )?;
                    }
                    other => {
                        return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                            "MHSP pages are unsupported on '{}' target",
                            other.label()
                        )));
                    }
                }
            }
            view.validate_all_numerics_parallel()?;
            Ok(("mhsp", view.envelope.n_pos, view.layers.len()))
        }
        PageFormat::Chsp => {
            let view = ParsedChspView::parse(blob)?;
            if let Some(tgt) = target {
                match tgt {
                    OxilTargetArchitecture::Cascade3(c3) => {
                        c3.validate_chsp_parts(
                            &view.header,
                            view.envelope.n_pos,
                            view.mamba_layers.len(),
                            view.attn_layers.len(),
                        )?;
                    }
                    other => {
                        return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                            "CHSP pages are unsupported on '{}' target",
                            other.label()
                        )));
                    }
                }
            }
            view.validate_all_numerics_parallel()?;
            Ok((
                "chsp",
                view.envelope.n_pos,
                view.mamba_layers.len() + view.attn_layers.len(),
            ))
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonPutPagePayload {
    #[serde(default)]
    page_handle: Option<String>,
    #[serde(default)]
    tenant_id: Option<String>,
    #[serde(default)]
    mongrel_kv_v2_b64: Option<String>,
    #[serde(default)]
    mongrelkv_v2_b64: Option<String>,
    #[serde(default)]
    page_b64: Option<String>,
}

fn header_str_checked<'a>(
    headers: &'a HeaderMap,
    names: &[&str],
    label: &str,
) -> Result<Option<&'a str>, OxilMongrelKvError> {
    let mut found: Option<&'a str> = None;
    let mut saw_any = false;
    for name in names {
        for val in headers.get_all(*name) {
            let text = val.to_str().map_err(|_| {
                OxilMongrelKvError::InvalidRequest(format!(
                    "header `{name}` must contain valid UTF-8"
                ))
            })?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                if saw_any && found.is_some() {
                    return Err(OxilMongrelKvError::InvalidRequest(format!(
                        "conflicting {label} headers"
                    )));
                }
                saw_any = true;
                continue;
            }
            if let Some(prev) = found {
                if prev != trimmed {
                    return Err(OxilMongrelKvError::InvalidRequest(format!(
                        "conflicting {label} headers"
                    )));
                }
            } else if saw_any {
                return Err(OxilMongrelKvError::InvalidRequest(format!(
                    "conflicting {label} headers"
                )));
            } else {
                found = Some(trimmed);
            }
            saw_any = true;
        }
    }
    Ok(found)
}

/// Handles `POST /v1/mongrelkv/pages` for both binary (`application/octet-stream`) and JSON bodies.
#[must_use]
pub fn handle_put_page(
    config: Option<&MongrelKvServerConfig>,
    target: Option<&OxilTargetArchitecture>,
    headers: &HeaderMap,
    body: &Bytes,
) -> Response {
    match put_page_inner(config, target, headers, body) {
        Ok(summary) => (StatusCode::OK, Json(summary)).into_response(),
        Err(err) => mongrel_kv_error_response(&err),
    }
}

fn put_page_inner(
    config: Option<&MongrelKvServerConfig>,
    target: Option<&OxilTargetArchitecture>,
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<CachedPageSummary, OxilMongrelKvError> {
    let Some(cfg) = config else {
        return Err(OxilMongrelKvError::Disabled);
    };
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let header_tenant = header_str_checked(headers, &["x-tenant-id"], "X-Tenant-Id")?;
    let header_handle = header_str_checked(
        headers,
        &["x-mongrelkv-handle", "x-mongrelkv-page-id"],
        "X-MongrelKV-Handle",
    )?;

    if content_type.starts_with("application/octet-stream") {
        let tenant = header_tenant.unwrap_or("");
        return cfg.page_store().put_validated(
            tenant,
            header_handle,
            body.as_ref(),
            target,
            cfg.strict_bolt_geometry,
        );
    }

    let payload: JsonPutPagePayload = serde_json::from_slice(body).map_err(|e| {
        OxilMongrelKvError::InvalidRequest(format!(
            "invalid JSON body for /v1/mongrelkv/pages: {e}"
        ))
    })?;
    let b64_sources = [
        payload.mongrel_kv_v2_b64.as_deref(),
        payload.mongrelkv_v2_b64.as_deref(),
        payload.page_b64.as_deref(),
    ];
    let present: Vec<&str> = b64_sources.into_iter().flatten().collect();
    if present.len() != 1 {
        return Err(OxilMongrelKvError::InvalidRequest(
            "expected exactly one of `mongrel_kv_v2_b64`, `mongrelkv_v2_b64`, or `page_b64`".into(),
        ));
    }
    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let blob = decode_base64_strict(present[0], max_blob)?;
    let tenant = match (payload.tenant_id.as_deref().map(str::trim), header_tenant) {
        (Some(jt), Some(ht)) if jt != ht => {
            return Err(OxilMongrelKvError::InvalidRequest(
                "conflicting tenant_id between JSON body and X-Tenant-Id header".into(),
            ));
        }
        (Some(jt), _) => jt,
        (None, Some(ht)) => ht,
        (None, None) => "",
    };
    let handle = match (payload.page_handle.as_deref().map(str::trim), header_handle) {
        (Some(jh), Some(hh)) if !jh.is_empty() && jh != hh => {
            return Err(OxilMongrelKvError::InvalidRequest(
                "conflicting page_handle between JSON body and X-MongrelKV-Handle header".into(),
            ));
        }
        (Some(jh), _) if !jh.is_empty() => Some(jh),
        (_, hh) => hh,
    };
    cfg.page_store()
        .put_validated(tenant, handle, blob, target, cfg.strict_bolt_geometry)
}

/// Handles `DELETE /v1/mongrelkv/pages/{handle}` under the caller's `X-Tenant-Id` scope.
#[must_use]
pub fn handle_delete_page(
    config: Option<&MongrelKvServerConfig>,
    headers: &HeaderMap,
    handle: &str,
) -> Response {
    let Some(cfg) = config else {
        return mongrel_kv_error_response(&OxilMongrelKvError::Disabled);
    };
    let tenant = match header_str_checked(headers, &["x-tenant-id"], "X-Tenant-Id") {
        Ok(t) => t.unwrap_or(""),
        Err(err) => return mongrel_kv_error_response(&err),
    };
    match cfg.page_store().delete(tenant, handle) {
        Ok(true) => (
            StatusCode::OK,
            Json(json!({ "deleted": true, "page_handle": handle })),
        )
            .into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "not_found_error",
                    "message": format!("MongrelKV page handle '{handle}' not found"),
                    "param": Value::Null,
                    "code": "mongrel_kv_page_not_found",
                }
            })),
        )
            .into_response(),
        Err(err) => mongrel_kv_error_response(&err),
    }
}

/// Strict RFC 4648 base64 decoder with zero external dependencies and bounded output length.
pub fn decode_base64_strict(input: &str, max_bytes: usize) -> Result<Vec<u8>, OxilMongrelKvError> {
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(OxilMongrelKvError::InvalidRequest(
            "base64 payload must be non-empty with length divisible by 4".into(),
        ));
    }
    let approx = (bytes.len() / 4) * 3;
    if approx > max_bytes.saturating_add(2) {
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "base64 payload exceeds {max_bytes}-byte limit"
        )));
    }
    let mut out = Vec::with_capacity(approx);
    let (chunks, _) = bytes.as_chunks::<4>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let pad_c = chunk[2] == b'=';
        let pad_d = chunk[3] == b'=';
        if (pad_c || pad_d) && !is_last {
            return Err(OxilMongrelKvError::InvalidRequest(
                "unexpected base64 padding before final quantum".into(),
            ));
        }
        if pad_c && !pad_d {
            return Err(OxilMongrelKvError::InvalidRequest(
                "invalid base64 padding sequence".into(),
            ));
        }
        out.push((a << 2) | (b >> 4));
        if !pad_c {
            let c = b64_val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if !pad_d {
                let d = b64_val(chunk[3])?;
                out.push((c << 6) | d);
            } else if (c & 0x03) != 0 {
                return Err(OxilMongrelKvError::InvalidRequest(
                    "non-zero trailing bits in base64 padding".into(),
                ));
            }
        } else if (b & 0x0f) != 0 {
            return Err(OxilMongrelKvError::InvalidRequest(
                "non-zero trailing bits in base64 padding".into(),
            ));
        }
    }
    if out.len() > max_bytes {
        return Err(OxilMongrelKvError::InvalidRequest(format!(
            "decoded base64 size {} exceeds {max_bytes}-byte limit",
            out.len()
        )));
    }
    Ok(out)
}

fn b64_val(byte: u8) -> Result<u8, OxilMongrelKvError> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(OxilMongrelKvError::InvalidRequest(
            "invalid base64 character".into(),
        )),
    }
}
