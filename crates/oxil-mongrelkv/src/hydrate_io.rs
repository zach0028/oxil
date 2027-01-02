//! Confined bounded page, manifest, and `.raw` sidecar I/O helpers.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use mongrelkv::{
    HybridEnvelope, MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES,
    MemoryPageManifest, MkkvPage, PageSecurityPolicy, crc32_ieee, parse_manifest_json,
    read_bounded_regular_file, resolve_confined_path, sha256_hex, verify_page_security,
};

use crate::OxilMongrelKvError;
use crate::policy::{MongrelKvServerConfig, eq_hex_ct};
use crate::request::MongrelKvPageSpec;

pub(crate) enum PageBlob {
    Shared(Arc<[u8]>),
    Owned(Vec<u8>),
}

impl std::ops::Deref for PageBlob {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Shared(arc) => arc,
            Self::Owned(vec) => vec,
        }
    }
}

pub(crate) struct LoadedFileBundle {
    pub(crate) blob: PageBlob,
    blob_sha256: OnceLock<String>,
    pub(crate) manifest: Option<MemoryPageManifest>,
    pub(crate) raw_sidecar: Option<Vec<u8>>,
}

impl LoadedFileBundle {
    /// Returns the canonical lowercase hex SHA-256 of `self.blob`, computing it at most once
    /// (and zero times when already cached in `MongrelKvPageStore`).
    pub(crate) fn sha256(&self) -> &str {
        self.blob_sha256
            .get_or_init(|| sha256_hex(&self.blob))
            .as_str()
    }
}

pub(crate) fn load_file_bundle(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
) -> Result<LoadedFileBundle, OxilMongrelKvError> {
    if let Some(handle) = spec.page_handle() {
        let (blob, sha) = config.page_store().get(spec.tenant_id(), handle)?;
        let cell = OnceLock::new();
        let _ = cell.set(sha);
        return Ok(LoadedFileBundle {
            blob: PageBlob::Shared(blob),
            blob_sha256: cell,
            manifest: None,
            raw_sidecar: None,
        });
    }
    let page_path = resolve_confined_path(Path::new(spec.path()), config.allowed_dirs())?;
    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let blob = PageBlob::Owned(read_bounded_regular_file(&page_path, max_blob)?);

    let manifest_path = resolve_optional_manifest_path(config, spec, &page_path)?;
    let manifest = match manifest_path {
        Some(mp) => {
            let m_bytes = read_bounded_regular_file(&mp, MAX_MANIFEST_BYTES)?;
            let parsed = parse_manifest_json(&m_bytes)?;
            Some(parsed)
        }
        None => None,
    };

    let raw_sidecar = resolve_optional_raw_sidecar(config, spec, &page_path, manifest.as_ref())?;
    Ok(LoadedFileBundle {
        blob,
        blob_sha256: OnceLock::new(),
        manifest,
        raw_sidecar,
    })
}

/// Runs canonical [`verify_page_security`] while reusing `bundle.sha256()` so the raw page
/// bytes are hashed at most once across security verification and cache-salt derivation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_page_security_once(
    bundle: &LoadedFileBundle,
    mut policy: PageSecurityPolicy,
    mkkv_page: Option<&MkkvPage>,
    hybrid_envelope: Option<&HybridEnvelope>,
    request_system_prompt_sha256: Option<&str>,
    request_base_fingerprint: Option<&str>,
) -> Result<(), OxilMongrelKvError> {
    if let Some(exp_crc) = policy.expected_crc32.take() {
        let actual_crc = crc32_ieee(&bundle.blob);
        if actual_crc != exp_crc {
            return Err(OxilMongrelKvError::Security(format!(
                "page CRC32 mismatch: actual 0x{actual_crc:08x} != expected 0x{exp_crc:08x}"
            )));
        }
    }
    if let Some(exp_sha) = policy.expected_sha256.take()
        && !eq_hex_ct(bundle.sha256(), &exp_sha)
    {
        return Err(OxilMongrelKvError::Security(
            "page SHA-256 digest mismatch".into(),
        ));
    }
    verify_page_security(
        &bundle.blob,
        &policy,
        bundle.manifest.as_ref(),
        bundle.raw_sidecar.as_deref(),
        mkkv_page,
        hybrid_envelope,
        request_system_prompt_sha256,
        request_base_fingerprint,
    )?;
    Ok(())
}

fn resolve_optional_manifest_path(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
    canonical_page_path: &Path,
) -> Result<Option<PathBuf>, OxilMongrelKvError> {
    if let Some(explicit) = spec.manifest_path() {
        return Ok(Some(resolve_confined_path(
            Path::new(explicit),
            config.allowed_dirs(),
        )?));
    }
    let mut candidates = Vec::with_capacity(2);
    let mut appended = canonical_page_path.as_os_str().to_os_string();
    appended.push(".manifest.json");
    candidates.push(PathBuf::from(appended));
    candidates.push(canonical_page_path.with_extension("manifest.json"));
    for cand in candidates {
        if fs::symlink_metadata(&cand).is_ok() {
            return Ok(Some(resolve_confined_path(&cand, config.allowed_dirs())?));
        }
    }
    Ok(None)
}

fn resolve_optional_raw_sidecar(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
    canonical_page_path: &Path,
    manifest: Option<&MemoryPageManifest>,
) -> Result<Option<Vec<u8>>, OxilMongrelKvError> {
    let max_raw = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    if let Some(explicit) = spec.raw_path() {
        let p = resolve_confined_path(Path::new(explicit), config.allowed_dirs())?;
        return Ok(Some(read_bounded_regular_file(&p, max_raw)?));
    }
    let needs_raw = manifest.is_some_and(|m| !m.content_hash.is_empty() || !m.checksum.is_empty());
    if !needs_raw {
        return Ok(None);
    }
    let cand = canonical_page_path.with_extension("raw");
    if fs::symlink_metadata(&cand).is_ok() {
        let p = resolve_confined_path(&cand, config.allowed_dirs())?;
        return Ok(Some(read_bounded_regular_file(&p, max_raw)?));
    }
    Ok(None)
}

pub(crate) fn check_request_sys_expectation(
    spec: &MongrelKvPageSpec,
    request_system_prompt_sha256: Option<&str>,
) -> Result<(), OxilMongrelKvError> {
    if let (Some(req_exp), Some(actual_sys)) = (
        spec.expected_system_prompt_sha256(),
        request_system_prompt_sha256,
    ) && !eq_hex_ct(req_exp, actual_sys)
    {
        return Err(OxilMongrelKvError::Security(
            "request expected_system_prompt_sha256 does not match actual request system prompt"
                .into(),
        ));
    }
    Ok(())
}
