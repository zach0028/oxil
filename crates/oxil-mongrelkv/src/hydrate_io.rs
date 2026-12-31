//! Single-`dirfd` confined bounded page, manifest, and `.raw` sidecar I/O helpers.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use mongrelkv::{
    HybridEnvelope, MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES,
    MemoryPageManifest, MkkvPage, PageSecurityPolicy, crc32_ieee, parse_manifest_json,
    read_confined_file, read_confined_page_bundle, sha256_hex, verify_page_security,
};

use crate::OxilMongrelKvError;
use crate::cache::DigestBundleKey;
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
    blob_crc32: OnceLock<u32>,
    pub(crate) manifest: Option<MemoryPageManifest>,
    manifest_sha256: Option<String>,
    pub(crate) raw_sidecar: Option<Vec<u8>>,
    raw_sha256: Option<String>,
}

impl LoadedFileBundle {
    /// Returns the canonical lowercase hex SHA-256 of `self.blob`, computing it at most once
    /// (and zero times when already cached in `MongrelKvPageStore`).
    pub(crate) fn sha256(&self) -> &str {
        self.blob_sha256
            .get_or_init(|| sha256_hex(&self.blob))
            .as_str()
    }

    /// Returns the canonical IEEE-802.3 CRC32 of `self.blob`, computing it at most once.
    pub(crate) fn crc32(&self) -> u32 {
        *self.blob_crc32.get_or_init(|| crc32_ieee(&self.blob))
    }

    /// Builds a cryptographic digest key covering blob + manifest + raw sidecar contents.
    pub(crate) fn digest_key(&self) -> DigestBundleKey {
        DigestBundleKey {
            blob_sha256: self.sha256().to_owned(),
            blob_crc32: self.crc32(),
            manifest_sha256: self.manifest_sha256.clone(),
            raw_sha256: self.raw_sha256.clone(),
        }
    }
}

/// Loads the page blob and sibling/explicit `.manifest.json` + `.raw` sidecars via single-`dirfd`
/// `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` confinement (`mongrelkv::read_confined_page_bundle`).
pub(crate) fn load_file_bundle(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
) -> Result<LoadedFileBundle, OxilMongrelKvError> {
    if let Some(handle) = spec.page_handle() {
        let (blob, sha, crc) = config
            .page_store()
            .get_with_digests(spec.tenant_id(), handle)?;
        let sha_cell = OnceLock::new();
        let _ = sha_cell.set(sha);
        let crc_cell = OnceLock::new();
        let _ = crc_cell.set(crc);
        return Ok(LoadedFileBundle {
            blob: PageBlob::Shared(blob),
            blob_sha256: sha_cell,
            blob_crc32: crc_cell,
            manifest: None,
            manifest_sha256: None,
            raw_sidecar: None,
            raw_sha256: None,
        });
    }

    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let page_path = Path::new(spec.path());

    let (page_bytes, manifest_bytes_opt, raw_bytes_opt) =
        match (spec.manifest_path(), spec.raw_path()) {
            (None, None) => {
                // Single pinned parent `dirfd` reads page + sibling `.manifest.json` + `.raw` atomically.
                let confined =
                    read_confined_page_bundle(page_path, config.allowed_dirs(), max_blob)?;
                (
                    confined.page_bytes,
                    confined.manifest_json,
                    confined.raw_bytes,
                )
            }
            (Some(explicit_m), Some(explicit_r)) => {
                let p = read_confined_file(page_path, config.allowed_dirs(), max_blob)?;
                let m = read_confined_file(
                    Path::new(explicit_m),
                    config.allowed_dirs(),
                    MAX_MANIFEST_BYTES,
                )?;
                let r = read_confined_file(Path::new(explicit_r), config.allowed_dirs(), max_blob)?;
                (p, Some(m), Some(r))
            }
            (Some(explicit_m), None) => {
                let confined =
                    read_confined_page_bundle(page_path, config.allowed_dirs(), max_blob)?;
                let m = read_confined_file(
                    Path::new(explicit_m),
                    config.allowed_dirs(),
                    MAX_MANIFEST_BYTES,
                )?;
                (confined.page_bytes, Some(m), confined.raw_bytes)
            }
            (None, Some(explicit_r)) => {
                let confined =
                    read_confined_page_bundle(page_path, config.allowed_dirs(), max_blob)?;
                let r = read_confined_file(Path::new(explicit_r), config.allowed_dirs(), max_blob)?;
                (confined.page_bytes, confined.manifest_json, Some(r))
            }
        };

    let (manifest, manifest_sha256) = match manifest_bytes_opt {
        Some(m_bytes) => {
            let m_sha = sha256_hex(&m_bytes);
            let parsed = parse_manifest_json(&m_bytes)?;
            (Some(parsed), Some(m_sha))
        }
        None => (None, None),
    };

    let raw_sha256 = raw_bytes_opt.as_deref().map(sha256_hex);

    Ok(LoadedFileBundle {
        blob: PageBlob::Owned(page_bytes),
        blob_sha256: OnceLock::new(),
        blob_crc32: OnceLock::new(),
        manifest,
        manifest_sha256,
        raw_sidecar: raw_bytes_opt,
        raw_sha256,
    })
}

/// Runs canonical [`verify_page_security`] while reusing `bundle.sha256()` and `bundle.crc32()`
/// so the raw page bytes are hashed and checksummed at most once across verification, caching,
/// and cache-salt derivation.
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
        let actual_crc = bundle.crc32();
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
