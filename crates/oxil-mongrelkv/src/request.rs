//! OpenAI, Anthropic, and Responses API request DTOs and fail-closed `system_prompt_sha256`
//! derivation.

use mongrelkv::sha256_hex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::OxilMongrelKvError;

/// Structured per-page specification accepted in `mongrel_kv_page` or `mongrel_kv_pages`.
///
/// Uses `#[serde(deny_unknown_fields)]` so misspelled security fields (for example
/// `expected_system_prompt_hash` instead of `expected_system_prompt_sha256`) fail closed
/// instead of being silently ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MongrelKvPageObject {
    /// Confined path to the `.mkkv`, `.mhsp`, or `.chsp` binary page inside `--enable-mongrel-kv-dir`.
    #[serde(default)]
    pub path: String,
    /// Optional handle of a page previously uploaded via `POST /v1/mongrelkv/pages`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_handle: Option<String>,
    /// Optional explicit confined path to the companion `.manifest.json` sidecar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_path: Option<String>,
    /// Optional explicit confined path to the companion `.raw` sidecar verified against manifest hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_path: Option<String>,
    /// Optional explicit token position offset for RoPE rebasing of sparse global-only `MKKV` pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos_offset: Option<u32>,
    /// Optional expected IEEE CRC32 over the raw page file bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_crc32: Option<u32>,
    /// Optional expected lowercase hex SHA-256 over the raw page file bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// Optional expected `system_prompt_sha256` bound to both the manifest and live request prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_system_prompt_sha256: Option<String>,
    /// Optional expected base-model `vo_basis_sha256` fingerprint bound to the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_base_fingerprint: Option<String>,
    /// Optional tenant identifier folded into the cryptographic prefix-cache isolation salt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
}

/// Wire specification for one MongrelKV page: either a plain path string or a structured object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MongrelKvPageSpec {
    /// Plain confined path string (e.g. `"memory/page_01.mkkv"`).
    Path(String),
    /// Structured object carrying optional explicit sidecar paths, offset, and digest expectations.
    Object(MongrelKvPageObject),
}

impl MongrelKvPageSpec {
    /// Convenience constructor for a plain path specification.
    #[must_use]
    pub fn from_path(path: impl Into<String>) -> Self {
        Self::Path(path.into())
    }

    /// Raw page path string supplied by the caller.
    #[must_use]
    pub fn path(&self) -> &str {
        match self {
            Self::Path(p) => p.as_str(),
            Self::Object(o) => o.path.as_str(),
        }
    }

    /// Optional cached page handle uploaded via `POST /v1/mongrelkv/pages`.
    #[must_use]
    pub fn page_handle(&self) -> Option<&str> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.page_handle.as_deref(),
        }
    }

    /// Optional explicit manifest sidecar path.
    #[must_use]
    pub fn manifest_path(&self) -> Option<&str> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.manifest_path.as_deref(),
        }
    }

    /// Optional explicit `.raw` sidecar path.
    #[must_use]
    pub fn raw_path(&self) -> Option<&str> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.raw_path.as_deref(),
        }
    }

    /// Optional explicit target token position offset.
    #[must_use]
    pub const fn pos_offset(&self) -> Option<u32> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.pos_offset,
        }
    }

    /// Optional expected IEEE CRC32.
    #[must_use]
    pub const fn expected_crc32(&self) -> Option<u32> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.expected_crc32,
        }
    }

    /// Optional expected SHA-256 hex digest over page bytes.
    #[must_use]
    pub fn expected_sha256(&self) -> Option<&str> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.expected_sha256.as_deref(),
        }
    }

    /// Optional expected `system_prompt_sha256`.
    #[must_use]
    pub fn expected_system_prompt_sha256(&self) -> Option<&str> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.expected_system_prompt_sha256.as_deref(),
        }
    }

    /// Optional expected base-model `vo_basis_sha256`.
    #[must_use]
    pub fn expected_base_fingerprint(&self) -> Option<&str> {
        match self {
            Self::Path(_) => None,
            Self::Object(o) => o.expected_base_fingerprint.as_deref(),
        }
    }

    /// Effective tenant label (`""` when omitted so anonymous scope never aliases `"default"`).
    #[must_use]
    pub fn tenant_id(&self) -> &str {
        match self {
            Self::Path(_) => "",
            Self::Object(o) => o.tenant_id.as_deref().map_or("", str::trim),
        }
    }
}

/// Opt-in MongrelKV fields embedded in OpenAI, Anthropic, and Responses requests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MongrelKvRequestInput {
    /// Single MongrelKV page to inject before prompt suffix tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mongrel_kv_page: Option<MongrelKvPageSpec>,
    /// Ordered list of MongrelKV pages to compose (`MKKV` sparse global-only multi-page).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mongrel_kv_pages: Option<Vec<MongrelKvPageSpec>>,
}

impl MongrelKvRequestInput {
    /// Fast `O(1)` check returning `false` when no MongrelKV fields were supplied (zero overhead).
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.mongrel_kv_page.is_some() || self.mongrel_kv_pages.is_some()
    }

    /// Normalizes `mongrel_kv_page` / `mongrel_kv_pages`, rejecting mutual ambiguity,
    /// empty page lists, empty paths, and excessive page counts fail-closed.
    pub fn normalize(
        &self,
        max_pages: usize,
    ) -> Result<Vec<MongrelKvPageSpec>, OxilMongrelKvError> {
        match (&self.mongrel_kv_page, &self.mongrel_kv_pages) {
            (Some(_), Some(_)) => Err(OxilMongrelKvError::InvalidRequest(
                "`mongrel_kv_page` and `mongrel_kv_pages` are mutually exclusive".into(),
            )),
            (None, None) => Ok(Vec::new()),
            (Some(single), None) => {
                validate_page_spec(single)?;
                Ok(vec![single.clone()])
            }
            (None, Some(list)) => {
                if list.is_empty() {
                    return Err(OxilMongrelKvError::InvalidRequest(
                        "`mongrel_kv_pages` must not be empty".into(),
                    ));
                }
                if list.len() > max_pages {
                    return Err(OxilMongrelKvError::InvalidRequest(format!(
                        "`mongrel_kv_pages` count {} exceeds server limit {max_pages}",
                        list.len()
                    )));
                }
                for spec in list {
                    validate_page_spec(spec)?;
                }
                Ok(list.clone())
            }
        }
    }
}

fn validate_page_spec(spec: &MongrelKvPageSpec) -> Result<(), OxilMongrelKvError> {
    let has_path = !spec.path().trim().is_empty();
    let has_handle = spec.page_handle().is_some_and(|h| !h.trim().is_empty());
    if has_path == has_handle {
        return Err(OxilMongrelKvError::InvalidRequest(
            "MongrelKV page spec must specify exactly one of `path` or `page_handle`".into(),
        ));
    }
    if spec.page_handle().is_some() && !has_handle {
        return Err(OxilMongrelKvError::InvalidRequest(
            "MongrelKV page_handle must not be empty".into(),
        ));
    }
    if has_handle && (spec.manifest_path().is_some() || spec.raw_path().is_some()) {
        return Err(OxilMongrelKvError::InvalidRequest(
            "MongrelKV cached `page_handle` cannot be combined with disk `manifest_path` or `raw_path`"
                .into(),
        ));
    }
    if let Some(m) = spec.manifest_path()
        && m.trim().is_empty()
    {
        return Err(OxilMongrelKvError::InvalidRequest(
            "MongrelKV manifest_path must not be empty".into(),
        ));
    }
    if let Some(r) = spec.raw_path()
        && r.trim().is_empty()
    {
        return Err(OxilMongrelKvError::InvalidRequest(
            "MongrelKV raw_path must not be empty".into(),
        ));
    }
    Ok(())
}

/// Computes canonical lowercase hex `SHA-256` over extracted system prompt text segments.
///
/// Multiple segments are joined with `"\n"`; an empty slice hashes `""` (`e3b0c442...`).
#[must_use]
pub fn compute_system_prompt_sha256_from_texts(parts: &[&str]) -> String {
    if parts.is_empty() {
        return sha256_hex(b"");
    }
    if parts.len() == 1 {
        return sha256_hex(parts[0].as_bytes());
    }
    let joined = parts.join("\n");
    sha256_hex(joined.as_bytes())
}

/// Derives `system_prompt_sha256` server-side from raw OpenAI `messages` JSON objects.
///
/// Fails closed if any `system` or `developer` message contains non-text content parts
/// (such as media blocks or unknown object variants), ensuring system prompt hashing cannot
/// be bypassed by smuggling multimodal payloads in the system role.
pub fn compute_system_prompt_sha256_from_openai_json(
    messages: &[Value],
) -> Result<String, OxilMongrelKvError> {
    let mut segments: Vec<String> = Vec::new();
    for msg in messages {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "system" && role != "developer" {
            continue;
        }
        match obj.get("content") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => segments.push(s.clone()),
            Some(Value::Array(parts)) => {
                let mut acc = String::new();
                for part in parts {
                    let Some(pobj) = part.as_object() else {
                        return Err(OxilMongrelKvError::InvalidRequest(
                            "system message content part must be a JSON object".into(),
                        ));
                    };
                    let kind = pobj.get("type").and_then(Value::as_str).unwrap_or("");
                    if kind != "text" && kind != "input_text" {
                        return Err(OxilMongrelKvError::InvalidRequest(format!(
                            "non-text content part '{kind}' is forbidden inside system message when MongrelKV is active"
                        )));
                    }
                    let text = pobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                        OxilMongrelKvError::InvalidRequest(
                            "system text content part missing string `text` field".into(),
                        )
                    })?;
                    acc.push_str(text);
                }
                segments.push(acc);
            }
            Some(_) => {
                return Err(OxilMongrelKvError::InvalidRequest(
                    "system message `content` must be a string or array of text parts".into(),
                ));
            }
        }
    }
    let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
    Ok(compute_system_prompt_sha256_from_texts(&refs))
}

/// Derives `system_prompt_sha256` server-side from Anthropic `system` + inline `messages` JSON.
///
/// Fails closed if `system` or any inline `system`/`developer` message contains non-text blocks.
pub fn compute_system_prompt_sha256_from_anthropic_json(
    system: Option<&Value>,
    messages: &[Value],
) -> Result<String, OxilMongrelKvError> {
    let mut segments: Vec<String> = Vec::new();
    if let Some(sys) = system {
        match sys {
            Value::Null => {}
            Value::String(s) => segments.push(s.clone()),
            Value::Array(blocks) => {
                for block in blocks {
                    let Some(bobj) = block.as_object() else {
                        return Err(OxilMongrelKvError::InvalidRequest(
                            "Anthropic `system` block must be a JSON object".into(),
                        ));
                    };
                    let kind = bobj.get("type").and_then(Value::as_str).unwrap_or("");
                    if kind != "text" {
                        return Err(OxilMongrelKvError::InvalidRequest(format!(
                            "non-text Anthropic `system` block '{kind}' is forbidden when MongrelKV is active"
                        )));
                    }
                    let text = bobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                        OxilMongrelKvError::InvalidRequest(
                            "Anthropic `system` text block missing string `text` field".into(),
                        )
                    })?;
                    segments.push(text.to_owned());
                }
            }
            _ => {
                return Err(OxilMongrelKvError::InvalidRequest(
                    "Anthropic `system` must be a string or array of text blocks".into(),
                ));
            }
        }
    }
    for msg in messages {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "system" && role != "developer" {
            continue;
        }
        match obj.get("content") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => segments.push(s.clone()),
            Some(Value::Array(blocks)) => {
                for block in blocks {
                    let Some(bobj) = block.as_object() else {
                        return Err(OxilMongrelKvError::InvalidRequest(
                            "inline Anthropic system block must be a JSON object".into(),
                        ));
                    };
                    let kind = bobj.get("type").and_then(Value::as_str).unwrap_or("");
                    if kind != "text" {
                        return Err(OxilMongrelKvError::InvalidRequest(format!(
                            "non-text inline Anthropic system block '{kind}' is forbidden when MongrelKV is active"
                        )));
                    }
                    let text = bobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                        OxilMongrelKvError::InvalidRequest(
                            "inline Anthropic system text block missing string `text` field".into(),
                        )
                    })?;
                    segments.push(text.to_owned());
                }
            }
            Some(_) => {
                return Err(OxilMongrelKvError::InvalidRequest(
                    "inline Anthropic system `content` must be a string or array of text blocks"
                        .into(),
                ));
            }
        }
    }
    let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
    Ok(compute_system_prompt_sha256_from_texts(&refs))
}
