//! Deterministic HTTP 400 validation helpers shared by `oxil-server` routes and integration tests.

use axum::Json;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::OxilMongrelKvError;
use crate::arch::OxilTargetArchitecture;
use crate::hydrate::{HydratedPrefixPlan, load_and_hydrate_pages};
use crate::policy::MongrelKvServerConfig;
use crate::request::{
    MongrelKvRequestInput, compute_system_prompt_sha256_from_anthropic_json,
    compute_system_prompt_sha256_from_openai_json,
};

fn raw_openai_has_media(raw_messages: &[Value]) -> bool {
    raw_messages.iter().any(|msg| {
        msg.get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    let Some(obj) = p.as_object() else {
                        return false;
                    };
                    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    matches!(
                        kind,
                        "image_url"
                            | "input_image"
                            | "image"
                            | "video_url"
                            | "input_video"
                            | "video"
                            | "input_audio"
                            | "audio_url"
                            | "audio"
                            | "input_file"
                            | "file"
                    ) || obj.contains_key("image_url")
                        || obj.contains_key("video_url")
                        || obj.contains_key("input_audio")
                        || obj.contains_key("audio_url")
                        || obj.contains_key("image")
                        || obj.contains_key("video")
                        || obj.contains_key("audio")
                })
            })
    })
}

fn raw_anthropic_has_media(raw_messages: &[Value]) -> bool {
    raw_messages.iter().any(|msg| {
        msg.get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|b| {
                    let Some(obj) = b.as_object() else {
                        return false;
                    };
                    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    matches!(kind, "image" | "video" | "audio" | "document")
                        || obj.contains_key("source")
                })
            })
    })
}

/// Resolves and hydrates optional MongrelKV pages on an OpenAI `/v1/chat/completions` or
/// `/v1/responses` request.
///
/// Fast path: when `input` carries neither `mongrel_kv_page` nor `mongrel_kv_pages`, returns
/// `Ok(None)` immediately with zero allocations and zero filesystem access.
pub fn resolve_openai_mongrel_kv(
    config: Option<&MongrelKvServerConfig>,
    target: &OxilTargetArchitecture,
    input: &MongrelKvRequestInput,
    raw_messages: &[Value],
) -> Result<Option<HydratedPrefixPlan>, OxilMongrelKvError> {
    if !input.is_present() {
        return Ok(None);
    }
    let Some(cfg) = config else {
        return Err(OxilMongrelKvError::Disabled);
    };
    if raw_openai_has_media(raw_messages) {
        return Err(OxilMongrelKvError::InvalidRequest(
            "multimodal media attachments cannot be combined with MongrelKV prefix pages".into(),
        ));
    }
    let specs = input.normalize(cfg.max_pages_per_request)?;
    let sys_sha = compute_system_prompt_sha256_from_openai_json(raw_messages)?;
    let plan = load_and_hydrate_pages(cfg, target, &specs, Some(sys_sha.as_str()))?;
    Ok(Some(plan))
}

/// Resolves and hydrates optional MongrelKV pages on an Anthropic `/v1/messages` request.
///
/// Fast path: when `input` carries neither `mongrel_kv_page` nor `mongrel_kv_pages`, returns
/// `Ok(None)` immediately with zero allocations and zero filesystem access.
pub fn resolve_anthropic_mongrel_kv(
    config: Option<&MongrelKvServerConfig>,
    target: &OxilTargetArchitecture,
    input: &MongrelKvRequestInput,
    system: Option<&Value>,
    raw_messages: &[Value],
) -> Result<Option<HydratedPrefixPlan>, OxilMongrelKvError> {
    if !input.is_present() {
        return Ok(None);
    }
    let Some(cfg) = config else {
        return Err(OxilMongrelKvError::Disabled);
    };
    if raw_anthropic_has_media(raw_messages) {
        return Err(OxilMongrelKvError::InvalidRequest(
            "multimodal media attachments cannot be combined with MongrelKV prefix pages".into(),
        ));
    }
    let specs = input.normalize(cfg.max_pages_per_request)?;
    let sys_sha = compute_system_prompt_sha256_from_anthropic_json(system, raw_messages)?;
    let plan = load_and_hydrate_pages(cfg, target, &specs, Some(sys_sha.as_str()))?;
    Ok(Some(plan))
}

/// Converts an [`OxilMongrelKvError`] into OXIL's canonical HTTP 400 JSON error response.
#[must_use]
pub fn mongrel_kv_error_response(err: &OxilMongrelKvError) -> Response {
    let body = json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": err.to_string(),
            "param": Value::Null,
            "code": err.error_code(),
        }
    });
    (err.http_status(), Json(body)).into_response()
}
