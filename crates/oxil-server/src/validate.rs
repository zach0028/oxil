//! Centralized HTTP 400 parameter validation shared across all 4 `oxil-server` engines
//! (`Qwen4`, `Universal Direct Metal 4`, `Mistral 5`, and `Inkling 2`; Issue #116).

use oxil_engine::EngineError;

use crate::routes::ApiError;
use crate::schema::{AnthropicMessagesRequest, ChatCompletionRequest};

const FALLBACK_MAX_TOKENS_CAP: usize = 4_194_304;

/// Validates sampling hyperparameters consistently across all engines and endpoints.
pub(crate) fn validate_sampling_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
) -> Result<(), ApiError> {
    if let Some(t) = temperature
        && (!t.is_finite() || !(0.0..=2.0).contains(&t))
    {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "`temperature` must be finite and within [0.0, 2.0], got {t}"
        ))));
    }
    if let Some(p) = top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "`top_p` must be finite and within (0.0, 1.0], got {p}"
        ))));
    }
    if let Some(m) = min_p
        && (!m.is_finite() || !(0.0..=1.0).contains(&m))
    {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "`min_p` must be finite and within [0.0, 1.0], got {m}"
        ))));
    }
    if let Some(pp) = presence_penalty
        && (!pp.is_finite() || !(-2.0..=2.0).contains(&pp))
    {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "`presence_penalty` must be finite and within [-2.0, 2.0], got {pp}"
        ))));
    }
    Ok(())
}

/// Validates an explicitly requested `max_tokens` / `max_completion_tokens` value against
/// `1..=max_context_tokens`. Omitted fields (`None`) pass untouched so defaults can clamp cleanly.
pub(crate) fn validate_explicit_max_tokens(
    field_name: &str,
    requested: Option<usize>,
    max_context_tokens: usize,
) -> Result<(), ApiError> {
    let Some(n) = requested else {
        return Ok(());
    };
    if n == 0 {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "`{field_name}` must be >= 1, got 0"
        ))));
    }
    let cap = if max_context_tokens > 0 {
        max_context_tokens
    } else {
        FALLBACK_MAX_TOKENS_CAP
    };
    if n > cap {
        return Err(ApiError(EngineError::ContextOverflow {
            requested: n,
            limit: cap,
        }));
    }
    Ok(())
}

/// Validates an OpenAI `/v1/chat/completions` (or translated `/v1/responses`) payload before
/// touching any inference engine or KV cache.
pub(crate) fn validate_openai_request(
    req: &ChatCompletionRequest,
    max_context_tokens: usize,
) -> Result<(), ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    validate_sampling_params(
        req.temperature,
        req.top_p,
        req.min_p,
        req.resolve_presence_penalty(),
    )?;
    validate_explicit_max_tokens("max_tokens", req.max_tokens, max_context_tokens)?;
    validate_explicit_max_tokens(
        "max_completion_tokens",
        req.max_completion_tokens,
        max_context_tokens,
    )?;
    Ok(())
}

/// Validates an Anthropic `/v1/messages` payload before touching any inference engine or KV cache.
pub(crate) fn validate_anthropic_request(
    req: &AnthropicMessagesRequest,
    max_context_tokens: usize,
) -> Result<(), ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    validate_sampling_params(req.temperature, req.top_p, None, None)?;
    validate_explicit_max_tokens("max_tokens", Some(req.max_tokens), max_context_tokens)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;

    use super::*;

    fn parse_oa(json: &str) -> Result<ChatCompletionRequest, serde_json::Error> {
        serde_json::from_str(json)
    }

    fn parse_an(json: &str) -> Result<AnthropicMessagesRequest, serde_json::Error> {
        serde_json::from_str(json)
    }

    #[test]
    fn rejects_all_issue_116_out_of_range_openai_params_with_400() -> Result<(), serde_json::Error>
    {
        let cases = [
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":2.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":999999999}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":999999999}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_p":5.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_p":0.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_p":-0.2}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":-0.1}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":1.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"presence_penalty":3.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"presence_penalty":-2.5}"#,
            r#"{"messages":[]}"#,
        ];
        for body in cases {
            let req = parse_oa(body)?;
            let err = validate_openai_request(&req, 40_960);
            assert!(err.is_err(), "payload should be rejected: {body}");
            if let Err(api_err) = err {
                assert_eq!(
                    api_err.into_response().status(),
                    StatusCode::BAD_REQUEST,
                    "payload must map to HTTP 400: {body}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_non_finite_sampling_params_and_anthropic_invalid_params_with_400()
    -> Result<(), serde_json::Error> {
        assert!(validate_sampling_params(Some(f32::NAN), None, None, None).is_err());
        assert!(validate_sampling_params(Some(f32::INFINITY), None, None, None).is_err());
        assert!(validate_sampling_params(None, Some(f32::NAN), None, None).is_err());
        assert!(validate_sampling_params(None, None, Some(f32::NEG_INFINITY), None).is_err());
        assert!(validate_sampling_params(None, None, None, Some(f32::NAN)).is_err());

        for body in [
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-1.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":999999999}"#,
        ] {
            let req = parse_an(body)?;
            let err = validate_anthropic_request(&req, 40_960);
            assert!(err.is_err(), "Anthropic payload should be rejected: {body}");
            if let Err(api_err) = err {
                assert_eq!(api_err.into_response().status(), StatusCode::BAD_REQUEST);
            }
        }
        Ok(())
    }

    #[test]
    fn accepts_valid_boundary_sampling_and_omitted_max_tokens() -> Result<(), serde_json::Error> {
        let valid_cases = [
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.0,"top_p":1.0,"min_p":0.0,"presence_penalty":1.5,"max_tokens":1}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":2.0,"top_p":0.01,"min_p":1.0,"presence_penalty":-2.0,"max_tokens":40960}"#,
        ];
        for body in valid_cases {
            let req = parse_oa(body)?;
            assert!(
                validate_openai_request(&req, 40_960).is_ok(),
                "valid payload rejected: {body}"
            );
        }

        // Omitted `max_tokens` (effective default 32_768) still passes on smaller-context models
        // so downstream clamping applies cleanly without breaking default clients.
        let omitted = parse_oa(r#"{"messages":[{"role":"user","content":"hi"}]}"#)?;
        assert!(validate_openai_request(&omitted, 8_192).is_ok());

        let an_ok = parse_an(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.7,"top_p":0.9,"max_tokens":4096}"#,
        )?;
        assert!(validate_anthropic_request(&an_ok, 40_960).is_ok());
        Ok(())
    }

    #[test]
    fn rejects_malformed_nested_array_or_empty_openai_content_parts()
    -> Result<(), serde_json::Error> {
        // Direct nested array fails serde deserialization (HTTP 400 via CompatJson).
        assert!(
            serde_json::from_str::<ChatCompletionRequest>(
                r#"{"messages":[{"role":"user","content":[["nested"]]}]}"#
            )
            .is_err()
        );
        // Empty object or unknown/payload-less part passes serde defaults but fails `convert_messages` with HTTP 400.
        for bad_parts in [
            r#"{"messages":[{"role":"user","content":[{}]}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"text"}]}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"nested","items":["a","b"]}]}]}"#,
        ] {
            let req = parse_oa(bad_parts)?;
            let res = crate::openai::convert_messages(&req.messages);
            assert!(
                res.is_err(),
                "malformed content parts must be rejected: {bad_parts}"
            );
            if let Err(api_err) = res {
                assert_eq!(api_err.into_response().status(), StatusCode::BAD_REQUEST);
            }
        }
        Ok(())
    }
}
