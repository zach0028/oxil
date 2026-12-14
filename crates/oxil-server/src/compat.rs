//! HTTP client compatibility middleware and JSON extractor for `OpenAI` and Anthropic SDKs.

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde_json::Value;

const DEFAULT_ALLOW_HEADERS: &str =
    "authorization, content-type, x-api-key, anthropic-version, anthropic-beta";

/// Adds permissive CORS headers and answers browser `OPTIONS` preflight requests (`204 No Content`)
/// so web UIs (Open WebUI, TypingMind, LibreChat, browser extensions) work out of the box.
pub(crate) async fn cors_middleware(req: Request, next: Next) -> Response {
    let requested_headers = req
        .headers()
        .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
        .cloned();

    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        let headers = resp.headers_mut();
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_ORIGIN,
            HeaderValue::from_static("*"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            requested_headers.unwrap_or_else(|| HeaderValue::from_static(DEFAULT_ALLOW_HEADERS)),
        );
        headers.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("86400"),
        );
        headers.insert(
            header::VARY,
            HeaderValue::from_static("Origin, Access-Control-Request-Headers"),
        );
        return resp;
    }

    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("Retry-After"),
    );
    resp
}

/// Drop-in replacement for [`axum::Json`] that turns malformed/invalid JSON rejections into
/// structured `OpenAI`/Anthropic JSON error envelopes (`HTTP 400`) instead of `text/plain` 422.
pub(crate) struct CompatJson<T>(pub(crate) T);

impl<S, T> FromRequest<S> for CompatJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(val)) => Ok(Self(val)),
            Err(rejection) => Err(json_rejection_response(&rejection)),
        }
    }
}

fn json_rejection_response(rejection: &JsonRejection) -> Response {
    let (status, code) = match rejection {
        JsonRejection::JsonDataError(_) | JsonRejection::JsonSyntaxError(_) => {
            (StatusCode::BAD_REQUEST, "invalid_json")
        }
        JsonRejection::MissingJsonContentType(_) => {
            (StatusCode::UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type")
        }
        JsonRejection::BytesRejection(_) => (rejection.status(), "invalid_body"),
        _ => (StatusCode::BAD_REQUEST, "invalid_request"),
    };
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": rejection.body_text(),
            "param": Value::Null,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use oxil_backend::ByteBudget;
    use oxil_engine::{MemoryGuard, MemoryGuardConfig};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use crate::{AppState, ServerDefaults, build_router};

    async fn send_raw(addr: std::net::SocketAddr, req: &str) -> Result<String, std::io::Error> {
        let mut s = TcpStream::connect(addr).await?;
        s.write_all(req.as_bytes()).await?;
        let mut buf = String::new();
        s.read_to_string(&mut buf).await?;
        Ok(buf)
    }

    #[tokio::test]
    async fn cors_preflight_models_retrieve_and_json_400_work_over_http()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("oxil_srv_compat_{}", std::process::id()));
        let ckpt = dir.join("Demo-Qwen4");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&ckpt)?;
        std::fs::write(
            ckpt.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"partial_rotary_factor":0.25,"num_experts":256,"num_experts_per_tok":8,"hc_count":4,"indexer_budget":2048,"max_position_embeddings":1048576,"ple_layer_ids":[2],"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"vocab_size":248320}}"#,
        )?;

        let state = Arc::new(AppState {
            model_dir: PathBuf::from(&dir),
            memory_guard: MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget::from_gib(
                16,
            ))),
            mlx_version: "0.32.5".to_owned(),
            engine: None,
            defaults: ServerDefaults::default(),
        });
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        // 1. CORS OPTIONS preflight reflects requested headers with 204.
        let opt = send_raw(
            addr,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nAccess-Control-Request-Headers: authorization, x-title\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(opt.starts_with("HTTP/1.1 204"));
        assert!(
            opt.to_ascii_lowercase()
                .contains("access-control-allow-origin: *")
        );
        assert!(
            opt.to_ascii_lowercase()
                .contains("access-control-allow-headers: authorization, x-title")
        );

        // 2. GET /v1/models includes OpenAI `created` + `owned_by`.
        let list = send_raw(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(list.starts_with("HTTP/1.1 200"));
        assert!(list.contains("\"owned_by\":\"oxil\""));
        assert!(list.contains("\"created\":"));

        // 3. GET /v1/models/{id} supports exact ID, org/id wildcard, and 404 JSON.
        let hit = send_raw(
            addr,
            "GET /v1/models/org/Demo-Qwen4 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(hit.starts_with("HTTP/1.1 200"));
        assert!(hit.contains("\"id\":\"Demo-Qwen4\""));

        let miss = send_raw(
            addr,
            "GET /v1/models/does-not-exist HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(miss.starts_with("HTTP/1.1 404"));
        assert!(miss.contains("\"type\":\"not_found_error\""));

        // 4. Malformed JSON returns HTTP 400 structured JSON with CORS header (not text/plain 422).
        let bad = send_raw(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{broken",
        )
        .await?;
        assert!(bad.starts_with("HTTP/1.1 400"));
        assert!(bad.to_ascii_lowercase().contains("application/json"));
        assert!(
            bad.to_ascii_lowercase()
                .contains("access-control-allow-origin: *")
        );
        assert!(bad.contains("\"type\":\"invalid_request_error\""));

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
