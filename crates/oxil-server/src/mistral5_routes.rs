//! Pure Direct Metal 4 HTTP router for Mistral 5 (`NemoChonk`) checkpoints.
//!
//! Serves `/health`, `/v1/models`, and `/v1/chat/completions` (JSON + SSE + `[THINK]` +
//! `[TOOL_CALLS]` + live prefix-continuation) with zero coupling to the Qwen4 `libmlx` path.

use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_backend::TokenId;
use oxil_engine::current_phys_footprint;
use oxil_models::{
    Mistral5KvMode, Mistral5LoadOptions, Mistral5Model, Mistral5SampleParams, encode_mistral5_chat,
    parse_mistral5_completion,
};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::compat::CompatJson;
use crate::openai::convert_messages;
use crate::routes::{ApiError, ServerDefaults};
use crate::schema::{
    AssistantMessageOut, ChatChoice, ChatChunkChoice, ChatChunkResponse, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, OpenAiFunctionCallOut, OpenAiToolCallOut, OpenAiUsage,
    PromptTokensDetails,
};
use crate::sse::{CancelOnDropSseStream, OxilMetricsJson, next_request_id, unix_timestamp_secs};

/// Shared runtime state for a Mistral 5 Direct Metal 4 HTTP server.
pub struct Mistral5AppState {
    /// Model display ID (checkpoint directory basename).
    pub model_id: String,
    /// Pure Direct Metal 4 Mistral 5 model.
    pub model: Arc<Mistral5Model>,
    /// Server-level sampling and reasoning defaults.
    pub defaults: ServerDefaults,
    /// Serializes GPU execution + tracks last token prefix for hot Turn-2 continuation.
    exec_lock: Mutex<Vec<u32>>,
}

impl Mistral5AppState {
    /// Creates a new shared Mistral 5 server state.
    #[must_use]
    pub fn new(model_id: String, model: Mistral5Model, defaults: ServerDefaults) -> Self {
        Self {
            model_id,
            model: Arc::new(model),
            defaults,
            exec_lock: Mutex::new(Vec::new()),
        }
    }
}

/// Loads a Mistral 5 checkpoint and serves it over HTTP until Ctrl-C.
pub async fn serve_mistral5(
    model_root: &Path,
    host: &str,
    port: u16,
    kv_mode: Mistral5KvMode,
    enable_mtp: bool,
    defaults: ServerDefaults,
) -> Result<(), Box<dyn Error>> {
    let model_id = model_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mistral5")
        .to_owned();
    info!(
        checkpoint = %model_root.display(),
        ?kv_mode,
        mtp = enable_mtp,
        "loading Mistral 5 (NemoChonk) on pure Direct Metal 4"
    );
    let model = Mistral5Model::load(
        model_root,
        Mistral5LoadOptions {
            kv_mode,
            enable_mtp,
            quantize_trunk_fp8: true,
        },
    )?;
    let state = Arc::new(Mistral5AppState::new(model_id.clone(), model, defaults));
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, model = %model_id, "oxil-server listening (Mistral 5 Direct Metal 4)");
    axum::serve(listener, build_mistral5_router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

/// Builds the Axum router serving Mistral 5 over Direct Metal 4.
pub fn build_mistral5_router(state: Arc<Mistral5AppState>) -> Router {
    Router::new()
        .route("/health", get(m5_health_handler))
        .route("/stats", get(m5_health_handler))
        .route("/v1/models", get(m5_models_handler))
        .route("/v1/chat/completions", post(m5_chat_handler))
        .with_state(state)
}

/// Returns the byte length of `s` guaranteed not to cut a trailing prefix of `tag`.
fn safe_prefix_before_tag(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let start = s.len() - k;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return start;
        }
    }
    s.len()
}

async fn m5_health_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<serde_json::Value> {
    let mem = state.model.mem_stats().ok();
    let backend = if mem.as_ref().is_some_and(|m| m.used_metal4) {
        "direct-metal4"
    } else {
        "direct-metal3"
    };
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "loaded_model": state.model_id,
        "architecture": "mistral5_nemochonk",
        "decode_backend": backend,
        "mtp_loaded": state.model.mtp_enabled(),
        "kv_mode": match state.model.kv_mode() {
            oxil_models::Mistral5KvMode::Fp8 => "fp8",
            oxil_models::Mistral5KvMode::Tq4 => "tq4",
        },
        "max_context_tokens": state.model.config.max_position_embeddings,
        "phys_footprint_bytes": current_phys_footprint().as_bytes(),
        "kv_cache_bytes": mem.as_ref().map_or(0, |m| m.kv_cache_bytes),
        "memory_pressure": "ok",
    }))
}

async fn m5_models_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<serde_json::Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": unix_timestamp_secs(),
            "owned_by": "oxil",
        }]
    }))
}

async fn m5_chat_handler(
    State(state): State<Arc<Mistral5AppState>>,
    CompatJson(req): CompatJson<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(oxil_engine::EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let messages = convert_messages(&req.messages)?;
    let tools = req.tools.clone();
    let (enable_thinking, req_effort) = req.resolve_reasoning_controls();
    let effort = state.defaults.resolve_effort(enable_thinking, req_effort);
    let max_tokens = req.effective_max_tokens().clamp(1, 32_768);
    let temp = req.temperature.unwrap_or(0.0);
    let sample = Mistral5SampleParams {
        temperature: temp,
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        min_p: if temp > 0.0 { 0.005 } else { 0.0 },
        seed: req.seed.unwrap_or(42),
    };
    let model_name = if req.model.is_empty() {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let completion_id = format!("chatcmpl-oxil-m5-{}", req_id.0);
    let created = unix_timestamp_secs();
    let tools_opt = (!tools.is_empty()).then_some(tools.as_slice());
    let prompt_ids: Vec<u32> =
        encode_mistral5_chat(&state.model.tokenizer, &messages, tools_opt, effort)
            .into_iter()
            .map(|t| t.0)
            .collect();

    if req.stream {
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let cancel = CancellationToken::new();
        let cancel_bg = cancel.clone();
        let st = Arc::clone(&state);
        let cid = completion_id.clone();
        let mname = model_name.clone();
        tokio::task::spawn_blocking(move || {
            let _guard = st.exec_lock.lock();
            let mut emitted_think = 0usize;
            let mut emitted_content = 0usize;
            let mut acc_ids: Vec<TokenId> = Vec::new();
            let send_delta = |content: Option<String>, reasoning: Option<String>| -> bool {
                let chunk = ChatChunkResponse {
                    id: cid.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: mname.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content,
                            reasoning_content: reasoning,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                    x_oxil: None,
                };
                match serde_json::to_string(&chunk) {
                    Ok(line) => tx.send(Ok(Event::default().data(line))).is_ok(),
                    Err(_) => true,
                }
            };
            let eos = st.model.tokenizer.eos_id().0;
            let res = st
                .model
                .generate_mtp(&prompt_ids, max_tokens, sample, 512, |tok| {
                    if cancel_bg.is_cancelled() || tok == eos {
                        return false;
                    }
                    acc_ids.push(TokenId(tok));
                    let full = st.model.tokenizer.decode(&acc_ids, false);
                    if let Some(after_open) = full.strip_prefix("[THINK]") {
                        if let Some(close_idx) = after_open.find("[/THINK]") {
                            let rsn_full = &after_open[..close_idx];
                            if rsn_full.len() > emitted_think
                                && rsn_full.is_char_boundary(emitted_think)
                            {
                                let d = rsn_full[emitted_think..].to_owned();
                                emitted_think = rsn_full.len();
                                if !send_delta(None, Some(d)) {
                                    return false;
                                }
                            }
                            let cnt_full = &after_open[close_idx + 8..];
                            if cnt_full.len() > emitted_content
                                && cnt_full.is_char_boundary(emitted_content)
                            {
                                let d = cnt_full[emitted_content..].to_owned();
                                emitted_content = cnt_full.len();
                                if !send_delta(Some(d), None) {
                                    return false;
                                }
                            }
                        } else {
                            let safe = safe_prefix_before_tag(after_open, "[/THINK]");
                            if safe > emitted_think && after_open.is_char_boundary(emitted_think) {
                                let d = after_open[emitted_think..safe].to_owned();
                                emitted_think = safe;
                                if !send_delta(None, Some(d)) {
                                    return false;
                                }
                            }
                        }
                    } else if (full.len() >= 7 || !"[THINK]".starts_with(&full))
                        && full.len() > emitted_content
                        && full.is_char_boundary(emitted_content)
                    {
                        let d = full[emitted_content..].to_owned();
                        emitted_content = full.len();
                        if !send_delta(Some(d), None) {
                            return false;
                        }
                    }
                    true
                });
            let fin = match res {
                Ok((_, dec_metrics)) => {
                    let finish = if dec_metrics.completion_tokens >= max_tokens {
                        "length"
                    } else {
                        "stop"
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let mtp_acc = if dec_metrics.draft_proposed > 0 {
                        dec_metrics.draft_accepted as f64 / dec_metrics.draft_proposed as f64
                    } else {
                        0.0
                    };
                    ChatChunkResponse {
                        id: cid,
                        object: "chat.completion.chunk",
                        created,
                        model: mname,
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(finish),
                        }],
                        usage: Some(OpenAiUsage {
                            prompt_tokens: dec_metrics.prompt_tokens,
                            completion_tokens: dec_metrics.completion_tokens,
                            total_tokens: dec_metrics.prompt_tokens + dec_metrics.completion_tokens,
                            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
                        }),
                        x_oxil: Some(OxilMetricsJson {
                            ttft_ms: dec_metrics.prefill_ms,
                            decode_tok_s: dec_metrics.decode_tok_s(),
                            hypic_prefix_reused_tokens: 0,
                            hypic_stitched_tokens: 0,
                            hypic_recomputed_tokens: dec_metrics.prompt_tokens,
                            ssd_hydrated_chunks: 0,
                            mtp_enabled: dec_metrics.mtp_used,
                            mtp_acceptance_rate: mtp_acc,
                            hot_session_hit: false,
                        }),
                    }
                }
                Err(_) => ChatChunkResponse {
                    id: cid,
                    object: "chat.completion.chunk",
                    created,
                    model: mname,
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some("stop"),
                    }],
                    usage: None,
                    x_oxil: None,
                },
            };
            if let Ok(line) = serde_json::to_string(&fin) {
                let _ = tx.send(Ok(Event::default().data(line)));
            }
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
        });

        return Ok(Sse::new(CancelOnDropSseStream::new(rx, cancel))
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let st = Arc::clone(&state);
    let t0 = Instant::now();
    let (toks, dec_metrics) = tokio::task::spawn_blocking(move || {
        let _guard = st.exec_lock.lock();
        st.model
            .generate_mtp(&prompt_ids, max_tokens, sample, 512, |_| true)
    })
    .await
    .map_err(|e| ApiError(oxil_engine::EngineError::InvalidRequest(e.to_string())))?
    .map_err(|e| ApiError(oxil_engine::EngineError::InvalidRequest(e.to_string())))?;

    let eos = state.model.tokenizer.eos_id().0;
    let tids: Vec<TokenId> = toks
        .iter()
        .copied()
        .filter(|&t| t != eos)
        .map(TokenId)
        .collect();
    let raw_text = state.model.tokenizer.decode(&tids, false);
    let (reasoning, content, parsed_calls) = parse_mistral5_completion(&raw_text, &tools);
    let tool_calls_out: Vec<OpenAiToolCallOut> = parsed_calls
        .into_iter()
        .map(|tc| OpenAiToolCallOut {
            id: tc.id,
            kind: "function",
            function: OpenAiFunctionCallOut {
                name: tc.name,
                arguments: tc.arguments_json,
            },
        })
        .collect();
    let finish_reason = if !tool_calls_out.is_empty() {
        "tool_calls"
    } else if dec_metrics.completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    };
    let content_out = if content.is_empty() && !tool_calls_out.is_empty() {
        None
    } else {
        Some(content)
    };
    #[allow(clippy::cast_precision_loss)]
    let mtp_acc = if dec_metrics.draft_proposed > 0 {
        dec_metrics.draft_accepted as f64 / dec_metrics.draft_proposed as f64
    } else {
        0.0
    };
    let _elapsed = t0.elapsed();
    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: AssistantMessageOut {
                role: "assistant",
                content: content_out,
                reasoning_content: reasoning,
                tool_calls: tool_calls_out,
            },
            finish_reason,
        }],
        usage: OpenAiUsage {
            prompt_tokens: dec_metrics.prompt_tokens,
            completion_tokens: dec_metrics.completion_tokens,
            total_tokens: dec_metrics.prompt_tokens + dec_metrics.completion_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
        },
        x_oxil: OxilMetricsJson {
            ttft_ms: dec_metrics.prefill_ms,
            decode_tok_s: dec_metrics.decode_tok_s(),
            hypic_prefix_reused_tokens: 0,
            hypic_stitched_tokens: 0,
            hypic_recomputed_tokens: dec_metrics.prompt_tokens,
            ssd_hydrated_chunks: 0,
            mtp_enabled: dec_metrics.mtp_used,
            mtp_acceptance_rate: mtp_acc,
            hot_session_hit: false,
        },
    };
    Ok(Json(resp).into_response())
}
