//! Pure Direct Metal 4 HTTP router for Mistral 5 (`NemoChonk`) checkpoints.
//!
//! Serves `/health`, `/v1/models`, and `/v1/chat/completions` (JSON + SSE + `[THINK]` +
//! `[TOOL_CALLS]` + live prefix-continuation) with zero coupling to the Qwen4 `libmlx` path.

use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_backend::TokenId;
use oxil_engine::current_phys_footprint;
use oxil_models::{
    ChatMessage, M5HotPoolConfig, M5ImageGrid, M5MultimodalPrompt, Mistral5KvMode,
    Mistral5LoadOptions, Mistral5Model, Mistral5SampleParams, Mistral5SessionManager,
    ReasoningEffort, ResolvedVisionMode, Utf8StreamDecoder, VisionMode, collect_message_media,
    encode_mistral5_chat, encode_mistral5_chat_multimodal, parse_mistral5_completion,
};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::anthropic::count_tokens_handler;
use crate::compat::{CompatJson, cors_middleware};
use crate::constraints::resolve_openai_constraint;
use crate::mistral5_anthropic::{StopSequenceFilter, m5_anthropic_messages_handler};
use crate::mistral5_batch::{M5StreamEvent, Mistral5BatchWorker};
use crate::mistral5_sse::Mistral5SseParser;
use crate::openai::convert_messages;
use crate::routes::{ApiError, ModelSummary, ModelsListResponse, ServerDefaults};
use crate::schema::{
    AssistantMessageOut, ChatChoice, ChatChunkChoice, ChatChunkResponse, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, OpenAiFunctionCallOut, OpenAiToolCallDelta,
    OpenAiToolCallOut, OpenAiUsage, PromptTokensDetails, StopParam,
};
use crate::sse::{CancelOnDropSseStream, OxilMetricsJson, next_request_id, unix_timestamp_secs};

/// Shared runtime state for a Mistral 5 Direct Metal 4 HTTP server.
pub struct Mistral5AppState {
    /// Model display ID (checkpoint directory basename).
    pub model_id: String,
    /// Pure Direct Metal 4 Mistral 5 model.
    pub model: Arc<Mistral5Model>,
    /// Multi-slot `HotSessionPool` (`4` slots + `Esc` rewind + `parked_side` + `M5S1` NVMe store).
    pub sessions: Arc<Mistral5SessionManager>,
    /// Dedicated continuous-batching worker (`B = 1` MTP fast path + `B = 2..32` lockstep decode).
    pub batch: Mistral5BatchWorker,
    /// Server-level sampling and reasoning defaults.
    pub defaults: ServerDefaults,
    /// Whether local filesystem / `file://` media paths are permitted for image inputs.
    pub allow_local_media: bool,
}

impl Mistral5AppState {
    /// Creates a new shared Mistral 5 server state with `HotSessionPool`, continuous batching,
    /// and optional persistent `M5S1` NVMe store.
    pub fn new(
        model_id: String,
        model: Mistral5Model,
        pool_cfg: M5HotPoolConfig,
        defaults: ServerDefaults,
        allow_local_media: bool,
        max_batch_size: usize,
    ) -> Result<Self, oxil_models::ModelError> {
        let model = Arc::new(model);
        let sessions = Arc::new(Mistral5SessionManager::new(Arc::clone(&model), pool_cfg)?);
        let batch = Mistral5BatchWorker::spawn(Arc::clone(&sessions), max_batch_size);
        Ok(Self {
            model_id,
            model,
            sessions,
            batch,
            defaults,
            allow_local_media,
        })
    }
}

/// Prepared prompt tokens plus optional encoded BF16 visual embeddings for Mistral 5 routes.
pub(crate) struct M5PreparedPrompt {
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) img_token_id: u32,
    pub(crate) mm_embeds_bf16: Vec<u16>,
    pub(crate) media_spans: Vec<(usize, [u8; 32])>,
}

impl M5PreparedPrompt {
    pub(crate) fn as_multimodal(&self) -> Option<M5MultimodalPrompt<'_>> {
        if self.media_spans.is_empty() {
            None
        } else {
            Some(M5MultimodalPrompt {
                img_token_id: self.img_token_id,
                mm_embeds_bf16: &self.mm_embeds_bf16,
                media_spans: &self.media_spans,
            })
        }
    }
}

/// Tokenizes `messages` and, when images are attached, runs the lazy Direct Metal 4 Vision ViT
/// on a blocking thread (with `M5MediaCache` reuse and automatic post-encode eviction).
pub(crate) async fn prepare_m5_prompt(
    state: &Arc<Mistral5AppState>,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    effort: ReasoningEffort,
) -> Result<M5PreparedPrompt, ApiError> {
    let tools_opt = (!tools.is_empty()).then_some(tools);
    let media_inputs = collect_message_media(messages);
    let (prompt_ids, img_token_id, mm_embeds_bf16, media_spans) = if media_inputs.is_empty() {
        let ids: Vec<u32> =
            encode_mistral5_chat(&state.model.tokenizer, messages, tools_opt, effort)
                .into_iter()
                .map(|t| t.0)
                .collect();
        (ids, 10u32, Vec::new(), Vec::new())
    } else {
        let model = Arc::clone(&state.model);
        let allow_local = state.allow_local_media;
        let (encoded, _vstats) =
            tokio::task::spawn_blocking(move || model.encode_images(&media_inputs, allow_local))
                .await
                .map_err(|e| ApiError(oxil_engine::EngineError::InvalidRequest(e.to_string())))?
                .map_err(|e| ApiError(oxil_engine::EngineError::InvalidRequest(e.to_string())))?;

        let total_elems: usize = encoded.iter().map(|e| e.embeds_bf16.len()).sum();
        let mut mm_embeds_bf16 = Vec::with_capacity(total_elems);
        let mut grids = Vec::with_capacity(encoded.len());
        for img in &encoded {
            mm_embeds_bf16.extend_from_slice(&img.embeds_bf16);
            grids.push(M5ImageGrid {
                mh: img.mh,
                mw: img.mw,
                media_hash: img.media_hash,
            });
        }
        let vcfg = state.model.config.vision.as_ref();
        let img_tok = vcfg.map_or(10u32, |v| v.image_token_id);
        let (tids, spans) = encode_mistral5_chat_multimodal(
            &state.model.tokenizer,
            messages,
            tools_opt,
            effort,
            vcfg,
            &grids,
        );
        let ids: Vec<u32> = tids.into_iter().map(|t| t.0).collect();
        (ids, img_tok, mm_embeds_bf16, spans)
    };
    if prompt_ids.len() > state.model.config.max_position_embeddings {
        return Err(ApiError(oxil_engine::EngineError::ContextOverflow {
            requested: prompt_ids.len(),
            limit: state.model.config.max_position_embeddings,
        }));
    }
    Ok(M5PreparedPrompt {
        prompt_ids,
        img_token_id,
        mm_embeds_bf16,
        media_spans,
    })
}

/// Loads a Mistral 5 checkpoint and serves it over HTTP until Ctrl-C.
#[allow(clippy::too_many_arguments)]
pub async fn serve_mistral5(
    model_root: &Path,
    host: &str,
    port: u16,
    kv_mode: Mistral5KvMode,
    enable_mtp: bool,
    vision_mode: VisionMode,
    allow_local_media: bool,
    max_batch_size: usize,
    pool_cfg: M5HotPoolConfig,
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
        ?vision_mode,
        max_batch_size,
        hot_slots = pool_cfg.max_slots,
        hot_checkpoints = pool_cfg.max_checkpoints,
        ssd_cache_dir = ?pool_cfg.ssd_cache_dir,
        "loading Mistral 5 (NemoChonk) on pure Direct Metal 4"
    );
    let model = Mistral5Model::load(
        model_root,
        Mistral5LoadOptions {
            kv_mode,
            enable_mtp,
            quantize_trunk_fp8: true,
            vision_mode,
        },
    )?;
    let state = Arc::new(Mistral5AppState::new(
        model_id.clone(),
        model,
        pool_cfg,
        defaults,
        allow_local_media,
        max_batch_size,
    )?);
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    let pool_st = state.sessions.pool_stats();
    info!(
        %addr,
        model = %model_id,
        ssd_enabled = pool_st.ssd_enabled,
        ssd_chunks = pool_st.ssd_chunk_count,
        "oxil-server listening (Mistral 5 Direct Metal 4)"
    );
    let state_shutdown = Arc::clone(&state);
    axum::serve(listener, build_mistral5_router(state))
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            state_shutdown.sessions.flush_ssd();
        })
        .await?;
    Ok(())
}

/// Builds the Axum router serving Mistral 5 over Direct Metal 4 (`OpenAI` + Anthropic + CORS).
pub fn build_mistral5_router(state: Arc<Mistral5AppState>) -> Router {
    Router::new()
        .route("/health", get(m5_health_handler))
        .route("/stats", get(m5_health_handler))
        .route("/v1/models", get(m5_models_handler))
        .route("/v1/models/{*id}", get(m5_get_model_handler))
        .route("/v1/chat/completions", post(m5_chat_handler))
        .route("/v1/messages", post(m5_anthropic_messages_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

async fn m5_health_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<serde_json::Value> {
    let mem = state.model.mem_stats().ok();
    let pool = state.sessions.pool_stats();
    let batch = state.batch.stats();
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
        "vision_loaded": state.model.vision_loaded(),
        "vision_mode": match state.model.vision_mode() {
            Some(ResolvedVisionMode::Eager) => "eager",
            Some(ResolvedVisionMode::Lazy) => "lazy",
            Some(ResolvedVisionMode::Off) | None => "off",
        },
        "vision_resident": state.model.vision_resident(),
        "kv_mode": match state.model.kv_mode() {
            oxil_models::Mistral5KvMode::Fp8 => "fp8",
            oxil_models::Mistral5KvMode::Tq4 => "tq4",
        },
        "max_context_tokens": state.model.config.max_position_embeddings,
        "phys_footprint_bytes": current_phys_footprint().as_bytes(),
        "kv_cache_bytes": mem.as_ref().map_or(0, |m| m.kv_cache_bytes),
        "hot_slots_active": pool.hot_slots_active,
        "hot_slots_max": pool.hot_slots_max,
        "hot_pool_bytes": pool.hot_pool_bytes,
        "parked_side_active": pool.parked_side_active,
        "ssd_cache_enabled": pool.ssd_enabled,
        "ssd_cached_chunks": pool.ssd_chunk_count,
        "ssd_total_bytes": pool.ssd_total_bytes,
        "max_batch_size": batch.max_batch_size,
        "active_requests": batch.active_requests,
        "queued_requests": batch.queued_requests,
        "memory_pressure": "ok",
    }))
}

fn m5_model_summary(state: &Mistral5AppState) -> ModelSummary {
    let ctx = state.model.config.max_position_embeddings;
    ModelSummary {
        id: state.model_id.clone(),
        object: "model",
        created: unix_timestamp_secs(),
        owned_by: "oxil",
        architecture: "mistral5_nemochonk".to_owned(),
        hybrid_gdn: true,
        context_length: ctx,
        max_model_len: ctx,
        context_window: ctx,
    }
}

async fn m5_models_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: vec![m5_model_summary(&state)],
    })
}

async fn m5_get_model_handler(
    State(state): State<Arc<Mistral5AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ModelSummary>, ApiError> {
    let requested = id.trim_matches('/');
    if requested.is_empty() {
        return Err(ApiError(oxil_engine::EngineError::ModelNotFound(
            String::new(),
        )));
    }
    if requested == state.model_id {
        return Ok(Json(m5_model_summary(&state)));
    }
    if let Some((org, name)) = requested.split_once('/')
        && !org.is_empty()
        && !name.is_empty()
        && !name.contains('/')
        && name == state.model_id
    {
        return Ok(Json(m5_model_summary(&state)));
    }
    Err(ApiError(oxil_engine::EngineError::ModelNotFound(
        requested.to_owned(),
    )))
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
    let (tools, _constraint) = resolve_openai_constraint(
        req.tools.clone(),
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        req.response_format.as_ref(),
    )
    .map_err(ApiError)?;
    let (enable_thinking, req_effort) = req.resolve_reasoning_controls();
    let effort = state.defaults.resolve_effort(enable_thinking, req_effort);
    let max_tokens = req.effective_max_tokens().clamp(1, 32_768);
    let temp = req
        .temperature
        .or(state.defaults.temperature)
        .unwrap_or(0.0);
    let sample = Mistral5SampleParams {
        temperature: temp,
        top_p: req.top_p.or(state.defaults.top_p).unwrap_or(1.0),
        top_k: req.top_k.or(state.defaults.top_k).unwrap_or(0),
        min_p: if temp > 0.0 { 0.005 } else { 0.0 },
        seed: req.seed.unwrap_or(42),
    };
    let stop_sequences = match req.stop {
        Some(StopParam::Single(s)) => vec![s],
        Some(StopParam::List(list)) => list,
        None => Vec::new(),
    };
    let model_name = if req.model.is_empty() {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let completion_id = format!("chatcmpl-oxil-m5-{}", req_id.0);
    let created = unix_timestamp_secs();
    let prepared = prepare_m5_prompt(&state, &messages, &tools, effort).await?;

    if req.stream {
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let cancel = CancellationToken::new();
        let mut ev_rx = state
            .batch
            .submit(prepared, max_tokens, sample, cancel.clone());
        let cancel_bg = cancel.clone();
        let st = Arc::clone(&state);
        let cid = completion_id.clone();
        let mname = model_name.clone();
        let tools_bg = tools.clone();
        tokio::spawn(async move {
            let mut stream_state = Mistral5SseParser::new(!tools_bg.is_empty());
            let mut stop_filter = StopSequenceFilter::new(stop_sequences);
            let mut utf8_dec = Utf8StreamDecoder::new();
            let send_delta = |content: Option<String>,
                              reasoning: Option<String>,
                              tool_calls: Option<Vec<OpenAiToolCallDelta>>|
             -> bool {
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
                            tool_calls,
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
            let mut non_eos_tokens = 0usize;
            let mut done_res: Option<
                Result<
                    (
                        oxil_models::Mistral5DecodeStats,
                        oxil_models::M5PrefillReport,
                    ),
                    oxil_models::ModelError,
                >,
            > = None;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    M5StreamEvent::Token(tok) => {
                        if cancel_bg.is_cancelled() || tok == eos {
                            continue;
                        }
                        non_eos_tokens += 1;
                        let piece =
                            utf8_dec.push_bytes(st.model.tokenizer.token_bytes(TokenId(tok)));
                        if piece.is_empty() {
                            continue;
                        }
                        for (c, r) in stream_state.push_text(&piece) {
                            if let Some(rs) = r
                                && !send_delta(None, Some(rs), None)
                            {
                                cancel_bg.cancel();
                                break;
                            }
                            if let Some(cs) = c {
                                let (safe, hit) = stop_filter.push(&cs);
                                if let Some(prefix) = safe
                                    && !send_delta(Some(prefix), None, None)
                                {
                                    cancel_bg.cancel();
                                    break;
                                }
                                if hit.is_some() {
                                    cancel_bg.cancel();
                                    break;
                                }
                            }
                        }
                    }
                    M5StreamEvent::Done { stats, prefill } => {
                        done_res = Some(Ok((stats, prefill)));
                        break;
                    }
                    M5StreamEvent::Error(err) => {
                        done_res = Some(Err(err));
                        break;
                    }
                }
            }
            let tail_utf8 = utf8_dec.finish();
            if !tail_utf8.is_empty() {
                for (c, r) in stream_state.push_text(&tail_utf8) {
                    if let Some(rs) = r {
                        let _ = send_delta(None, Some(rs), None);
                    }
                    if let Some(cs) = c
                        && stop_filter.matched().is_none()
                    {
                        let (safe, _) = stop_filter.push(&cs);
                        if let Some(prefix) = safe {
                            let _ = send_delta(Some(prefix), None, None);
                        }
                    }
                }
            }
            let (flushed, buffered_tools_raw) = stream_state.finish();
            for (c, r) in flushed {
                if let Some(rs) = r {
                    let _ = send_delta(None, Some(rs), None);
                }
                if let Some(cs) = c
                    && stop_filter.matched().is_none()
                {
                    let (safe, _) = stop_filter.push(&cs);
                    if let Some(prefix) = safe {
                        let _ = send_delta(Some(prefix), None, None);
                    }
                }
            }
            let (tail_opt, hit_stop) = stop_filter.finish();
            let hit_stop_seq = hit_stop.is_some();
            if let Some(tail) = tail_opt {
                let _ = send_delta(Some(tail), None, None);
            }
            let mut emitted_tool_calls = false;
            if !hit_stop_seq && let Some(raw_tc) = buffered_tools_raw {
                let (_r, extra_text, parsed_calls) = parse_mistral5_completion(&raw_tc, &tools_bg);
                if !extra_text.is_empty() {
                    let _ = send_delta(Some(extra_text), None, None);
                }
                if !parsed_calls.is_empty() {
                    emitted_tool_calls = true;
                    let deltas: Vec<OpenAiToolCallDelta> = parsed_calls
                        .into_iter()
                        .enumerate()
                        .map(|(index, tc)| OpenAiToolCallDelta {
                            index,
                            id: format!("call_oxil_m5_{}_{index}", req_id.0),
                            kind: "function",
                            function: OpenAiFunctionCallOut {
                                name: tc.name,
                                arguments: tc.arguments_json,
                            },
                        })
                        .collect();
                    let _ = send_delta(None, None, Some(deltas));
                }
            }
            let fin = match done_res.unwrap_or_else(|| {
                Ok((
                    oxil_models::Mistral5DecodeStats::default(),
                    oxil_models::M5PrefillReport::default(),
                ))
            }) {
                Ok((dec_metrics, prefill_rep)) => {
                    let finish = if hit_stop_seq {
                        "stop"
                    } else if emitted_tool_calls {
                        "tool_calls"
                    } else if non_eos_tokens >= max_tokens {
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
                            completion_tokens: non_eos_tokens,
                            total_tokens: dec_metrics.prompt_tokens + non_eos_tokens,
                            prompt_tokens_details: PromptTokensDetails {
                                cached_tokens: prefill_rep.cached_tokens,
                            },
                        }),
                        x_oxil: Some(OxilMetricsJson {
                            ttft_ms: dec_metrics.prefill_ms,
                            decode_tok_s: dec_metrics.decode_tok_s(),
                            hypic_prefix_reused_tokens: prefill_rep.prefix_reused_tokens,
                            hypic_stitched_tokens: prefill_rep.stitched_tokens,
                            hypic_recomputed_tokens: prefill_rep.recomputed_tokens,
                            ssd_hydrated_chunks: prefill_rep.ssd_hydrated_chunks,
                            mtp_enabled: dec_metrics.mtp_used,
                            mtp_acceptance_rate: mtp_acc,
                            hot_session_hit: prefill_rep.hot_session_hit,
                        }),
                    }
                }
                Err(err) => {
                    let err_payload = json!({
                        "error": {
                            "message": err.to_string(),
                            "type": "server_error"
                        }
                    });
                    if let Ok(line) = serde_json::to_string(&err_payload) {
                        let _ = tx.send(Ok(Event::default().data(line)));
                    }
                    let _ = tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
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

    let t0 = Instant::now();
    let cancel = CancellationToken::new();
    let mut ev_rx = state
        .batch
        .submit(prepared, max_tokens, sample, cancel.clone());
    let eos_id = state.model.tokenizer.eos_id().0;
    let mut toks = Vec::with_capacity(max_tokens.min(1024));
    let mut stop_checker = (!stop_sequences.is_empty()).then(|| {
        (
            Mistral5SseParser::new(!tools.is_empty()),
            StopSequenceFilter::new(stop_sequences.clone()),
            Utf8StreamDecoder::new(),
        )
    });
    let mut dec_metrics = oxil_models::Mistral5DecodeStats::default();
    let mut prefill_rep = oxil_models::M5PrefillReport::default();
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            M5StreamEvent::Token(tok) => {
                toks.push(tok);
                if tok != eos_id
                    && let Some((parser, stop_f, utf8_dec)) = stop_checker.as_mut()
                {
                    let piece =
                        utf8_dec.push_bytes(state.model.tokenizer.token_bytes(TokenId(tok)));
                    for (c, _) in parser.push_text(&piece) {
                        if let Some(cs) = c
                            && stop_f.push(&cs).1.is_some()
                        {
                            cancel.cancel();
                            break;
                        }
                    }
                }
            }
            M5StreamEvent::Done { stats, prefill } => {
                dec_metrics = stats;
                prefill_rep = prefill;
                break;
            }
            M5StreamEvent::Error(err) => {
                return Err(ApiError(oxil_engine::EngineError::InvalidRequest(
                    err.to_string(),
                )));
            }
        }
    }

    let eos = state.model.tokenizer.eos_id().0;
    let tids: Vec<TokenId> = toks
        .iter()
        .copied()
        .filter(|&t| t != eos)
        .map(TokenId)
        .collect();
    let raw_text = state.model.tokenizer.decode(&tids, false);
    let (reasoning, mut content, parsed_calls) = parse_mistral5_completion(&raw_text, &tools);
    let mut hit_stop_seq = false;
    if !stop_sequences.is_empty() {
        let mut f = StopSequenceFilter::new(stop_sequences);
        let (safe, hit) = f.push(&content);
        let mut trimmed = safe.unwrap_or_default();
        if hit.is_some() {
            hit_stop_seq = true;
        } else if let (Some(tail), _) = f.finish() {
            trimmed.push_str(&tail);
        }
        content = trimmed;
    }
    let tool_calls_out: Vec<OpenAiToolCallOut> = if hit_stop_seq {
        Vec::new()
    } else {
        parsed_calls
            .into_iter()
            .enumerate()
            .map(|(index, tc)| OpenAiToolCallOut {
                id: format!("call_oxil_m5_{}_{index}", req_id.0),
                kind: "function",
                function: OpenAiFunctionCallOut {
                    name: tc.name,
                    arguments: tc.arguments_json,
                },
            })
            .collect()
    };
    let hit_eos = toks.last().copied() == Some(eos);
    let finish_reason = if hit_stop_seq {
        "stop"
    } else if !tool_calls_out.is_empty() {
        "tool_calls"
    } else if !hit_eos && tids.len() >= max_tokens {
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
            completion_tokens: tids.len(),
            total_tokens: dec_metrics.prompt_tokens + tids.len(),
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: prefill_rep.cached_tokens,
            },
        },
        x_oxil: OxilMetricsJson {
            ttft_ms: dec_metrics.prefill_ms,
            decode_tok_s: dec_metrics.decode_tok_s(),
            hypic_prefix_reused_tokens: prefill_rep.prefix_reused_tokens,
            hypic_stitched_tokens: prefill_rep.stitched_tokens,
            hypic_recomputed_tokens: prefill_rep.recomputed_tokens,
            ssd_hydrated_chunks: prefill_rep.ssd_hydrated_chunks,
            mtp_enabled: dec_metrics.mtp_used,
            mtp_acceptance_rate: mtp_acc,
            hot_session_hit: prefill_rep.hot_session_hit,
        },
    };
    Ok(Json(resp).into_response())
}
