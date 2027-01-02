//! Text-only single-stream HTTP router for Inkling 2 (`inkling2_loop`).

use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::middleware;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_engine::{
    EngineError, MemoryGuard, SamplingParams, current_phys_footprint, macos_vm_pressure_level,
};
use oxil_models::{
    AudioEnrichOptions, ChatMessage, ContentPart, MediaKind, ModelConfig, ReasoningEffort,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::anthropic::{
    collect_anthropic_json, convert_anthropic_messages_with_tools, count_tokens_handler,
    resolve_anthropic_effort, split_anthropic_tools,
};
use crate::anthropic_sse::build_anthropic_sse;
use crate::compat::{CompatJson, cors_middleware};
use crate::constraints::{resolve_anthropic_constraint, resolve_openai_constraint};
use crate::inkling_worker::{InklingGenRequest, InklingWorker, InklingWorkerInfo};
use crate::openai::{
    build_sse_response, collect_json_response, convert_messages, enrich_messages_async,
};
use crate::routes::{ApiError, ModelSummary, ModelsListResponse, ServerDefaults};
use crate::schema::{AnthropicMessagesRequest, ChatCompletionRequest, StopParam};
use crate::sse::{next_request_id, unix_timestamp_secs};

/// Shared runtime state for the Inkling 2 text-only server.
pub struct InklingAppState {
    /// Static metadata for the loaded Inkling worker.
    pub info: InklingWorkerInfo,
    /// Single-stream worker handle.
    pub worker: InklingWorker,
    /// Process memory guard.
    pub memory_guard: MemoryGuard,
    /// Server-level sampling and reasoning defaults.
    pub defaults: ServerDefaults,
    /// Whether local filesystem media paths are permitted (media itself is rejected).
    pub allow_local_media: bool,
    /// Whether the checkpoint ships bundled MTP weights (ignored by this backend).
    pub mtp_bundled: bool,
}

/// Builds the Axum router serving OpenAI + Anthropic endpoints for Inkling 2.
pub fn build_inkling_router(state: Arc<InklingAppState>) -> Router {
    Router::new()
        .route("/health", get(inkling_health))
        .route("/props", get(inkling_props_handler))
        .route("/v1/models", get(inkling_list_models))
        .route("/v1/models/{*id}", get(inkling_get_model))
        .route("/v1/chat/completions", post(inkling_chat_completions))
        .route("/v1/messages", post(inkling_anthropic_messages))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

/// Validates CLI flags and launches the Inkling 2 HTTP server for `model_dir`.
#[allow(clippy::too_many_arguments)]
pub async fn serve_inkling_checked(
    model_dir: &Path,
    host: &str,
    port: u16,
    has_dflash_dir: bool,
    no_mtp: bool,
    memory_guard: MemoryGuard,
    defaults: ServerDefaults,
    allow_local_media: bool,
) -> Result<(), Box<dyn Error>> {
    if has_dflash_dir {
        return Err(
            "Inkling 2 text-only backend does not support DFlash2 companion checkpoints (`--dflash-dir`); remove the flag"
                .into(),
        );
    }
    if no_mtp {
        info!("Inkling 2 text-only backend active; MTP/DFlash/speculative decoding disabled");
    } else {
        info!("Inkling 2 text-only backend active; bundled MTP weights are ignored");
    }
    serve_inkling(
        model_dir,
        host,
        port,
        memory_guard,
        defaults,
        allow_local_media,
    )
    .await
}

/// Loads an Inkling 2 checkpoint on the dedicated worker and serves HTTP.
pub async fn serve_inkling(
    model_dir: &Path,
    host: &str,
    port: u16,
    memory_guard: MemoryGuard,
    defaults: ServerDefaults,
    allow_local_media: bool,
) -> Result<(), Box<dyn Error>> {
    let dir = model_dir.to_path_buf();
    let mtp_bundled = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .is_some_and(|val| val.get("mtp_config").is_some());
    if mtp_bundled {
        warn!(
            "Inkling 2 checkpoint bundles MTP weights; text-only backend ignores them and rejects MTP/speculative requests"
        );
    }
    let worker = tokio::task::spawn_blocking(move || InklingWorker::start(&dir))
        .await
        .map_err(|e| EngineError::Model(oxil_models::ModelError::InvalidShape(e.to_string())))??;
    let info = worker.info().clone();
    info!(
        model = %info.model_id,
        arch = %info.architecture,
        backend = "libmlx-inkling2",
        max_context = info.max_context_tokens,
        load_secs = format!("{:.2}", info.load_secs),
        mtp_bundled,
        "Inkling 2 text-only model loaded (single-stream)"
    );
    let state = Arc::new(InklingAppState {
        info,
        worker,
        memory_guard,
        defaults,
        allow_local_media,
        mtp_bundled,
    });
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, "oxil-server (Inkling 2 text-only) listening on OpenAI + Anthropic endpoints");
    axum::serve(listener, build_inkling_router(state))
        .with_graceful_shutdown(crate::shutdown_signal())
        .await?;
    Ok(())
}

fn inkling_model_summary(state: &InklingAppState) -> ModelSummary {
    ModelSummary {
        id: state.info.model_id.clone(),
        object: "model",
        created: unix_timestamp_secs(),
        owned_by: "oxil",
        architecture: state.info.architecture.clone(),
        hybrid_gdn: false,
        context_length: state.info.max_context_tokens,
        max_model_len: state.info.max_context_tokens,
        context_window: state.info.max_context_tokens,
    }
}

async fn inkling_health(State(state): State<Arc<InklingAppState>>) -> Json<Value> {
    let phys = current_phys_footprint().as_bytes();
    let gpu = oxil_backend::MlxBackend::live_active_memory_bytes().as_bytes();
    let pressure = crate::health_diag::direct_pressure_label(
        &state.memory_guard,
        phys,
        macos_vm_pressure_level(),
    );
    let live = state.worker.live_stats();
    let diag = crate::health_diag::snapshot("libmlx-inkling2", "none", None);
    Json(json!({
        "status": if pressure == "hard" { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
        "mlx_version": state.info.mlx_version,
        "loaded_model": state.info.model_id,
        "model_format": "mlx",
        "architecture": state.info.architecture,
        "mtp_loaded": false,
        "mtp_bundled": state.mtp_bundled,
        "dflash_loaded": false,
        "vision_loaded": false,
        "vision_resident": false,
        "vision_mode": Value::Null,
        "hyprex_active": false,
        "hyprex": Value::Null,
        "kv_mode": "bf16",
        "ple_offload": Value::Null,
        "decode_backend": "libmlx-inkling2",
        "max_batch_size": 1,
        "active_requests": live.active_requests.load(Ordering::Relaxed),
        "queued_requests": live.queued_requests.load(Ordering::Relaxed),
        "prefill_tokens_done": live.prefill_tokens_done.load(Ordering::Relaxed),
        "prefill_tokens_total": live.prefill_tokens_total.load(Ordering::Relaxed),
        "max_context_tokens": state.info.max_context_tokens,
        "phys_footprint_bytes": phys,
        "gpu_active_bytes": gpu,
        "disk_read_bytes": oxil_engine::current_disk_read_bytes(),
        "memory_pressure": pressure,
        "diag": diag,
        "capabilities": {
            "text": true,
            "vision": false,
            "audio": false,
            "mtp": false,
            "dflash": false,
            "speculative": false,
            "continuous_batching": false,
        },
    }))
}

async fn inkling_props_handler(
    State(state): State<Arc<InklingAppState>>,
) -> Json<oxil_mongrelkv::MongrelKvProps> {
    Json(crate::mongrelkv::inkling_props(
        state.info.model_id.clone(),
        state.info.architecture.clone(),
    ))
}

async fn inkling_list_models(
    State(state): State<Arc<InklingAppState>>,
) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: vec![inkling_model_summary(&state)],
    })
}

async fn inkling_get_model(
    State(state): State<Arc<InklingAppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ModelSummary>, ApiError> {
    let requested = id.trim_matches('/');
    if requested.is_empty() {
        return Err(ApiError(EngineError::ModelNotFound(String::new())));
    }
    if requested == state.info.model_id || requested == "default" {
        return Ok(Json(inkling_model_summary(&state)));
    }
    if let Some((org, name)) = requested.split_once('/')
        && !org.is_empty()
        && !name.is_empty()
        && !name.contains('/')
        && name == state.info.model_id
    {
        return Ok(Json(inkling_model_summary(&state)));
    }
    Err(ApiError(EngineError::ModelNotFound(requested.to_owned())))
}

fn reject_inkling_media(messages: &[ChatMessage], model_id: &str) -> Result<(), ApiError> {
    for msg in messages {
        for part in &msg.parts {
            if let ContentPart::Media(media) = part {
                let kind = match media.kind {
                    MediaKind::Image => "image",
                    MediaKind::Video => "video",
                    MediaKind::Audio => "audio",
                };
                return Err(ApiError(EngineError::InvalidRequest(format!(
                    "Inkling 2 backend for `{model_id}` is text-only and does not support {kind} inputs"
                ))));
            }
        }
    }
    Ok(())
}

fn value_requested(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => {
            !s.is_empty()
                && !s.eq_ignore_ascii_case("false")
                && !s.eq_ignore_ascii_case("off")
                && !s.eq_ignore_ascii_case("none")
        }
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
    }
}

fn reject_inkling_capabilities(
    model_id: &str,
    speculative: Option<&Value>,
    mtp: Option<&Value>,
    dflash: Option<&Value>,
) -> Result<(), ApiError> {
    if value_requested(speculative) || value_requested(mtp) || value_requested(dflash) {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "Inkling 2 backend for `{model_id}` (architecture `inkling2_loop`) is text-only and does not support bundled MTP, DFlash, or speculative decoding"
        ))));
    }
    Ok(())
}

fn reject_inkling_constraint(
    model_id: &str,
    constraint: Option<&oxil_engine::StructuredOutputConstraint>,
) -> Result<(), ApiError> {
    if constraint.is_some() {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "Inkling 2 backend for `{model_id}` does not support structured output constraints yet"
        ))));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolve_sampling(
    defaults: &ServerDefaults,
    effort: ReasoningEffort,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: Option<u64>,
    presence_penalty: Option<f32>,
    stop_sequences: Vec<String>,
) -> SamplingParams {
    defaults.resolve_sampling(
        effort,
        temperature,
        top_p,
        top_k,
        seed,
        presence_penalty,
        stop_sequences,
    )
}

#[allow(clippy::too_many_lines)]
async fn inkling_chat_completions(
    State(state): State<Arc<InklingAppState>>,
    CompatJson(mut req): CompatJson<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    crate::validate::validate_openai_request(&req, state.info.max_context_tokens)?;
    crate::mongrelkv::reject_inkling_mongrelkv_openai(&req)?;
    reject_inkling_capabilities(
        &state.info.model_id,
        req.speculative.as_ref(),
        req.mtp.as_ref(),
        req.dflash.as_ref(),
    )?;
    if let Some(extra) = req.extra_body.as_ref() {
        reject_inkling_capabilities(
            &state.info.model_id,
            extra.speculative.as_ref(),
            extra.mtp.as_ref(),
            extra.dflash.as_ref(),
        )?;
    }
    let messages = convert_messages(&req.messages)?;
    reject_inkling_media(&messages, &state.info.model_id)?;
    let messages = enrich_messages_async(
        messages,
        AudioEnrichOptions::text_only(state.allow_local_media),
    )
    .await?;
    reject_inkling_media(&messages, &state.info.model_id)?;
    let (tools, constraint) = resolve_openai_constraint(
        std::mem::take(&mut req.tools),
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        req.response_format.as_ref(),
    )
    .map_err(ApiError)?;
    reject_inkling_constraint(&state.info.model_id, constraint.as_ref())?;
    let (enable_thinking, req_effort) = req.resolve_reasoning_controls();
    let effort = state.defaults.resolve_effort(enable_thinking, req_effort);
    let preserve_thinking = req.resolve_preserve_thinking();
    let presence_penalty = req.resolve_presence_penalty();
    let max_tokens = req.effective_max_tokens();
    let stop_sequences = match req.stop {
        Some(StopParam::Single(s)) => vec![s],
        Some(StopParam::List(v)) => v,
        None => Vec::new(),
    };
    let sampling = resolve_sampling(
        &state.defaults,
        effort,
        req.temperature,
        req.top_p,
        req.top_k,
        req.seed,
        presence_penalty,
        stop_sequences,
    );
    let model_name = if req.model.is_empty() {
        state.info.model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let completion_id = format!("chatcmpl-oxil-{}", req_id.0);
    let created = unix_timestamp_secs();
    let cancel = CancellationToken::new();
    let rx = state
        .worker
        .submit(InklingGenRequest {
            id: req_id,
            messages,
            tools,
            effort,
            preserve_thinking,
            max_tokens,
            sampling,
            cancel: cancel.clone(),
        })
        .map_err(ApiError)?;
    if req.stream {
        Ok(build_sse_response(
            rx,
            cancel,
            completion_id,
            created,
            model_name,
        ))
    } else {
        collect_json_response(rx, completion_id, created, model_name).await
    }
}

async fn inkling_anthropic_messages(
    State(state): State<Arc<InklingAppState>>,
    CompatJson(mut req): CompatJson<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    crate::validate::validate_anthropic_request(&req, state.info.max_context_tokens)?;
    crate::mongrelkv::reject_inkling_mongrelkv_anthropic(&req)?;
    reject_inkling_capabilities(
        &state.info.model_id,
        req.speculative.as_ref(),
        req.mtp.as_ref(),
        req.dflash.as_ref(),
    )?;
    let (all_tools, constraint) = resolve_anthropic_constraint(
        std::mem::take(&mut req.tools),
        req.tool_choice.as_ref(),
        req.output_config.as_ref().and_then(|c| c.format.as_ref()),
    )
    .map_err(ApiError)?;
    reject_inkling_constraint(&state.info.model_id, constraint.as_ref())?;
    let tool_split = split_anthropic_tools(all_tools, req.tool_choice.as_ref());
    let messages = convert_anthropic_messages_with_tools(
        req.system.as_ref(),
        &req.messages,
        &tool_split.deferred_schemas,
    )?;
    reject_inkling_media(&messages, &state.info.model_id)?;
    let messages = enrich_messages_async(
        messages,
        AudioEnrichOptions::text_only(state.allow_local_media),
    )
    .await?;
    reject_inkling_media(&messages, &state.info.model_id)?;
    let effort = resolve_anthropic_effort(
        req.thinking.as_ref(),
        req.output_config.as_ref(),
        state.defaults.reasoning_effort,
    );
    let sampling = resolve_sampling(
        &state.defaults,
        effort,
        req.temperature,
        req.top_p,
        req.top_k,
        None,
        None,
        req.stop_sequences,
    );
    let model_name = if req.model.is_empty() {
        state.info.model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let msg_id = format!("msg_oxil_{}", req_id.0);
    let cancel = CancellationToken::new();
    let rx = state
        .worker
        .submit(InklingGenRequest {
            id: req_id,
            messages,
            tools: tool_split.prompt_tools,
            effort,
            preserve_thinking: true,
            max_tokens: req.max_tokens,
            sampling,
            cancel: cancel.clone(),
        })
        .map_err(ApiError)?;
    if req.stream {
        Ok(build_anthropic_sse(rx, cancel, msg_id, model_name))
    } else {
        collect_anthropic_json(rx, msg_id, model_name).await
    }
}

/// Detects whether `dir` is an Inkling 2 checkpoint directory.
#[must_use]
pub fn is_inkling2_dir(dir: &Path) -> bool {
    ModelConfig::from_dir(dir).is_ok_and(|cfg| cfg.is_inkling2())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_models::{ChatMessage, ChatRole, ContentPart, MediaInput};

    #[test]
    fn rejects_inkling_media_inputs_with_explicit_error() -> Result<(), Box<dyn std::error::Error>>
    {
        let messages = vec![ChatMessage::multimodal(
            ChatRole::User,
            vec![ContentPart::Media(MediaInput {
                kind: MediaKind::Image,
                source: "data:image/png;base64,AAAA".to_owned(),
            })],
        )];
        let err = reject_inkling_media(&messages, "inkling-4bit")
            .err()
            .ok_or("image should be rejected")?;
        let msg = err.0.to_string();
        assert!(msg.contains("text-only"));
        assert!(msg.contains("image"));
        Ok(())
    }

    #[test]
    fn rejects_inkling_mtp_dflash_and_speculative_requests()
    -> Result<(), Box<dyn std::error::Error>> {
        let true_val = serde_json::json!(true);
        for (spec, mtp, dflash) in [
            (Some(&true_val), None, None),
            (None, Some(&true_val), None),
            (None, None, Some(&true_val)),
        ] {
            let err = reject_inkling_capabilities("inkling-4bit", spec, mtp, dflash)
                .err()
                .ok_or("capability should be rejected")?;
            let msg = err.0.to_string();
            assert!(msg.contains("MTP"));
            assert!(msg.contains("speculative"));
        }
        let false_val = serde_json::json!(false);
        assert!(
            reject_inkling_capabilities(
                "inkling-4bit",
                Some(&false_val),
                Some(&false_val),
                Some(&false_val)
            )
            .is_ok()
        );
        Ok(())
    }

    #[test]
    fn rejects_inkling_structured_constraints() -> Result<(), Box<dyn std::error::Error>> {
        let constraint = oxil_engine::StructuredOutputConstraint::JsonObject;
        let err = reject_inkling_constraint("inkling-4bit", Some(&constraint))
            .err()
            .ok_or("constraint should be rejected")?;
        assert!(err.0.to_string().contains("structured output"));
        assert!(reject_inkling_constraint("inkling-4bit", None).is_ok());
        Ok(())
    }

    #[test]
    fn chat_schema_exposes_speculative_markers() -> Result<(), serde_json::Error> {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "speculative": true,
                "mtp": true,
                "dflash": {"enabled": true}
            }"#,
        )?;
        assert_eq!(req.speculative, Some(serde_json::json!(true)));
        assert!(req.mtp.is_some());
        assert!(req.dflash.is_some());
        Ok(())
    }

    #[test]
    fn discovers_inkling_checkpoint_directory() {
        let dir =
            std::env::temp_dir().join(format!("oxil_inkling_discovery_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(std::fs::create_dir_all(&dir).is_ok());
        let mini = r#"{
          "model_type":"inkling2_loop",
          "text_config":{
            "hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,
            "unpadded_vocab_size":200058,"num_attention_heads":24,
            "num_key_value_heads":8,"head_dim":128,
            "swa_num_attention_heads":24,"swa_num_key_value_heads":8,
            "swa_head_dim":128,"sliding_window_size":1024,
            "d_rel":16,"rel_extent":1024,"sconv_kernel_size":4,
            "intermediate_size":1152,"n_routed_experts":128,
            "num_experts_per_tok":8,"route_scale":8.0,
            "qk_l2_clip_threshold":22.627416997969522,
            "rel_l2_clip_threshold":8.0,"n_layers_per_attn_res_block":6,
            "mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,
            "final_logit_softcapping":30.0,
            "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}
          }
        }"#;
        assert!(std::fs::write(dir.join("config.json"), mini).is_ok());
        assert!(is_inkling2_dir(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    #[ignore = "requires the local Inkling 2 Mini checkpoint"]
    fn loads_real_inkling_checkpoint_text_only() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::var("INKLING2_MODEL_DIR").unwrap_or_else(|_| {
            "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit"
                .to_owned()
        });
        let worker = InklingWorker::start(Path::new(&dir))?;
        assert_eq!(worker.info().architecture, "inkling2_loop");
        assert!(worker.info().max_context_tokens >= 1_048_576);
        assert!(is_inkling2_dir(Path::new(&dir)));
        Ok(())
    }
}
