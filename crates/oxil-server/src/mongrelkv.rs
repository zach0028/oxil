//! CLI configuration, typed system-prompt SHA-256 derivation, and fail-closed request
//! resolution for MongrelKV across `Qwen4`, `Universal`, and `Mistral 5` HTTP routers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::{delete, get, post};
use clap::Args;
use oxil_engine::EngineError;
use oxil_mongrelkv::{
    HydratedPrefixPlan, HydrationDType, MongrelKvProps, MongrelKvRequestInput,
    MongrelKvServerConfig, OxilMongrelKvError, OxilTargetArchitecture,
    compute_system_prompt_sha256_from_texts, handle_delete_page, handle_put_page,
    load_and_hydrate_pages_with_dtype, mongrel_kv_error_response,
};

use crate::discovery::expand_tilde;
use crate::mistral5_routes::Mistral5AppState;
use crate::routes::{ApiError, AppState};
use crate::schema::{
    AnthropicContent, AnthropicMessage, AnthropicMessagesRequest, AnthropicSystem,
    ChatCompletionRequest, OpenAiContent, OpenAiMessage,
};
use crate::schema_anthropic::AnthropicContentBlock;
use crate::univ_routes::UniversalAppState;

/// Opt-in CLI flags controlling MongrelKV binary page loading and security verification.
#[derive(Debug, Clone, Default, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct MongrelKvCliArgs {
    /// Allowlisted root directory for MongrelKV pages (repeatable; disabled if omitted).
    #[arg(long = "enable-mongrel-kv-dir")]
    pub enable_mongrel_kv_dir: Vec<PathBuf>,
    /// Expected 64-hex-char base-model `vo_basis_sha256` fingerprint enforced on every page.
    #[arg(long)]
    pub mongrel_kv_expected_base_fingerprint: Option<String>,
    /// Expected 64-hex-char `system_prompt_sha256` enforced on every page.
    #[arg(long)]
    pub mongrel_kv_expected_system_prompt_sha256: Option<String>,
    /// Name of environment variable holding the manifest RFC 2104 HMAC-SHA256 verification key.
    #[arg(long)]
    pub mongrel_kv_hmac_key_env: Option<String>,
    /// Require a verified `.manifest.json` sidecar for every MongrelKV page.
    #[arg(long, default_value_t = false)]
    pub mongrel_kv_require_manifest: bool,
    /// Require a verified combined `.raw` + page SHA-256 manifest checksum.
    #[arg(long, default_value_t = false)]
    pub mongrel_kv_require_checksum: bool,
    /// Require manifest `system_prompt_sha256` provenance on every page.
    #[arg(long, default_value_t = false)]
    pub mongrel_kv_require_system_prompt_sha256: bool,
    /// Require manifest `base_fingerprint.vo_basis_sha256` provenance on every page.
    #[arg(long, default_value_t = false)]
    pub mongrel_kv_require_base_fingerprint: bool,
    /// Enforce strict Bolt E4B layer/head-dim geometry when decoding `MKKV` pages.
    #[arg(long, default_value_t = false)]
    pub mongrel_kv_strict_bolt_geometry: bool,
    /// Opt-in immutable snapshot path cache (default `false` = TOCTOU-safe re-read + hash on
    /// every disk request). Enable only when `--enable-mongrel-kv-dir` holds immutable files.
    #[arg(long, default_value_t = false)]
    pub mongrel_kv_immutable_page_cache: bool,
}

impl MongrelKvCliArgs {
    /// Returns `true` if any `--enable-mongrel-kv-dir` or `--mongrel-kv-*` CLI flag was passed.
    #[must_use]
    pub fn has_any_flag(&self) -> bool {
        !self.enable_mongrel_kv_dir.is_empty()
            || self.mongrel_kv_expected_base_fingerprint.is_some()
            || self.mongrel_kv_expected_system_prompt_sha256.is_some()
            || self.mongrel_kv_hmac_key_env.is_some()
            || self.mongrel_kv_require_manifest
            || self.mongrel_kv_require_checksum
            || self.mongrel_kv_require_system_prompt_sha256
            || self.mongrel_kv_require_base_fingerprint
            || self.mongrel_kv_strict_bolt_geometry
            || self.mongrel_kv_immutable_page_cache
    }

    /// Fails closed when `--adapter` LoRA weight merging is combined with MongrelKV flags.
    pub fn reject_adapter(&self, has_adapter: bool) -> Result<(), String> {
        if has_adapter && self.has_any_flag() {
            return Err(
                "LoRA --adapter cannot be combined with MongrelKV flags; remove --enable-mongrel-kv-dir / --mongrel-kv-*"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Fails closed when Inkling 2 is launched with any MongrelKV CLI flag.
    pub fn reject_inkling(&self) -> Result<(), String> {
        if self.has_any_flag() {
            return Err(
                "Inkling 2 text-only backend does not support MongrelKV flags; remove --enable-mongrel-kv-dir / --mongrel-kv-*"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Builds an opt-in [`MongrelKvServerConfig`], returning `Ok(None)` when disabled.
    pub fn build_config(
        &self,
        model_dir: &Path,
    ) -> Result<Option<Arc<MongrelKvServerConfig>>, String> {
        let any_policy = self.mongrel_kv_expected_base_fingerprint.is_some()
            || self.mongrel_kv_expected_system_prompt_sha256.is_some()
            || self.mongrel_kv_hmac_key_env.is_some()
            || self.mongrel_kv_require_manifest
            || self.mongrel_kv_require_checksum
            || self.mongrel_kv_require_system_prompt_sha256
            || self.mongrel_kv_require_base_fingerprint
            || self.mongrel_kv_strict_bolt_geometry
            || self.mongrel_kv_immutable_page_cache;
        if self.enable_mongrel_kv_dir.is_empty() {
            if any_policy {
                return Err(
                    "MongrelKV policy flags require at least one --enable-mongrel-kv-dir <DIR>"
                        .to_owned(),
                );
            }
            return Ok(None);
        }
        let dirs: Vec<PathBuf> = self
            .enable_mongrel_kv_dir
            .iter()
            .map(|p| expand_tilde(p))
            .collect();
        let mut cfg = MongrelKvServerConfig::from_allowed_dirs(dirs).map_err(|e| e.to_string())?;
        cfg.expected_base_fingerprint
            .clone_from(&self.mongrel_kv_expected_base_fingerprint);
        cfg.expected_system_prompt_sha256
            .clone_from(&self.mongrel_kv_expected_system_prompt_sha256);
        cfg.require_manifest = self.mongrel_kv_require_manifest;
        cfg.require_checksum = self.mongrel_kv_require_checksum;
        cfg.require_system_prompt_sha256 = self.mongrel_kv_require_system_prompt_sha256;
        cfg.require_base_fingerprint = self.mongrel_kv_require_base_fingerprint;
        cfg.strict_bolt_geometry = self.mongrel_kv_strict_bolt_geometry;
        cfg.immutable_page_cache = self.mongrel_kv_immutable_page_cache;
        if let Some(ref env_var) = self.mongrel_kv_hmac_key_env {
            let key = std::env::var(env_var).map_err(|_| {
                format!("MongrelKV HMAC key environment variable '{env_var}' is not set")
            })?;
            cfg.set_manifest_hmac_key(key.into_bytes())
                .map_err(|e| e.to_string())?;
        }
        let _ = cfg
            .load_model_dir_base_fingerprint(model_dir)
            .map_err(|e| e.to_string())?;
        Ok(Some(Arc::new(cfg)))
    }
}

fn map_mk_err(err: &OxilMongrelKvError) -> ApiError {
    ApiError(EngineError::CodedInvalidRequest {
        code: err.error_code(),
        message: err.to_string(),
    })
}

fn openai_has_media(messages: &[OpenAiMessage]) -> bool {
    messages.iter().any(|msg| {
        matches!(
            msg.content.as_ref(),
            Some(OpenAiContent::Parts(parts))
                if parts.iter().any(|p| {
                    p.image_url.is_some()
                        || p.video_url.is_some()
                        || p.input_audio.is_some()
                        || p.audio_url.is_some()
                        || p.image.is_some()
                        || p.video.is_some()
                        || p.audio.is_some()
                        || (!p.kind.is_empty()
                            && p.kind != "text"
                            && p.kind != "input_text"
                            && p.kind != "output_text")
                })
        )
    })
}

fn anthropic_has_media(messages: &[AnthropicMessage]) -> bool {
    messages.iter().any(|msg| match &msg.content {
        AnthropicContent::Text(_) => false,
        AnthropicContent::Blocks(blocks) => blocks.iter().any(|b| {
            b.source.is_some()
                || matches!(b.kind.as_str(), "image" | "video" | "audio" | "document")
        }),
    })
}

fn extract_openai_input(req: &ChatCompletionRequest) -> Result<MongrelKvRequestInput, ApiError> {
    let top_present = req.mongrel_kv_page.is_some() || req.mongrel_kv_pages.is_some();
    let extra_present = req
        .extra_body
        .as_ref()
        .is_some_and(|e| e.mongrel_kv_page.is_some() || e.mongrel_kv_pages.is_some());
    if top_present && extra_present {
        return Err(map_mk_err(&OxilMongrelKvError::InvalidRequest(
            "cannot specify MongrelKV fields in both top-level request and `extra_body`".into(),
        )));
    }
    if top_present {
        Ok(MongrelKvRequestInput {
            mongrel_kv_page: req.mongrel_kv_page.clone(),
            mongrel_kv_pages: req.mongrel_kv_pages.clone(),
        })
    } else if let Some(extra) = req.extra_body.as_ref() {
        Ok(MongrelKvRequestInput {
            mongrel_kv_page: extra.mongrel_kv_page.clone(),
            mongrel_kv_pages: extra.mongrel_kv_pages.clone(),
        })
    } else {
        Ok(MongrelKvRequestInput::default())
    }
}

fn openai_system_prompt_sha256(messages: &[OpenAiMessage]) -> Result<String, OxilMongrelKvError> {
    let mut segments: Vec<String> = Vec::new();
    for msg in messages {
        if msg.role != "system" && msg.role != "developer" {
            continue;
        }
        match msg.content.as_ref() {
            None => {}
            Some(OpenAiContent::Text(s)) => segments.push(s.clone()),
            Some(OpenAiContent::Parts(parts)) => {
                let mut acc = String::new();
                for p in parts {
                    let has_non_text = p.thinking.is_some()
                        || p.image_url.is_some()
                        || p.video_url.is_some()
                        || p.input_audio.is_some()
                        || p.audio_url.is_some()
                        || p.image.is_some()
                        || p.video.is_some()
                        || p.audio.is_some()
                        || (!p.kind.is_empty() && p.kind != "text" && p.kind != "input_text");
                    if has_non_text {
                        return Err(OxilMongrelKvError::InvalidRequest(format!(
                            "non-text content part '{}' is forbidden inside system message when MongrelKV is active",
                            p.kind
                        )));
                    }
                    let text = p.text.as_deref().ok_or_else(|| {
                        OxilMongrelKvError::InvalidRequest(
                            "system text content part missing `text` field".into(),
                        )
                    })?;
                    acc.push_str(text);
                }
                segments.push(acc);
            }
        }
    }
    let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
    Ok(compute_system_prompt_sha256_from_texts(&refs))
}

fn push_anthropic_system_blocks(
    blocks: &[AnthropicContentBlock],
    segments: &mut Vec<String>,
) -> Result<(), OxilMongrelKvError> {
    for b in blocks {
        if b.kind != "text" || b.source.is_some() || b.thinking.is_some() || b.id.is_some() {
            return Err(OxilMongrelKvError::InvalidRequest(format!(
                "non-text Anthropic system block '{}' is forbidden when MongrelKV is active",
                b.kind
            )));
        }
        let text = b.text.as_deref().ok_or_else(|| {
            OxilMongrelKvError::InvalidRequest(
                "Anthropic system text block missing `text` field".into(),
            )
        })?;
        segments.push(text.to_owned());
    }
    Ok(())
}

fn anthropic_system_prompt_sha256(
    system: Option<&AnthropicSystem>,
    messages: &[AnthropicMessage],
) -> Result<String, OxilMongrelKvError> {
    let mut segments: Vec<String> = Vec::new();
    if let Some(sys) = system {
        match sys {
            AnthropicSystem::Text(s) => segments.push(s.clone()),
            AnthropicSystem::Blocks(blocks) => {
                push_anthropic_system_blocks(blocks, &mut segments)?;
            }
        }
    }
    for msg in messages {
        if msg.role != "system" && msg.role != "developer" {
            continue;
        }
        match &msg.content {
            AnthropicContent::Text(s) => segments.push(s.clone()),
            AnthropicContent::Blocks(blocks) => {
                push_anthropic_system_blocks(blocks, &mut segments)?;
            }
        }
    }
    let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
    Ok(compute_system_prompt_sha256_from_texts(&refs))
}

async fn resolve_for_target(
    cfg: Option<Arc<MongrelKvServerConfig>>,
    target: OxilTargetArchitecture,
    input: &MongrelKvRequestInput,
    sys_sha: Result<String, OxilMongrelKvError>,
    target_dtype: HydrationDType,
) -> Result<Option<HydratedPrefixPlan>, ApiError> {
    if !input.is_present() {
        return Ok(None);
    }
    let Some(server_cfg) = cfg else {
        return Err(map_mk_err(&OxilMongrelKvError::Disabled));
    };
    let specs = input
        .normalize(server_cfg.max_pages_per_request)
        .map_err(|e| map_mk_err(&e))?;
    let digest = sys_sha.map_err(|e| map_mk_err(&e))?;
    let plan = tokio::task::spawn_blocking(move || {
        load_and_hydrate_pages_with_dtype(
            &server_cfg,
            &target,
            &specs,
            Some(digest.as_str()),
            target_dtype,
        )
    })
    .await
    .map_err(|e| {
        map_mk_err(&OxilMongrelKvError::Io(format!(
            "MongrelKV blocking hydration task failed: {e}"
        )))
    })?
    .map_err(|e| map_mk_err(&e))?;
    Ok(Some(plan))
}

async fn resolve_qwen4_with_input(
    state: &AppState,
    input: &MongrelKvRequestInput,
    has_media: bool,
    sys_sha: Result<String, OxilMongrelKvError>,
) -> Result<Option<HydratedPrefixPlan>, ApiError> {
    if !input.is_present() {
        return Ok(None);
    }
    let Some(cfg) = state.mongrel_kv.clone() else {
        return Err(map_mk_err(&OxilMongrelKvError::Disabled));
    };
    if has_media {
        return Err(map_mk_err(&OxilMongrelKvError::InvalidRequest(
            "multimodal media attachments cannot be combined with MongrelKV prefix pages".into(),
        )));
    }
    let engine = state.engine.as_ref().ok_or_else(|| {
        map_mk_err(&OxilMongrelKvError::UnsupportedArchitecture(
            "no Qwen4 model geometry loaded".into(),
        ))
    })?;
    let info = engine.model_info();
    if info.kv_mode != oxil_models::KvQuantMode::Bf16 {
        return Err(map_mk_err(&OxilMongrelKvError::UnsupportedRuntime(
            "MongrelKV MHSP hydration requires BF16/F16 KV mode (--kv-quant bf16); \
             TurboQuant4 direct injection is not supported"
                .into(),
        )));
    }
    let geom = info.qwen4_geometry.clone().ok_or_else(|| {
        map_mk_err(&OxilMongrelKvError::UnsupportedArchitecture(
            "no Qwen4 model geometry loaded".into(),
        ))
    })?;
    let target_dtype = HydrationDType::from_act_is_f16(info.act_is_f16);
    resolve_for_target(
        Some(cfg),
        OxilTargetArchitecture::Qwen4Moe(geom),
        input,
        sys_sha,
        target_dtype,
    )
    .await
}

/// Validates and hydrates optional MongrelKV pages on the Qwen4 `/v1/chat/completions` route.
pub(crate) async fn resolve_qwen4_openai(
    state: &AppState,
    req: &ChatCompletionRequest,
) -> Result<Option<HydratedPrefixPlan>, ApiError> {
    let input = extract_openai_input(req)?;
    resolve_qwen4_with_input(
        state,
        &input,
        openai_has_media(&req.messages),
        openai_system_prompt_sha256(&req.messages),
    )
    .await
}

/// Validates and hydrates optional MongrelKV pages on the Qwen4 `/v1/messages` route.
pub(crate) async fn resolve_qwen4_anthropic(
    state: &AppState,
    req: &AnthropicMessagesRequest,
) -> Result<Option<HydratedPrefixPlan>, ApiError> {
    let input = MongrelKvRequestInput {
        mongrel_kv_page: req.mongrel_kv_page.clone(),
        mongrel_kv_pages: req.mongrel_kv_pages.clone(),
    };
    resolve_qwen4_with_input(
        state,
        &input,
        anthropic_has_media(&req.messages),
        anthropic_system_prompt_sha256(req.system.as_ref(), &req.messages),
    )
    .await
}

async fn resolve_universal_with_input(
    state: &UniversalAppState,
    input: &MongrelKvRequestInput,
    has_media: bool,
    sys_sha: Result<String, OxilMongrelKvError>,
) -> Result<(), ApiError> {
    if !input.is_present() {
        return Ok(());
    }
    let Some(cfg) = state.mongrel_kv.clone() else {
        return Err(map_mk_err(&OxilMongrelKvError::Disabled));
    };
    if has_media {
        return Err(map_mk_err(&OxilMongrelKvError::InvalidRequest(
            "multimodal media attachments cannot be combined with MongrelKV prefix pages".into(),
        )));
    }
    let target = OxilTargetArchitecture::Universal(oxil_models::universal_target_geometry(
        state.sessions.config(),
    ));
    let _plan = resolve_for_target(Some(cfg), target, input, sys_sha, HydrationDType::Bf16).await?;
    Err(map_mk_err(&OxilMongrelKvError::UnsupportedRuntime(
        "Universal Direct Metal 4 backend validated the sparse MKKV page, but host-to-GPU KV \
         buffer upload is not yet exposed by DirectUnivEngine; failing closed rather than \
         ignoring the injected prefix"
            .into(),
    )))
}

/// Validates MongrelKV pages on the Universal `/v1/chat/completions` route.
pub(crate) async fn resolve_universal_openai(
    state: &UniversalAppState,
    req: &ChatCompletionRequest,
) -> Result<(), ApiError> {
    let input = extract_openai_input(req)?;
    resolve_universal_with_input(
        state,
        &input,
        openai_has_media(&req.messages),
        openai_system_prompt_sha256(&req.messages),
    )
    .await
}

/// Validates MongrelKV pages on the Universal `/v1/messages` route.
pub(crate) async fn resolve_universal_anthropic(
    state: &UniversalAppState,
    req: &AnthropicMessagesRequest,
) -> Result<(), ApiError> {
    let input = MongrelKvRequestInput {
        mongrel_kv_page: req.mongrel_kv_page.clone(),
        mongrel_kv_pages: req.mongrel_kv_pages.clone(),
    };
    resolve_universal_with_input(
        state,
        &input,
        anthropic_has_media(&req.messages),
        anthropic_system_prompt_sha256(req.system.as_ref(), &req.messages),
    )
    .await
}

/// Validates MongrelKV requests on Mistral 5 `/v1/chat/completions` (always fails closed if present).
pub(crate) async fn resolve_mistral5_openai(
    state: &Mistral5AppState,
    req: &ChatCompletionRequest,
) -> Result<(), ApiError> {
    let input = extract_openai_input(req)?;
    if !input.is_present() {
        return Ok(());
    }
    let target = OxilTargetArchitecture::Mistral5 {
        model_id: state.model_id.clone(),
    };
    let _ = resolve_for_target(
        state.mongrel_kv.clone(),
        target,
        &input,
        openai_system_prompt_sha256(&req.messages),
        HydrationDType::Bf16,
    )
    .await?;
    Ok(())
}

pub(crate) use crate::mongrelkv_think::{
    reject_anthropic_thinking_for_mongrel_kv, reject_openai_thinking_for_mongrel_kv,
};

/// Mounts `/props` and `/v1/mongrelkv/pages` routes onto the Qwen4 router.
pub(crate) fn mount_qwen4_mongrelkv_routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    router
        .route("/props", get(qwen4_props_handler))
        .route("/v1/mongrelkv/pages", post(qwen4_put_page_handler))
        .route(
            "/v1/mongrelkv/pages/{handle}",
            delete(qwen4_delete_page_handler),
        )
}

/// Mounts `/props` and `/v1/mongrelkv/pages` routes onto the Universal router.
pub(crate) fn mount_univ_mongrelkv_routes(
    router: Router<Arc<UniversalAppState>>,
) -> Router<Arc<UniversalAppState>> {
    router
        .route("/props", get(univ_props_handler))
        .route("/v1/mongrelkv/pages", post(univ_put_page_handler))
        .route(
            "/v1/mongrelkv/pages/{handle}",
            delete(univ_delete_page_handler),
        )
}

/// Mounts `/props` and `/v1/mongrelkv/pages` routes onto the Mistral 5 router.
pub(crate) fn mount_mistral5_mongrelkv_routes(
    router: Router<Arc<Mistral5AppState>>,
) -> Router<Arc<Mistral5AppState>> {
    router
        .route("/props", get(m5_props_handler))
        .route("/v1/mongrelkv/pages", post(m5_put_page_handler))
        .route(
            "/v1/mongrelkv/pages/{handle}",
            delete(m5_delete_page_handler),
        )
}

fn qwen4_target_from_state(state: &AppState) -> (Option<String>, Option<OxilTargetArchitecture>) {
    match state.engine.as_ref() {
        Some(eng) => {
            let info = eng.model_info();
            let target = if info.kv_mode == oxil_models::KvQuantMode::Bf16 {
                info.qwen4_geometry
                    .clone()
                    .map(OxilTargetArchitecture::Qwen4Moe)
            } else {
                None
            };
            (Some(info.model_id.clone()), target)
        }
        None => (None, None),
    }
}

async fn qwen4_props_handler(State(state): State<Arc<AppState>>) -> Json<MongrelKvProps> {
    let (model_id, target) = qwen4_target_from_state(&state);
    Json(MongrelKvProps::for_target(
        model_id,
        target.as_ref(),
        state.mongrel_kv.as_deref(),
    ))
}

fn qwen4_page_cache_target(
    state: &AppState,
) -> Result<(Arc<MongrelKvServerConfig>, OxilTargetArchitecture), OxilMongrelKvError> {
    let Some(cfg) = state.mongrel_kv.clone() else {
        return Err(OxilMongrelKvError::Disabled);
    };
    let Some(eng) = state.engine.as_ref() else {
        return Err(OxilMongrelKvError::UnsupportedArchitecture(
            "no Qwen4 model geometry loaded".into(),
        ));
    };
    let info = eng.model_info();
    if info.kv_mode != oxil_models::KvQuantMode::Bf16 {
        return Err(OxilMongrelKvError::UnsupportedRuntime(
            "MongrelKV MHSP hydration requires BF16/F16 KV mode (--kv-quant bf16); \
             TurboQuant4 direct injection is not supported"
                .into(),
        ));
    }
    let geom = info.qwen4_geometry.clone().ok_or_else(|| {
        OxilMongrelKvError::UnsupportedArchitecture("no Qwen4 model geometry loaded".into())
    })?;
    Ok((cfg, OxilTargetArchitecture::Qwen4Moe(geom)))
}

async fn qwen4_put_page_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match qwen4_page_cache_target(&state) {
        Ok((cfg, target)) => {
            match tokio::task::spawn_blocking(move || {
                handle_put_page(Some(cfg.as_ref()), Some(&target), &headers, &body)
            })
            .await
            {
                Ok(resp) => resp,
                Err(e) => mongrel_kv_error_response(&OxilMongrelKvError::Io(format!(
                    "MongrelKV blocking page-cache task failed: {e}"
                ))),
            }
        }
        Err(err) => mongrel_kv_error_response(&err),
    }
}

async fn qwen4_delete_page_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(handle): AxumPath<String>,
) -> Response {
    match qwen4_page_cache_target(&state) {
        Ok((cfg, _)) => handle_delete_page(Some(cfg.as_ref()), &headers, &handle),
        Err(err) => mongrel_kv_error_response(&err),
    }
}

fn univ_target_from_state(state: &UniversalAppState) -> OxilTargetArchitecture {
    OxilTargetArchitecture::Universal(oxil_models::universal_target_geometry(
        state.sessions.config(),
    ))
}

async fn univ_props_handler(State(state): State<Arc<UniversalAppState>>) -> Json<MongrelKvProps> {
    let target = univ_target_from_state(&state);
    let mut props = MongrelKvProps::for_target(
        Some(state.model_id.clone()),
        Some(&target),
        state.mongrel_kv.as_deref(),
    );
    // DirectUnivEngine validates pages but does not yet expose host-to-GPU KV upload;
    // advertise honest runtime support on `/props` so clients never expect live injection.
    props.supports_mongrel_kv = false;
    props.supports_mongrel_kv_v2 = false;
    props.supports_mongrel_kv_hybrid = false;
    props.supports_mongrel_kv_page_cache = false;
    props.supports_mongrel_kv_binary_put = false;
    props.supports_mongrel_kv_kv_min_pos = false;
    props.mongrel_kv_format = "none";
    Json(props)
}

fn univ_page_cache_rejection(config: Option<&MongrelKvServerConfig>) -> Response {
    let err = if config.is_some() {
        OxilMongrelKvError::UnsupportedRuntime(
            "Universal Direct Metal 4 backend does not yet support MongrelKV KV upload or page caching"
                .into(),
        )
    } else {
        OxilMongrelKvError::Disabled
    };
    mongrel_kv_error_response(&err)
}

async fn univ_put_page_handler(State(state): State<Arc<UniversalAppState>>) -> Response {
    univ_page_cache_rejection(state.mongrel_kv.as_deref())
}

async fn univ_delete_page_handler(State(state): State<Arc<UniversalAppState>>) -> Response {
    univ_page_cache_rejection(state.mongrel_kv.as_deref())
}

async fn m5_props_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<MongrelKvProps> {
    let target = OxilTargetArchitecture::Mistral5 {
        model_id: state.model_id.clone(),
    };
    Json(MongrelKvProps::for_target(
        Some(state.model_id.clone()),
        Some(&target),
        state.mongrel_kv.as_deref(),
    ))
}

async fn m5_put_page_handler(
    State(state): State<Arc<Mistral5AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let cfg = state.mongrel_kv.clone();
    let target = OxilTargetArchitecture::Mistral5 {
        model_id: state.model_id.clone(),
    };
    match tokio::task::spawn_blocking(move || {
        handle_put_page(cfg.as_deref(), Some(&target), &headers, &body)
    })
    .await
    {
        Ok(resp) => resp,
        Err(e) => mongrel_kv_error_response(&OxilMongrelKvError::Io(format!(
            "MongrelKV blocking page-cache task failed: {e}"
        ))),
    }
}

async fn m5_delete_page_handler(State(state): State<Arc<Mistral5AppState>>) -> Response {
    let err = if state.mongrel_kv.is_some() {
        OxilMongrelKvError::UnsupportedArchitecture(
            "Mistral 5 does not support MongrelKV page caching".into(),
        )
    } else {
        OxilMongrelKvError::Disabled
    };
    mongrel_kv_error_response(&err)
}

/// Validates MongrelKV requests on Mistral 5 `/v1/messages` (always fails closed if present).
pub(crate) async fn resolve_mistral5_anthropic(
    state: &Mistral5AppState,
    req: &AnthropicMessagesRequest,
) -> Result<(), ApiError> {
    let input = MongrelKvRequestInput {
        mongrel_kv_page: req.mongrel_kv_page.clone(),
        mongrel_kv_pages: req.mongrel_kv_pages.clone(),
    };
    if !input.is_present() {
        return Ok(());
    }
    let target = OxilTargetArchitecture::Mistral5 {
        model_id: state.model_id.clone(),
    };
    let _ = resolve_for_target(
        state.mongrel_kv.clone(),
        target,
        &input,
        anthropic_system_prompt_sha256(req.system.as_ref(), &req.messages),
        HydrationDType::Bf16,
    )
    .await?;
    Ok(())
}

/// Fails closed when MongrelKV fields are sent to the Inkling 2 OpenAI endpoint.
pub(crate) fn reject_inkling_mongrelkv_openai(req: &ChatCompletionRequest) -> Result<(), ApiError> {
    let input = extract_openai_input(req)?;
    if !input.is_present() {
        return Ok(());
    }
    Err(map_mk_err(&OxilMongrelKvError::UnsupportedArchitecture(
        "Inkling 2 (`inkling2_loop`) backend does not support MongrelKV prefix hydration".into(),
    )))
}

/// Fails closed when MongrelKV fields are sent to the Inkling 2 Anthropic endpoint.
pub(crate) fn reject_inkling_mongrelkv_anthropic(
    req: &AnthropicMessagesRequest,
) -> Result<(), ApiError> {
    let input = MongrelKvRequestInput {
        mongrel_kv_page: req.mongrel_kv_page.clone(),
        mongrel_kv_pages: req.mongrel_kv_pages.clone(),
    };
    if !input.is_present() {
        return Ok(());
    }
    Err(map_mk_err(&OxilMongrelKvError::UnsupportedArchitecture(
        "Inkling 2 (`inkling2_loop`) backend does not support MongrelKV prefix hydration".into(),
    )))
}

/// Builds `/props` capability payload for the Inkling 2 router (always disabled).
#[must_use]
pub(crate) fn inkling_props(model_id: String, architecture: String) -> MongrelKvProps {
    MongrelKvProps {
        model_id: Some(model_id),
        architecture,
        supports_mongrel_kv: false,
        supports_mongrel_kv_v2: false,
        supports_mongrel_kv_hybrid: false,
        supports_mongrel_kv_page_cache: false,
        supports_mongrel_kv_binary_put: false,
        supports_mongrel_kv_kv_min_pos: false,
        mongrel_kv_format: "none",
        cached_pages: 0,
    }
}
