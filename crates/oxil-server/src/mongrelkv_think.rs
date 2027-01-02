//! Fail-closed OpenAI and Anthropic thinking/reasoning rejection guards for MongrelKV turns.

use oxil_engine::EngineError;
use oxil_models::ReasoningEffort;
use oxil_mongrelkv::OxilMongrelKvError;

use crate::routes::ApiError;
use crate::schema::{
    AnthropicMessagesRequest, ChatCompletionRequest, ChatTemplateKwargs, OpenAiReasoning,
    OpenAiThinking,
};

fn map_mk_err(err: &OxilMongrelKvError) -> ApiError {
    ApiError(EngineError::CodedInvalidRequest {
        code: err.error_code(),
        message: err.to_string(),
    })
}

fn effort_enables(raw: &str) -> bool {
    let n = raw.trim().to_ascii_lowercase();
    !n.is_empty() && !matches!(n.as_str(), "off" | "none" | "disabled" | "false" | "0")
}

fn thinking_enables(th: &OpenAiThinking) -> bool {
    match th {
        OpenAiThinking::Enabled(b) => *b,
        OpenAiThinking::Obj {
            kind,
            budget_tokens,
        } => {
            budget_tokens.is_some_and(|b| b > 0)
                || !matches!(
                    kind.trim().to_ascii_lowercase().as_str(),
                    "disabled" | "off" | "none"
                )
        }
    }
}

fn reasoning_enables(r: &OpenAiReasoning) -> bool {
    match r {
        OpenAiReasoning::Enabled(b) => *b,
        OpenAiReasoning::Effort(s) => effort_enables(s),
        OpenAiReasoning::Obj {
            effort,
            enabled,
            max_tokens,
        } => {
            *enabled == Some(true)
                || max_tokens.is_some_and(|n| n > 0)
                || effort.as_deref().is_some_and(effort_enables)
        }
    }
}

fn tier_enables(
    en: Option<bool>,
    pres: Option<bool>,
    eff: Option<&str>,
    kw: Option<&ChatTemplateKwargs>,
    rsn: Option<&OpenAiReasoning>,
    th: Option<&OpenAiThinking>,
) -> bool {
    en == Some(true)
        || pres == Some(true)
        || eff.is_some_and(effort_enables)
        || rsn.is_some_and(reasoning_enables)
        || th.is_some_and(thinking_enables)
        || kw.is_some_and(|k| {
            k.enable_thinking == Some(true)
                || k.preserve_thinking == Some(true)
                || k.reasoning_effort.as_deref().is_some_and(effort_enables)
                || k.thinking.as_ref().is_some_and(thinking_enables)
        })
}

/// Rejects explicit thinking/reasoning parameters across every request tier when MongrelKV is attached.
pub(crate) fn reject_openai_thinking_for_mongrel_kv(
    req: &ChatCompletionRequest,
    enable_thinking: Option<bool>,
    req_effort: Option<ReasoningEffort>,
) -> Result<(), ApiError> {
    let extra_on = req.extra_body.as_ref().is_some_and(|e| {
        tier_enables(
            e.enable_thinking,
            e.preserve_thinking,
            e.reasoning_effort.as_deref(),
            e.chat_template_kwargs.as_ref(),
            e.reasoning.as_ref(),
            e.thinking.as_ref(),
        )
    });
    let top_on = tier_enables(
        req.enable_thinking,
        req.preserve_thinking,
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
        req.reasoning.as_ref(),
        req.thinking.as_ref(),
    );
    if enable_thinking == Some(true)
        || req_effort.is_some_and(|e| e != ReasoningEffort::Off)
        || top_on
        || extra_on
    {
        return Err(map_mk_err(&OxilMongrelKvError::InvalidRequest(
            "thinking/reasoning mode cannot be enabled on MongrelKV prefix turns".into(),
        )));
    }
    Ok(())
}

/// Rejects explicit Anthropic thinking/effort parameters when MongrelKV is attached.
pub(crate) fn reject_anthropic_thinking_for_mongrel_kv(
    req: &AnthropicMessagesRequest,
) -> Result<(), ApiError> {
    if let Some(ref th) = req.thinking {
        let kind = th.kind.trim().to_ascii_lowercase();
        let enabled = kind != "disabled" || th.budget_tokens.is_some_and(|b| b > 0);
        if enabled {
            return Err(map_mk_err(&OxilMongrelKvError::InvalidRequest(
                "Anthropic `thinking` cannot be enabled on MongrelKV prefix turns".into(),
            )));
        }
    }
    if let Some(eff) = req.output_config.as_ref().and_then(|c| c.effort.as_deref()) {
        let norm = eff.trim().to_ascii_lowercase();
        if !norm.is_empty() && norm != "none" && norm != "off" {
            return Err(map_mk_err(&OxilMongrelKvError::InvalidRequest(
                "Anthropic `output_config.effort` cannot enable reasoning on MongrelKV prefix turns"
                    .into(),
            )));
        }
    }
    Ok(())
}
