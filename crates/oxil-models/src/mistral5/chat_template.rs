//! Mistral v15 chat template (`[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`)
//! and response parsers for Mistral 5 (`NemoChonk`).

use oxil_backend::TokenId;

use crate::chat_template::{ChatMessage, ChatRole, ReasoningEffort};
use crate::mistral5::tekken::TekkenTokenizer;
use crate::tool_call::{ParsedToolCall, has_declared_tool};

/// Encodes a chat conversation into Mistral v15 Tekken token IDs matching `InstructTokenizerV15`.
#[must_use]
pub fn encode_mistral5_chat(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools_json: Option<&[serde_json::Value]>,
    effort: ReasoningEffort,
) -> Vec<TokenId> {
    let bos = tok.bos_id();
    let eos = tok.eos_id();
    let inst_open = tok.special_id("[INST]").unwrap_or(TokenId(3));
    let inst_close = tok.special_id("[/INST]").unwrap_or(TokenId(4));
    let tools_open = tok.special_id("[AVAILABLE_TOOLS]").unwrap_or(TokenId(5));
    let tools_close = tok.special_id("[/AVAILABLE_TOOLS]").unwrap_or(TokenId(6));
    let tool_res_open = tok.special_id("[TOOL_RESULTS]").unwrap_or(TokenId(7));
    let tool_res_close = tok.special_id("[/TOOL_RESULTS]").unwrap_or(TokenId(8));
    let tool_calls_tok = tok.special_id("[TOOL_CALLS]").unwrap_or(TokenId(9));
    let sys_open = tok.special_id("[SYSTEM_PROMPT]").unwrap_or(TokenId(17));
    let sys_close = tok.special_id("[/SYSTEM_PROMPT]").unwrap_or(TokenId(18));
    let args_tok = tok.special_id("[ARGS]").unwrap_or(TokenId(32));
    let think_open = tok.special_id("[THINK]").unwrap_or(TokenId(34));
    let think_close = tok.special_id("[/THINK]").unwrap_or(TokenId(35));
    let settings_open = tok.special_id("[MODEL_SETTINGS]").unwrap_or(TokenId(36));
    let settings_close = tok.special_id("[/MODEL_SETTINGS]").unwrap_or(TokenId(37));

    let mut ids = Vec::with_capacity(256);
    ids.push(bos);

    let effort_str = match effort {
        ReasoningEffort::Off | ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "max",
    };

    let mut emitted_first_user_preamble = false;
    for msg in messages {
        match msg.role {
            ChatRole::System | ChatRole::Developer => {
                ids.push(sys_open);
                ids.extend(tok.encode_ordinary(&msg.content));
                ids.push(sys_close);
            }
            ChatRole::User => {
                if !emitted_first_user_preamble {
                    emitted_first_user_preamble = true;
                    if let Some(tools) = tools_json
                        && !tools.is_empty()
                        && let Ok(s) = serde_json::to_string(tools)
                    {
                        ids.push(tools_open);
                        ids.extend(tok.encode_ordinary(&s));
                        ids.push(tools_close);
                    }
                    // Exact `InstructTokenizerV15._encode_settings` format (Python json.dumps spacing).
                    let settings = format!(r#"{{"reasoning_effort": "{effort_str}"}}"#);
                    ids.push(settings_open);
                    ids.extend(tok.encode_ordinary(&settings));
                    ids.push(settings_close);
                }
                ids.push(inst_open);
                ids.extend(tok.encode_ordinary(&msg.content));
                ids.push(inst_close);
            }
            ChatRole::Assistant => {
                if let Some(ref think) = msg.reasoning_content
                    && !think.is_empty()
                {
                    ids.push(think_open);
                    ids.extend(tok.encode_ordinary(think));
                    ids.push(think_close);
                }
                if !msg.content.is_empty() {
                    ids.extend(tok.encode_ordinary(&msg.content));
                }
                for tc in &msg.tool_calls {
                    ids.push(tool_calls_tok);
                    ids.extend(tok.encode_ordinary(&tc.name));
                    ids.push(args_tok);
                    ids.extend(tok.encode_ordinary(&tc.arguments));
                }
                ids.push(eos);
            }
            ChatRole::Tool => {
                ids.push(tool_res_open);
                ids.extend(tok.encode_ordinary(&msg.content));
                ids.push(tool_res_close);
            }
        }
    }
    ids
}

/// Splits a decoded Mistral 5 completion (including `[THINK]`/`[/THINK]`/`[TOOL_CALLS]`/`[ARGS]`)
/// into `(reasoning, visible_content, parsed_tool_calls)`.
#[must_use]
pub fn parse_mistral5_completion(
    raw: &str,
    declared_tools: &[serde_json::Value],
) -> (Option<String>, String, Vec<ParsedToolCall>) {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let cleaned = raw.replace("</s>", "");
    let mut rest = cleaned.as_str();

    // Extract leading/inline `[THINK]...[/THINK]` blocks.
    let mut visible = String::new();
    while let Some(start) = rest.find("[THINK]") {
        visible.push_str(&rest[..start]);
        let after = &rest[start + "[THINK]".len()..];
        if let Some(end) = after.find("[/THINK]") {
            reasoning_parts.push(after[..end].to_owned());
            rest = &after[end + "[/THINK]".len()..];
        } else {
            reasoning_parts.push(after.to_owned());
            rest = "";
            break;
        }
    }
    visible.push_str(rest);

    // Parse `[TOOL_CALLS]name[ARGS]{json}` segments from the visible tail.
    let mut text_out = String::new();
    let mut calls = Vec::new();
    let mut cursor = visible.as_str();
    while let Some(tc_pos) = cursor.find("[TOOL_CALLS]") {
        text_out.push_str(&cursor[..tc_pos]);
        let after_tc = &cursor[tc_pos + "[TOOL_CALLS]".len()..];
        let Some(args_pos) = after_tc.find("[ARGS]") else {
            text_out.push_str(&cursor[tc_pos..]);
            cursor = "";
            break;
        };
        if let Some(earlier_tc) = after_tc[..args_pos].find("[TOOL_CALLS]") {
            let cut = tc_pos + "[TOOL_CALLS]".len() + earlier_tc;
            text_out.push_str(&cursor[tc_pos..cut]);
            cursor = &cursor[cut..];
            continue;
        }
        let raw_name = after_tc[..args_pos].trim();
        let name = raw_name
            .split("[CALL_ID]")
            .next()
            .unwrap_or(raw_name)
            .trim();
        let after_args = &after_tc[args_pos + "[ARGS]".len()..];
        let trimmed_lead = after_args.len() - after_args.trim_start().len();
        let json_slice = &after_args[trimmed_lead..];
        let valid_name = !name.is_empty()
            && (declared_tools.is_empty() || has_declared_tool(declared_tools, name));
        let mut stream =
            serde_json::Deserializer::from_str(json_slice).into_iter::<serde_json::Value>();
        if valid_name && let Some(Ok(val)) = stream.next() {
            let consumed = trimmed_lead + stream.byte_offset();
            let arguments_json = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_owned());
            let call_idx = calls.len();
            calls.push(ParsedToolCall {
                id: format!("call_oxil_m5_{call_idx}"),
                name: name.to_owned(),
                arguments: val,
                arguments_json,
            });
            cursor = &after_args[consumed..];
        } else {
            let next_tc = after_args.find("[TOOL_CALLS]").unwrap_or(after_args.len());
            text_out.push_str(
                &cursor
                    [tc_pos..tc_pos + "[TOOL_CALLS]".len() + args_pos + "[ARGS]".len() + next_tc],
            );
            cursor = &after_args[next_tc..];
        }
    }
    text_out.push_str(cursor);

    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };
    (reasoning, text_out, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mistral5_think_and_tool_calls() {
        let raw = r#"[THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}"#;
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"get_weather"}})];
        let (think, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(think.as_deref(), Some("Need weather."));
        assert_eq!(text, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_json, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn parses_tool_calls_with_literal_tag_in_args_prose_and_trailing_text() {
        let raw = r#"Mentioning [TOOL_CALLS] in prose before [TOOL_CALLS]write_file[ARGS]{"body":"contains [TOOL_CALLS] literal"} trailing note."#;
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"write_file"}})];
        let (think, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(think, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(
            calls[0].arguments_json,
            r#"{"body":"contains [TOOL_CALLS] literal"}"#
        );
        assert_eq!(
            text,
            "Mentioning [TOOL_CALLS] in prose before  trailing note."
        );
    }
}
