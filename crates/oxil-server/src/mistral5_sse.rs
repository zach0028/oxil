//! Incremental `O(1)`-per-token SSE tag parser (`[THINK]`/`[/THINK]`/`[TOOL_CALLS]`)
//! and partial-suffix boundary helper for Mistral 5 (`NemoChonk`).

/// Returns the byte length of `s` guaranteed not to cut a trailing prefix of `tag`.
pub(crate) fn safe_prefix_before_tag(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let start = s.len() - k;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return start;
        }
    }
    s.len()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum M5SsePhase {
    Start,
    InThink,
    Content,
    BufferingTools,
}

pub(crate) type SseTextDelta = (Option<String>, Option<String>);

/// Incremental `O(1)`-per-token SSE parser for `[THINK]`/`[/THINK]` and `[TOOL_CALLS]`.
pub(crate) struct Mistral5SseParser {
    phase: M5SsePhase,
    has_tools: bool,
    buf: String,
}

impl Mistral5SseParser {
    pub(crate) const fn new(has_tools: bool) -> Self {
        Self {
            phase: M5SsePhase::Start,
            has_tools,
            buf: String::new(),
        }
    }

    pub(crate) fn push_text(&mut self, piece: &str) -> Vec<SseTextDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.phase {
                M5SsePhase::Start => {
                    if self.buf.starts_with("[THINK]") {
                        self.buf.drain(.."[THINK]".len());
                        self.phase = M5SsePhase::InThink;
                    } else if !"[THINK]".starts_with(&self.buf) {
                        self.phase = M5SsePhase::Content;
                    } else {
                        break;
                    }
                }
                M5SsePhase::InThink => {
                    if let Some(close_idx) = self.buf.find("[/THINK]") {
                        if close_idx > 0 {
                            out.push((None, Some(self.buf[..close_idx].to_owned())));
                        }
                        self.buf.drain(..close_idx + "[/THINK]".len());
                        self.phase = M5SsePhase::Content;
                    } else {
                        let safe = safe_prefix_before_tag(&self.buf, "[/THINK]");
                        if safe > 0 {
                            let chunk = self.buf[..safe].to_owned();
                            self.buf.drain(..safe);
                            out.push((None, Some(chunk)));
                        }
                        break;
                    }
                }
                M5SsePhase::Content => {
                    if self.has_tools {
                        if let Some(tc_idx) = self.buf.find("[TOOL_CALLS]") {
                            if tc_idx > 0 {
                                out.push((Some(self.buf[..tc_idx].to_owned()), None));
                                self.buf.drain(..tc_idx);
                            }
                            self.phase = M5SsePhase::BufferingTools;
                            break;
                        }
                        let safe = safe_prefix_before_tag(&self.buf, "[TOOL_CALLS]");
                        if safe > 0 {
                            let chunk = self.buf[..safe].to_owned();
                            self.buf.drain(..safe);
                            out.push((Some(chunk), None));
                        }
                    } else if !self.buf.is_empty() {
                        out.push((Some(std::mem::take(&mut self.buf)), None));
                    }
                    break;
                }
                M5SsePhase::BufferingTools => break,
            }
        }
        out
    }

    pub(crate) fn finish(mut self) -> (Vec<SseTextDelta>, Option<String>) {
        let mut out = Vec::new();
        match self.phase {
            M5SsePhase::Start | M5SsePhase::Content => {
                if !self.buf.is_empty() {
                    out.push((Some(std::mem::take(&mut self.buf)), None));
                }
                (out, None)
            }
            M5SsePhase::InThink => {
                if !self.buf.is_empty() {
                    out.push((None, Some(std::mem::take(&mut self.buf))));
                }
                (out, None)
            }
            M5SsePhase::BufferingTools => (out, Some(self.buf)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_models::{Utf8StreamDecoder, parse_mistral5_completion};
    use serde_json::json;

    #[test]
    fn sse_parser_handles_split_utf8_emoji_think_tags_and_tool_calls() {
        let mut dec = Utf8StreamDecoder::new();
        let mut parser = Mistral5SseParser::new(true);
        let raw = "[THI\
                   NK]Check 🚀 café[/THI\
                   NK]Done 🎉[TOOL_CA\
                   LLS]read_file[ARGS]{\"path\":\"a.rs\"}";
        let bytes = raw.as_bytes();
        let mut think = String::new();
        let mut content = String::new();
        for &b in bytes {
            let s = dec.push_bytes(&[b]);
            for (c, r) in parser.push_text(&s) {
                if let Some(cs) = c {
                    content.push_str(&cs);
                }
                if let Some(rs) = r {
                    think.push_str(&rs);
                }
            }
        }
        let rem = dec.finish();
        for (c, r) in parser.push_text(&rem) {
            if let Some(cs) = c {
                content.push_str(&cs);
            }
            if let Some(rs) = r {
                think.push_str(&rs);
            }
        }
        let (flushed, raw_tc) = parser.finish();
        for (c, r) in flushed {
            if let Some(cs) = c {
                content.push_str(&cs);
            }
            if let Some(rs) = r {
                think.push_str(&rs);
            }
        }
        assert_eq!(think, "Check 🚀 café");
        assert_eq!(content, "Done 🎉");
        let tools = vec![json!({"type":"function","function":{"name":"read_file"}})];
        let (_, extra, calls) = parse_mistral5_completion(&raw_tc.unwrap_or_default(), &tools);
        assert_eq!(extra, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, r#"{"path":"a.rs"}"#);
    }

    #[test]
    fn sse_parser_flushes_partial_tag_prefix_at_eof() {
        let mut parser = Mistral5SseParser::new(false);
        let emitted = parser.push_text("[THI");
        assert_eq!(emitted, Vec::<SseTextDelta>::new());
        let (flushed, raw_tc) = parser.finish();
        assert!(raw_tc.is_none());
        assert_eq!(flushed, vec![(Some("[THI".to_owned()), None)]);
    }
}
