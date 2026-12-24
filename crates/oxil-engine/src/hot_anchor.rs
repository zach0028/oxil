//! Routing metadata kept beside each pooled session: visual content identity and the two rewind
//! anchors (last prompt end, last user turn) that the checkpoint ring never drops first.

use oxil_backend::TokenId;
use oxil_models::{ChatMessage, ChatRole};

use crate::hot_prefill::HotCheckpoint;

/// Token position and content hash of every visual span in a prompt (empty for text).
///
/// All image pads share one token id, so token equality alone cannot tell two images apart.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MediaSpans(pub(crate) Vec<(usize, u64)>);

impl MediaSpans {
    /// First token position at which the visual content of two prompts differs.
    pub(crate) fn first_mismatch(&self, other: &Self) -> Option<usize> {
        let same = self
            .0
            .iter()
            .zip(&other.0)
            .take_while(|(a, b)| a == b)
            .count();
        let mine = self.0.get(same);
        mine.into_iter().chain(other.0.get(same)).map(|s| s.0).min()
    }
}

/// Routing metadata stored beside each pooled [`HotSession`].
///
/// `prompt_end` and `user_anchor` are the two rewind anchors that survive a client dropping
/// `<think>` blocks from its history.
#[derive(Debug, Clone, Default)]
pub(crate) struct SlotMeta {
    pub(crate) media: MediaSpans,
    /// Length of the last prompt prefilled into this session (`0` = unknown).
    pub(crate) prompt_end: usize,
    /// Length of the last prompt that ended in a user message (`0` = none). Survives tool loops
    /// so a later `<think>`-stripping turn still has an anchor to rewind to.
    pub(crate) user_anchor: usize,
}

pub(crate) fn ends_with_user_turn(messages: &[ChatMessage]) -> bool {
    messages
        .last()
        .is_some_and(|m| matches!(m.role, ChatRole::User))
}

/// Routing metadata of a turn that resumed `matched` tokens of a session carrying `prior`. The
/// user anchor stays pinned across tool turns while the history under it is unchanged.
pub(crate) fn turn_meta(
    prior: &SlotMeta,
    media: MediaSpans,
    prompt_len: usize,
    matched: usize,
    user_turn: bool,
) -> SlotMeta {
    let user_anchor = if user_turn {
        prompt_len
    } else if prior.user_anchor <= matched {
        prior.user_anchor
    } else {
        0
    };
    SlotMeta {
        media,
        prompt_end: prompt_len,
        user_anchor,
    }
}

/// Enforces the checkpoint ring size, keeping the live end, `prompt_end`, the pinned user anchor,
/// and then the longest remaining checkpoints.
pub(crate) fn retain_checkpoints(
    checkpoints: &mut Vec<HotCheckpoint>,
    live_len: usize,
    meta: &SlotMeta,
    max_checkpoints: usize,
) {
    checkpoints.sort_by_key(|c| c.token_len);
    let rank = |len: usize| {
        if len == live_len {
            3
        } else if len == meta.prompt_end {
            2
        } else {
            u8::from(len == meta.user_anchor)
        }
    };
    while checkpoints.len() > max_checkpoints.max(1) {
        let victim = checkpoints
            .iter()
            .enumerate()
            .min_by_key(|(_, c)| (rank(c.token_len), c.token_len))
            .map_or(0, |(i, _)| i);
        checkpoints.remove(victim);
    }
}

/// Length of the leading system turn, assuming `tokens[0]` opens every turn (`<|im_start|>`).
pub(crate) fn head_len(tokens: &[TokenId]) -> usize {
    tokens.first().map_or(0, |open| {
        tokens
            .iter()
            .skip(1)
            .position(|t| t == open)
            .map_or(0, |p| p + 1)
    })
}
