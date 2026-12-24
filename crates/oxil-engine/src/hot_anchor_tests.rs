//! Visual-content matching, fork guarding and dual-anchor `<think>`-stripping tests.

use oxil_backend::TokenId;
use oxil_models::{ChatMessage, ChatRole, Qwen4Cache};

use super::{HotSessionPool, PoolDecision};
use crate::hot_anchor::{MediaSpans, SlotMeta, ends_with_user_turn, retain_checkpoints, turn_meta};
use crate::hot_prefill::{HotCheckpoint, HotSession, push_checkpoint};

fn tokens(ids: &[u32]) -> Vec<TokenId> {
    ids.iter().map(|&i| TokenId(i)).collect()
}

fn checkpoints(lens: &[usize]) -> Vec<HotCheckpoint> {
    lens.iter()
        .map(|&token_len| HotCheckpoint {
            token_len,
            snap: Qwen4Cache { layers: Vec::new() }.snapshot_hot(),
            mtp_snap: None,
            dflash_snap: None,
        })
        .collect()
}

fn lens(cps: &[HotCheckpoint]) -> Vec<usize> {
    cps.iter().map(|c| c.token_len).collect()
}

fn session(live: &[u32], cps: &[usize]) -> HotSession {
    HotSession {
        cache: Qwen4Cache { layers: Vec::new() },
        mtp_state: None,
        dflash_ring: None,
        live_tokens: tokens(live),
        checkpoints: checkpoints(cps),
    }
}

#[test]
fn different_same_size_images_never_match() {
    // 7 = image pad: both chats tokenize identically around different pixels.
    let live = [9, 1, 9, 2, 7, 7, 7, 3, 4];
    let incoming = tokens(&[9, 1, 9, 2, 7, 7, 7, 3, 4, 5]);
    let cat = MediaSpans(vec![(4, 0xCA7)]);
    let dog = MediaSpans(vec![(4, 0xD06)]);
    let mut pool = HotSessionPool::with_limits(1 << 30, 1, 4);
    pool.push_mru_with(
        session(&live, &[8, 9]),
        SlotMeta {
            media: cat.clone(),
            ..SlotMeta::default()
        },
    );
    assert_eq!(
        pool.decide(&incoming, 0, &cat),
        PoolDecision::HotLive { slot_idx: 0 }
    );
    for other in [dog, MediaSpans::default()] {
        assert!(matches!(
            pool.decide(&incoming, 0, &other),
            PoolDecision::Miss { .. }
        ));
        assert_eq!(pool.matching_slot(&incoming, &other), None);
    }
    // A new image appended after the live region keeps the incremental splice.
    let extended = MediaSpans(vec![(4, 0xCA7), (9, 0xD06)]);
    assert_eq!(
        pool.decide(&incoming, 0, &extended),
        PoolDecision::HotLive { slot_idx: 0 }
    );
}

#[test]
fn system_prompt_only_overlap_forks_into_the_free_slot() {
    let live = [9, 1, 1, 9, 2, 2];
    let other_chat = tokens(&[9, 1, 1, 9, 5, 5, 5]);
    let text = MediaSpans::default();
    let mut pool = HotSessionPool::with_limits(1 << 30, 2, 4);
    pool.push_mru(session(&live, &[3, 6]));
    assert!(matches!(
        pool.decide(&other_chat, 0, &text),
        PoolDecision::Miss {
            reason: "fork_new_slot",
            ..
        }
    ));
    pool.push_mru(session(&[9, 8], &[2]));
    assert!(matches!(
        pool.decide(&other_chat, 0, &text),
        PoolDecision::HotRewind { slot_idx: 0, .. }
    ));
}

#[test]
fn ring_keeps_end_prompt_end_and_user_anchor() {
    let meta = SlotMeta {
        prompt_end: 500,
        user_anchor: 100,
        ..SlotMeta::default()
    };
    let mut cps = checkpoints(&[50, 100, 300, 400, 500, 600]);
    retain_checkpoints(&mut cps, 600, &meta, 4);
    assert_eq!(lens(&cps), [100, 400, 500, 600]);
    retain_checkpoints(&mut cps, 600, &meta, 2);
    assert_eq!(lens(&cps), [500, 600]);
}

#[test]
fn soft_trim_keeps_the_newest_prompt_end_and_eviction_spares_the_mru() {
    let meta = SlotMeta {
        prompt_end: 3,
        ..SlotMeta::default()
    };
    let mut pool = HotSessionPool::with_limits(1 << 30, 2, 4);
    pool.push_mru_with(session(&[1, 2, 3, 4], &[2, 3, 4]), meta.clone());
    pool.push_mru_with(session(&[5, 6, 7, 8], &[2, 3, 4]), meta);
    assert_eq!(pool.trim_checkpoints(false), 3);
    assert!(pool.evict_one_lru(true));
    assert!(!pool.evict_one_lru(true));
    let (kept, meta) = pool.take_slot(0);
    assert_eq!(lens(&kept.checkpoints), [3, 4]);
    assert_eq!(meta.prompt_end, 3);
}

#[test]
fn user_anchor_is_pinned_across_tool_turns_and_dropped_by_edits_below_it() {
    let text = MediaSpans::default;
    let user = turn_meta(&SlotMeta::default(), text(), 100, 0, true);
    assert_eq!((user.prompt_end, user.user_anchor), (100, 100));
    let tool = turn_meta(&user, text(), 180, 140, false);
    assert_eq!((tool.prompt_end, tool.user_anchor), (180, 100));
    let edited = turn_meta(&tool, text(), 90, 60, false);
    assert_eq!(edited.user_anchor, 0);
    let msg = |role| ChatMessage::text(role, "x");
    assert!(ends_with_user_turn(&[msg(ChatRole::User)]));
    assert!(!ends_with_user_turn(&[
        msg(ChatRole::User),
        msg(ChatRole::Tool)
    ]));
}

/// Five tool steps, then a follow-up whose history lost every `<think>` block: the history
/// first differs right after the user message's generation prompt.
#[test]
fn think_stripped_follow_up_after_a_tool_loop_hits_the_user_anchor() {
    let cache = Qwen4Cache { layers: Vec::new() };
    let mut meta = SlotMeta::default();
    let mut checkpoints: Vec<HotCheckpoint> = Vec::new();
    let (mut matched, mut len) = (0, 0);
    for step in 0..6 {
        let prompt_end = 100 + step * 50;
        meta = turn_meta(&meta, MediaSpans::default(), prompt_end, matched, step == 0);
        len = prompt_end + 30;
        for at in [prompt_end, len] {
            push_checkpoint(&mut checkpoints, at, cache.snapshot_hot(), None, None);
        }
        retain_checkpoints(&mut checkpoints, len, &meta, 4);
        matched = len;
    }
    let live: Vec<TokenId> = (0..).map(TokenId).take(len).collect();
    let mut stripped = live[..100].to_vec();
    stripped.extend((0..300).map(|i| TokenId(10_000 + i)));
    let mut pool = HotSessionPool::with_limits(1 << 30, 1, 4);
    pool.push_mru_with(
        HotSession {
            cache: Qwen4Cache { layers: Vec::new() },
            mtp_state: None,
            dflash_ring: None,
            live_tokens: live,
            checkpoints,
        },
        meta,
    );
    let decision = pool.decide(&stripped, 0, &MediaSpans::default());
    assert!(
        matches!(decision, PoolDecision::HotRewind { .. }),
        "{decision:?}"
    );
    if let PoolDecision::HotRewind { cp_idx, .. } = decision {
        assert_eq!(pool.take_slot(0).0.checkpoints[cp_idx].token_len, 100);
    }
}
