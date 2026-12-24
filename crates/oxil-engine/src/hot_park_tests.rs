//! Batched hot-pool park/read round trips and copy-on-write anchor handling.

use oxil_backend::{MlxBackend, TokenId, require_metal_backend};
use oxil_models::{AttentionLayerCache, KvQuantMode, LayerCache, Qwen4Cache};

use super::{ParkState, PoolTake, park_batch_slot, take_warm};
use crate::hot_anchor::MediaSpans;
use crate::hot_pool::HotSessionPool;

type Res = Result<(), Box<dyn std::error::Error>>;

fn cache_at(offset: usize) -> Qwen4Cache {
    let layer = AttentionLayerCache {
        offset,
        ..AttentionLayerCache::default()
    };
    Qwen4Cache {
        layers: vec![LayerCache::Attention(layer)],
    }
}

fn tokens(range: std::ops::Range<u32>) -> Vec<TokenId> {
    range.map(TokenId).collect()
}

/// A stream that prefilled `prompt_len` tokens and then decoded up to `len`.
fn decoded(prompt_len: usize, len: usize, user_turn: bool) -> (Qwen4Cache, ParkState) {
    let mut cache = cache_at(prompt_len);
    let mut park = ParkState::default();
    park.seal(&cache, prompt_len, 0, MediaSpans::default(), user_turn);
    if let Some(LayerCache::Attention(a)) = cache.layers.first_mut() {
        a.offset = len;
    }
    (cache, park)
}

fn take(backend: &MlxBackend, pool: &mut HotSessionPool, incoming: &[TokenId]) -> PoolTake {
    let kv = KvQuantMode::Bf16;
    take_warm(backend, pool, incoming, 0, &MediaSpans::default(), kv)
}

#[test]
fn parked_batch_stream_resumes_live_then_rewinds_to_its_prompt_anchor() -> Res {
    let backend = require_metal_backend!();
    let mut pool = HotSessionPool::with_limits(1 << 30, 2, 4);
    let (cache, park) = decoded(1_000, 1_900, true);
    let live = tokens(0..1_900);
    assert!(park_batch_slot(
        &backend,
        &mut pool,
        cache,
        live.clone(),
        park,
        false
    )?);

    // Verbatim history: the whole reply is resumed.
    let mut next = live.clone();
    next.extend(tokens(5_000..5_010));
    let PoolTake::Hit(warm) = take(&backend, &mut pool, &next) else {
        return Err("expected a live hit".into());
    };
    assert_eq!((warm.cache_mode, warm.matched), ("hot_live", 1_900));
    assert_eq!(warm.hot.cache.offset(), 1_900);
    assert_eq!(pool.slot_count(), 0, "a claimed session leaves the pool");

    let (cache, park) = decoded(1_000, 1_900, true);
    assert!(park_batch_slot(
        &backend, &mut pool, cache, live, park, false
    )?);
    // The client dropped the reply's `<think>` block: history diverges at the prompt end.
    let mut stripped = tokens(0..1_000);
    stripped.extend(tokens(7_000..7_300));
    let PoolTake::Hit(warm) = take(&backend, &mut pool, &stripped) else {
        return Err("expected a rewind".into());
    };
    assert_eq!((warm.cache_mode, warm.matched), ("hot_rewind", 1_000));
    assert_eq!((warm.rewind_tokens, warm.hot.cache.offset()), (900, 1_000));
    Ok(())
}

#[test]
fn cancelled_or_inconsistent_streams_rewind_and_unanchored_ones_are_dropped() -> Res {
    let backend = require_metal_backend!();
    let mut pool = HotSessionPool::with_limits(1 << 30, 4, 4);
    for (cached, committed, cancelled) in [(1_500, 1_500, true), (1_500, 1_499, false)] {
        let (cache, park) = decoded(1_000, cached, true);
        let toks = tokens(0..committed);
        assert!(park_batch_slot(
            &backend, &mut pool, cache, toks, park, cancelled
        )?);
        let (kept, _) = pool.take_slot(0);
        assert_eq!(
            (kept.cache.offset(), kept.live_tokens.len()),
            (1_000, 1_000)
        );
    }

    // A cold prefill cancelled before it finished has nothing exact to go back to.
    let cold = ParkState::default();
    let toks = tokens(0..100);
    assert!(!park_batch_slot(
        &backend,
        &mut pool,
        cache_at(40),
        toks,
        cold,
        true
    )?);
    // An ephemeral side request is never parked.
    let (cache, mut side) = decoded(100, 100, true);
    side.side = true;
    let toks = tokens(0..100);
    assert!(!park_batch_slot(
        &backend, &mut pool, cache, toks, side, false
    )?);
    assert_eq!(pool.slot_count(), 0);
    Ok(())
}
