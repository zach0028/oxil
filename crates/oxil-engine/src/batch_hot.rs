//! Multi-agent continuous batching helpers:
//! 1. `HotSessionPool` Checkout/Return inside `BatchScheduler` (eliminates `100% miss="batch"`
//!    multi-minute recomputes when `B >= 2` concurrent agents share the server).
//! 2. Decode-First context-aware prefill micro-chunk budgets & decode-burst interleaving (prevents
//!    long-context prefill chunks from starving active decoding streams down to `< 1 tok/s`).
//! 3. Warm `DFlashKvRing` handoff & conservative cold-batch `accept_ema` seeding.

use std::sync::atomic::Ordering;

use oxil_backend::{ComputeBackend, TokenId};
use oxil_kv::ChunkReuseMode;
use oxil_models::{ChunkedPrefillDone, ChunkedPrefillDriver, DFlashKvRing, Qwen4Tokenizer};

use crate::batch_slot::{ActiveSlot, finalize_slot};
use crate::batch_spec::sync_or_init_dflash_ring;
use crate::decode_dispatch::run_decode_loop_yieldable;
use crate::hot_pool::PoolDecision;
use crate::hot_prefill::planned_ssd_prefix_tokens;
use crate::runtime::WorkerRuntime;
use crate::telemetry::CacheSummary;
use crate::types::{EngineError, GenerationEvent};
use crate::worker::WorkerJob;

/// Number of decode steps executed per prefill micro-chunk while at least one stream is decoding
/// and another stream is still prefilling (keeps multi-agent ITL smooth at 10-25 tok/s).
pub(crate) const DECODE_BURST_WHILE_PREFILLING: usize = 4;

/// Metadata carried on [`crate::batch_slot::InflightPrefill`] from `HotSessionPool` checkout.
pub(crate) struct BatchHotMeta {
    pub(crate) dflash_ring: Option<DFlashKvRing>,
    pub(crate) hot_hit: bool,
    pub(crate) parked_hot: bool,
    pub(crate) hot_rewind_tokens: usize,
    pub(crate) hot_miss_reason: &'static str,
    pub(crate) diverged_at: Option<usize>,
}

impl Default for BatchHotMeta {
    fn default() -> Self {
        Self {
            dflash_ring: None,
            hot_hit: false,
            parked_hot: false,
            hot_rewind_tokens: 0,
            hot_miss_reason: "batch",
            diverged_at: None,
        }
    }
}

/// Runs `f` with `store`'s per-request SSD admission gate bound to `(prompt_tokens, !parked_side)`
/// and always restores `set_ssd_record_allowed(true)` on exit (even if `f` returns `Err`).
pub(crate) fn with_scoped_ssd_gate<T>(
    store: &mut oxil_kv::HypicStore,
    prompt_tokens: usize,
    parked_side: bool,
    f: impl FnOnce(&mut oxil_kv::HypicStore) -> T,
) -> T {
    store.begin_request(prompt_tokens);
    store.set_ssd_record_allowed(!parked_side);
    let out = f(store);
    store.set_ssd_record_allowed(true);
    out
}

/// Attempts to check out a live or checkpoint-rewound `HotSession` from `rt.hot_pool` for a
/// batched text request, returning a resumable [`ChunkedPrefillDriver`] positioned at `matched`
/// plus preserved [`DFlashKvRing`] and telemetry metadata. Falls back cleanly to standard
/// `ChunkedPrefillDriver::start` on a miss.
pub(crate) fn start_batched_text_driver(
    rt: &mut WorkerRuntime,
    chunks: Vec<Vec<TokenId>>,
    flat_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<(ChunkedPrefillDriver, BatchHotMeta), EngineError> {
    let chunk_refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
    let ssd_prefix_tokens = planned_ssd_prefix_tokens(&rt.store, &rt.cache_namespace, &chunk_refs);

    match rt.hot_pool.decide(flat_tokens, ssd_prefix_tokens) {
        PoolDecision::HotLive { slot_idx } => {
            let hot = rt.hot_pool.take_slot(slot_idx);
            let matched = hot.live_tokens.len();
            if matched > 0 && matched < flat_tokens.len() && hot.cache.offset() == matched {
                let driver =
                    with_scoped_ssd_gate(&mut rt.store, flat_tokens.len(), false, |store| {
                        ChunkedPrefillDriver::start_from_hot_cache(
                            &rt.model,
                            &rt.backend,
                            &rt.cache_namespace,
                            chunks,
                            matched,
                            hot.cache,
                            store,
                            rt.kv_mode,
                            max_tokens,
                            "hot_live",
                        )
                    })?;
                return Ok((
                    driver,
                    BatchHotMeta {
                        dflash_ring: hot.dflash_ring,
                        hot_hit: true,
                        parked_hot: false,
                        hot_rewind_tokens: 0,
                        hot_miss_reason: "none",
                        diverged_at: None,
                    },
                ));
            }
            // Defensively re-insert if boundary invariants changed unexpectedly.
            rt.hot_pool.push_mru(hot);
        }
        PoolDecision::HotRewind {
            slot_idx,
            cp_idx,
            diverged_at: lcp,
        } => {
            let mut hot = rt.hot_pool.take_slot(slot_idx);
            let matched = hot.checkpoints[cp_idx].token_len;
            let rewind_tokens = hot.live_tokens.len().saturating_sub(matched);
            hot.cache.restore_hot(&hot.checkpoints[cp_idx].snap);
            if let (Some(ring), Some(df_snap)) = (
                hot.dflash_ring.as_mut(),
                hot.checkpoints[cp_idx].dflash_snap.as_ref(),
            ) {
                ring.restore(df_snap);
            }
            if matched > 0 && matched < flat_tokens.len() && hot.cache.offset() == matched {
                let driver =
                    with_scoped_ssd_gate(&mut rt.store, flat_tokens.len(), false, |store| {
                        ChunkedPrefillDriver::start_from_hot_cache(
                            &rt.model,
                            &rt.backend,
                            &rt.cache_namespace,
                            chunks,
                            matched,
                            hot.cache,
                            store,
                            rt.kv_mode,
                            max_tokens,
                            "hot_rewind",
                        )
                    })?;
                return Ok((
                    driver,
                    BatchHotMeta {
                        dflash_ring: hot.dflash_ring,
                        hot_hit: true,
                        parked_hot: false,
                        hot_rewind_tokens: rewind_tokens,
                        hot_miss_reason: "none",
                        diverged_at: Some(lcp),
                    },
                ));
            }
            rt.hot_pool.push_mru(hot);
        }
        PoolDecision::Miss {
            diverged_at,
            parked_side,
            reason,
        } => {
            // Only shed cold slots when this isn't an ephemeral parked side-call.
            if !parked_side {
                oxil_backend::oxil_metal::clear_transient_residency();
                if rt
                    .hot_pool
                    .evict_for_new_slot(flat_tokens.len(), rt.kv_mode)
                {
                    rt.backend.clear_cache();
                }
            }
            let driver =
                with_scoped_ssd_gate(&mut rt.store, flat_tokens.len(), parked_side, |store| {
                    ChunkedPrefillDriver::start(
                        &rt.model,
                        &rt.backend,
                        &rt.cache_namespace,
                        chunks,
                        store,
                        rt.kv_mode,
                        max_tokens,
                    )
                })?;
            return Ok((
                driver,
                BatchHotMeta {
                    dflash_ring: None,
                    hot_hit: false,
                    parked_hot: parked_side,
                    hot_rewind_tokens: 0,
                    hot_miss_reason: reason,
                    diverged_at,
                },
            ));
        }
    }

    let driver = with_scoped_ssd_gate(&mut rt.store, flat_tokens.len(), false, |store| {
        ChunkedPrefillDriver::start(
            &rt.model,
            &rt.backend,
            &rt.cache_namespace,
            chunks,
            store,
            rt.kv_mode,
            max_tokens,
        )
    })?;
    Ok((driver, BatchHotMeta::default()))
}

/// Builds accurate [`CacheSummary`] and synchronized warm [`DFlashKvRing`] + initial `accept_ema`
/// when a batched prefill graduates to an active decode slot.
pub(crate) fn build_batched_slot_cache_state(
    rt: &WorkerRuntime,
    meta: BatchHotMeta,
    done: &ChunkedPrefillDone,
    prompt_tokens: usize,
    temperature: f32,
) -> (CacheSummary, Option<DFlashKvRing>, f32) {
    let summary = CacheSummary {
        prompt_tokens,
        prefix_reused: done.report.prefix_reused_tokens,
        stitched: done.report.stitched_tokens,
        recomputed: done.report.recomputed_tokens,
        ssd_hydrated: done.ssd_hydrated_chunks,
        ssd_recorded: done.ssd_recorded_chunks,
        ssd_total_bytes: rt.store.ssd_bytes_approx(),
        hot_hit: meta.hot_hit,
        parked_hot: meta.parked_hot,
        hot_rewind_tokens: meta.hot_rewind_tokens,
        hot_checkpoints: 0,
        cache_mode: done.cache_mode,
        hot_miss_reason: meta.hot_miss_reason,
        diverged_at: meta.diverged_at,
    };
    let ring = sync_or_init_dflash_ring(rt.dflash.as_ref(), meta.dflash_ring, prompt_tokens);
    // Cold unprimed DFlash rings under high temperature start near the B>=3 cutoff so low-acceptance
    // multi-agent turns throttle back to pure L=1 batched decode within 1-2 steps instead of burning
    // 10+ steps of 120ms speculative verify overhead.
    let init_ema = if meta.hot_hit || temperature <= 0.5 {
        3.0
    } else {
        1.9
    };
    (summary, ring, init_ema)
}

/// Scales the per-tick prefill sub-chunk budget when active decoding streams are running so
/// 64K-100K+ context prefills never stall active peer agents for multiple seconds per token.
#[must_use]
pub(crate) const fn decode_first_prefill_budget(
    base_budget: usize,
    active_count: usize,
    prefill_ctx_tokens: usize,
) -> usize {
    if active_count == 0 {
        return base_budget;
    }
    let ctx_cap = if prefill_ctx_tokens >= 64_000 {
        128
    } else if prefill_ctx_tokens >= 24_000 {
        256
    } else if prefill_ctx_tokens >= 8_000 {
        512
    } else {
        base_budget
    };
    if ctx_cap < base_budget {
        ctx_cap
    } else {
        base_budget
    }
}

/// Returns the total tokens matching exact chunk prefix boundaries in `rt.store`.
pub(crate) fn exact_cached_prefix(rt: &WorkerRuntime, chunks: &[Vec<TokenId>]) -> usize {
    if chunks.is_empty() {
        return 0;
    }
    let refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
    rt.store
        .plan(&rt.cache_namespace, &refs)
        .iter()
        .take_while(|p| p.mode == ChunkReuseMode::ExactPrefixBoundary)
        .map(|p| p.token_len)
        .sum()
}

/// Estimates prompt length in tokens from UTF-8 character counts before tokenization.
pub(crate) fn rough_prompt_tokens_estimate(job: &WorkerJob, max_ctx: usize) -> usize {
    let chars: usize = job
        .req
        .messages
        .iter()
        .map(|m| m.content.len() + m.reasoning_content.as_deref().map_or(0, str::len))
        .sum();
    (chars / 3).saturating_add(64).min(max_ctx)
}

/// Checks for premature bare EOS on tool turns or `<think>` repetition loops on a batched slot,
/// substituting a recovery bridge (`</think>` or `\n`) with zero KV rollback.
pub(crate) fn try_recover_batched_token(
    tokenizer: &Qwen4Tokenizer,
    slot: &mut ActiveSlot,
    sampled: TokenId,
) -> Option<bool> {
    if !slot.job.req.tools.is_empty()
        && tokenizer.is_eos(sampled)
        && !slot.emitter.has_visible_output_or_tool()
        && !slot.did_empty_eos_recovery
        && slot.remaining_tokens() > 1
    {
        slot.did_empty_eos_recovery = true;
        slot.sampler.unrecord_token(sampled);
        let bridge = if slot.emitter.is_in_think() {
            tokenizer.think_close_id()
        } else {
            tokenizer.encode_segment("\n", false).first().copied()
        };
        if let Some(emit_tok) = bridge {
            slot.exclude_eos_next_step = true;
            tracing::warn!(
                req_id = slot.job.req.id.0,
                was_in_think = slot.emitter.is_in_think(),
                "recovered from premature empty EOS on batched tool-enabled turn"
            );
            slot.sampler.record_external_token(emit_tok);
            slot.next_input_token = emit_tok;
            let keep = slot.emitter.push_token(tokenizer, emit_tok);
            return Some(keep && slot.remaining_tokens() > 0);
        }
    }

    if slot
        .think_loop_guard
        .observe(sampled, slot.emitter.is_in_think())
        && slot.remaining_tokens() > 1
        && let Some(close_tok) = tokenizer.think_close_id()
    {
        slot.sampler.unrecord_token(sampled);
        slot.sampler.record_external_token(close_tok);
        slot.next_input_token = close_tok;
        tracing::warn!(
            req_id = slot.job.req.id.0,
            completion_tokens = slot.emitter.completion_tokens,
            "recovered from <think> repetition loop on batched turn"
        );
        return Some(slot.emitter.push_token(tokenizer, close_tok) && slot.remaining_tokens() > 0);
    }

    None
}

/// Runs a lone active batch slot on the fast `B == 1` `DFlash2` yieldable loop, preserving
/// `<think>` repetition-loop protection and clean re-promotion if a concurrent peer arrives.
pub(crate) fn run_demoted_dflash_slot(
    rt: &mut WorkerRuntime,
    mut slot: ActiveSlot,
) -> Option<ActiveSlot> {
    let df = rt.dflash.as_ref()?;
    let mut ring = crate::batch_spec::take_synced_dflash_ring(
        df,
        slot.dflash_ring.take(),
        slot.committed_tokens.len(),
    );
    slot.pending_draft.clear();
    let mut sampling = slot.job.req.sampling.clone();
    sampling.seed = Some(slot.sampler.rng_state());
    let (rem, can_batch, cancel) = (
        slot.remaining_tokens(),
        rt.max_batch_size > 1,
        slot.job.req.cancel.clone(),
    );
    let mut think_loop_hit = false;
    let res = run_decode_loop_yieldable(
        &rt.backend,
        &rt.model,
        Some(df),
        Some(&mut ring),
        None,
        None,
        &mut slot.cache,
        &sampling,
        &mut slot.sampler,
        slot.next_input_token,
        None,
        rem,
        &mut slot.committed_tokens,
        |tok| {
            let keep = slot.emitter.push_token(&rt.tokenizer, tok);
            if keep
                && slot
                    .think_loop_guard
                    .observe(tok, slot.emitter.is_in_think())
            {
                think_loop_hit = true;
                return false;
            }
            keep
        },
        || cancel.is_cancelled(),
        || can_batch && rt.pending_chats.load(Ordering::Acquire) > 0,
    );
    oxil_backend::oxil_metal::clear_transient_residency();
    match res {
        Ok(out) => {
            if let Some(s) = out.prng_state {
                slot.sampler.set_rng_state(s);
            }
            if let Some(stats) = out.stats {
                slot.mtp_stats = Some(stats);
            }
            if think_loop_hit
                && slot.remaining_tokens() > 1
                && !slot.is_cancelled()
                && let Some(close_tok) = rt.tokenizer.think_close_id()
            {
                slot.did_empty_eos_recovery = true;
                slot.sampler.record_external_token(close_tok);
                tracing::warn!(
                    req_id = slot.job.req.id.0,
                    "recovered from <think> loop on demoted DFlash2 turn"
                );
                if slot.emitter.push_token(&rt.tokenizer, close_tok) && slot.remaining_tokens() > 0
                {
                    slot.next_input_token = close_tok;
                    drop(ring);
                    return Some(slot);
                }
            }
            if out.yielded
                && slot.remaining_tokens() > 0
                && !slot.is_cancelled()
                && slot.emitter.finish_reason.is_none()
            {
                slot.next_input_token = out.next_input_token;
                slot.dflash_ring = Some(ring);
                return Some(slot);
            }
            drop(ring);
            finalize_slot(rt, slot, false);
            None
        }
        Err(err) => {
            drop(ring);
            let tx = slot.job.events_tx;
            drop(slot.cache);
            drop(slot.active_guard);
            drop(slot.inflight_guard);
            let _ = tx.send(GenerationEvent::Error(err));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig, SsdWriteConfig, SsdWritePolicy};

    use super::{decode_first_prefill_budget, with_scoped_ssd_gate};

    #[test]
    fn decode_first_budget_tapers_with_context_only_when_peers_are_decoding() {
        // Idle batch (no active decode peers): full prefill throughput preserved.
        assert_eq!(decode_first_prefill_budget(2_048, 0, 100_000), 2_048);
        assert_eq!(decode_first_prefill_budget(1_024, 0, 100_000), 1_024);

        // Active decode peers present: progressively taper chunk size with context length.
        assert_eq!(decode_first_prefill_budget(1_024, 3, 2_000), 1_024);
        assert_eq!(decode_first_prefill_budget(1_024, 3, 12_000), 512);
        assert_eq!(decode_first_prefill_budget(1_024, 3, 40_000), 256);
        assert_eq!(decode_first_prefill_budget(1_024, 3, 100_000), 128);
        // Never exceeds tight-memory base budget.
        assert_eq!(decode_first_prefill_budget(512, 2, 2_000), 512);
    }

    #[test]
    fn scoped_ssd_gate_isolates_interleaved_parked_and_long_requests()
    -> Result<(), oxil_kv::KvError> {
        let dir =
            std::env::temp_dir().join(format!("oxil_batch_hot_ssd_gate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store =
            HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
        store.set_write_config(SsdWriteConfig {
            policy: SsdWritePolicy::Always,
            ..SsdWriteConfig::default()
        });

        // Interleaved parked side-call (even if it errors!) must forbid SSD during its scope
        // and restore `record_allowed = true` immediately on exit.
        let side_res: Result<(), ()> = with_scoped_ssd_gate(&mut store, 24_000, true, |s| {
            assert!(!s.records_to_ssd(), "parked side call must not admit SSD");
            Err(())
        });
        assert!(side_res.is_err());

        // Short prompt (< 16K) interleaved between sub-chunks must not admit SSD...
        with_scoped_ssd_gate(&mut store, 2_048, false, |s| {
            assert!(!s.records_to_ssd(), "short prompt below threshold");
        });

        // ...while the concurrent long prompt (>= 16K) keeps full SSD admission on every step!
        with_scoped_ssd_gate(&mut store, 24_000, false, |s| {
            assert!(
                s.records_to_ssd(),
                "long prompt must retain SSD admission after interleaved parked/short peers"
            );
        });

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
