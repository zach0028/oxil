//! Hot-pool resume and batch parking. [`take_warm`] is the one place a pooled session is claimed
//! (solo, multimodal, and batch admission alike); [`park_batch_slot`] returns a batch stream to
//! the pool, so continuous batching preserves sessions the way the solo path does.

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_models::{ChunkedPrefillDriver, KvQuantMode, Qwen4Cache};

use crate::hot_anchor::{MediaSpans, SlotMeta, retain_checkpoints, turn_meta};
use crate::hot_pool::{HotSessionPool, PoolDecision};
use crate::hot_prefill::{
    HotCheckpoint, HotSession, PrefillSnap, planned_ssd_prefix_tokens, push_checkpoint, rewind_to,
    should_capture_reply_checkpoint,
};
use crate::runtime::WorkerRuntime;
use crate::types::EngineError;

/// A claimed session, already rewound so its cache holds exactly `matched` prompt tokens.
pub(crate) struct Warm {
    pub(crate) hot: HotSession,
    pub(crate) meta: SlotMeta,
    pub(crate) matched: usize,
    pub(crate) rewind_tokens: usize,
    pub(crate) cache_mode: &'static str,
    pub(crate) diverged_at: Option<usize>,
}

pub(crate) enum PoolTake {
    Hit(Box<Warm>),
    Miss {
        /// Ephemeral side request: must not be parked nor written to SSD.
        side: bool,
        reason: &'static str,
        diverged_at: Option<usize>,
    },
}

/// How an admission was routed, for telemetry.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PoolRoute {
    pub(crate) hot_mode: Option<&'static str>,
    /// Prompt tokens resumed from the pooled session (`0` on a miss).
    pub(crate) matched: usize,
    pub(crate) rewind_tokens: usize,
    pub(crate) miss_reason: &'static str,
    pub(crate) diverged_at: Option<usize>,
}

/// What a batch stream needs to go back into the pool.
#[derive(Default)]
pub(crate) struct ParkState {
    /// Prompt length the `anchor` was taken at.
    pub(crate) prompt_len: usize,
    /// Cache state at `prompt_len` (shares buffers until the next decode step copies them);
    /// `None` for a cold prefill that has not finished.
    pub(crate) anchor: Option<PrefillSnap>,
    pub(crate) prior: Vec<HotCheckpoint>,
    pub(crate) meta: SlotMeta,
    /// Ephemeral side request: never parked.
    pub(crate) side: bool,
}

impl ParkState {
    /// Carries a solo stream's anchors into batching. Drafter snapshots are not carried: a parked
    /// batch session recreates its drafters on resume.
    pub(crate) fn promoted(
        snap: PrefillSnap,
        prior: Vec<HotCheckpoint>,
        meta: SlotMeta,
        side: bool,
        prompt_len: usize,
    ) -> Self {
        Self {
            prompt_len,
            anchor: Some(PrefillSnap {
                cache: snap.cache,
                mtp: None,
                dflash: None,
            }),
            prior,
            meta,
            side,
        }
    }

    /// Anchors the finished prompt, `matched` tokens of which were resumed. `cache` must hold
    /// exactly `prompt_len` tokens. Every Direct Metal decode step copies buffers this snapshot
    /// still references before writing them (`ensure_mutable_metal_buf_batch`).
    pub(crate) fn seal(
        &mut self,
        cache: &Qwen4Cache,
        prompt_len: usize,
        matched: usize,
        media: MediaSpans,
        user_turn: bool,
    ) {
        if self.side {
            return;
        }
        self.meta = turn_meta(&self.meta, media, prompt_len, matched, user_turn);
        self.prompt_len = prompt_len;
        self.anchor = Some(PrefillSnap {
            cache: cache.snapshot_hot(),
            mtp: None,
            dflash: None,
        });
    }
}

/// Claims the pooled session `incoming` continues, or evicts to make room for a new one.
pub(crate) fn take_warm(
    backend: &MlxBackend,
    pool: &mut HotSessionPool,
    incoming: &[TokenId],
    ssd_prefix_tokens: usize,
    media: &MediaSpans,
    kv_mode: KvQuantMode,
) -> PoolTake {
    let (hot, meta, matched, rewind_tokens, cache_mode, diverged_at) =
        match pool.decide(incoming, ssd_prefix_tokens, media) {
            PoolDecision::HotLive { slot_idx } => {
                let (hot, meta) = pool.take_slot(slot_idx);
                let matched = hot.live_tokens.len();
                (hot, meta, matched, 0, "hot_live", None)
            }
            PoolDecision::HotRewind {
                slot_idx,
                cp_idx,
                diverged_at,
            } => {
                let (mut hot, meta) = pool.take_slot(slot_idx);
                let matched = hot.checkpoints[cp_idx].token_len;
                let rewound = hot.live_tokens.len().saturating_sub(matched);
                rewind_to(&mut hot, cp_idx);
                (hot, meta, matched, rewound, "hot_rewind", Some(diverged_at))
            }
            PoolDecision::Miss {
                diverged_at,
                parked_side,
                reason,
            } => {
                // Release Metal 4 transient residency before evicting cached KV/ring buffers.
                oxil_backend::oxil_metal::clear_transient_residency();
                // A visual session takes a free slot so follow-ups about the image hit.
                let side = parked_side && (media.0.is_empty() || !pool.has_free_slot());
                let evicted = if side {
                    pool.evict_lru_for_parked_side(incoming.len(), kv_mode)
                } else {
                    pool.evict_for_new_slot(incoming.len(), kv_mode)
                };
                if evicted {
                    backend.clear_cache();
                }
                return PoolTake::Miss {
                    side,
                    reason,
                    diverged_at,
                };
            }
        };
    if hot.cache.offset() != matched {
        // Fail closed: never prefill on top of a cache whose length disagrees with its tokens.
        tracing::warn!(
            offset = hot.cache.offset(),
            matched,
            "dropping inconsistent hot session"
        );
        return PoolTake::Miss {
            side: false,
            reason: "offset_mismatch",
            diverged_at,
        };
    }
    PoolTake::Hit(Box::new(Warm {
        hot,
        meta,
        matched,
        rewind_tokens,
        cache_mode,
        diverged_at,
    }))
}

/// Starts a batched text prefill from the hot pool when it can, else cold / `HYPIC`.
pub(crate) fn start_batch_prefill(
    rt: &mut WorkerRuntime,
    chunks: Vec<Vec<TokenId>>,
    flat_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<(ChunkedPrefillDriver, ParkState, PoolRoute), EngineError> {
    let refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
    let ssd_prefix = planned_ssd_prefix_tokens(&rt.store, &rt.cache_namespace, &refs);
    let take = take_warm(
        &rt.backend,
        &mut rt.hot_pool,
        flat_tokens,
        ssd_prefix,
        &MediaSpans::default(),
        rt.kv_mode,
    );
    match take {
        PoolTake::Hit(warm) => {
            let route = PoolRoute {
                hot_mode: Some(warm.cache_mode),
                matched: warm.matched,
                rewind_tokens: warm.rewind_tokens,
                miss_reason: "none",
                diverged_at: warm.diverged_at,
            };
            let park = ParkState {
                prompt_len: warm.matched,
                anchor: Some(PrefillSnap {
                    cache: warm.hot.cache.snapshot_hot(),
                    mtp: None,
                    dflash: None,
                }),
                prior: warm.hot.checkpoints,
                meta: warm.meta,
                side: false,
            };
            let driver = ChunkedPrefillDriver::start_warm(
                &rt.model,
                &rt.backend,
                &rt.cache_namespace,
                chunks,
                &mut rt.store,
                rt.kv_mode,
                max_tokens,
                warm.hot.cache,
                warm.matched,
            )?;
            Ok((driver, park, route))
        }
        PoolTake::Miss {
            side,
            reason,
            diverged_at,
        } => {
            let mut driver = ChunkedPrefillDriver::start(
                &rt.model,
                &rt.backend,
                &rt.cache_namespace,
                chunks,
                &mut rt.store,
                rt.kv_mode,
                max_tokens,
            )?;
            driver.set_ssd_record(!side);
            let park = ParkState {
                side,
                ..ParkState::default()
            };
            let route = PoolRoute {
                hot_mode: None,
                matched: 0,
                rewind_tokens: 0,
                miss_reason: reason,
                diverged_at,
            };
            Ok((driver, park, route))
        }
    }
}

/// Returns a finished or cancelled batch stream to the pool. `tokens` are exactly what `cache`
/// ingested; a cancelled or inconsistent stream rewinds to its anchor, else it is dropped.
/// Drafter state is recreated on resume, so none is parked. Returns whether it was parked.
pub(crate) fn park_batch_slot(
    backend: &MlxBackend,
    pool: &mut HotSessionPool,
    mut cache: Qwen4Cache,
    mut tokens: Vec<TokenId>,
    park: ParkState,
    cancelled: bool,
) -> Result<bool, EngineError> {
    let ParkState {
        prompt_len,
        anchor,
        mut prior,
        meta,
        side,
    } = park;
    if side || tokens.len() < prompt_len {
        return Ok(false);
    }
    if cancelled || cache.offset() != tokens.len() {
        let Some(anchor) = anchor.as_ref() else {
            return Ok(false);
        };
        cache.restore_hot(&anchor.cache);
        tokens.truncate(prompt_len);
    }
    cache.materialize(backend)?;
    let len = tokens.len();
    prior.retain(|c| c.token_len <= len);
    for cp in &mut prior {
        (cp.mtp_snap, cp.dflash_snap) = (None, None);
    }
    if let Some(anchor) = anchor {
        push_checkpoint(&mut prior, prompt_len, anchor.cache, None, None);
    }
    if should_capture_reply_checkpoint(false, len, prompt_len, pool.is_tight_budget()) {
        push_checkpoint(&mut prior, len, cache.snapshot_hot(), None, None);
    }
    retain_checkpoints(&mut prior, len, &meta, pool.max_checkpoints());
    pool.push_mru_with(
        HotSession {
            cache,
            mtp_state: None,
            dflash_ring: None,
            live_tokens: tokens,
            checkpoints: prior,
        },
        meta,
    );
    Ok(true)
}

#[cfg(test)]
#[path = "hot_park_tests.rs"]
mod tests;
