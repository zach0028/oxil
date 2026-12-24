//! Admission backpressure and packed-prefill gathering for continuous batching.

use std::collections::VecDeque;

use oxil_backend::{ComputeBackend, TokenId};
use oxil_models::{apply_preserve_thinking, collect_message_media};

use crate::batch_scheduler::{PendingJob, cancel_prefill_one};
use crate::batch_slot::{InflightPrefill, prepare_inflight_prefill};
use crate::hot_anchor::MediaSpans;
use crate::memory::est_batch_stream_bytes;
use crate::reclaim::{effective_soft_ceiling_bytes, measure_and_publish, reclaim_memory};
use crate::runtime::WorkerRuntime;
use crate::types::GenerationEvent;
use crate::worker::{ActiveGuard, WorkerJob};

fn rough_prompt_tokens_estimate(job: &WorkerJob, max_ctx: usize) -> usize {
    let chars: usize = job
        .req
        .messages
        .iter()
        .map(|m| m.content.len() + m.reasoning_content.as_deref().map_or(0, str::len))
        .sum();
    (chars / 3).saturating_add(64).min(max_ctx)
}

pub(crate) fn gather_packable_prefills(
    rt: &mut WorkerRuntime,
    pending: &mut VecDeque<PendingJob>,
    has_active_streams: bool,
    max_streams: usize,
    token_limit: usize,
    had_any_media: &mut bool,
) -> (Vec<InflightPrefill>, usize, Option<InflightPrefill>) {
    let mut group: Vec<InflightPrefill> = Vec::with_capacity(max_streams.min(pending.len()));
    let (mut packed_tokens, mut reserved_bytes, mut parked) = (0usize, 0u64, None);
    while group.len() < max_streams && !pending.is_empty() {
        let est_prompt = rough_prompt_tokens_estimate(&pending[0].job, rt.max_context_tokens);
        let est_bytes =
            est_batch_stream_bytes(est_prompt, pending[0].job.req.max_tokens.max(1), rt.kv_mode);
        let has_live = has_active_streams || !group.is_empty();
        if !can_admit_next_pending(rt, &pending[0].job, has_live, reserved_bytes) {
            break;
        }
        let Some(next_p) = pending.pop_front() else {
            break;
        };
        drop(next_p.pending_guard);
        let ag = ActiveGuard::acquire(std::sync::Arc::clone(&rt.active_requests));
        let ip = match prepare_inflight_prefill(rt, next_p.job, next_p.inflight_guard, ag) {
            Ok(ip) => ip,
            Err((err, job, ig, ag, media)) => {
                *had_any_media |= media;
                drop(ag);
                drop(ig);
                let _ = job.events_tx.send(GenerationEvent::Error(err));
                continue;
            }
        };
        *had_any_media |= ip.turn_had_media;
        if ip.job.req.cancel.is_cancelled() {
            cancel_prefill_one(rt, ip);
            continue;
        }
        let Some(rem_len) = ip.packable_remaining_len() else {
            parked = Some(ip);
            break;
        };
        if rem_len > token_limit || (!group.is_empty() && packed_tokens + rem_len > token_limit) {
            parked = Some(ip);
            break;
        }
        packed_tokens += rem_len;
        reserved_bytes = reserved_bytes.saturating_add(est_bytes);
        group.push(ip);
        if packed_tokens >= token_limit {
            break;
        }
    }
    (group, packed_tokens, parked)
}

pub(crate) fn can_admit_next_pending(
    rt: &mut WorkerRuntime,
    job: &WorkerJob,
    has_active_streams: bool,
    extra_reserved_bytes: u64,
) -> bool {
    if !has_active_streams {
        return true;
    }
    let soft_limit = effective_soft_ceiling_bytes(rt);
    if soft_limit == u64::MAX {
        return true;
    }
    let est_prompt = rough_prompt_tokens_estimate(job, rt.max_context_tokens);
    let mut own_bytes = est_batch_stream_bytes(est_prompt, job.req.max_tokens.max(1), rt.kv_mode);
    let est_bytes = own_bytes.saturating_add(extra_reserved_bytes);
    let (gpu, phys) = measure_and_publish(rt);
    if gpu
        .as_bytes()
        .max(phys.as_bytes())
        .saturating_add(est_bytes)
        <= soft_limit
    {
        return true;
    }
    // Over budget: find the session this request resumes, so every eviction below spares it.
    // The discount applies to this request alone, never to what others have reserved.
    let keep_mru = protect_matching_slot(rt, job, &mut own_bytes);
    let est_bytes = own_bytes.saturating_add(extra_reserved_bytes);
    let stats = reclaim_memory(rt, false, false, est_bytes);
    let after = stats.gpu_after.as_bytes().max(stats.phys_after.as_bytes());
    if after.saturating_add(est_bytes) <= soft_limit {
        return true;
    }
    // Release Metal 4 transient residency so freed KV buffers are never left committed.
    oxil_backend::oxil_metal::clear_transient_residency();
    while rt.hot_pool.evict_one_lru(keep_mru) {
        rt.backend.clear_cache();
        let (g2, p2) = measure_and_publish(rt);
        if g2.as_bytes().max(p2.as_bytes()).saturating_add(est_bytes) <= soft_limit {
            return true;
        }
    }
    false
}

/// Moves the hot session `job` would resume to the MRU end and discounts its resident bytes from
/// `est_bytes`. Returns whether the MRU slot must survive eviction.
fn protect_matching_slot(rt: &mut WorkerRuntime, job: &WorkerJob, est_bytes: &mut u64) -> bool {
    // A visual prompt cannot be matched before its `ViT` encode: keep the newest session.
    if !collect_message_media(&job.req.messages).is_empty() {
        return true;
    }
    let stripped =
        (!job.req.preserve_thinking).then(|| apply_preserve_thinking(&job.req.messages, false));
    let chunks = rt.token_cache.chunk_chat_with_tools(
        &rt.tokenizer,
        stripped.as_deref().unwrap_or(&job.req.messages),
        &job.req.tools,
        job.req.reasoning_effort,
        rt.chunk_tokens,
    );
    let flat: Vec<TokenId> = chunks.into_iter().flatten().collect();
    let Some(idx) = rt.hot_pool.matching_slot(&flat, &MediaSpans::default()) else {
        return false;
    };
    *est_bytes = est_bytes.saturating_sub(rt.hot_pool.slot_bytes(idx));
    rt.hot_pool.promote(idx);
    true
}
