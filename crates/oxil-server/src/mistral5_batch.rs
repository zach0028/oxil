//! Continuous batching worker (`Mistral5BatchWorker`) for Mistral 5 Direct Metal 4 HTTP serving.
//!
//! Serves BOTH `OpenAI` (`/v1/chat/completions`) and Anthropic (`/v1/messages`) requests:
//! - When `active == 1` and `queued == 0`: runs the zero-regression `B = 1` `HotSessionPool` +
//!   `MTP depth=3` + `HYPIC-M5` + `M5S1` fast path, yielding cleanly at the next committed MTP
//!   boundary (`~65 ms`) if a 2nd concurrent request arrives mid-generation.
//! - When `active >= 2` (up to `max_batch_size`, default `8` on 64 GB, `16` on 96-128 GB, `32`
//!   on 192+ GB): prefills arriving streams into isolated `M5SessionSlot`s (reusing `HotFork`
//!   and `M5S1` prefixes!) and executes lockstep Direct Metal 4 `forward_batch_step` decoding
//!   with heterogeneous per-row sampling and instant client disconnect cancellation.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use oxil_models::{
    M5_MAX_BATCH_STREAMS, M5PrefillReport, M5YieldableOutcome, Mistral5BatchSlotGuard,
    Mistral5DecodeStats, Mistral5Model, Mistral5SampleParams, Mistral5SessionManager, ModelError,
    SplitMix64,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::mistral5_routes::M5PreparedPrompt;

/// Incremental token or completion event emitted by [`Mistral5BatchWorker`].
pub(crate) enum M5StreamEvent {
    /// One generated Tekken token ID (including EOS if encountered).
    Token(u32),
    /// Normal completion or cancellation with full decode + prefill telemetry.
    Done {
        stats: Mistral5DecodeStats,
        prefill: M5PrefillReport,
    },
    /// Model or Metal execution error.
    Error(ModelError),
}

/// Live concurrency snapshot exposed on `/health`.
#[derive(Debug, Clone, Copy, Default)]
pub struct M5BatchStats {
    /// Streams currently prefilling or decoding on GPU.
    pub active_requests: usize,
    /// Requests waiting in the admission queue.
    pub queued_requests: usize,
    /// Maximum concurrent streams permitted (`1..=32`).
    pub max_batch_size: usize,
}

struct M5BatchJob {
    prepared: M5PreparedPrompt,
    max_tokens: usize,
    sample: Mistral5SampleParams,
    cancel: CancellationToken,
    event_tx: mpsc::UnboundedSender<M5StreamEvent>,
}

struct ActiveBatchStream {
    slot: Mistral5BatchSlotGuard,
    job: M5BatchJob,
    next_input_token: u32,
    rng: SplitMix64,
    generated_count: usize,
    stats: Mistral5DecodeStats,
    prefill: M5PrefillReport,
    decode_start: Instant,
}

/// Handle to the dedicated Mistral 5 continuous-batching worker thread (`Send + Sync`).
pub struct Mistral5BatchWorker {
    tx: mpsc::UnboundedSender<M5BatchJob>,
    active: Arc<AtomicUsize>,
    queued: Arc<AtomicUsize>,
    max_batch_size: usize,
}

impl Mistral5BatchWorker {
    /// Spawns the dedicated Mistral 5 continuous-batching worker thread.
    pub fn spawn(sessions: Arc<Mistral5SessionManager>, max_batch_size: usize) -> Self {
        let cap = max_batch_size.clamp(1, M5_MAX_BATCH_STREAMS);
        let (tx, rx) = mpsc::unbounded_channel();
        let active = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(AtomicUsize::new(0));
        let active_bg = Arc::clone(&active);
        let queued_bg = Arc::clone(&queued);
        let _ = thread::Builder::new()
            .name("oxil-m5-batch".to_owned())
            .spawn(move || run_worker_loop(&sessions, rx, &active_bg, &queued_bg, cap));
        Self {
            tx,
            active,
            queued,
            max_batch_size: cap,
        }
    }

    /// Returns live concurrency counters for `/health`.
    #[must_use]
    pub fn stats(&self) -> M5BatchStats {
        M5BatchStats {
            active_requests: self.active.load(Ordering::Acquire),
            queued_requests: self.queued.load(Ordering::Acquire),
            max_batch_size: self.max_batch_size,
        }
    }

    /// Submits a prepared Mistral 5 prompt (text or multimodal) and returns its streaming event channel.
    pub(crate) fn submit(
        &self,
        prepared: M5PreparedPrompt,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        cancel: CancellationToken,
    ) -> mpsc::UnboundedReceiver<M5StreamEvent> {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        self.queued.fetch_add(1, Ordering::AcqRel);
        let job = M5BatchJob {
            prepared,
            max_tokens,
            sample,
            cancel,
            event_tx,
        };
        if self.tx.send(job).is_err() {
            self.queued.fetch_sub(1, Ordering::AcqRel);
        }
        event_rx
    }
}

fn drain_queue(
    rx: &mut mpsc::UnboundedReceiver<M5BatchJob>,
    pending: &mut VecDeque<M5BatchJob>,
    queued: &AtomicUsize,
) {
    while let Ok(job) = rx.try_recv() {
        queued.fetch_sub(1, Ordering::AcqRel);
        if job.cancel.is_cancelled() || job.event_tx.is_closed() {
            continue;
        }
        pending.push_back(job);
    }
}

fn run_worker_loop(
    sessions: &Arc<Mistral5SessionManager>,
    mut rx: mpsc::UnboundedReceiver<M5BatchJob>,
    active_ctr: &AtomicUsize,
    queued_ctr: &AtomicUsize,
    max_batch_size: usize,
) {
    let mut pending: VecDeque<M5BatchJob> = VecDeque::new();
    let mut active: Vec<ActiveBatchStream> = Vec::new();
    let mut logits_buf: Vec<f32> = Vec::new();
    let model = Arc::clone(sessions.model());
    let eos = model.tokenizer.eos_id().0;
    let vocab = model.config.vocab_size;

    loop {
        if active.is_empty() && pending.is_empty() {
            let Some(first) = rx.blocking_recv() else {
                break;
            };
            queued_ctr.fetch_sub(1, Ordering::AcqRel);
            if !first.cancel.is_cancelled() && !first.event_tx.is_closed() {
                pending.push_back(first);
            }
        }
        drain_queue(&mut rx, &mut pending, queued_ctr);

        // Solo `B = 1` fast path: full HotSessionPool + Esc rewind + HYPIC-M5 + M5S1 + MTP depth=3!
        // Yields cleanly at the next committed MTP boundary if a 2nd request arrives.
        if active.is_empty() && pending.len() == 1 {
            let Some(job) = pending.pop_front() else {
                continue;
            };
            active_ctr.store(1, Ordering::Release);
            let cancel_ref = &job.cancel;
            let tx_ref = &job.event_tx;
            let yield_ok = max_batch_size > 1;
            let res = sessions.generate_session_yieldable(
                &job.prepared.prompt_ids,
                job.prepared.as_multimodal(),
                job.max_tokens,
                job.sample,
                |tok| {
                    if cancel_ref.is_cancelled() {
                        return false;
                    }
                    tx_ref.send(M5StreamEvent::Token(tok)).is_ok()
                },
                || cancel_ref.is_cancelled() || tx_ref.is_closed(),
                || yield_ok && queued_ctr.load(Ordering::Acquire) > 0,
            );
            match res {
                Ok(M5YieldableOutcome::Completed { stats, prefill, .. }) => {
                    let _ = job.event_tx.send(M5StreamEvent::Done { stats, prefill });
                    active_ctr.store(0, Ordering::Release);
                }
                Ok(M5YieldableOutcome::Yielded {
                    batch_slot,
                    next_input_token,
                    rng,
                    generated_count,
                    stats,
                    prefill,
                }) => {
                    active.push(ActiveBatchStream {
                        slot: batch_slot,
                        job,
                        next_input_token,
                        rng,
                        generated_count,
                        stats,
                        prefill,
                        decode_start: Instant::now(),
                    });
                }
                Err(err) => {
                    let _ = job.event_tx.send(M5StreamEvent::Error(err));
                    active_ctr.store(0, Ordering::Release);
                }
            }
            continue;
        }

        // Admit waiting jobs into isolated batch slots up to `max_batch_size`.
        while active.len() < max_batch_size {
            let Some(job) = pending.pop_front() else {
                break;
            };
            if job.cancel.is_cancelled() || job.event_tx.is_closed() {
                continue;
            }
            active_ctr.store(active.len() + 1, Ordering::Release);
            let need_logits = job.sample.temperature > 0.0;
            let cancel_ref = &job.cancel;
            let tx_ref = &job.event_tx;
            let prep_res = sessions.prepare_batch_slot(
                &job.prepared.prompt_ids,
                job.prepared.as_multimodal(),
                job.max_tokens,
                need_logits,
                || cancel_ref.is_cancelled() || tx_ref.is_closed(),
            );
            match prep_res {
                Ok(Some((batch_slot, first_argmax, first_logits, prefill))) => {
                    let mut rng = SplitMix64::new(job.sample.seed);
                    let mut stats = Mistral5DecodeStats {
                        prompt_tokens: job.prepared.prompt_ids.len(),
                        prefill_ms: prefill.prefill_ms + prefill.ssd_hydrate_ms,
                        mtp_used: false,
                        ..Mistral5DecodeStats::default()
                    };
                    if job.max_tokens == 0 {
                        let _ = job.event_tx.send(M5StreamEvent::Done { stats, prefill });
                        continue;
                    }
                    let first_tok = Mistral5Model::sample_batch_row(
                        first_argmax,
                        need_logits.then_some(first_logits.as_slice()),
                        job.sample,
                        &mut rng,
                    );
                    stats.completion_tokens = 1;
                    let ok_send = job.event_tx.send(M5StreamEvent::Token(first_tok)).is_ok();
                    if !ok_send
                        || first_tok == eos
                        || job.max_tokens <= 1
                        || job.cancel.is_cancelled()
                    {
                        let _ = job.event_tx.send(M5StreamEvent::Done { stats, prefill });
                    } else {
                        active.push(ActiveBatchStream {
                            slot: batch_slot,
                            job,
                            next_input_token: first_tok,
                            rng,
                            generated_count: 1,
                            stats,
                            prefill,
                            decode_start: Instant::now(),
                        });
                    }
                }
                Ok(None) => {
                    let stats = Mistral5DecodeStats {
                        prompt_tokens: job.prepared.prompt_ids.len(),
                        ..Mistral5DecodeStats::default()
                    };
                    let prefill = M5PrefillReport {
                        prompt_tokens: job.prepared.prompt_ids.len(),
                        cancelled_in_prefill: true,
                        ..M5PrefillReport::default()
                    };
                    let _ = job.event_tx.send(M5StreamEvent::Done { stats, prefill });
                }
                Err(err) => {
                    let _ = job.event_tx.send(M5StreamEvent::Error(err));
                }
            }
            drain_queue(&mut rx, &mut pending, queued_ctr);
        }

        // Prune cancelled / closed streams before GPU dispatch, sending real Done metrics.
        let mut p_idx = 0usize;
        while p_idx < active.len() {
            if active[p_idx].job.cancel.is_cancelled() || active[p_idx].job.event_tx.is_closed() {
                let mut finished = active.remove(p_idx);
                finished.stats.decode_ms += finished.decode_start.elapsed().as_secs_f64() * 1000.0;
                let _ = finished.job.event_tx.send(M5StreamEvent::Done {
                    stats: finished.stats,
                    prefill: finished.prefill,
                });
            } else {
                p_idx += 1;
            }
        }
        active_ctr.store(active.len(), Ordering::Release);
        if active.is_empty() {
            continue;
        }

        // Execute ONE lockstep Direct Metal 4 batched decode step across all `B` active streams!
        let slot_ids: Vec<u32> = active.iter().map(|st| st.slot.slot_id()).collect();
        let in_toks: Vec<u32> = active.iter().map(|st| st.next_input_token).collect();
        let any_sampled = active.iter().any(|st| st.job.sample.temperature > 0.0);

        let t_step = Instant::now();
        let step_res = model.forward_batch_step(&slot_ids, &in_toks, any_sampled, &mut logits_buf);
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;

        match step_res {
            Ok(argmax_toks) => {
                let mut i = 0usize;
                while i < active.len() {
                    let argmax = argmax_toks.get(i).copied().unwrap_or(eos);
                    let logits_row = if any_sampled && active[i].job.sample.temperature > 0.0 {
                        logits_buf.get(i * vocab..(i + 1) * vocab)
                    } else {
                        None
                    };
                    let next_tok = Mistral5Model::sample_batch_row(
                        argmax,
                        logits_row,
                        active[i].job.sample,
                        &mut active[i].rng,
                    );
                    active[i].stats.verify_steps += 1;
                    active[i].stats.verify_ms += step_ms;
                    active[i].generated_count += 1;
                    active[i].stats.completion_tokens = active[i].generated_count;
                    let ok_send = active[i]
                        .job
                        .event_tx
                        .send(M5StreamEvent::Token(next_tok))
                        .is_ok();
                    let done = !ok_send
                        || next_tok == eos
                        || active[i].generated_count >= active[i].job.max_tokens
                        || active[i].job.cancel.is_cancelled();
                    if done {
                        let mut finished = active.remove(i);
                        finished.stats.decode_ms +=
                            finished.decode_start.elapsed().as_secs_f64() * 1000.0;
                        let _ = finished.job.event_tx.send(M5StreamEvent::Done {
                            stats: finished.stats,
                            prefill: finished.prefill,
                        });
                    } else {
                        active[i].next_input_token = next_tok;
                        i += 1;
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for st in active.drain(..) {
                    let _ =
                        st.job
                            .event_tx
                            .send(M5StreamEvent::Error(ModelError::UnsupportedFormat(
                                msg.clone(),
                            )));
                }
            }
        }
        active_ctr.store(active.len(), Ordering::Release);
    }
}
