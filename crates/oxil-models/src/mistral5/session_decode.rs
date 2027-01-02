//! Speculative `MTP depth=3` and `L=1` decode loop for [`Mistral5SessionManager`].

use std::time::Instant;

use crate::ModelError;
use crate::boost::suffix::{
    DeepSamGovernor, M5_MAX_DEEP_SAM_DRAFTS, M5_MAX_SPEC_VERIFY_LEN, seed_m5_sam,
};
use crate::mistral5::hot_pool::{M5HotSlot, Mistral5SessionManager, metal_err};
use crate::mistral5::{
    M5AdaptiveMtp, M5DecodeGrammar, M5ThinkBudgetGuard, Mistral5DecodeStats, Mistral5SampleParams,
    SplitMix64, filter_m5_grammar_token, m5_gpu_row_desc, m5_gpu_sample_enabled,
    sample_from_logits, verify_sampled_draft,
};

pub(crate) enum DecodeSlotResult {
    Finished {
        tokens: Vec<u32>,
        stats: Mistral5DecodeStats,
    },
    Yielded {
        next_input_token: u32,
        rng: SplitMix64,
        think_guard: M5ThinkBudgetGuard,
        generated_count: usize,
        stats: Mistral5DecodeStats,
    },
}

/// Minimum thinking tokens required before spending a GDP checkpoint slot at `[/THINK]`.
/// Keeps empty or trivial `<think>` blocks from crowding out the pre-decode `Esc` checkpoint.
const MIN_THINK_CP_TOKENS: usize = 64;

#[inline]
const fn should_capture_think_close_cp(
    allow_checkpoints: bool,
    prompt_len: usize,
    slot_len: usize,
    just_committed_think_close: bool,
    captured_think_close_cp: bool,
) -> bool {
    allow_checkpoints
        && just_committed_think_close
        && !captured_think_close_cp
        && slot_len.saturating_sub(prompt_len) >= MIN_THINK_CP_TOKENS
}

impl Mistral5SessionManager {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn decode_slot_locked<F, Y>(
        &self,
        slot: &mut M5HotSlot,
        prompt_len: usize,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        first_argmax: u32,
        first_logits: &[f32],
        total_prefill_ms: f64,
        allow_checkpoints: bool,
        mut lazy_grammar: Option<&mut (dyn M5DecodeGrammar + 'static)>,
        on_token: &mut F,
        should_yield: &Y,
    ) -> Result<DecodeSlotResult, ModelError>
    where
        F: FnMut(u32) -> bool,
        Y: Fn() -> bool,
    {
        let mtp = self.model.mtp_enabled();
        let need_logits = sample.temperature > 0.0;
        let mut rng = SplitMix64::new(sample.seed);
        let mut generated = Vec::with_capacity(max_tokens);
        let mut stats = Mistral5DecodeStats {
            prompt_tokens: prompt_len,
            prefill_ms: total_prefill_ms,
            mtp_used: mtp,
            ..Mistral5DecodeStats::default()
        };
        if max_tokens == 0 {
            return Ok(DecodeSlotResult::Finished {
                tokens: generated,
                stats,
            });
        }

        let eos = self.model.tokenizer.eos_id().0;
        let think_open = self
            .model
            .tokenizer
            .special_id("[THINK]")
            .map_or(34, |t| t.0);
        let think_close = self
            .model
            .tokenizer
            .special_id("[/THINK]")
            .map_or(35, |t| t.0);
        let mut captured_think_close_cp = false;
        let mut think_guard = M5ThinkBudgetGuard::new(think_open, think_close, eos, max_tokens);
        let mut cur_tok = if need_logits {
            sample_from_logits(first_logits, sample, &mut rng)
        } else {
            first_argmax
        };
        cur_tok = think_guard.filter_and_observe(cur_tok, 0);
        let tok = &self.model.tokenizer;
        if let Some(g) = lazy_grammar.as_deref_mut() {
            g.observe_unconstrained(tok, cur_tok);
        }

        let t_dec = Instant::now();
        generated.push(cur_tok);
        stats.completion_tokens = 1;
        if cur_tok == eos || !on_token(cur_tok) || generated.len() >= max_tokens {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(DecodeSlotResult::Finished {
                tokens: generated,
                stats,
            });
        }
        if should_yield() {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(DecodeSlotResult::Yielded {
                next_input_token: cur_tok,
                rng,
                think_guard,
                generated_count: generated.len(),
                stats,
            });
        }

        let eng = self.model.engine();
        let v = self.model.config.vocab_size;
        let gpu_sample = need_logits && m5_gpu_sample_enabled();

        if !mtp {
            let mut logits_buf = if need_logits && !gpu_sample {
                vec![0.0f32; v]
            } else {
                Vec::new()
            };
            while generated.len() < max_tokens {
                let g_active = lazy_grammar
                    .as_deref()
                    .is_some_and(M5DecodeGrammar::is_active);
                let step_need_logits = need_logits || g_active;
                let step_gpu_sample = gpu_sample && !g_active;
                if step_need_logits && !step_gpu_sample && logits_buf.len() < v {
                    logits_buf.resize(v, 0.0);
                }
                let t_step = Instant::now();
                let raw_tok = if step_gpu_sample {
                    let row = m5_gpu_row_desc(sample, &mut rng, None);
                    let out = eng
                        .forward_sampled(&[cur_tok], false, false, &[row])
                        .map_err(metal_err)?;
                    out.tokens.first().copied().unwrap_or(eos)
                } else {
                    let out = eng
                        .forward(
                            &[cur_tok],
                            step_need_logits,
                            false,
                            false,
                            false,
                            if step_need_logits {
                                &mut logits_buf[..v]
                            } else {
                                &mut []
                            },
                        )
                        .map_err(metal_err)?;
                    if need_logits {
                        sample_from_logits(&logits_buf[..v], sample, &mut rng)
                    } else {
                        out.argmax_tokens.first().copied().unwrap_or(eos)
                    }
                };
                slot.tokens.push(cur_tok);
                self.maybe_capture_think_close_checkpoint(
                    slot,
                    allow_checkpoints,
                    prompt_len,
                    cur_tok == think_close,
                    &mut captured_think_close_cp,
                );
                stats.verify_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                stats.verify_steps += 1;

                let guarded = think_guard.filter_and_observe(raw_tok, generated.len());
                let next_tok = filter_m5_grammar_token(
                    lazy_grammar.as_deref_mut(),
                    tok,
                    guarded,
                    (step_need_logits && !step_gpu_sample)
                        .then(|| logits_buf.get(..v))
                        .flatten(),
                    sample,
                    &mut rng,
                    max_tokens.saturating_sub(generated.len()),
                );
                generated.push(next_tok);
                stats.completion_tokens = generated.len();
                if next_tok == eos || !on_token(next_tok) {
                    break;
                }
                cur_tok = next_tok;
                if generated.len() < max_tokens && should_yield() {
                    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    return Ok(DecodeSlotResult::Yielded {
                        next_input_token: cur_tok,
                        rng,
                        think_guard,
                        generated_count: generated.len(),
                        stats,
                    });
                }
            }
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(DecodeSlotResult::Finished {
                tokens: generated,
                stats,
            });
        }

        let mut mtp_gov = M5AdaptiveMtp::new(self.model.config.mtp_depth);
        let mut deep_sam = DeepSamGovernor::for_mistral5();
        let mut evict = DeepSamGovernor::new_m5_evict(
            self.model
                .hyprex_stats()
                .ok()
                .map(|s| (s.active, s.hits, s.misses)),
            self.model.config.moe_num_experts,
            self.model.config.moe_top_k,
        );
        let mut sam = seed_m5_sam(&slot.tokens, cur_tok, max_tokens);
        let mut verify_logits = if need_logits && !gpu_sample {
            vec![0.0f32; 4 * v]
        } else {
            Vec::new()
        };
        let mut verify_buf = Vec::with_capacity(M5_MAX_SPEC_VERIFY_LEN);
        let mut sample_rows = Vec::with_capacity(M5_MAX_SPEC_VERIFY_LEN);
        let mut prefetched_drafts: Option<Vec<u32>> = None;
        let mut prefetched_is_sam = false;
        let mut prev_commit_ms = 0.0f64;

        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let force_think_l1 =
                allow_checkpoints && !captured_think_close_cp && cur_tok == think_close;
            let raw_d = if force_think_l1 {
                0
            } else {
                mtp_gov.next_depth(remaining)
            };
            let d = u32::try_from(evict.cap_drafts(raw_d as usize, false)).unwrap_or(raw_d);
            if prefetched_drafts.is_none()
                && !force_think_l1
                && remaining > 1
                && let Some(sam_drafts) =
                    deep_sam.propose_m5_sam(&mut sam, remaining - 1, need_logits, &evict)
            {
                prefetched_drafts = Some(sam_drafts);
                prefetched_is_sam = true;
                prev_commit_ms = 0.0;
            }
            let g_active = lazy_grammar
                .as_deref()
                .is_some_and(M5DecodeGrammar::is_active);
            let step_need_logits = need_logits || g_active;
            let step_gpu_sample = gpu_sample && !g_active;
            if step_need_logits && !step_gpu_sample && verify_logits.len() < 4 * v {
                verify_logits.resize(4 * v, 0.0);
            }
            if d == 0 && prefetched_drafts.is_none() {
                let t_vf = Instant::now();
                let raw_tok = if step_gpu_sample {
                    let row = m5_gpu_row_desc(sample, &mut rng, None);
                    let out = eng
                        .forward_sampled(&[cur_tok], false, true, &[row])
                        .map_err(metal_err)?;
                    out.tokens.first().copied().unwrap_or(eos)
                } else {
                    let step = eng
                        .forward(
                            &[cur_tok],
                            step_need_logits,
                            false,
                            false,
                            true,
                            if step_need_logits {
                                &mut verify_logits[..v]
                            } else {
                                &mut []
                            },
                        )
                        .map_err(metal_err)?;
                    if need_logits {
                        sample_from_logits(&verify_logits[..v], sample, &mut rng)
                    } else {
                        step.argmax_tokens.first().copied().unwrap_or(eos)
                    }
                };
                slot.tokens.push(cur_tok);
                self.maybe_capture_think_close_checkpoint(
                    slot,
                    allow_checkpoints,
                    prompt_len,
                    cur_tok == think_close,
                    &mut captured_think_close_cp,
                );
                let l1_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
                stats.verify_ms += l1_ms;
                stats.verify_steps += 1;
                if !force_think_l1 {
                    mtp_gov.observe(0, 0, 0, l1_ms);
                }
                if evict.is_active()
                    && let Ok(st) = self.model.hyprex_stats()
                {
                    evict.observe_hyprex(st.hits, st.misses);
                }
                prev_commit_ms = 0.0;

                let guarded = think_guard.filter_and_observe(raw_tok, generated.len());
                let next_tok = filter_m5_grammar_token(
                    lazy_grammar.as_deref_mut(),
                    tok,
                    guarded,
                    (step_need_logits && !step_gpu_sample)
                        .then(|| verify_logits.get(..v))
                        .flatten(),
                    sample,
                    &mut rng,
                    max_tokens.saturating_sub(generated.len()),
                );
                generated.push(next_tok);
                stats.completion_tokens = generated.len();
                if let Some(ref mut s) = sam {
                    s.extend(next_tok);
                }
                if next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens {
                    break;
                }
                cur_tok = next_tok;
                if should_yield() {
                    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    return Ok(DecodeSlotResult::Yielded {
                        next_input_token: cur_tok,
                        rng,
                        think_guard,
                        generated_count: generated.len(),
                        stats,
                    });
                }
                continue;
            }

            let mut draft_ms_step = 0.0f64;
            let used_sam = prefetched_drafts.is_some() && prefetched_is_sam;
            let mut drafts = if let Some(mut pf) = prefetched_drafts.take() {
                let cap = if used_sam {
                    M5_MAX_DEEP_SAM_DRAFTS.min(remaining.saturating_sub(1))
                } else {
                    d as usize
                };
                if pf.len() > cap {
                    pf.truncate(cap);
                }
                pf
            } else if d > 0 {
                let t_dr = Instant::now();
                let dr = eng.mtp_draft(cur_tok, d).map_err(metal_err)?.draft_tokens;
                draft_ms_step = t_dr.elapsed().as_secs_f64() * 1000.0;
                stats.draft_ms += draft_ms_step;
                dr
            } else {
                Vec::new()
            };
            let used_hybrid = !used_sam
                && !force_think_l1
                && deep_sam.extend_m5_mtp(
                    sam.as_ref(),
                    &mut drafts,
                    remaining.saturating_sub(1),
                    need_logits,
                    &evict,
                ) > 0;
            stats.draft_proposed += drafts.len();

            verify_buf.clear();
            verify_buf.push(cur_tok);
            verify_buf.extend_from_slice(&drafts);
            let l_len = verify_buf.len();
            if step_need_logits && !step_gpu_sample && verify_logits.len() < l_len * v {
                verify_logits.resize(l_len * v, 0.0);
            }

            let t_vf = Instant::now();
            let (gpu_eval, cpu_argmax) = if step_gpu_sample {
                sample_rows.clear();
                for &cand in &drafts {
                    sample_rows.push(m5_gpu_row_desc(sample, &mut rng, Some(cand)));
                }
                sample_rows.push(m5_gpu_row_desc(sample, &mut rng, None));
                let eval = eng
                    .forward_sampled(&verify_buf, true, false, &sample_rows)
                    .map_err(metal_err)?;
                (Some(eval), Vec::new())
            } else {
                let step = eng
                    .forward(
                        &verify_buf,
                        false,
                        step_need_logits,
                        true,
                        false,
                        if step_need_logits {
                            &mut verify_logits[..l_len * v]
                        } else {
                            &mut []
                        },
                    )
                    .map_err(metal_err)?;
                (None, step.argmax_tokens)
            };
            let vf_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
            stats.verify_ms += vf_ms;
            stats.verify_steps += 1;

            let mut accepted_in_verify = 1usize;
            let mut stopped = false;
            let mut next_tok = eos;
            let mut matched_all = true;
            let mut lazy_triggered_tok: Option<u32> = None;

            for (i, &cand) in drafts.iter().enumerate() {
                if let Some(close_tok) = think_guard.force_close_if_needed(cand, generated.len()) {
                    next_tok = close_tok;
                    matched_all = false;
                    break;
                }
                if g_active {
                    let row = &verify_logits[i * v..(i + 1) * v];
                    let rem_now = max_tokens.saturating_sub(generated.len());
                    if !lazy_grammar
                        .as_deref()
                        .is_none_or(|g| g.accepts_token(tok, cand))
                    {
                        next_tok = lazy_grammar.as_deref_mut().map_or(eos, |g| {
                            g.select_next_token(tok, row, sample, &mut rng, rem_now)
                        });
                        matched_all = false;
                        break;
                    }
                    let ver_res = if need_logits {
                        verify_sampled_draft(row, cand, sample, &mut rng)
                    } else {
                        let tgt = cpu_argmax.get(i).copied().unwrap_or(eos);
                        if tgt == cand { Ok(()) } else { Err(tgt) }
                    };
                    match ver_res {
                        Ok(()) => {
                            stats.draft_accepted += 1;
                            accepted_in_verify += 1;
                            think_guard.observe(cand);
                            if let Some(g) = lazy_grammar.as_deref_mut() {
                                g.advance_active(tok, cand);
                            }
                            generated.push(cand);
                            if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                                stopped = true;
                                matched_all = false;
                                break;
                            }
                        }
                        Err(correction) => {
                            next_tok = filter_m5_grammar_token(
                                lazy_grammar.as_deref_mut(),
                                tok,
                                correction,
                                Some(row),
                                sample,
                                &mut rng,
                                rem_now,
                            );
                            matched_all = false;
                            break;
                        }
                    }
                    continue;
                }
                let draft_ok = if let Some(ref eval) = gpu_eval {
                    if eval.accepted.get(i).copied().unwrap_or(0) != 0 {
                        Ok(eval.tokens.get(i + 1).copied().unwrap_or(eos))
                    } else {
                        Err(eval.tokens.get(i).copied().unwrap_or(eos))
                    }
                } else if need_logits {
                    let row = &verify_logits[i * v..(i + 1) * v];
                    match verify_sampled_draft(row, cand, sample, &mut rng) {
                        Ok(()) => Ok(sample_from_logits(
                            &verify_logits[(i + 1) * v..(i + 2) * v],
                            sample,
                            &mut rng,
                        )),
                        Err(correction) => Err(correction),
                    }
                } else {
                    let tgt = cpu_argmax.get(i).copied().unwrap_or(eos);
                    if tgt == cand {
                        Ok(cpu_argmax.get(i + 1).copied().unwrap_or(eos))
                    } else {
                        Err(tgt)
                    }
                };
                match draft_ok {
                    Ok(after_think_tok) => {
                        stats.draft_accepted += 1;
                        think_guard.observe(cand);
                        generated.push(cand);
                        if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                            accepted_in_verify += 1;
                            stopped = true;
                            matched_all = false;
                            break;
                        }
                        if let Some(g) = lazy_grammar.as_deref_mut() {
                            g.observe_unconstrained(tok, cand);
                            if g.is_active() {
                                // Commit everything strictly before `cand`, keep `cand` as
                                // `cur_tok` so the next step runs with CPU logits & strict mask.
                                lazy_triggered_tok = Some(cand);
                                matched_all = false;
                                break;
                            }
                        }
                        accepted_in_verify += 1;
                        if cand == think_close && allow_checkpoints && !captured_think_close_cp {
                            next_tok = after_think_tok;
                            matched_all = false;
                            break;
                        }
                    }
                    Err(correction) => {
                        next_tok = correction;
                        matched_all = false;
                        break;
                    }
                }
            }

            if matched_all {
                let last_idx = drafts.len();
                let raw_last = if let Some(ref eval) = gpu_eval {
                    eval.tokens.get(last_idx).copied().unwrap_or(eos)
                } else if need_logits {
                    let row = &verify_logits[last_idx * v..(last_idx + 1) * v];
                    sample_from_logits(row, sample, &mut rng)
                } else {
                    cpu_argmax.get(last_idx).copied().unwrap_or(eos)
                };
                next_tok = if g_active {
                    let row = &verify_logits[last_idx * v..(last_idx + 1) * v];
                    filter_m5_grammar_token(
                        lazy_grammar.as_deref_mut(),
                        tok,
                        raw_last,
                        Some(row),
                        sample,
                        &mut rng,
                        max_tokens.saturating_sub(generated.len()),
                    )
                } else {
                    raw_last
                };
            }

            let accepted_drafts = if lazy_triggered_tok.is_some() {
                accepted_in_verify
            } else {
                accepted_in_verify.saturating_sub(1)
            };
            if used_sam || used_hybrid {
                if let Some(ref mut s) = sam {
                    deep_sam.observe(s, accepted_drafts, drafts.len(), need_logits);
                }
            } else {
                let used_d = u32::try_from(drafts.len()).unwrap_or(0);
                mtp_gov.observe(
                    used_d,
                    drafts.len(),
                    accepted_drafts,
                    draft_ms_step + vf_ms + prev_commit_ms,
                );
            }
            if evict.is_active()
                && let Ok(st) = self.model.hyprex_stats()
            {
                evict.observe_step(st.hits, st.misses, accepted_drafts, drafts.len());
            }

            let committed_slice = &verify_buf[..accepted_in_verify];
            let just_committed_think_close = committed_slice.last() == Some(&think_close);
            slot.tokens.extend_from_slice(committed_slice);
            if let Some(ref mut s) = sam {
                for &t_id in &committed_slice[1..] {
                    s.extend(t_id);
                }
            }
            if let Some(trig_tok) = lazy_triggered_tok {
                let t_cm = Instant::now();
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
                if let Some(ref mut s) = sam {
                    s.extend(trig_tok);
                }
                stats.completion_tokens = generated.len();
                prefetched_drafts = None;
                prefetched_is_sam = false;
                prev_commit_ms = 0.0;
                cur_tok = trig_tok;
                if should_yield() {
                    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    return Ok(DecodeSlotResult::Yielded {
                        next_input_token: cur_tok,
                        rng,
                        think_guard,
                        generated_count: generated.len(),
                        stats,
                    });
                }
                continue;
            }
            if stopped {
                let t_cm = Instant::now();
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
                self.maybe_capture_think_close_checkpoint(
                    slot,
                    allow_checkpoints,
                    prompt_len,
                    just_committed_think_close,
                    &mut captured_think_close_cp,
                );
                stats.completion_tokens = generated.len();
                break;
            }

            next_tok = think_guard.filter_and_observe(next_tok, generated.len());
            if !g_active && let Some(g) = lazy_grammar.as_deref_mut() {
                g.observe_unconstrained(tok, next_tok);
            }
            generated.push(next_tok);
            stats.completion_tokens = generated.len();
            if let Some(ref mut s) = sam {
                s.extend(next_tok);
            }
            let stop_after_next =
                next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens;
            let yield_now = !stop_after_next && should_yield();
            let hold_for_think_cp = allow_checkpoints
                && !captured_think_close_cp
                && (just_committed_think_close || next_tok == think_close);
            let sam_next = if stop_after_next || yield_now || hold_for_think_cp {
                None
            } else {
                let rem_after = max_tokens - generated.len();
                if rem_after > 1 {
                    deep_sam.propose_m5_sam(&mut sam, rem_after - 1, need_logits, &evict)
                } else {
                    None
                }
            };
            let next_d = if stop_after_next || yield_now || hold_for_think_cp || sam_next.is_some()
            {
                0
            } else {
                let planned_next_d = mtp_gov.next_depth(max_tokens - generated.len());
                u32::try_from(evict.cap_drafts(planned_next_d as usize, false))
                    .unwrap_or(planned_next_d)
            };

            let t_cm = Instant::now();
            if let Some(sam_drafts) = sam_next {
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                prefetched_drafts = Some(sam_drafts);
                prefetched_is_sam = true;
                prev_commit_ms = 0.0;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            } else if next_d > 0 {
                let fused = eng
                    .commit_spec_and_mtp_draft(committed_slice, next_tok, next_d)
                    .map_err(metal_err)?;
                prefetched_drafts = Some(fused.draft_tokens);
                prefetched_is_sam = false;
                prev_commit_ms = t_cm.elapsed().as_secs_f64() * 1000.0;
                stats.commit_ms += prev_commit_ms;
            } else {
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                prefetched_is_sam = false;
                prev_commit_ms = 0.0;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            }
            self.maybe_capture_think_close_checkpoint(
                slot,
                allow_checkpoints,
                prompt_len,
                just_committed_think_close,
                &mut captured_think_close_cp,
            );

            if stop_after_next {
                break;
            }
            cur_tok = next_tok;
            if yield_now {
                stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                return Ok(DecodeSlotResult::Yielded {
                    next_input_token: cur_tok,
                    rng,
                    think_guard,
                    generated_count: generated.len(),
                    stats,
                });
            }
        }

        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok(DecodeSlotResult::Finished {
            tokens: generated,
            stats,
        })
    }

    fn maybe_capture_think_close_checkpoint(
        &self,
        slot: &mut M5HotSlot,
        allow_checkpoints: bool,
        prompt_len: usize,
        just_committed_think_close: bool,
        captured_think_close_cp: &mut bool,
    ) {
        let len = slot.tokens.len();
        if !should_capture_think_close_cp(
            allow_checkpoints,
            prompt_len,
            len,
            just_committed_think_close,
            *captured_think_close_cp,
        ) {
            return;
        }
        if let Ok(gdp_bytes) = self.capture_gdp_snapshot(slot.slot_id) {
            self.push_live_checkpoint(slot, len, gdp_bytes);
            *captured_think_close_cp = true;
        }
    }

    pub(crate) fn capture_gdp_snapshot(&self, slot_id: u32) -> Result<Vec<u8>, ModelError> {
        let sz = usize::try_from(self.layout.gdp_snapshot_bytes)
            .map_err(|_| ModelError::InvalidShape("gdp snapshot size overflow".into()))?;
        let mut buf = vec![0u8; sz];
        self.model
            .engine()
            .snapshot_gdp(slot_id, &mut buf)
            .map_err(metal_err)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::{MIN_THINK_CP_TOKENS, should_capture_think_close_cp};

    #[test]
    fn decode_checkpoint_triggers_once_at_non_trivial_think_close() {
        let start = 16_568usize;
        let short = start + MIN_THINK_CP_TOKENS - 1;
        let long = start + MIN_THINK_CP_TOKENS;
        assert!(!should_capture_think_close_cp(
            false, start, long, true, false
        ));
        assert!(!should_capture_think_close_cp(
            true, start, short, true, false
        ));
        assert!(!should_capture_think_close_cp(
            true, start, long, false, false
        ));
        assert!(should_capture_think_close_cp(
            true, start, long, true, false
        ));
        assert!(!should_capture_think_close_cp(
            true, start, long, true, true
        ));
    }
}
