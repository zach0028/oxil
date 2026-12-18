//! Prefill, NVMe `M5S1` hydration/recording, and lossless `MTP depth=3` / `L=1` decode
//! execution methods for [`Mistral5SessionManager`].

use std::time::Instant;

use oxil_kv::{M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_MTP};

use crate::ModelError;
use crate::mistral5::chunking::{M5PromptChunk, split_m5_prompt_chunks};
use crate::mistral5::hot_pool::{
    M5GdpCheckpoint, M5HotSlot, M5PrefillReport, Mistral5SessionManager, get_slot_mut, metal_err,
};
use crate::mistral5::{
    Mistral5DecodeStats, Mistral5SampleParams, SplitMix64, sample_from_logits, verify_sampled_draft,
};

impl Mistral5SessionManager {
    /// Executes a complete session-aware turn (`HotLive` / `HotEscRewind` / `HotFork` /
    /// `ParkedSide` / `SsdPrefixRestore` / `Cold`) with chunk-aligned NVMe recording and
    /// lossless `MTP depth=3` (or `L=1`) speculative decode.
    pub fn generate_session<F, C>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        sample: Mistral5SampleParams,
        mut on_token: F,
        is_cancelled: C,
    ) -> Result<(Vec<u32>, Mistral5DecodeStats, M5PrefillReport), ModelError>
    where
        F: FnMut(u32) -> bool,
        C: Fn() -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt".to_owned()));
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let chunks = split_m5_prompt_chunks(prompt_tokens, self.cfg.chunk_tokens);
        let (target_is_parked, slot_idx, mut report) =
            self.resolve_slot_locked(&mut guard, prompt_tokens, &chunks)?;

        let slot = get_slot_mut(&mut guard, target_is_parked, slot_idx)?;
        let slot_id = slot.slot_id;
        self.model.engine().slot_bind(slot_id).map_err(metal_err)?;

        let need_logits = sample.temperature > 0.0;
        let sync_mtp = self.model.mtp_enabled();
        let (first_argmax, first_logits, recorded, prefill_ms, cancelled) = self
            .prefill_slot_locked(
                slot,
                prompt_tokens,
                &chunks,
                need_logits,
                sync_mtp,
                &is_cancelled,
            )?;

        report.slot_id = slot_id;
        report.prefill_ms = prefill_ms;
        report.ssd_recorded_chunks = recorded;
        report.recomputed_tokens = prompt_tokens.len().saturating_sub(report.cached_tokens);
        report.cancelled_in_prefill = cancelled;

        if cancelled {
            slot.gpu_mem_bytes = self.model.engine().slot_mem_bytes(slot_id).unwrap_or(0);
            let stats = Mistral5DecodeStats {
                prompt_tokens: prompt_tokens.len(),
                prefill_ms: prefill_ms + report.ssd_hydrate_ms,
                mtp_used: sync_mtp,
                ..Mistral5DecodeStats::default()
            };
            return Ok((Vec::new(), stats, report));
        }

        // Capture pre-decode Esc checkpoint at `kv_pos == prompt_tokens.len()` (< 0.4 ms).
        if !target_is_parked
            && self.cfg.max_checkpoints > 0
            && let Ok(gdp_bytes) = self.capture_gdp_snapshot(slot_id)
        {
            let mtp_pos = self.model.engine().slot_mtp_kv_pos(slot_id).unwrap_or(0);
            slot.push_checkpoint(
                M5GdpCheckpoint {
                    len: slot.tokens.len(),
                    mtp_kv_pos: mtp_pos,
                    gdp_bytes,
                },
                self.cfg.max_checkpoints,
            );
        }

        let (generated, stats) = self.decode_slot_locked(
            slot,
            prompt_tokens.len(),
            max_tokens,
            sample,
            first_argmax,
            &first_logits,
            prefill_ms + report.ssd_hydrate_ms,
            &mut on_token,
        )?;

        slot.gpu_mem_bytes = self.model.engine().slot_mem_bytes(slot_id).unwrap_or(0);
        let tick = guard.next_tick();
        if let Ok(s) = get_slot_mut(&mut guard, target_is_parked, slot_idx) {
            s.last_used = tick;
        }
        self.evict_over_ram_budget_locked(&mut guard, slot_id);

        Ok((generated, stats, report))
    }

    pub(crate) fn try_hydrate_from_ssd(
        &self,
        slot: &mut M5HotSlot,
        prompt: &[u32],
        chunks: &[M5PromptChunk],
    ) -> (usize, usize, f64) {
        let Some(ssd) = &self.ssd else {
            return (0, 0, 0.0);
        };
        if chunks.is_empty() {
            return (0, 0, 0.0);
        }
        let mut usable_k = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            if ch.end() >= prompt.len() {
                break;
            }
            let Some(meta) = ssd.lookup_prefix(&ch.prefix_hash) else {
                break;
            };
            if meta.tok_start as usize != ch.start || meta.tok_len as usize != ch.len {
                break;
            }
            if meta.has_gdp() {
                usable_k = i + 1;
            }
        }
        if usable_k == 0 {
            return (0, 0, 0.0);
        }

        let hashes: Vec<[u8; 32]> = chunks[..usable_k].iter().map(|c| c.prefix_hash).collect();
        let t0 = Instant::now();
        let Ok(records) = ssd.hydrate_prefix_chain(&hashes, true) else {
            return (0, 0, 0.0);
        };
        let Some(last_rec) = records.last() else {
            return (0, 0, 0.0);
        };
        if last_rec.gdp_bytes.len() as u64 != self.layout.gdp_snapshot_bytes {
            return (0, 0, 0.0);
        }

        let eng = self.model.engine();
        let mtp_active = self.model.mtp_enabled();
        for rec in &records {
            let load_mtp = mtp_active && rec.meta.has_mtp();
            if eng
                .slice_kv_load(
                    slot.slot_id,
                    rec.meta.tok_start,
                    rec.meta.tok_len,
                    load_mtp,
                    &rec.kv_bytes,
                    &rec.idx_bytes,
                )
                .is_err()
            {
                let _ = eng.slot_reset(slot.slot_id);
                return (0, 0, 0.0);
            }
        }

        let restored_tokens = chunks[usable_k - 1].end();
        let Ok(kv_u32) = u32::try_from(restored_tokens) else {
            let _ = eng.slot_reset(slot.slot_id);
            return (0, 0, 0.0);
        };
        let mtp_u32 = if mtp_active && last_rec.meta.has_mtp() {
            kv_u32.saturating_sub(1)
        } else {
            0
        };
        if eng
            .restore_gdp(slot.slot_id, &last_rec.gdp_bytes, kv_u32, mtp_u32)
            .is_err()
        {
            let _ = eng.slot_reset(slot.slot_id);
            return (0, 0, 0.0);
        }

        slot.tokens.clear();
        slot.tokens.extend_from_slice(&prompt[..restored_tokens]);
        slot.push_checkpoint(
            M5GdpCheckpoint {
                len: restored_tokens,
                mtp_kv_pos: mtp_u32,
                gdp_bytes: last_rec.gdp_bytes.clone(),
            },
            self.cfg.max_checkpoints,
        );
        let hyd_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (usable_k, restored_tokens, hyd_ms)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_slot_locked<C>(
        &self,
        slot: &mut M5HotSlot,
        prompt_tokens: &[u32],
        chunks: &[M5PromptChunk],
        need_logits: bool,
        sync_mtp: bool,
        is_cancelled: &C,
    ) -> Result<(u32, Vec<f32>, usize, f64, bool), ModelError>
    where
        C: Fn() -> bool,
    {
        let start_pos = slot.tokens.len();
        let total = prompt_tokens.len();
        if start_pos >= total {
            return Err(ModelError::InvalidShape(
                "prefill_slot_locked requires at least 1 uncached suffix token".into(),
            ));
        }

        let t0 = Instant::now();
        let mut last_tok = 0u32;
        let mut logits = if need_logits {
            vec![0.0f32; self.model.config.vocab_size]
        } else {
            Vec::new()
        };

        let mut next_chunk_idx = chunks
            .iter()
            .position(|c| c.end() > start_pos)
            .unwrap_or(chunks.len());
        let mut pos = start_pos;
        let mut recorded_chunks = 0usize;
        let eng = self.model.engine();

        while pos < total {
            if is_cancelled() {
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return Ok((last_tok, logits, recorded_chunks, prefill_ms, true));
            }
            let max_step = if pos >= 524_288 {
                128usize
            } else if pos >= 262_144 {
                256usize
            } else {
                512usize
            };
            let mut end = (pos + max_step).min(total);
            if let Some(ch) = chunks.get(next_chunk_idx)
                && ch.end() <= total
                && ch.end() > pos
                && ch.end() < end
            {
                end = ch.end();
            }

            let is_last = end == total;
            let out = eng
                .forward(
                    &prompt_tokens[pos..end],
                    is_last && need_logits,
                    false,
                    false,
                    sync_mtp,
                    if is_last && need_logits {
                        &mut logits
                    } else {
                        &mut []
                    },
                )
                .map_err(metal_err)?;
            slot.tokens.extend_from_slice(&prompt_tokens[pos..end]);
            if let Some(&tok) = out.argmax_tokens.last() {
                last_tok = tok;
            }
            pos = end;

            while let Some(ch) = chunks.get(next_chunk_idx) {
                if ch.end() > pos {
                    break;
                }
                if ch.end() == pos
                    && let Some((gdp_bytes, queued)) =
                        self.maybe_record_chunk_to_ssd(slot.slot_id, ch)
                {
                    if queued {
                        recorded_chunks += 1;
                    }
                    if pos < total && self.cfg.max_checkpoints > 0 {
                        let mtp_pos = eng.slot_mtp_kv_pos(slot.slot_id).unwrap_or(0);
                        slot.push_checkpoint(
                            M5GdpCheckpoint {
                                len: pos,
                                mtp_kv_pos: mtp_pos,
                                gdp_bytes,
                            },
                            self.cfg.max_checkpoints,
                        );
                    }
                }
                next_chunk_idx += 1;
            }
        }

        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((last_tok, logits, recorded_chunks, prefill_ms, false))
    }

    fn maybe_record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
    ) -> Option<(Vec<u8>, bool)> {
        let ssd = self.ssd.as_ref()?;
        if ssd.lookup_prefix(&chunk.prefix_hash).is_some() {
            return None;
        }
        let eng = self.model.engine();
        let include_mtp = self.model.mtp_enabled();
        let layers = usize::try_from(self.layout.num_dsa_layers).ok()? + usize::from(include_mtp);
        let kv_bytes_len =
            layers * chunk.len * usize::try_from(self.layout.dsa_kv_row_bytes).ok()?;
        let idx_bytes_len =
            layers * chunk.len * usize::try_from(self.layout.dsa_idx_row_bytes).ok()?;
        let tok_start = u32::try_from(chunk.start).ok()?;
        let tok_len = u32::try_from(chunk.len).ok()?;

        let mut kv_bytes = vec![0u8; kv_bytes_len];
        let mut idx_bytes = vec![0u8; idx_bytes_len];
        eng.slice_kv_copy(
            slot_id,
            tok_start,
            tok_len,
            include_mtp,
            &mut kv_bytes,
            &mut idx_bytes,
        )
        .ok()?;
        let gdp_bytes = self.capture_gdp_snapshot(slot_id).ok()?;

        let rec = M5ChunkRecord {
            meta: M5ChunkMeta {
                flags: M5S1_FLAG_HAS_GDP | if include_mtp { M5S1_FLAG_HAS_MTP } else { 0 },
                kv_mode: self.layout.kv_mode,
                tok_start,
                tok_len,
                num_dsa_layers: self.layout.num_dsa_layers,
                num_gdp_layers: self.layout.num_gdp_layers,
                dsa_kv_row_bytes: self.layout.dsa_kv_row_bytes,
                dsa_idx_row_bytes: self.layout.dsa_idx_row_bytes,
                model_fingerprint: *self.model.model_fingerprint(),
                prefix_hash: chunk.prefix_hash,
                content_hash: chunk.content_hash,
                kv_len: u64::try_from(kv_bytes.len()).unwrap_or(0),
                idx_len: u64::try_from(idx_bytes.len()).unwrap_or(0),
                gdp_len: u64::try_from(gdp_bytes.len()).unwrap_or(0),
                hypic_len: 0,
                kv_idx_blake3: [0u8; 32],
                gdp_blake3: [0u8; 32],
                hypic_blake3: [0u8; 32],
            },
            kv_bytes,
            idx_bytes,
            gdp_bytes: gdp_bytes.clone(),
            hypic_bytes: Vec::new(),
        };
        let queued = ssd.put_async(rec).unwrap_or(false);
        Some((gdp_bytes, queued))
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

    #[allow(clippy::too_many_arguments)]
    fn decode_slot_locked<F>(
        &self,
        slot: &mut M5HotSlot,
        prompt_len: usize,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        first_argmax: u32,
        first_logits: &[f32],
        total_prefill_ms: f64,
        on_token: &mut F,
    ) -> Result<(Vec<u32>, Mistral5DecodeStats), ModelError>
    where
        F: FnMut(u32) -> bool,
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
            return Ok((generated, stats));
        }

        let eos = self.model.tokenizer.eos_id().0;
        let mut cur_tok = if need_logits {
            sample_from_logits(first_logits, sample, &mut rng)
        } else {
            first_argmax
        };

        let t_dec = Instant::now();
        generated.push(cur_tok);
        stats.completion_tokens = 1;
        if cur_tok == eos || !on_token(cur_tok) || generated.len() >= max_tokens {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok((generated, stats));
        }

        let eng = self.model.engine();
        let v = self.model.config.vocab_size;

        if !mtp {
            let mut logits_buf = if need_logits {
                vec![0.0f32; v]
            } else {
                Vec::new()
            };
            while generated.len() < max_tokens {
                let t_step = Instant::now();
                let out = eng
                    .forward(
                        &[cur_tok],
                        need_logits,
                        false,
                        false,
                        false,
                        if need_logits {
                            &mut logits_buf
                        } else {
                            &mut []
                        },
                    )
                    .map_err(metal_err)?;
                slot.tokens.push(cur_tok);
                stats.verify_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                stats.verify_steps += 1;

                let next_tok = if need_logits {
                    sample_from_logits(&logits_buf, sample, &mut rng)
                } else {
                    out.argmax_tokens.first().copied().unwrap_or(eos)
                };
                generated.push(next_tok);
                stats.completion_tokens = generated.len();
                if next_tok == eos || !on_token(next_tok) {
                    break;
                }
                cur_tok = next_tok;
            }
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok((generated, stats));
        }

        let depth = u32::try_from(self.model.config.mtp_depth.min(3)).unwrap_or(3);
        let mut verify_logits = if need_logits {
            vec![0.0f32; 4 * v]
        } else {
            Vec::new()
        };
        let mut verify_buf = Vec::with_capacity(4);

        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let d = depth.min(u32::try_from(remaining.saturating_sub(1)).unwrap_or(depth));
            let t_dr = Instant::now();
            let drafts = if d > 0 {
                eng.mtp_draft(cur_tok, d).map_err(metal_err)?.draft_tokens
            } else {
                Vec::new()
            };
            stats.draft_ms += t_dr.elapsed().as_secs_f64() * 1000.0;
            stats.draft_proposed += drafts.len();

            verify_buf.clear();
            verify_buf.push(cur_tok);
            verify_buf.extend_from_slice(&drafts);
            let l_len = verify_buf.len();

            let t_vf = Instant::now();
            let step = eng
                .forward(
                    &verify_buf,
                    false,
                    need_logits,
                    true,
                    false,
                    if need_logits {
                        &mut verify_logits[..l_len * v]
                    } else {
                        &mut []
                    },
                )
                .map_err(metal_err)?;
            stats.verify_ms += t_vf.elapsed().as_secs_f64() * 1000.0;
            stats.verify_steps += 1;

            let mut accepted_in_verify = 1usize;
            let mut stopped = false;
            let mut next_tok = eos;
            let mut matched_all = true;

            for (i, &cand) in drafts.iter().enumerate() {
                if need_logits {
                    let row = &verify_logits[i * v..(i + 1) * v];
                    match verify_sampled_draft(row, cand, sample, &mut rng) {
                        Ok(()) => {
                            stats.draft_accepted += 1;
                            accepted_in_verify += 1;
                            generated.push(cand);
                            if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                                stopped = true;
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
                } else {
                    let tgt = step.argmax_tokens.get(i).copied().unwrap_or(eos);
                    if tgt == cand {
                        stats.draft_accepted += 1;
                        accepted_in_verify += 1;
                        generated.push(cand);
                        if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                            stopped = true;
                            matched_all = false;
                            break;
                        }
                    } else {
                        next_tok = tgt;
                        matched_all = false;
                        break;
                    }
                }
            }

            if matched_all {
                let last_idx = drafts.len();
                next_tok = if need_logits {
                    let row = &verify_logits[last_idx * v..(last_idx + 1) * v];
                    sample_from_logits(row, sample, &mut rng)
                } else {
                    step.argmax_tokens.get(last_idx).copied().unwrap_or(eos)
                };
            }

            let t_cm = Instant::now();
            eng.commit_spec(&verify_buf[..accepted_in_verify])
                .map_err(metal_err)?;
            slot.tokens
                .extend_from_slice(&verify_buf[..accepted_in_verify]);
            stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;

            if stopped {
                stats.completion_tokens = generated.len();
                break;
            }

            generated.push(next_tok);
            stats.completion_tokens = generated.len();
            if next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens {
                break;
            }
            cur_tok = next_tok;
        }

        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, stats))
    }
}
