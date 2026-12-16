//! Lossless greedy and stochastic `DFlash2` (`L = 8`) block-diffusion speculative decode loops.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::oxil_metal::RawBuf;
use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::direct_target::DirectVerifyState;
use crate::qwen4::mtp_decode::{MtpDecodeStats, build_mtp_stats};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};
use crate::qwen4::spec_tree::{
    SpecTreePlan, gather_tree_seq_3d, spec_tree_enabled, verify_greedy_tree,
};
use crate::qwen4::spec_verify::VerifyState;

enum PendingTaps {
    Tensor(Tensor),
    DirectRaw {
        buf: RawBuf,
        is_f16: bool,
        n_ctx: usize,
    },
}

enum VerifyBackendState {
    Direct(DirectVerifyState),
    Mlx {
        state: VerifyState,
        taps: Option<Tensor>,
    },
}

impl DFlash2DraftModel {
    /// Runs 100% lossless greedy `DFlash2` (`block_size = 8`) speculative decoding and returns
    /// `(generated_tokens_including_first, stats)` matching baseline greedy decode bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy_speculative(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_cache: &mut Qwen4Cache,
        ring: &mut DFlashKvRing,
        first_token: TokenId,
        decode_steps: usize,
    ) -> Result<(Vec<u32>, MtpDecodeStats), ModelError> {
        let mut generated = Vec::with_capacity(1 + decode_steps);
        generated.push(first_token.0);
        let mut committed = Vec::new();
        let stats = self.decode_streaming_speculative(
            model,
            backend,
            target_cache,
            ring,
            first_token,
            decode_steps,
            None,
            &mut committed,
            &mut |tok| {
                generated.push(tok.0);
                true
            },
        )?;
        Ok((generated, stats))
    }

    /// Streams 100% lossless `DFlash2` (`block_size = 8`) speculative decoding (greedy when
    /// `sample_cfg` is `None`, or exact Leviathan rejection sampling when `Some`), calling
    /// `on_token` for every committed token and halting cleanly if it returns `false`.
    ///
    /// Appends every token committed into `target_cache` and `ring` into `committed_tokens` so
    /// `HotSession` stays bit-exact even when EOS/stop fires mid-block.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_streaming_speculative<F>(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_cache: &mut Qwen4Cache,
        ring: &mut DFlashKvRing,
        first_token: TokenId,
        max_new_tokens: usize,
        sample_cfg: Option<MtpSampleConfig>,
        committed_tokens: &mut Vec<TokenId>,
        on_token: &mut F,
    ) -> Result<MtpDecodeStats, ModelError>
    where
        F: FnMut(TokenId) -> bool,
    {
        let num_props = self.config().num_proposals();
        let tap_layers = &self.config().target_layer_ids;
        let tap_width = to_i32(tap_layers.len() * self.config().hidden_size)?;
        let temp = sample_cfg.map_or(0.0, |c| c.temperature);
        let mut prng = sample_cfg.map(|c| SplitMixRng::from_seed(c.seed));
        let mut seen_tokens: Option<HashSet<u32>> = sample_cfg
            .filter(|c| c.has_presence_penalty())
            .map(|_| HashSet::from([first_token.0]));

        let mut cur_tok = first_token;
        let mut verify_steps = 0usize;
        let mut proposed_drafts = 0usize;
        let mut accepted_drafts = 0usize;
        let mut produced = 0usize;
        let mut draft_secs = 0.0_f64;
        let mut verify_secs = 0.0_f64;
        let mut commit_secs = 0.0_f64;
        let mut uniforms = vec![0.0_f32; num_props];
        let mut pending_taps: Option<PendingTaps> = None;

        let t_start = Instant::now();
        while produced < max_new_tokens {
            let remaining = max_new_tokens - produced;
            if remaining == 1 {
                match pending_taps.take() {
                    Some(PendingTaps::Tensor(taps)) => {
                        self.append_context_hidden_lazy(backend, &taps, ring)?;
                    }
                    Some(PendingTaps::DirectRaw { buf, is_f16, n_ctx }) => {
                        let _ = self
                            .append_context_raw_direct(model, backend, buf, is_f16, n_ctx, ring)?;
                    }
                    None => {}
                }
                let tv = Instant::now();
                let need_logits = sample_cfg.is_some();
                if let Some(dir) = model.try_forward_verify_direct(
                    backend,
                    &[cur_tok],
                    1,
                    0,
                    target_cache,
                    tap_layers,
                    self.tap_mode(),
                    need_logits,
                )? {
                    let next_tok = if let Some(logits) = dir.logits.as_ref() {
                        select_single_token(
                            backend,
                            logits,
                            sample_cfg,
                            prng.as_mut(),
                            seen_tokens.as_ref(),
                        )?
                    } else {
                        TokenId(dir.argmax_tokens[0])
                    };
                    verify_secs += tv.elapsed().as_secs_f64();
                    let tc = Instant::now();
                    let kept_raw = model.commit_verify_direct(target_cache, &dir.state, &[0])?;
                    committed_tokens.push(cur_tok);
                    ring.observe_token_ids(&[cur_tok]);
                    if let Some((buf, is_f16, n_ctx)) = kept_raw {
                        let _ = self
                            .append_context_raw_direct(model, backend, buf, is_f16, n_ctx, ring)?;
                    }
                    commit_secs += tc.elapsed().as_secs_f64();
                    verify_steps += 1;
                    produced += 1;
                    let _ = on_token(next_tok);
                    break;
                }
                let (logits, _, _, maybe_taps) = model.forward_verify_batch_tapped(
                    backend,
                    &[cur_tok],
                    target_cache,
                    tap_layers,
                    self.tap_mode(),
                )?;
                let next_tok = select_single_token(
                    backend,
                    &logits,
                    sample_cfg,
                    prng.as_mut(),
                    seen_tokens.as_ref(),
                )?;
                verify_secs += tv.elapsed().as_secs_f64();
                let tc = Instant::now();
                committed_tokens.push(cur_tok);
                ring.observe_token_ids(&[cur_tok]);
                if let Some(taps) = maybe_taps {
                    self.append_context_hidden(backend, &taps, ring)?;
                }
                commit_secs += tc.elapsed().as_secs_f64();
                verify_steps += 1;
                produced += 1;
                let _ = on_token(next_tok);
                break;
            }

            let td = Instant::now();
            if let Some(r) = prng.as_mut() {
                for u in &mut uniforms {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *u = r.next_unit() as f32;
                    }
                }
            }
            let path = match pending_taps.take() {
                Some(PendingTaps::DirectRaw { buf, is_f16, n_ctx }) => {
                    if let Some(p) = self.try_propose_block_direct_raw(
                        model,
                        backend,
                        cur_tok,
                        ring,
                        Some((buf, is_f16, n_ctx)),
                        temp,
                        &uniforms,
                    )? {
                        p
                    } else {
                        let _ = self
                            .append_context_raw_direct(model, backend, buf, is_f16, n_ctx, ring)?;
                        self.propose_block_fused(
                            model, backend, cur_tok, ring, None, temp, &uniforms,
                        )?
                    }
                }
                Some(PendingTaps::Tensor(taps)) => self.propose_block_fused(
                    model,
                    backend,
                    cur_tok,
                    ring,
                    Some(&taps),
                    temp,
                    &uniforms,
                )?,
                None => {
                    self.propose_block_fused(model, backend, cur_tok, ring, None, temp, &uniforms)?
                }
            };
            draft_secs += td.elapsed().as_secs_f64();

            let max_props = num_props.min(remaining - 1);
            let (tree_plan, active_props) = if sample_cfg.is_none()
                && max_props == num_props
                && spec_tree_enabled()
                && model.can_verify_tree(target_cache)
                && let Some(tree) = path
                    .greedy_tree
                    .as_ref()
                    .filter(|t| t.has_fork() && t.tokens.len() == 1 + max_props)
            {
                (tree.clone(), max_props)
            } else {
                let dyn_k = path.dynamic_k.clamp(2, num_props).min(max_props);
                let mut verify_toks = Vec::with_capacity(1 + dyn_k);
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&path.tokens[..dyn_k]);
                (SpecTreePlan::linear(verify_toks), dyn_k)
            };

            let tv = Instant::now();
            let need_logits = sample_cfg.is_some();
            let (accepted_toks, node_indices, bonus_or_fix, v_state) = if let Some(dir) = model
                .try_forward_verify_direct(
                    backend,
                    &tree_plan.tokens,
                    tree_plan.trunk_len,
                    tree_plan.fork_idx,
                    target_cache,
                    tap_layers,
                    self.tap_mode(),
                    need_logits,
                )? {
                let (acc_t, n_idx, b_fix) = if let (Some(cfg), Some(r), Some(logits)) =
                    (sample_cfg, prng.as_mut(), dir.logits.as_ref())
                {
                    let target_dists = SparseDist::from_tensor_rows_penalized(
                        backend,
                        logits,
                        tree_plan.tokens.len(),
                        cfg,
                        seen_tokens.as_ref(),
                        &path.tokens[..active_props],
                    )?;
                    let (acc, fix) = verify_stochastic_chain(
                        &path.tokens[..active_props],
                        &path.candidate_ids[..active_props],
                        &path.q_rows[..active_props],
                        &target_dists,
                        r,
                    );
                    (
                        path.tokens[..acc].to_vec(),
                        (0..=acc).collect::<Vec<usize>>(),
                        fix,
                    )
                } else {
                    let raw_ids: Vec<i32> = dir
                        .argmax_tokens
                        .iter()
                        .map(|&id| i32::try_from(id).unwrap_or(0))
                        .collect();
                    if tree_plan.has_fork() {
                        let out = verify_greedy_tree(&tree_plan, &raw_ids)?;
                        (out.accepted_tokens, out.node_indices, out.bonus_or_fix)
                    } else {
                        let (acc, fix) =
                            verify_greedy_chain(&path.tokens[..active_props], &raw_ids)?;
                        (
                            path.tokens[..acc].to_vec(),
                            (0..=acc).collect::<Vec<usize>>(),
                            fix,
                        )
                    }
                };
                let _ = dir.raw_taps;
                (acc_t, n_idx, b_fix, VerifyBackendState::Direct(dir.state))
            } else {
                let (logits, _, verify_state, maybe_taps) = if tree_plan.has_fork() {
                    model.forward_verify_tree_tapped(
                        backend,
                        &tree_plan,
                        target_cache,
                        tap_layers,
                        self.tap_mode(),
                    )?
                } else {
                    model.forward_verify_batch_tapped(
                        backend,
                        &tree_plan.tokens,
                        target_cache,
                        tap_layers,
                        self.tap_mode(),
                    )?
                };
                let (acc_t, n_idx, b_fix) = if let (Some(cfg), Some(r)) =
                    (sample_cfg, prng.as_mut())
                {
                    let target_dists = SparseDist::from_tensor_rows_penalized(
                        backend,
                        &logits,
                        tree_plan.tokens.len(),
                        cfg,
                        seen_tokens.as_ref(),
                        &path.tokens[..active_props],
                    )?;
                    let (acc, fix) = verify_stochastic_chain(
                        &path.tokens[..active_props],
                        &path.candidate_ids[..active_props],
                        &path.q_rows[..active_props],
                        &target_dists,
                        r,
                    );
                    (
                        path.tokens[..acc].to_vec(),
                        (0..=acc).collect::<Vec<usize>>(),
                        fix,
                    )
                } else if tree_plan.has_fork() {
                    let raw_ids = backend.argmax_tokens(&logits)?;
                    let out = verify_greedy_tree(&tree_plan, &raw_ids)?;
                    (out.accepted_tokens, out.node_indices, out.bonus_or_fix)
                } else {
                    let raw_ids = backend.argmax_tokens(&logits)?;
                    let (acc, fix) = verify_greedy_chain(&path.tokens[..active_props], &raw_ids)?;
                    (
                        path.tokens[..acc].to_vec(),
                        (0..=acc).collect::<Vec<usize>>(),
                        fix,
                    )
                };
                (
                    acc_t,
                    n_idx,
                    b_fix,
                    VerifyBackendState::Mlx {
                        state: verify_state,
                        taps: maybe_taps,
                    },
                )
            };
            let accepted = accepted_toks.len();
            verify_secs += tv.elapsed().as_secs_f64();

            // Emit to `on_token` BEFORE committing so mid-block EOS/stop rolls back any
            // post-EOS draft tokens and keeps `HotSession` 100% aligned for Turn 2 `hot_live`!
            let mut stop = false;
            let mut emitted_drafts = 0usize;
            for &d in &accepted_toks {
                produced += 1;
                if !on_token(d) {
                    stop = true;
                    break;
                }
                emitted_drafts += 1;
            }
            if !stop {
                produced += 1;
                if !on_token(bonus_or_fix) {
                    stop = true;
                }
            }

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            let commit_indices = &node_indices[..keep];
            match v_state {
                VerifyBackendState::Direct(d_state) => {
                    if let Some((buf, is_f16, n_ctx)) =
                        model.commit_verify_direct(target_cache, &d_state, commit_indices)?
                    {
                        pending_taps = Some(PendingTaps::DirectRaw { buf, is_f16, n_ctx });
                    }
                }
                VerifyBackendState::Mlx {
                    state: verify_state,
                    taps: maybe_taps,
                } => {
                    if tree_plan.has_fork() {
                        model.commit_verify_tree_state(
                            backend,
                            target_cache,
                            verify_state,
                            commit_indices,
                        )?;
                    } else {
                        model.commit_verify_state(backend, target_cache, verify_state, keep)?;
                    }
                    if let Some(taps) = maybe_taps {
                        let kept_taps = gather_tree_seq_3d(
                            backend,
                            &taps,
                            &tree_plan,
                            commit_indices,
                            tap_width,
                        )?;
                        pending_taps = Some(PendingTaps::Tensor(kept_taps));
                    }
                }
            }
            let committed_step: Vec<TokenId> = commit_indices
                .iter()
                .map(|&idx| tree_plan.tokens[idx])
                .collect();
            committed_tokens.extend_from_slice(&committed_step);
            ring.observe_token_ids(&committed_step);
            if let Some(seen) = seen_tokens.as_mut() {
                for &d in &accepted_toks[..emitted_drafts] {
                    seen.insert(d.0);
                }
                if !stop {
                    seen.insert(bonus_or_fix.0);
                }
            }
            commit_secs += tc.elapsed().as_secs_f64();

            verify_steps += 1;
            proposed_drafts += active_props;
            accepted_drafts += accepted;
            if verify_steps.is_multiple_of(32) {
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = bonus_or_fix;
            if stop {
                break;
            }
        }
        match pending_taps.take() {
            Some(PendingTaps::Tensor(taps)) => {
                self.append_context_hidden(backend, &taps, ring)?;
            }
            Some(PendingTaps::DirectRaw { buf, is_f16, n_ctx }) => {
                let _ = self.append_context_raw_direct(model, backend, buf, is_f16, n_ctx, ring)?;
            }
            None => {}
        }
        ring.materialize(backend)?;
        backend.synchronize()?;
        Ok(build_mtp_stats(
            num_props,
            verify_steps,
            produced,
            proposed_drafts,
            accepted_drafts,
            t_start.elapsed().as_secs_f64(),
            draft_secs,
            verify_secs,
            commit_secs,
        ))
    }
}

pub(super) fn select_single_token(
    backend: &MlxBackend,
    logits: &Tensor,
    sample_cfg: Option<MtpSampleConfig>,
    rng: Option<&mut SplitMixRng>,
    seen_tokens: Option<&HashSet<u32>>,
) -> Result<TokenId, ModelError> {
    if let (Some(cfg), Some(r)) = (sample_cfg, rng) {
        let dists =
            SparseDist::from_tensor_rows_penalized(backend, logits, 1, cfg, seen_tokens, &[])?;
        Ok(TokenId(dists[0].sample(r)))
    } else {
        let id = u32::try_from(backend.argmax_last_token(logits)?)
            .map_err(|_| ModelError::InvalidShape("negative argmax token id".into()))?;
        Ok(TokenId(id))
    }
}

pub(super) fn verify_greedy_chain(
    drafts: &[TokenId],
    target_argmax: &[i32],
) -> Result<(usize, TokenId), ModelError> {
    let mut accepted = 0usize;
    let first = u32::try_from(target_argmax[0])
        .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))?;
    let mut bonus_or_fix = TokenId(first);
    for (i, &draft) in drafts.iter().enumerate() {
        let pred = u32::try_from(target_argmax[i])
            .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))?;
        if TokenId(pred) == draft {
            accepted += 1;
            let next = u32::try_from(target_argmax[i + 1])
                .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))?;
            bonus_or_fix = TokenId(next);
        } else {
            bonus_or_fix = TokenId(pred);
            break;
        }
    }
    Ok((accepted, bonus_or_fix))
}

pub(super) fn verify_stochastic_chain(
    drafts: &[TokenId],
    candidate_ids: &[Vec<u32>],
    q_rows: &[Vec<f32>],
    target_dists: &[SparseDist],
    rng: &mut SplitMixRng,
) -> (usize, TokenId) {
    let mut accepted = 0usize;
    for s in 0..drafts.len() {
        let d = drafts[s].0;
        let q_dist = SparseDist::from_pairs(&candidate_ids[s], &q_rows[s]);
        let q_d = q_dist.prob(d);
        let p_d = target_dists[s].prob(d);
        if q_d > 0.0 && rng.next_unit() * q_d <= p_d {
            accepted += 1;
        } else {
            let fix = target_dists[s].sample_residual(&q_dist, rng);
            return (accepted, TokenId(fix));
        }
    }
    let bonus = target_dists[drafts.len()].sample(rng);
    (accepted, TokenId(bonus))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_stochastic_rejection_preserves_exact_target_marginal() {
        let cand_ids = vec![vec![0u32, 1, 2, 3]];
        let q_rows = vec![vec![0.50_f32, 0.30, 0.15, 0.05]];
        let target_p = [0.20_f32, 0.45, 0.25, 0.10];
        let target_dists = vec![
            SparseDist::from_pairs(&[0, 1, 2, 3], &target_p),
            SparseDist::from_pairs(&[0], &[1.0]),
        ];
        let mut rng = SplitMixRng::from_seed(Some(42));
        let mut counts = [0u64; 4];
        let trials = 200_000u64;
        for _ in 0..trials {
            let q_dist = SparseDist::from_pairs(&cand_ids[0], &q_rows[0]);
            let d = TokenId(q_dist.sample(&mut rng));
            let (acc, tok) =
                verify_stochastic_chain(&[d], &cand_ids, &q_rows, &target_dists, &mut rng);
            let emitted = if acc == 1 { d.0 } else { tok.0 };
            counts[emitted as usize] += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        for i in 0..4 {
            let emp = (counts[i] as f64) / (trials as f64);
            let err = (emp - f64::from(target_p[i])).abs();
            assert!(
                err < 0.005,
                "token {i}: empirical {emp} vs target {}",
                target_p[i]
            );
        }
    }
}
