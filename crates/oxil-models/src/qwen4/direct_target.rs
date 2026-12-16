//! Zero-MLX 2-Command-Buffer direct Metal 3/4 execution for [`Qwen4MoeModel`].
//!
//! Executes Embed + all 40 hybrid GDN/QSA/PLE/MoE layers + Final HC + fused `lm_head + tile-argmax`
//! inside TWO early-kicked Metal 3/4 Command Buffers (`CB_0` = Layers `0..3`, `CB_1` = Layers
//! `4..39` + `lm_head`), plus 1-CB GPU commit/rollback across all layers.
//!
//! Automatically falls back to `libmlx` for non-affine FITQ (`Trellis`/`Plain8`) checkpoints or
//! when `OXIL_NO_DIRECT_QWEN4=1` is set.

use oxil_backend::oxil_metal::{self, Qwen4LayerCacheDesc, Qwen4PlanDesc, RawBuf};
use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache, to_i32};
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::dflash_direct::prefer_metal4_queue;
pub(crate) use crate::qwen4::direct_plan::DirectQwen4Cache;
use crate::qwen4::qsa_indexer::{
    QUEST_EXACT_DIRECT_LIMIT, QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT, QUEST_MID_PAGE_TOPK,
    QUEST_PAGE_BLOCKS, QsaIndexer,
};
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

/// Captured snapshot state for committing a direct Metal speculative verify step.
pub(super) struct DirectVerifyState {
    plan: Qwen4PlanDesc,
    caches: Vec<Qwen4LayerCacheDesc>,
    tokens: Vec<TokenId>,
    trunk_len: usize,
    fork_idx: usize,
    snap_gen: u64,
}

/// Result of a direct Metal speculative verify step (`1 <= L <= 8`, linear or 2-branch tree).
pub(super) struct DirectVerifyOut {
    pub(super) argmax_tokens: Vec<u32>,
    pub(super) logits: Option<Tensor>,
    pub(super) state: DirectVerifyState,
    pub(super) raw_taps: Option<(RawBuf, bool, usize)>,
}

fn alloc_zeros_act(
    backend: &MlxBackend,
    shape: &[i32],
    act_is_f16: bool,
) -> Result<Tensor, ModelError> {
    if act_is_f16 {
        Ok(backend.zeros_f16(shape)?)
    } else {
        Ok(backend.zeros_bf16(shape)?)
    }
}

impl Qwen4MoeModel {
    fn take_direct_logits_buf(
        &self,
        backend: &MlxBackend,
        l: usize,
        act_is_f16: bool,
    ) -> Result<Tensor, ModelError> {
        if let Ok(mut guard) = self.direct_plan.lock()
            && let Some(dc) = guard.as_mut()
        {
            if l == 1 {
                if let Some(buf) = dc.logits_l1_buf.take() {
                    return Ok(buf);
                }
            } else if let Some((cached_l, buf)) = dc.logits_batch_buf.take()
                && cached_l == l
            {
                return Ok(buf);
            }
        }
        alloc_zeros_act(
            backend,
            &[1, to_i32(l)?, to_i32(self.config.vocab_size)?],
            act_is_f16,
        )
    }

    fn store_direct_logits_buf(&self, l: usize, buf: Tensor) {
        if let Ok(mut guard) = self.direct_plan.lock()
            && let Some(dc) = guard.as_mut()
        {
            if l == 1 {
                dc.logits_l1_buf = Some(buf);
            } else {
                dc.logits_batch_buf = Some((l, buf));
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn prepare_direct_caches(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        cache: &mut Qwen4Cache,
        seq_len: usize,
        has_fork: bool,
    ) -> Result<Option<Vec<Qwen4LayerCacheDesc>>, ModelError> {
        let act_f16 = plan.act_is_f16;
        let act_dt = u32::from(act_f16);
        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let mut out = Vec::with_capacity(self.layers.len());

        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(g), LayerCache::Gdn(c)) => {
                    let has_state = c.recurrent_state.is_some();
                    if c.recurrent_state.is_none() {
                        let z = backend.zeros_f32(&[1, to_i32(g.num_v_heads)?, 128, 128])?;
                        backend.eval(&z)?;
                        c.recurrent_state = Some(z);
                    }
                    let conv_dim = (2 * g.num_k_heads + g.num_v_heads) * g.head_k_dim;
                    if c.conv_state.is_none() {
                        let z = alloc_zeros_act(backend, &[1, 3, to_i32(conv_dim)?], act_f16)?;
                        backend.eval(&z)?;
                        c.conv_state = Some(z);
                    }
                    let st_info = backend.ensure_mutable_metal_buf(
                        c.recurrent_state
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing gdn state".into()))?,
                    )?;
                    let cv_info =
                        backend.ensure_mutable_metal_buf(c.conv_state.as_mut().ok_or_else(
                            || ModelError::InvalidShape("missing gdn conv".into()),
                        )?)?;
                    if st_info.dtype != 2 || cv_info.dtype != act_dt {
                        return Ok(None);
                    }
                    let (ple_buf, ple_off) = if let Some(ple) = layer.ple.as_ref() {
                        if c.ple_conv_state.is_none() {
                            let z = alloc_zeros_act(
                                backend,
                                &[1, to_i32(ple.short_conv_state_len)?, to_i32(hc * h)?],
                                act_f16,
                            )?;
                            backend.eval(&z)?;
                            c.ple_conv_state = Some(z);
                        }
                        let pi = backend.ensure_mutable_metal_buf(
                            c.ple_conv_state.as_mut().ok_or_else(|| {
                                ModelError::InvalidShape("missing ple conv".into())
                            })?,
                        )?;
                        if pi.dtype != act_dt {
                            return Ok(None);
                        }
                        (pi.raw.mtl_buf, pi.raw.offset)
                    } else {
                        (0, 0)
                    };
                    out.push(Qwen4LayerCacheDesc {
                        gdn_state_buf: st_info.raw.mtl_buf,
                        gdn_state_off: st_info.raw.offset,
                        gdn_conv_buf: cv_info.raw.mtl_buf,
                        gdn_conv_off: cv_info.raw.offset,
                        gdn_has_state: has_state,
                        ple_conv_buf: ple_buf,
                        ple_conv_off: ple_off,
                        kv_is_tq4: false,
                        kv_cap: 0,
                        kv_offset: 0,
                        rope_offset: 0,
                        k_main_buf: 0,
                        k_main_off: 0,
                        k_sc_buf: 0,
                        k_sc_off: 0,
                        v_main_buf: 0,
                        v_main_off: 0,
                        v_sc_buf: 0,
                        v_sc_off: 0,
                        raw_tail_buf: 0,
                        raw_tail_off: 0,
                        raw_tail_len: 0,
                        pooled_buf: 0,
                        pooled_off: 0,
                        pooled_blocks: 0,
                        quest_buf: 0,
                        quest_off: 0,
                        quest_pages: 0,
                        quest_page_blocks: 16,
                        quest_page_topk: 0,
                    });
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                    let is_tq4 = c.kv_mode == KvQuantMode::TurboQuant4;
                    if is_tq4 && (fa.head_dim != 256 || fa.num_heads != fa.num_kv_heads * 8) {
                        return Ok(None);
                    }
                    let needed = c.offset + seq_len;
                    let cur_cap = if is_tq4 {
                        c.k_tq4
                            .as_ref()
                            .and_then(|t| t.codes.shape().get(2).copied())
                            .unwrap_or(0)
                    } else {
                        c.keys
                            .as_ref()
                            .and_then(|t| t.shape().get(2).copied())
                            .unwrap_or(0)
                    };
                    if cur_cap < needed {
                        reserve_attention_cache(backend, c, &self.config, needed)?;
                    }
                    let cr = fa.indexer.compress_ratio;
                    let idx_dim = fa.indexer.head_dim;
                    let min_blks = c.pooled_blocks + 4;
                    if c.pooled_index_keys
                        .as_ref()
                        .and_then(|t| t.shape().get(2).copied())
                        .unwrap_or(0)
                        < min_blks
                    {
                        let cap_b = min_blks.next_multiple_of(64);
                        let fresh = alloc_zeros_act(
                            backend,
                            &[1, 1, to_i32(cap_b)?, to_i32(idx_dim)?],
                            act_f16,
                        )?;
                        let next = if let Some(old) = c.pooled_index_keys.take()
                            && c.pooled_blocks > 0
                        {
                            let pb = to_i32(c.pooled_blocks)?;
                            let prev = backend.slice(
                                &old,
                                &[0, 0, 0, 0],
                                &[1, 1, pb, to_i32(idx_dim)?],
                            )?;
                            backend.slice_update_inplace(
                                fresh,
                                &prev,
                                &[0, 0, 0, 0],
                                &[1, 1, pb, to_i32(idx_dim)?],
                            )?
                        } else {
                            fresh
                        };
                        backend.eval(&next)?;
                        c.pooled_index_keys = Some(next);
                    }
                    // Ensure fixed `[1, compress_ratio, idx_dim]` raw_index_tail buffer.
                    if c.raw_index_tail
                        .as_ref()
                        .and_then(|t| t.shape().get(1).copied())
                        .unwrap_or(0)
                        < cr
                    {
                        let fresh =
                            alloc_zeros_act(backend, &[1, to_i32(cr)?, to_i32(idx_dim)?], act_f16)?;
                        let next = if let Some(old) = c.raw_index_tail.take()
                            && c.raw_index_tail_len > 0
                        {
                            let tl = to_i32(c.raw_index_tail_len)?;
                            let id = to_i32(idx_dim)?;
                            let prev = backend.slice(&old, &[0, 0, 0], &[1, tl, id])?;
                            backend.slice_update_inplace(fresh, &prev, &[0, 0, 0], &[1, tl, id])?
                        } else {
                            fresh
                        };
                        backend.eval(&next)?;
                        c.raw_index_tail = Some(next);
                    }

                    // Keep 2-level Quest bounds fresh once every 64 tokens (> 40K ctx or override).
                    let eff_blks = if has_fork {
                        c.pooled_blocks
                    } else {
                        c.pooled_blocks + (c.raw_index_tail_len + seq_len) / cr
                    };
                    let force_exact = c.qsa_quest_pages_override == Some(0);
                    let (page_topk, direct_limit) = match c.qsa_quest_pages_override {
                        Some(k) if k > 0 => (k, k.saturating_mul(QUEST_PAGE_BLOCKS)),
                        _ if eff_blks <= QUEST_MID_BLOCKS_LIMIT => {
                            (QUEST_MID_PAGE_TOPK, QUEST_EXACT_DIRECT_LIMIT)
                        }
                        _ => (QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT),
                    };
                    let use_quest = !force_exact && eff_blks > direct_limit;
                    if use_quest && c.pooled_blocks / QUEST_PAGE_BLOCKS > c.quest_pages {
                        QsaIndexer::flush_quest_pages(backend, c)?;
                    }
                    let (q_buf, q_off, q_pages, q_topk) = if use_quest
                        && page_topk <= 1024
                        && let Some(qb) = c.quest_bounds.as_ref()
                    {
                        let qi = backend.inspect_metal_buf(qb)?;
                        if qi.is_contiguous && qi.dtype == act_dt {
                            (
                                qi.raw.mtl_buf,
                                qi.raw.offset,
                                u32::try_from(c.quest_pages).unwrap_or(0),
                                u32::try_from(page_topk).unwrap_or(0),
                            )
                        } else {
                            (0, 0, 0, 0)
                        }
                    } else {
                        (0, 0, 0, 0)
                    };

                    let (kv_cap, km, ks, vm, vs) = if is_tq4 {
                        let kt = c
                            .k_tq4
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing k_tq4".into()))?;
                        let cap = kt.codes.shape().get(2).copied().unwrap_or(0);
                        let kc = backend.ensure_mutable_metal_buf(&mut kt.codes)?;
                        let ksc = backend.ensure_mutable_metal_buf(&mut kt.scales)?;
                        let vt = c
                            .v_tq4
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing v_tq4".into()))?;
                        let vc = backend.ensure_mutable_metal_buf(&mut vt.codes)?;
                        let vsc = backend.ensure_mutable_metal_buf(&mut vt.scales)?;
                        if kc.dtype != 4 || vc.dtype != 4 || ksc.dtype != 1 || vsc.dtype != 1 {
                            return Ok(None);
                        }
                        (cap, kc.raw, ksc.raw, vc.raw, vsc.raw)
                    } else {
                        let k = c
                            .keys
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing keys".into()))?;
                        let cap = k.shape().get(2).copied().unwrap_or(0);
                        let ki = backend.ensure_mutable_metal_buf(k)?;
                        let v = c
                            .values
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing values".into()))?;
                        let vi = backend.ensure_mutable_metal_buf(v)?;
                        if ki.dtype != act_dt || vi.dtype != act_dt {
                            return Ok(None);
                        }
                        (cap, ki.raw, ki.raw, vi.raw, vi.raw)
                    };
                    let tail_info =
                        backend.ensure_mutable_metal_buf(c.raw_index_tail.as_mut().ok_or_else(
                            || ModelError::InvalidShape("missing raw_tail".into()),
                        )?)?;
                    let pool_info = backend.ensure_mutable_metal_buf(
                        c.pooled_index_keys
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing pooled".into()))?,
                    )?;
                    if tail_info.dtype != act_dt || pool_info.dtype != act_dt {
                        return Ok(None);
                    }
                    let rope_off = (to_i32(c.offset)? + c.mrope_position_delta).max(0);
                    out.push(Qwen4LayerCacheDesc {
                        gdn_state_buf: 0,
                        gdn_state_off: 0,
                        gdn_conv_buf: 0,
                        gdn_conv_off: 0,
                        gdn_has_state: false,
                        ple_conv_buf: 0,
                        ple_conv_off: 0,
                        kv_is_tq4: is_tq4,
                        kv_cap: u32::try_from(kv_cap).unwrap_or(0),
                        kv_offset: u32::try_from(c.offset).unwrap_or(0),
                        rope_offset: rope_off,
                        k_main_buf: km.mtl_buf,
                        k_main_off: km.offset,
                        k_sc_buf: ks.mtl_buf,
                        k_sc_off: ks.offset,
                        v_main_buf: vm.mtl_buf,
                        v_main_off: vm.offset,
                        v_sc_buf: vs.mtl_buf,
                        v_sc_off: vs.offset,
                        raw_tail_buf: tail_info.raw.mtl_buf,
                        raw_tail_off: tail_info.raw.offset,
                        raw_tail_len: u32::try_from(c.raw_index_tail_len).unwrap_or(0),
                        pooled_buf: pool_info.raw.mtl_buf,
                        pooled_off: pool_info.raw.offset,
                        pooled_blocks: u32::try_from(c.pooled_blocks).unwrap_or(0),
                        quest_buf: q_buf,
                        quest_off: q_off,
                        quest_pages: q_pages,
                        quest_page_blocks: u32::try_from(QUEST_PAGE_BLOCKS).unwrap_or(16),
                        quest_page_topk: q_topk,
                    });
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(out))
    }

    #[allow(clippy::type_complexity)]
    fn lookup_ple_upfront(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        trunk_len: usize,
        fork_idx: usize,
        cache: &Qwen4Cache,
    ) -> Result<Option<Option<(Tensor, RawBuf, bool)>>, ModelError> {
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter()) {
            if let (Some(ple), LayerCache::Gdn(gc)) = (&layer.ple, slot) {
                let emb =
                    ple.lookup_embeddings_for_direct(backend, tokens, trunk_len, fork_idx, gc)?;
                let info = backend.inspect_metal_buf(&emb)?;
                if !info.is_contiguous
                    || !info.raw.offset.is_multiple_of(16)
                    || (info.dtype != 0 && info.dtype != 1)
                {
                    return Ok(None);
                }
                return Ok(Some(Some((emb, info.raw, info.dtype == 1))));
            }
        }
        Ok(Some(None))
    }

    fn commit_direct_metadata(
        &self,
        cache: &mut Qwen4Cache,
        tokens: &[TokenId],
        commit_indices: &[usize],
    ) {
        let keep = commit_indices.len();
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(gc)) => {
                    if let Some(ple) = layer.ple.as_ref() {
                        ple.advance_history_on_commit(gc, tokens, commit_indices);
                    }
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(ac)) => {
                    let cr = fa.indexer.compress_ratio;
                    let total = ac.raw_index_tail_len + keep;
                    ac.offset += keep;
                    ac.raw_index_len += keep;
                    ac.pooled_blocks += total / cr;
                    ac.raw_index_tail_len = total % cr;
                }
                _ => {}
            }
        }
    }

    /// Runs 1-token direct Metal 3/4 decode (`in_place_commit = true`), optionally capturing
    /// all 40 post-layer materialized `[1, 1, HC*H]` hidden states for the KL/layer oracle.
    pub(super) fn try_forward_decode_one_direct(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
        capture_layers: bool,
    ) -> Result<Option<(Tensor, Vec<Tensor>)>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        let Some(ple_holder) = self.lookup_ple_upfront(backend, &[token], 1, 0, cache)? else {
            return Ok(None);
        };
        let Some(layer_caches) = self.prepare_direct_caches(backend, &plan, cache, 1, false)?
        else {
            return Ok(None);
        };
        let mut logits = self.take_direct_logits_buf(backend, 1, plan.act_is_f16)?;
        let lg_info = backend.ensure_mutable_metal_buf(&mut logits)?;
        let (oracle_tensor, oracle_raw) = if capture_layers {
            let mut t = backend.zeros_f32(&[
                to_i32(self.layers.len())?,
                to_i32(self.config.hc_count * self.config.hidden_size)?,
            ])?;
            let raw = backend.ensure_mutable_metal_buf(&mut t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let ple_arg = ple_holder.as_ref().map(|(_, r, f)| (*r, *f));

        backend.sync_for_metal();
        let _ = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &[token.0],
            1,
            0,
            ple_arg,
            &[],
            0,
            Some(lg_info.raw),
            oracle_raw,
            true,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        self.store_direct_logits_buf(1, logits.clone());
        self.commit_direct_metadata(cache, &[token], &[0]);

        let mut traces = Vec::new();
        if let Some(ot) = oracle_tensor {
            let width = to_i32(self.config.hc_count * self.config.hidden_size)?;
            traces.reserve(self.layers.len());
            for li in 0..self.layers.len() {
                let li_i = to_i32(li)?;
                let row = backend.slice(&ot, &[li_i, 0], &[li_i + 1, width])?;
                traces.push(backend.reshape(&row, &[1, 1, width])?);
            }
        }
        Ok(Some((logits, traces)))
    }

    /// Runs 2-CB Early-Kick direct Metal 3/4 speculative verify (`1 <= L <= 8`, linear or 2-branch
    /// tree). When `need_logits == false` (greedy), skips full logits write via 32 B tile-argmax!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_verify_direct(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        trunk_len: usize,
        fork_idx: usize,
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        need_logits: bool,
    ) -> Result<Option<DirectVerifyOut>, ModelError> {
        let l = tokens.len();
        if l == 0 || l > 8 {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        let has_fork = trunk_len < l;
        let Some(ple_holder) =
            self.lookup_ple_upfront(backend, tokens, trunk_len, fork_idx, cache)?
        else {
            return Ok(None);
        };
        let Some(layer_caches) = self.prepare_direct_caches(backend, &plan, cache, l, has_fork)?
        else {
            return Ok(None);
        };

        let (logits_tensor, logits_raw) = if need_logits {
            let mut t = self.take_direct_logits_buf(backend, l, plan.act_is_f16)?;
            let raw = backend.ensure_mutable_metal_buf(&mut t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let tok_u32: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let tap_u32: Vec<u32> = tap_layers
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let tap_mode_u32 = match tap_mode {
            DFlashTapMode::PostNextHcMix => 0u32,
            DFlashTapMode::LayerOutputMean => 1u32,
        };
        let ple_arg = ple_holder.as_ref().map(|(_, r, f)| (*r, *f));

        backend.sync_for_metal();
        let step_out = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &tok_u32,
            u32::try_from(trunk_len).unwrap_or(0),
            u32::try_from(fork_idx).unwrap_or(0),
            ple_arg,
            &tap_u32,
            tap_mode_u32,
            logits_raw,
            None,
            false,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);
        if let Some(ref lt) = logits_tensor {
            self.store_direct_logits_buf(l, lt.clone());
        }

        let raw_taps = (step_out.taps_mtl_buf != 0).then_some((
            RawBuf {
                mtl_buf: step_out.taps_mtl_buf,
                offset: step_out.taps_offset,
            },
            step_out.taps_is_f16,
            l,
        ));
        Ok(Some(DirectVerifyOut {
            argmax_tokens: step_out.argmax_tokens,
            logits: logits_tensor,
            state: DirectVerifyState {
                plan,
                caches: layer_caches,
                tokens: tokens.to_vec(),
                trunk_len,
                fork_idx,
                snap_gen: step_out.snap_gen,
            },
            raw_taps,
        }))
    }

    /// Commits `commit_indices` across all 30 GDN + 1 PLE + 10 QSA layers in ONE Metal 3/4 CB
    /// and returns zero-copy raw kept taps ready for `DFlash2DraftModel::try_propose_block_direct_raw`.
    pub(super) fn commit_verify_direct(
        &self,
        cache: &mut Qwen4Cache,
        state: &DirectVerifyState,
        commit_indices: &[usize],
    ) -> Result<Option<(RawBuf, bool, usize)>, ModelError> {
        let idx_u32: Vec<u32> = commit_indices
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let out = oxil_metal::qwen4_commit_step(
            &state.plan,
            &state.caches,
            &idx_u32,
            u32::try_from(state.trunk_len).unwrap_or(0),
            u32::try_from(state.fork_idx).unwrap_or(0),
            state.snap_gen,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        self.commit_direct_metadata(cache, &state.tokens, commit_indices);
        Ok((out.taps_mtl_buf != 0).then_some((
            RawBuf {
                mtl_buf: out.taps_mtl_buf,
                offset: out.taps_offset,
            },
            out.taps_is_f16,
            commit_indices.len(),
        )))
    }
}
