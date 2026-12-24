//! LRU cache for encoded `ViT` visual spans and hot-session-aware multimodal prefill dispatch.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_kv::HypicStore;
use oxil_models::{
    ChatMessage, DFlash2DraftModel, HotMtpState, KvQuantMode, MediaExpansion, MediaInput,
    ModelError, MtpDraftModel, ProcessedMedia, Qwen4MoeModel, ReasoningEffort, VisionSpecialTokens,
    VisualSpan, chunk_qwen4_chat_multimodal, collect_message_media, media_input_key,
    preprocess_media,
};
use serde_json::Value;

use crate::hot_anchor::{MediaSpans, SlotMeta};
use crate::hot_park::{PoolTake, take_warm};
use crate::hot_pool::HotSessionPool;
use crate::hot_prefill::{
    HOT_SESSION_HEADROOM, PRE_RESERVE_OUTPUT_CAP, PrefillRun, ensure_drafters, finish_hot_delta,
};
use crate::reclaim::guard_before_vision_load;
use crate::runtime::WorkerRuntime;
use crate::types::EngineError;

const MAX_CACHED_VISUALS: usize = 16;

#[derive(Clone)]
struct CachedVisual {
    key: [u8; 32],
    expansion: MediaExpansion,
    spans: Vec<VisualSpan>,
}

/// Bounded LRU cache of encoded `Qwen4VisionTower` visual spans (`0 ms` re-encode on follow-up turns).
pub(crate) struct MediaCache {
    entries: VecDeque<CachedVisual>,
    cached_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
}

impl MediaCache {
    pub(crate) fn new(cached_keys: Arc<Mutex<HashSet<[u8; 32]>>>) -> Self {
        Self {
            entries: VecDeque::new(),
            cached_keys,
        }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<(MediaExpansion, Vec<VisualSpan>)> {
        let idx = self.entries.iter().position(|e| &e.key == key)?;
        let entry = self.entries.remove(idx)?;
        let out = (entry.expansion.clone(), entry.spans.clone());
        self.entries.push_front(entry);
        Some(out)
    }

    fn insert(&mut self, key: [u8; 32], expansion: MediaExpansion, spans: Vec<VisualSpan>) {
        if let Some(idx) = self.entries.iter().position(|e| e.key == key) {
            self.entries.remove(idx);
        }
        self.entries.push_front(CachedVisual {
            key,
            expansion,
            spans,
        });
        let mut evicted = Vec::new();
        while self.entries.len() > MAX_CACHED_VISUALS {
            if let Some(old) = self.entries.pop_back() {
                evicted.push(old.key);
            }
        }
        let mut guard = self
            .cached_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key);
        for old_key in evicted {
            guard.remove(&old_key);
        }
    }

    /// Evicts every cached visual span and clears the shared predecode key index atomically.
    pub(crate) fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        let mut guard = self
            .cached_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
        count
    }

    #[cfg(test)]
    pub(crate) fn insert_for_test(&mut self, key: [u8; 32], expansion: MediaExpansion) {
        self.insert(key, expansion, Vec::new());
    }
}

pub(crate) struct PreparedMultimodal {
    pub(crate) chunks: Vec<Vec<TokenId>>,
    pub(crate) flat_tokens: Vec<TokenId>,
    pub(crate) visual_spans: Vec<VisualSpan>,
    /// Position and content hash of every visual span, guarding hot-session matches.
    pub(crate) media: MediaSpans,
}

/// Preprocesses & encodes any images/videos referenced in `messages`, returning `Ok(None)` when
/// the conversation is purely textual.
///
/// Checks [`MediaCache`] *before* lazily loading `Qwen4VisionTower` so follow-up turns about an
/// already-cached image never reload `893 MB` of ViT weights from disk.
pub(crate) fn prepare_multimodal_inputs(
    rt: &mut WorkerRuntime,
    predecoded: &mut HashMap<[u8; 32], ProcessedMedia>,
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
) -> Result<Option<PreparedMultimodal>, EngineError> {
    let media_list = collect_message_media(messages);
    if media_list.is_empty() {
        return Ok(None);
    }
    let vision_cfg = rt.model.vision_config().cloned().ok_or_else(|| {
        EngineError::InvalidRequest(
            "vision is disabled (--vision off) or this checkpoint has no vision_tower weights"
                .into(),
        )
    })?;

    // Pass 1: gather every `MediaCache` hit before any miss can invoke `guard_before_vision_load`
    // (which may clear stale cache entries to make room for lazy `VisionTower` loading).
    let mut resolved: Vec<Option<(MediaExpansion, Vec<VisualSpan>)>> = vec![None; media_list.len()];
    let mut misses: Vec<(usize, [u8; 32], ProcessedMedia)> = Vec::new();
    for (idx, item) in media_list.iter().enumerate() {
        let key = media_input_key(item);
        if let Some(hit) = rt.media_cache.get(&key) {
            resolved[idx] = Some(hit);
        } else {
            let proc_media = match predecoded.remove(&key) {
                Some(p) => p,
                None => preprocess_media(item, &vision_cfg, &rt.media_cfg)?,
            };
            misses.push((idx, key, proc_media));
        }
    }

    // Pass 2: lazily load `Qwen4VisionTower` once (with projected OOM guard) and encode misses.
    if !misses.is_empty() && !rt.model.vision_resident() {
        guard_before_vision_load(rt)?;
    }
    for (idx, key, proc_media) in misses {
        let vt = rt.model.ensure_vision_loaded(&rt.backend, &rt.model_dir)?;
        rt.vision_resident.store(true, Ordering::Release);
        rt.gpu_active_bytes.store(
            rt.backend.memory_stats().active.as_bytes(),
            Ordering::Relaxed,
        );
        let encoded =
            vt.encode_patches(&rt.backend, &proc_media.patches_f32, proc_media.grid_thw)?;
        let frame_toks = proc_media.frame_tokens();
        let grid_t = proc_media.temporal_blocks();
        let out_h = i32::try_from(vision_cfg.out_hidden_size)
            .map_err(|_| ModelError::InvalidShape("out_hidden_size overflow".into()))?;
        let mut item_spans = Vec::with_capacity(grid_t);
        if grid_t == 1 {
            item_spans.push(VisualSpan {
                embeddings: encoded,
                grid: proc_media.merged_frame_grid,
            });
        } else {
            let mut ev = rt.backend.eval_batch();
            for t in 0..grid_t {
                let s0 = i32::try_from(t * frame_toks)
                    .map_err(|_| ModelError::InvalidShape("frame start overflow".into()))?;
                let s1 = i32::try_from((t + 1) * frame_toks)
                    .map_err(|_| ModelError::InvalidShape("frame end overflow".into()))?;
                let slice = rt.backend.slice(&encoded, &[s0, 0], &[s1, out_h])?;
                ev.push(&slice);
                item_spans.push(VisualSpan {
                    embeddings: slice,
                    grid: proc_media.merged_frame_grid,
                });
            }
            ev.eval()?;
        }
        let exp = MediaExpansion {
            kind: proc_media.kind,
            frame_tokens: frame_toks,
            frame_timestamps: proc_media.frame_timestamps,
        };
        rt.media_cache.insert(key, exp.clone(), item_spans.clone());
        resolved[idx] = Some((exp, item_spans));
    }

    let mut expansions = Vec::with_capacity(media_list.len());
    let mut visual_spans = Vec::new();
    let mut span_hashes = Vec::new();
    for (item, (exp, spans)) in media_list.iter().zip(resolved.into_iter().flatten()) {
        expansions.push(exp);
        span_hashes.extend(std::iter::repeat_n(content_hash(item), spans.len()));
        visual_spans.extend(spans);
    }

    let chunks = chunk_qwen4_chat_multimodal(
        &rt.tokenizer,
        messages,
        tools,
        effort,
        &expansions,
        rt.chunk_tokens,
    );
    let flat_tokens: Vec<TokenId> = chunks.iter().flatten().copied().collect();
    let media = media_spans(&flat_tokens, rt.model.vision_tokens(), &span_hashes);
    Ok(Some(PreparedMultimodal {
        chunks,
        flat_tokens,
        visual_spans,
        media,
    }))
}

/// Runs hot-session-aware multimodal prefill: follow-up text turns about an already-prefilled
/// photo/video hit `hot_live` (`~110 ms`, zero `ViT` re-run), and new visuals splice incrementally.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_multimodal_prefill(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    mtp: Option<&MtpDraftModel>,
    dflash: Option<&DFlash2DraftModel>,
    model_id: &str,
    kv_mode: KvQuantMode,
    store: &mut HypicStore,
    hot_pool: &mut HotSessionPool,
    prep: &PreparedMultimodal,
    max_tokens: usize,
) -> Result<PrefillRun, EngineError> {
    let chunk_refs: Vec<&[TokenId]> = prep.chunks.iter().map(Vec::as_slice).collect();
    let reserve_total =
        prep.flat_tokens.len() + max_tokens.min(PRE_RESERVE_OUTPUT_CAP) + HOT_SESSION_HEADROOM;
    let sp = model.vision_tokens();

    let take = take_warm(
        backend,
        hot_pool,
        &prep.flat_tokens,
        0,
        &prep.media,
        kv_mode,
    );
    let (preserve_existing_hot, hot_miss_reason, diverged_at) = match take {
        PoolTake::Hit(warm) => {
            let mut hot = warm.hot;
            ensure_drafters(&mut hot, mtp, dflash, kv_mode);
            let matched = warm.matched;
            let before_spans = count_visual_spans(&prep.flat_tokens[..matched], sp);
            let delta_spans = &prep.visual_spans[before_spans..];
            let mut run = if delta_spans.is_empty() {
                finish_hot_delta(
                    backend,
                    model,
                    mtp,
                    dflash,
                    model_id,
                    kv_mode,
                    store,
                    hot,
                    &chunk_refs,
                    prep.flat_tokens.len(),
                    matched,
                    reserve_total,
                    warm.rewind_tokens,
                    warm.cache_mode,
                    warm.diverged_at,
                )?
            } else {
                let (logits, last_hidden) = model.prefill_multimodal(
                    backend,
                    &prep.flat_tokens[matched..],
                    delta_spans,
                    &mut hot.cache,
                    mtp.zip(hot.mtp_state.as_mut()),
                    dflash.zip(hot.dflash_ring.as_mut()),
                    reserve_total,
                )?;
                PrefillRun {
                    logits,
                    last_hidden,
                    cache: hot.cache,
                    mtp_state: hot.mtp_state,
                    dflash_ring: hot.dflash_ring,
                    prefix_reused: matched,
                    stitched: 0,
                    recomputed: prep.flat_tokens.len() - matched,
                    ssd_hydrated: 0,
                    ssd_recorded: 0,
                    ssd_hydrate_ms: 0.0,
                    hot_hit: true,
                    preserve_existing_hot: false,
                    hot_rewind_tokens: warm.rewind_tokens,
                    cache_mode: if warm.cache_mode == "hot_live" {
                        "hot_live_mm"
                    } else {
                        "hot_rewind_mm"
                    },
                    hot_miss_reason: "none",
                    diverged_at: warm.diverged_at,
                    prior_checkpoints: hot.checkpoints,
                    prior_meta: SlotMeta::default(),
                }
            };
            run.prior_meta = warm.meta;
            return Ok(run);
        }
        PoolTake::Miss {
            side,
            reason,
            diverged_at,
        } => (side, reason, diverged_at),
    };

    let mut cache = model.new_cache_reserved(backend, kv_mode, reserve_total)?;
    let mut mtp_state = mtp.map(|_| HotMtpState::new(kv_mode));
    if let Some(ms) = mtp_state.as_mut() {
        ms.reserve(backend, model, reserve_total)?;
    }
    let mut dflash_ring = dflash.map(DFlash2DraftModel::new_ring);
    let (logits, last_hidden) = model.prefill_multimodal(
        backend,
        &prep.flat_tokens,
        &prep.visual_spans,
        &mut cache,
        mtp.zip(mtp_state.as_mut()),
        dflash.zip(dflash_ring.as_mut()),
        reserve_total,
    )?;

    Ok(PrefillRun {
        logits,
        last_hidden,
        cache,
        mtp_state,
        dflash_ring,
        prefix_reused: 0,
        stitched: 0,
        recomputed: prep.flat_tokens.len(),
        ssd_hydrated: 0,
        ssd_recorded: 0,
        ssd_hydrate_ms: 0.0,
        hot_hit: false,
        preserve_existing_hot,
        hot_rewind_tokens: 0,
        cache_mode: "multimodal",
        hot_miss_reason,
        diverged_at,
        prior_checkpoints: Vec::new(),
        prior_meta: SlotMeta::default(),
    })
}

fn content_hash(item: &MediaInput) -> u64 {
    let key = media_input_key(item);
    let mut head = [0u8; 8];
    head.copy_from_slice(&key[..8]);
    u64::from_le_bytes(head)
}

/// Start position of every visual pad run in `tokens`.
fn visual_span_starts(tokens: &[TokenId], sp: VisionSpecialTokens) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let tid = tokens[i].0;
        if tid == sp.image_token_id || tid == sp.video_token_id {
            starts.push(i);
            while i < tokens.len() && tokens[i].0 == tid {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    starts
}

fn count_visual_spans(tokens: &[TokenId], sp: VisionSpecialTokens) -> usize {
    visual_span_starts(tokens, sp).len()
}

/// Pairs each pad run with its content hash. A count mismatch hashes every run as unknown
/// content keyed by the whole set, so such prompts only match an identical set.
fn media_spans(tokens: &[TokenId], sp: VisionSpecialTokens, hashes: &[u64]) -> MediaSpans {
    let starts = visual_span_starts(tokens, sp);
    let fallback = hashes.iter().fold(0u64, |acc, h| acc.rotate_left(7) ^ h);
    let aligned = starts.len() == hashes.len();
    MediaSpans(
        starts
            .into_iter()
            .enumerate()
            .map(|(i, at)| (at, if aligned { hashes[i] } else { fallback }))
            .collect(),
    )
}

#[cfg(test)]
mod span_tests {
    use oxil_backend::TokenId;
    use oxil_models::{MediaInput, MediaKind, VisionSpecialTokens};

    use super::{content_hash, media_spans};

    #[test]
    fn same_size_images_get_distinct_spans_at_the_same_position() {
        let sp = VisionSpecialTokens {
            image_token_id: 7,
            video_token_id: 8,
            ..VisionSpecialTokens::default()
        };
        let tokens: Vec<TokenId> = [1, 2, 7, 7, 7, 3].map(TokenId).to_vec();
        let image = |source: &str| MediaInput {
            kind: MediaKind::Image,
            source: source.to_owned(),
        };
        let cat = media_spans(&tokens, sp, &[content_hash(&image("data:cat"))]);
        let dog = media_spans(&tokens, sp, &[content_hash(&image("data:dog"))]);
        assert_eq!(cat.0.len(), 1);
        assert_eq!((cat.0[0].0, dog.0[0].0), (2, 2));
        assert_ne!(cat, dog);
    }
}
