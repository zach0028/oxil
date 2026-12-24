//! Warm resume of a [`ChunkedPrefillDriver`] from a pooled session's live cache.

use oxil_backend::{MlxBackend, TokenId};
use oxil_kv::{ChunkMatcher, HypicStore};

use super::{BATCH_PRE_RESERVE_OUTPUT_CAP, ChunkedPrefillDriver, DriverState};
use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::hypic_gdn_stream::RecordProfiler;
use crate::qwen4::hypic_ops::empty_report;

impl ChunkedPrefillDriver {
    /// Resumes a hot session whose `cache` holds exactly the first `matched` prompt tokens, so
    /// only the remainder is prefilled. A chunk entered midway is never recorded into `HYPIC`.
    #[allow(clippy::too_many_arguments)]
    pub fn start_warm(
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        model_id: &str,
        chunks: Vec<Vec<TokenId>>,
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        max_tokens: usize,
        mut cache: Qwen4Cache,
        matched: usize,
    ) -> Result<Self, ModelError> {
        let total_tokens: usize = chunks.iter().map(Vec::len).sum();
        if matched >= total_tokens || cache.offset() != matched || chunks.iter().any(Vec::is_empty)
        {
            return Err(ModelError::InvalidShape(format!(
                "warm prefill mismatch: matched={matched} offset={} total={total_tokens}",
                cache.offset()
            )));
        }
        let (mut chunk_idx, mut sub_offset) = (0, matched);
        while sub_offset >= chunks[chunk_idx].len() {
            sub_offset -= chunks[chunk_idx].len();
            chunk_idx += 1;
        }
        store.begin_request(total_tokens);
        cache.reserve_tokens_typed(
            backend,
            model.config(),
            total_tokens + max_tokens.min(BATCH_PRE_RESERVE_OUTPUT_CAP),
            model.act_is_f16(backend),
        )?;
        let chunk_refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
        let hashes = ChunkMatcher::compute_hashes(model_id, &chunk_refs);
        let cfg = store.planner_config();
        let mut report = empty_report(total_tokens);
        report.prefix_reused_tokens = matched;
        let n_qsa = model.config().full_attention_layer_count();
        Ok(Self {
            model_id: model_id.to_owned(),
            kv_mode,
            chunks,
            total_tokens,
            ssd_record: true,
            state: DriverState::Streaming {
                cache,
                hashes,
                chunk_idx,
                sub_offset,
                sub_idx: 0,
                qsa_parts: (0..n_qsa).map(|_| Vec::new()).collect(),
                gdn_acc: None,
                running_tokens: matched,
                report,
                ssd_hydrated_chunks: 0,
                ssd_recorded_chunks: 0,
                ssd_hydrate_ms: 0.0,
                seam_tokens: cfg.seam_tokens,
                decay_threshold: cfg.decay_threshold,
                prof: RecordProfiler::from_env(),
                skip_record: (sub_offset > 0).then_some(chunk_idx),
                chain_guard: true,
            },
        })
    }
}
