//! Storage backing (`Ram` vs zero-copy NVMe `Mmap`) for Qwen4 Per-Layer Embedding (PLE) tables.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use oxil_backend::{ComputeBackend, MlxBackend, QuantArgs, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::mmap_weights::{MmapQuantizedTable, gather_sharded_rows};
use crate::qwen4::hypic_probe::concat_axis;
use crate::qwen4::ple_config::ResolvedPleBacking;
use crate::row_cache::{QuantizedRowCache, RowCacheStats};
use crate::weights::{EmbeddingWeights, WeightStore};

/// Underlying storage for PLE n-gram embedding tables (`Ram` or `Mmap`).
pub(super) enum PleBacking {
    Ram {
        shard_offsets: Vec<usize>,
        shards: Vec<EmbeddingWeights>,
    },
    Mmap {
        shard_offsets: Vec<usize>,
        tables: Vec<MmapQuantizedTable>,
        cache: Mutex<QuantizedRowCache>,
    },
}

impl PleBacking {
    /// Loads PLE tables in either sharded (`shards.0..N-1`) or per-head (`0..15`) key layout.
    pub(super) fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        emb_prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
        backing: ResolvedPleBacking,
        row_cache_bytes: usize,
    ) -> Result<Self, ModelError> {
        let prefixes = resolve_table_prefixes(store, emb_prefix, config)?;
        let use_mmap = backing == ResolvedPleBacking::Mmap
            && prefixes
                .first()
                .is_some_and(|p| store.contains(&format!("{p}.scales")));

        if use_mmap {
            let mut tables = Vec::with_capacity(prefixes.len());
            let mut shard_offsets = Vec::with_capacity(prefixes.len() + 1);
            shard_offsets.push(0usize);
            let mut running = 0usize;
            for prefix in &prefixes {
                let tbl = store.open_mmap_quantized_table(prefix, quant)?;
                running += tbl.num_rows();
                shard_offsets.push(running);
                tables.push(tbl);
            }
            let max_row_bytes = tables
                .iter()
                .map(MmapQuantizedTable::packed_row_bytes)
                .max()
                .unwrap_or(0);
            let cache = QuantizedRowCache::new(row_cache_bytes, max_row_bytes);
            return Ok(Self::Mmap {
                shard_offsets,
                tables,
                cache: Mutex::new(cache),
            });
        }

        let mut shards = Vec::with_capacity(prefixes.len());
        let mut shard_offsets = Vec::with_capacity(prefixes.len() + 1);
        shard_offsets.push(0usize);
        let mut running = 0usize;
        let mut ev = backend.eval_batch();
        for (idx, prefix) in prefixes.iter().enumerate() {
            let shard = store.take_embedding(prefix, quant)?;
            shard.push_eval(&mut ev);
            running += shard.row_count();
            shard_offsets.push(running);
            shards.push(shard);
            if (idx + 1) % 16 == 0 {
                ev.eval()?;
                backend.clear_cache();
            }
        }
        ev.eval()?;
        Ok(Self::Ram {
            shard_offsets,
            shards,
        })
    }

    pub(super) const fn is_mmap(&self) -> bool {
        matches!(self, Self::Mmap { .. })
    }

    pub(super) fn cache_stats(&self) -> Option<RowCacheStats> {
        match self {
            Self::Ram { .. } => None,
            Self::Mmap { cache, .. } => {
                let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                Some(guard.stats())
            }
        }
    }

    pub(super) fn lookup(
        &self,
        backend: &MlxBackend,
        flat_ids: &[usize],
        seq_len: usize,
        ple_embed_dim: usize,
    ) -> Result<Tensor, ModelError> {
        match self {
            Self::Ram {
                shard_offsets,
                shards,
            } => lookup_ram(
                backend,
                shard_offsets,
                shards,
                flat_ids,
                seq_len,
                ple_embed_dim,
            ),
            Self::Mmap {
                shard_offsets,
                tables,
                cache,
            } => {
                let mut lookups = Vec::with_capacity(flat_ids.len());
                for &global_id in flat_ids {
                    let tid = shard_offsets
                        .partition_point(|&off| off <= global_id)
                        .saturating_sub(1);
                    let local_id = global_id - shard_offsets[tid];
                    lookups.push((tid, local_id));
                }
                let flat = {
                    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                    gather_sharded_rows(backend, tables, &lookups, Some(&mut guard))?
                };
                Ok(backend.reshape(&flat, &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?])?)
            }
        }
    }
}

fn resolve_table_prefixes(
    store: &WeightStore,
    emb_prefix: &str,
    config: &Qwen4MoeTextConfig,
) -> Result<Vec<String>, ModelError> {
    let sharded_0 = format!("{emb_prefix}.ngram_embedding.shards.0.weight");
    if store.contains(&sharded_0) {
        return Ok((0..config.split_ngram_parts)
            .map(|idx| format!("{emb_prefix}.ngram_embedding.shards.{idx}"))
            .collect());
    }
    let per_head_0 = format!("{emb_prefix}.ngram_embedding.0.weight");
    if store.contains(&per_head_0) {
        let total_heads = config.ngram_size.saturating_sub(1) * config.heads_per_ngram;
        return Ok((0..total_heads)
            .map(|idx| format!("{emb_prefix}.ngram_embedding.{idx}"))
            .collect());
    }
    Err(ModelError::MissingWeight(format!(
        "{sharded_0} (or {per_head_0}); checkpoint appears to have stripped PLE tables"
    )))
}

fn lookup_ram(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Tensor, ModelError> {
    if (1..=8).contains(&seq_len)
        && let Some(fast) = lookup_ram_small_batch(
            backend,
            shard_offsets,
            shards,
            flat_ids,
            seq_len,
            ple_embed_dim,
        )?
    {
        return Ok(fast);
    }
    let mut per_shard: BTreeMap<usize, (Vec<usize>, Vec<i32>)> = BTreeMap::new();
    for (flat_pos, &global_id) in flat_ids.iter().enumerate() {
        let shard_idx = shard_offsets
            .partition_point(|&off| off <= global_id)
            .saturating_sub(1);
        let local_id = global_id - shard_offsets[shard_idx];
        let entry = per_shard.entry(shard_idx).or_default();
        entry.0.push(flat_pos);
        entry.1.push(to_i32(local_id)?);
    }

    let mut chunks = Vec::with_capacity(per_shard.len());
    let mut inv_perm = vec![0_i32; flat_ids.len()];
    let mut packed_idx = 0usize;
    for (shard_idx, (positions, local_ids)) in per_shard {
        let count = local_ids.len();
        let idx_t = backend.tensor_from_i32(&local_ids, &TensorShape::new(vec![count]))?;
        chunks.push(shards[shard_idx].forward(backend, &idx_t)?);
        for flat_pos in positions {
            inv_perm[flat_pos] = to_i32(packed_idx)?;
            packed_idx += 1;
        }
    }

    let gathered = concat_axis(backend, &chunks, 0)?;
    let inv_t = backend.tensor_from_i32(&inv_perm, &TensorShape::new(vec![inv_perm.len()]))?;
    let flat = backend.take_axis(&gathered, &inv_t, 0)?;
    Ok(backend.reshape(&flat, &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?])?)
}

fn lookup_ram_small_batch(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Option<Tensor>, ModelError> {
    let mut w_rows = Vec::with_capacity(flat_ids.len());
    let mut s_rows = Vec::with_capacity(flat_ids.len());
    let mut b_rows = Vec::with_capacity(flat_ids.len());
    let mut spec: Option<(i32, i32, &str)> = None;
    for &global_id in flat_ids {
        let shard_idx = shard_offsets
            .partition_point(|&off| off <= global_id)
            .saturating_sub(1);
        let local_id = to_i32(global_id - shard_offsets[shard_idx])?;
        let Some((wr, sr, br, gs, bits, mode)) =
            shards[shard_idx].slice_quantized_row(backend, local_id)?
        else {
            return Ok(None);
        };
        if let Some(prev) = spec {
            if prev != (gs, bits, mode) {
                return Ok(None);
            }
        } else {
            spec = Some((gs, bits, mode));
        }
        w_rows.push(wr);
        s_rows.push(sr);
        if let Some(b) = br {
            b_rows.push(b);
        }
    }
    let Some((group_size, bits, mode)) = spec else {
        return Ok(None);
    };
    let w_cat = concat_axis(backend, &w_rows, 0)?;
    let s_cat = concat_axis(backend, &s_rows, 0)?;
    let b_cat = if b_rows.len() == flat_ids.len() {
        Some(concat_axis(backend, &b_rows, 0)?)
    } else {
        None
    };
    let flat = backend.dequantize_affine(
        &w_cat,
        &s_cat,
        b_cat.as_ref(),
        QuantArgs {
            group_size,
            bits,
            mode,
        },
    )?;
    Ok(Some(backend.reshape(
        &flat,
        &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?],
    )?))
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
