//! In-command-buffer pruning through the real batched decode step (`B = 1..=32`): the pruned step
//! matches the plain one, and its candidates match both a CPU scan of the step's own logits and the
//! `libmlx` pruner it replaces.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::oxil_metal::ffi_row_prune::RowPrune;
use oxil_backend::{MlxBackend, TokenId, require_metal_backend};

use crate::qwen4::oracle_tests::build_mini_affine_qwen4_with_budget;
use crate::qwen4::{
    BatchLogitsMode, KvQuantMode, Qwen4Cache, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// Rows cycle through: everything, `top_k` within a window, and skipped.
const PLANS: [(f32, usize); 3] = [(f32::MAX, 0), (3.0, 5), (-1.0, 0)];

fn top(row: &[(u32, f32)], cutoff: f32, top_k: usize) -> Vec<(u32, u32)> {
    let max = row.iter().map(|c| c.1).fold(f32::MIN, f32::max);
    let mut kept: Vec<(u32, f32)> = row
        .iter()
        .copied()
        .filter(|c| c.1 >= max - cutoff)
        .collect();
    kept.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if top_k > 0 {
        kept.truncate(top_k);
    }
    kept.into_iter().map(|(id, v)| (id, v.to_bits())).collect()
}

fn mini_model(backend: &MlxBackend) -> TestResult<Qwen4MoeModel> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_batch_prune_{stamp}"));
    build_mini_affine_qwen4_with_budget(backend, &dir, 8, 48)?;
    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;
    fs::remove_dir_all(&dir)?;
    Ok(model)
}

fn prefilled(backend: &MlxBackend, model: &Qwen4MoeModel, s: usize) -> TestResult<Qwen4Cache> {
    let plen = [7usize, 58, 19, 51][s % 4];
    let mode = [KvQuantMode::Bf16, KvQuantMode::TurboQuant4][s % 2];
    let prompt: Vec<TokenId> = (0..plen)
        .map(|j| TokenId(u32::try_from((s * 17 + j * 7 + 3) % 120 + 1).unwrap_or(1)))
        .collect();
    let mut cache = model.new_cache_reserved(backend, mode, plen + 16)?;
    let _ = model.forward(backend, &prompt, &mut cache)?;
    Ok(cache)
}

#[test]
fn pruned_batch_step_matches_plain_step_and_libmlx_pruner() -> TestResult {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let model = mini_model(&backend)?;
    for batch in [1usize, 2, 4, 8, 16, 32] {
        let ids: Vec<u64> = (0..batch).map(|b| 8_100 + b as u64).collect();
        let (mut plain, mut pruned) = (Vec::new(), Vec::new());
        for b in 0..batch {
            plain.push(prefilled(&backend, &model, b)?);
            pruned.push(prefilled(&backend, &model, b)?);
        }
        let plans: Vec<(f32, usize)> = (0..batch).map(|b| PLANS[b % PLANS.len()]).collect();
        let cutoffs: Vec<f32> = plans.iter().map(|p| p.0).collect();
        let top_ks: Vec<usize> = plans.iter().map(|p| p.1).collect();
        let ks_u32: Vec<u32> = top_ks
            .iter()
            .map(|&k| u32::try_from(k).unwrap_or(0))
            .collect();
        for step in 0..3usize {
            let tokens: Vec<TokenId> = (0..batch)
                .map(|b| TokenId(u32::try_from((b * 11 + step * 5) % 120 + 1).unwrap_or(1)))
                .collect();
            let tag = format!("B={batch} step={step}");
            let mode = BatchLogitsMode::LogitsAndArgmax;
            let mut refs: Vec<&mut Qwen4Cache> = plain.iter_mut().collect();
            let want = model.forward_batch_step(&backend, &ids, &tokens, &mut refs, mode)?;
            let mut refs: Vec<&mut Qwen4Cache> = pruned.iter_mut().collect();
            let request = RowPrune {
                cutoffs: &cutoffs,
                top_ks: &ks_u32,
            };
            let got = model.forward_batch_step_pruned(
                &backend,
                &ids,
                &tokens,
                &mut refs,
                mode,
                Some(request),
            )?;
            assert!(want.pruned.is_none(), "{tag}");
            assert_eq!(got.argmax_tokens, want.argmax_tokens, "{tag}");

            let logits = got.logits.as_ref().ok_or("logits requested")?;
            let vocab = logits.shape()[1];
            let dense = logits.to_vec_f32()?;
            let want_dense = want.logits.ok_or("logits requested")?.to_vec_f32()?;
            assert!(
                dense
                    .iter()
                    .zip(&want_dense)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{tag}: pruning changed the logits"
            );
            let libmlx = backend.logits_tail_pruned_per_row(logits, &cutoffs, &top_ks)?;
            let rows = got.pruned.ok_or("candidates requested")?;
            assert_eq!(rows.len(), batch, "{tag}");
            for (b, (row, old)) in rows.iter().zip(&libmlx).enumerate() {
                let (cutoff, top_k) = plans[b];
                let row = row.as_ref().ok_or("unexpected overflow")?;
                if cutoff < 0.0 {
                    assert!(row.is_empty(), "{tag} row {b}: skipped row");
                    continue;
                }
                let cpu: Vec<(u32, f32)> = (0u32..)
                    .zip(dense[b * vocab..(b + 1) * vocab].iter().copied())
                    .collect();
                assert_eq!(
                    top(row, cutoff, top_k),
                    top(&cpu, cutoff, top_k),
                    "{tag} row {b}"
                );
                let mut old = old.clone().ok_or("unexpected overflow")?;
                old.sort_by_key(|c| c.0);
                assert_eq!(row, &old, "{tag} row {b}: libmlx parity");
            }
        }
    }
    Ok(())
}
