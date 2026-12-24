//! `ChunkedPrefillDriver` warm-resume, SSD write-gate, and copy-on-write anchor tests.

#![allow(clippy::cast_possible_truncation)]
use oxil_backend::{MlxBackend, Tensor, TokenId, require_metal_backend};
use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig, SsdWriteConfig, SsdWritePolicy};

use crate::qwen4::oracle_tests::build_mini_affine_qwen4_layers;
use crate::qwen4::{
    BatchLogitsMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode,
};
use crate::qwen4::{ChunkedPrefillDone, ChunkedPrefillDriver};

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn mini(backend: &MlxBackend, tag: &str) -> Res<(Qwen4MoeModel, std::path::PathBuf)> {
    let dir = std::env::temp_dir().join(format!("oxil_warm_{tag}_{}", std::process::id()));
    build_mini_affine_qwen4_layers(backend, &dir, 8)?;
    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;
    Ok((model, dir))
}

fn toks(range: std::ops::Range<u32>) -> Vec<TokenId> {
    range.map(|i| TokenId(i * 7 % 120 + 1)).collect()
}

fn run(
    mut driver: ChunkedPrefillDriver,
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    store: &mut HypicStore,
) -> Res<ChunkedPrefillDone> {
    loop {
        if let Some(done) = driver.step(model, backend, store, 4_096)? {
            return Ok(done);
        }
    }
}

fn assert_close(backend: &MlxBackend, a: &Tensor, b: &Tensor) -> Res {
    let m = crate::qwen4::compute_logit_oracle_metrics(backend, a, b)?;
    assert!(
        m.top1_match && m.kl_fwd < 2.5e-4,
        "warm diverged from cold: {m:?}"
    );
    Ok(())
}

#[test]
fn warm_resume_matches_cold_and_short_batches_never_write_ssd() -> Res {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let (model, dir) = mini(&backend, "ssd")?;
    let mut store = HypicStore::open_tiered_with_budget(
        PlannerConfig::default(),
        DriftGuardConfig::default(),
        dir.join("ssd"),
        1 << 30,
    )?;
    // `always` is the worst case: only the prompt-length gate keeps these off the SSD.
    store.set_write_config(SsdWriteConfig {
        policy: SsdWritePolicy::Always,
        min_chunk_tokens: 1,
        ..SsdWriteConfig::default()
    });
    let kv = KvQuantMode::Bf16;
    let first = vec![toks(0..600), toks(600..640)];
    let start = |chunks, store: &mut HypicStore| {
        ChunkedPrefillDriver::start(&model, &backend, "m", chunks, store, kv, 8)
    };
    let done = run(
        start(first.clone(), &mut store)?,
        &model,
        &backend,
        &mut store,
    )?;
    assert!(done.ssd_recorded_chunks > 0, "chunk must reach HYPIC RAM");

    let mut short_a = start(vec![toks(700..740)], &mut store)?;
    let mut short_b = start(vec![toks(800..830)], &mut store)?;
    let mut both = [&mut short_a, &mut short_b];
    ChunkedPrefillDriver::step_packed_batch(&mut both, &model, &backend, &mut store)?;

    // Resume mid-chunk and at the end, stepped and packed.
    let next = vec![toks(0..600), toks(600..640), toks(900..930)];
    let mut cold_cache = model.new_cache_reserved(&backend, kv, 700)?;
    let flat: Vec<TokenId> = next.concat();
    let cold = model.forward(&backend, &flat, &mut cold_cache)?;
    let mut warm = Vec::new();
    for matched in [620, 640] {
        let mut cache = model.new_cache_reserved(&backend, kv, 700)?;
        let _ = model.forward(&backend, &flat[..matched], &mut cache)?;
        warm.push(ChunkedPrefillDriver::start_warm(
            &model,
            &backend,
            "m",
            next.clone(),
            &mut store,
            kv,
            8,
            cache,
            matched,
        )?);
    }
    let mut stepped = warm.remove(0);
    assert_eq!(stepped.packable_remaining_len(), Some(50));
    let mut packed_drivers = [&mut stepped, &mut warm[0]];
    let packed =
        ChunkedPrefillDriver::step_packed_batch(&mut packed_drivers, &model, &backend, &mut store)?;
    for done in &packed {
        assert_eq!(done.cache.offset(), 670);
        assert_close(&backend, &done.logits, &cold)?;
    }
    assert_eq!(
        store.ssd_chunk_writes(),
        0,
        "prompts under 16K must stay off the SSD"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// The write gate is store-wide state: a long sibling admitted between two steps of a short
/// prompt must not let the short prompt's chunks reach the SSD.
#[test]
fn interleaved_long_prefill_never_admits_a_short_prompt_to_ssd() -> Res {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let (model, dir) = mini(&backend, "gate")?;
    let mut store = HypicStore::open_tiered_with_budget(
        PlannerConfig::default(),
        DriftGuardConfig::default(),
        dir.join("ssd"),
        1 << 30,
    )?;
    store.set_write_config(SsdWriteConfig {
        policy: SsdWritePolicy::Always,
        min_chunk_tokens: 1,
        min_prompt_tokens: 1_000,
    });
    let kv = KvQuantMode::Bf16;
    let start = |chunks, store: &mut HypicStore| {
        ChunkedPrefillDriver::start(&model, &backend, "m", chunks, store, kv, 8)
    };
    let short = start(vec![toks(0..600), toks(600..640)], &mut store)?;
    let long = start(vec![toks(2_000..3_200), toks(3_200..3_240)], &mut store)?;
    let done = run(short, &model, &backend, &mut store)?;
    assert!(done.ssd_recorded_chunks > 0, "chunk must reach HYPIC RAM");
    store.flush_ssd()?;
    assert_eq!(store.ssd_chunk_writes(), 0, "short prompt reached the SSD");
    // The long prompt itself is still admitted.
    let _ = run(long, &model, &backend, &mut store)?;
    store.flush_ssd()?;
    assert!(store.ssd_chunk_writes() > 0);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// A parked anchor shares GDN buffers with the live cache, so neither batched decode nor a warm
/// prefill (the cancelled-admission path) may write them in place.
#[test]
fn parked_anchor_survives_batched_decode_and_warm_prefill() -> Res {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let (model, dir) = mini(&backend, "cow")?;
    let mut store = HypicStore::new(PlannerConfig::default(), DriftGuardConfig::default());
    for kv in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        let mut cache = model.new_cache_reserved(&backend, kv, 96)?;
        let _ = model.forward(&backend, &toks(0..40), &mut cache)?;
        let anchor = cache.snapshot_hot();
        let mut runs = Vec::new();
        for pass in 0..3 {
            cache.restore_hot(&anchor);
            if pass == 2 {
                let chunks = vec![toks(0..40), toks(300..330)];
                let driver = ChunkedPrefillDriver::start_warm(
                    &model, &backend, "m", chunks, &mut store, kv, 8, cache, 40,
                )?;
                cache = run(driver, &model, &backend, &mut store)?.cache;
                cache.restore_hot(&anchor);
            }
            let mut rows = Vec::new();
            for &tok in &toks(50..56) {
                let out = model.forward_batch_step(
                    &backend,
                    &[7],
                    &[tok],
                    &mut [&mut cache],
                    BatchLogitsMode::LogitsOnly,
                )?;
                assert!(out.used_direct_metal);
                let logits = out.logits.ok_or("missing logits")?;
                rows.push(logits.to_vec_f32()?);
            }
            runs.push(rows);
        }
        assert_eq!(runs[0], runs[1], "{kv:?}: decode mutated the parked anchor");
        assert_eq!(
            runs[0], runs[2],
            "{kv:?}: prefill mutated the parked anchor"
        );
    }
    Qwen4MoeModel::clear_direct_batch_residency();
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
