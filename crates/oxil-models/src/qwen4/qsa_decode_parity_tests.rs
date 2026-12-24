//! Direct Metal decode past the old `40,960`-token exact ceiling: single step, `L = 8` verify,
//! batched decode and batched speculative verify against exact `libmlx` selection on the tiny model.

use oxil_backend::oxil_metal::ffi_sampling::GpuSampleRowDescFfi;
use oxil_backend::{MlxBackend, RawDType, Tensor, TensorShape, TokenId, require_metal_backend};

use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::quest_route::{NAX_EXACT_BLOCKS_LIMIT, direct_exact_limit};
use crate::qwen4::{
    BatchLogitsMode, KvQuantMode, Qwen4BatchSpecLaneInput, Qwen4LoadOptions, Qwen4MoeModel,
    ResolvedPleBacking, ResolvedVisionMode, compute_logit_oracle_metrics,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// Just past the old ceiling, and near the new one (`65,500` blocks).
const CONTEXTS: [usize; 2] = [41_000, 262_000];
const TOKENS: [TokenId; 8] = [
    TokenId(5),
    TokenId(19),
    TokenId(41),
    TokenId(77),
    TokenId(13),
    TokenId(63),
    TokenId(92),
    TokenId(108),
];

/// `n` pseudo-random words: a prime-length run, repeated, so no two rows or blocks line up with it.
fn noise<T: Copy>(n: usize, of: impl Fn(u32) -> T) -> Vec<T> {
    let mut s = 0x2545_F491u32;
    let run: Vec<T> = (0..65_521)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            of(s)
        })
        .collect();
    let mut out = run.repeat(n / run.len() + 1);
    out.truncate(n);
    out
}

/// The `TQ4` `KV` and pooled indexer keys a `tokens`-long prefill would leave, without running one.
/// Contents are noise; `libmlx` and Direct Metal only have to agree on them. The `GDN` states come
/// from a short real prefill, so they are live.
fn synthetic_cache(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    tokens: usize,
) -> TestResult<Qwen4Cache> {
    let mut cache = model.new_cache_reserved(backend, KvQuantMode::TurboQuant4, tokens + 68)?;
    model.forward(backend, &TOKENS, &mut cache)?;
    for slot in &mut cache.layers {
        let LayerCache::Attention(a) = slot else {
            continue;
        };
        for t in [a.k_tq4.as_mut(), a.v_tq4.as_mut()].into_iter().flatten() {
            let codes = t.codes.shape();
            let bytes = noise(codes.iter().product(), |s| s.to_le_bytes()[0]);
            t.codes =
                backend.tensor_from_raw_bytes(&bytes, &TensorShape::new(codes), RawDType::U8)?;
            let scales = t.scales.shape();
            // `F16` in `[0.0078, 0.0156)`.
            let bytes: Vec<u8> = noise(scales.iter().product(), |s| {
                (0x2000u16 | u16::from(s.to_le_bytes()[1])).to_le_bytes()
            })
            .concat();
            t.scales =
                backend.tensor_from_raw_bytes(&bytes, &TensorShape::new(scales), RawDType::F16)?;
        }
        let keys = a.pooled_index_keys.as_ref().ok_or("no pooled keys")?;
        let shape = keys
            .shape()
            .iter()
            .map(|&d| i32::try_from(d))
            .collect::<Result<Vec<_>, _>>()?;
        // `BF16` of magnitude `[0.5, 2)`, either sign.
        let words = noise(keys.shape().iter().product(), |s| {
            let [lo, hi, ..] = s.to_le_bytes();
            (u16::from(hi & 0x80) << 8) | (0x3F00 + u16::from(lo))
        });
        a.pooled_index_keys = Some(backend.tensor_from_u16_act(&words, &shape, false)?);
        a.pooled_blocks = tokens / 4;
        a.offset = tokens;
        a.raw_index_len = tokens;
        a.raw_index_tail_len = 0;
    }
    Ok(cache)
}

/// The same cache with `libmlx` selection forced exact.
fn exact_cache(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    tokens: usize,
) -> TestResult<Qwen4Cache> {
    let mut cache = synthetic_cache(model, backend, tokens)?;
    cache.configure_quest_audit(Some(0), false);
    Ok(cache)
}

/// Row `pos` of `[1, L, V]` logits.
fn row(backend: &MlxBackend, logits: &Tensor, pos: usize) -> TestResult<Tensor> {
    let vocab = i32::try_from(logits.shape().get(2).copied().unwrap_or(0))?;
    let p = i32::try_from(pos)?;
    Ok(backend.slice(logits, &[0, p, 0], &[1, p + 1, vocab])?)
}

fn assert_parity(backend: &MlxBackend, got: &Tensor, want: &Tensor, tag: &str) -> TestResult {
    let m = compute_logit_oracle_metrics(backend, got, want)?;
    let values = want.to_vec_f32()?;
    let tie = (values[m.ref_top1 as usize] - values[m.cand_top1 as usize]).abs()
        <= 2.0 * m.max_abs_logit_diff + 1e-4;
    assert!(
        m.kl_fwd < 1e-3 && (m.top1_match || tie),
        "{tag} diverged: {m:?}"
    );
    Ok(())
}

fn check_single_and_verify(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    context: usize,
) -> TestResult {
    let mut reference = exact_cache(model, backend, context)?;
    let mut direct = synthetic_cache(model, backend, context)?;
    let (want, _) =
        model.forward_decode_reference_one(backend, TOKENS[0], &mut reference, false)?;
    let (got, _) = model.forward_decode_one_audited(backend, TOKENS[0], &mut direct, false)?;
    assert_parity(backend, &got, &want, &format!("single @ {context}"))?;

    let (want, _, _, _) = model.forward_verify_batch_tapped(
        backend,
        &TOKENS,
        &mut reference,
        &[],
        DFlashTapMode::PostNextHcMix,
    )?;
    let parents: Vec<i8> = (-1..7).collect();
    let got = model
        .try_forward_verify_direct(
            backend,
            &TOKENS,
            &parents,
            &mut direct,
            &[],
            DFlashTapMode::PostNextHcMix,
            true,
            false,
        )?
        .ok_or("Direct Metal unavailable")?
        .logits
        .ok_or("no verify logits")?;
    for pos in 0..TOKENS.len() {
        let tag = format!("verify pos {pos} @ {context}");
        assert_parity(
            backend,
            &row(backend, &got, pos)?,
            &row(backend, &want, pos)?,
            &tag,
        )?;
    }
    Ok(())
}

fn check_batched_decode(model: &Qwen4MoeModel, backend: &MlxBackend, context: usize) -> TestResult {
    let mut caches = [
        synthetic_cache(model, backend, context)?,
        synthetic_cache(model, backend, context)?,
    ];
    let mut refs: Vec<&mut Qwen4Cache> = caches.iter_mut().collect();
    let out = model.forward_batch_step(
        backend,
        &[1, 2],
        &TOKENS[..2],
        &mut refs,
        BatchLogitsMode::LogitsAndArgmax,
    )?;
    assert!(out.used_direct_metal);
    let logits = out.logits.ok_or("no batch logits")?;
    let vocab = i32::try_from(logits.shape().get(1).copied().unwrap_or(0))?;
    for (b, &token) in TOKENS[..2].iter().enumerate() {
        let mut reference = exact_cache(model, backend, context)?;
        let (want, _) =
            model.forward_decode_reference_one(backend, token, &mut reference, false)?;
        let i = i32::try_from(b)?;
        let got = backend.slice(&logits, &[i, 0], &[i + 1, vocab])?;
        let got = backend.reshape(&got, &[1, 1, vocab])?;
        assert_parity(
            backend,
            &got,
            &want,
            &format!("batch stream {b} @ {context}"),
        )?;
    }
    Ok(())
}

/// Two lanes of different length (`L = 5` splits Top-K rows and merges them).
fn check_batched_speculative(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    context: usize,
) -> TestResult {
    let lane_tokens: [&[TokenId]; 2] = [&TOKENS[..5], &TOKENS[5..6]];
    let parents: [&[i8]; 2] = [&[-1, 0, 1, 2, 3], &[-1]];
    let mut caches = [
        synthetic_cache(model, backend, context)?,
        synthetic_cache(model, backend, context)?,
    ];
    let mut lanes: Vec<Qwen4BatchSpecLaneInput<'_>> = caches
        .iter_mut()
        .enumerate()
        .map(|(b, cache)| Qwen4BatchSpecLaneInput {
            stream_id: 11 + b as u64,
            tokens: lane_tokens[b],
            parents: parents[b],
            cache,
        })
        .collect();
    let rows = vec![GpuSampleRowDescFfi::neutral(); 6];
    let out = model
        .forward_batch_spec_direct(
            backend,
            &mut lanes,
            &[],
            DFlashTapMode::PostNextHcMix,
            &rows,
            &[],
            0,
            &[],
            0,
        )?
        .ok_or("Direct Metal unavailable")?;

    let mut picked = out.tokens.iter();
    for (b, tokens) in lane_tokens.iter().enumerate() {
        let mut reference = exact_cache(model, backend, context)?;
        let (want, _, _, _) = model.forward_verify_batch_tapped(
            backend,
            tokens,
            &mut reference,
            &[],
            DFlashTapMode::PostNextHcMix,
        )?;
        for pos in 0..tokens.len() {
            let values = row(backend, &want, pos)?.to_vec_f32()?;
            let best = values.iter().copied().fold(f32::MIN, f32::max);
            let got = picked.next().ok_or("missing sampled row")?;
            let gap = best - values[got.0 as usize];
            assert!(
                gap <= 1e-2,
                "speculative lane {b} pos {pos} @ {context}: gap {gap}"
            );
        }
    }
    Ok(())
}

#[test]
fn direct_decode_past_40960_tokens_matches_exact_selection() -> TestResult {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    // Elsewhere Direct Metal keeps `Quest` past `40,960` tokens, which is approximate.
    if direct_exact_limit() != NAX_EXACT_BLOCKS_LIMIT {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("oxil_qsa_decode_{}", std::process::id()));
    crate::qwen4::oracle_tests::build_mini_affine_qwen4_layers(&backend, &dir, 8)?;
    let options = Qwen4LoadOptions {
        ple_backing: ResolvedPleBacking::Ram,
        ple_row_cache_bytes: 1024 * 1024,
        vision_mode: ResolvedVisionMode::Off,
    };
    let model = Qwen4MoeModel::load_with_options(&dir, options)?;
    std::fs::remove_dir_all(&dir)?;
    for context in CONTEXTS {
        check_single_and_verify(&model, &backend, context)?;
        check_batched_decode(&model, &backend, context)?;
        check_batched_speculative(&model, &backend, context)?;
    }
    Ok(())
}
