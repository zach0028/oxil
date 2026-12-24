//! Kernel-level parity and timing of the tensor-unit QSA selection against a CPU `f32` reference and
//! the legacy kernels, through `oxil_qwen4_qsa_harness.mm`.

#![allow(
    unsafe_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::collections::HashSet;

use oxil_backend::{Tensor, oxil_metal, require_metal_backend};

/// Mirrors `OxilQsaHarnessArgs` in `oxil_qwen4_qsa_harness.mm`.
#[repr(C)]
struct HarnessArgs {
    q_idx: *const u16,
    pooled: *const u16,
    bounds: *const u16,
    scores: *mut f32,
    ids: *mut i32,
    legacy_ids: *mut i32,
    gpu_ms: *mut f64,
    l: u32,
    n_blk: u32,
    past_len: u32,
    k_sel: u32,
    mode: u32,
    layers: u32,
    reps: u32,
    valid_pages: u32,
    page_topk: u32,
    metal4: u32,
    f16: u32,
}

unsafe extern "C" {
    fn oxil_q4_qsa_nax_harness(args: *const HarnessArgs) -> i32;
}

const NAX: u32 = 0;
const EXACT: u32 = 1;
const QUEST: u32 = 2;
const K: usize = 512;

/// Activation format and queue of one harness run.
#[derive(Clone, Copy)]
struct Target {
    metal4: bool,
    f16: bool,
}

const M4_BF16: Target = Target {
    metal4: true,
    f16: false,
};

struct Case {
    l: usize,
    n_blk: usize,
    past: usize,
    q: Vec<f32>,
    keys: Vec<f32>,
}

struct Out {
    scores: Vec<f32>,
    ids: Vec<i32>,
    legacy: Vec<i32>,
    gpu_ms: f64,
}

fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// `f16` bits of a value that is zero or a normal `f16`, rounding the mantissa down.
fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let exp = (b >> 23) & 0xFF;
    let sign = ((b >> 16) & 0x8000) as u16;
    if exp < 113 {
        return sign;
    }
    sign | (((exp - 112) << 10) | ((b >> 13) & 0x3FF)) as u16
}

/// Rounds `v` to what the kernels see (`BF16`, then `F16` when `f16`).
fn quantized(v: f32, f16: bool) -> f32 {
    let v = f32::from_bits(u32::from(bf16(v)) << 16);
    if f16 && v.abs() < 2f32.powi(-14) {
        0.0
    } else {
        v
    }
}

fn gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut uni = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / 16_777_216.0
    };
    (0..n)
        .map(|_| quantized((0..6).map(|_| uni()).sum::<f32>() * 1.414 - 4.243, false))
        .collect()
}

/// `past` leaves the last block partial and gives different queries different causal limits.
fn random_case(l: usize, n_blk: usize) -> Case {
    Case {
        l,
        n_blk,
        past: n_blk * 4 - l - 1,
        q: gaussian(4 * l * 128, 11 + l as u64),
        keys: gaussian(n_blk * 128, 97 + n_blk as u64),
    }
}

fn run(case: &Case, mode: u32, layers: u32, reps: u32, target: Target, bounds: &[u16]) -> Out {
    let mut out = Out {
        scores: vec![0.0; case.l * case.n_blk],
        ids: vec![0; case.l * K],
        legacy: vec![0; case.l * K],
        gpu_ms: 0.0,
    };
    let pack: fn(&f32) -> u16 = if target.f16 {
        |&v| half(v)
    } else {
        |&v| bf16(v)
    };
    let q: Vec<u16> = case.q.iter().map(pack).collect();
    let keys: Vec<u16> = case.keys.iter().map(pack).collect();
    let mut ms = vec![0.0f64; reps as usize];
    let args = HarnessArgs {
        q_idx: q.as_ptr(),
        pooled: keys.as_ptr(),
        bounds: bounds.as_ptr(),
        scores: out.scores.as_mut_ptr(),
        ids: out.ids.as_mut_ptr(),
        legacy_ids: out.legacy.as_mut_ptr(),
        gpu_ms: ms.as_mut_ptr(),
        l: case.l as u32,
        n_blk: case.n_blk as u32,
        past_len: case.past as u32,
        k_sel: K as u32,
        mode,
        layers,
        reps,
        valid_pages: (bounds.len() / 288) as u32,
        page_topk: if case.n_blk <= 32_768 { 512 } else { 1_024 },
        metal4: u32::from(target.metal4),
        f16: u32::from(target.f16),
    };
    // SAFETY: every pointer covers the extent documented on `OxilQsaHarnessArgs` and outlives the call.
    let status = unsafe { oxil_q4_qsa_nax_harness(&raw const args) };
    assert_eq!(status, 0, "harness failed (3 = scratch leak)");
    ms.sort_by(f64::total_cmp);
    out.gpu_ms = ms[ms.len() / 2];
    out
}

/// `f32` scores of query `qi` (`-1` past its causal limit) and its ascending exact top-512.
fn cpu_reference(case: &Case, qi: usize) -> (Vec<f32>, Vec<i32>) {
    let complete = ((case.past + qi + 1) / 4).min(case.n_blk);
    let scores: Vec<f32> = (0..case.n_blk)
        .map(|b| {
            if b >= complete {
                return -1.0;
            }
            let key = &case.keys[b * 128..(b + 1) * 128];
            let sum: f32 = (0..4)
                .map(|h| {
                    let q = &case.q[(h * case.l + qi) * 128..][..128];
                    q.iter().zip(key).map(|(a, k)| a * k).sum::<f32>().max(0.0)
                })
                .sum();
            sum / 128.0f32.sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..complete).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(b.cmp(&a)));
    order.truncate(K);
    order.sort_unstable();
    let mut ids: Vec<i32> = order.into_iter().map(|i| i as i32).collect();
    ids.resize(K, -1);
    (scores, ids)
}

fn check(case: &Case, target: Target, exact_ties: bool) {
    let out = run(case, NAX, 1, 1, target, &[]);
    // The CPU reference samples long `L`; the legacy comparison below covers every row.
    let stride = if case.l > 32 { case.l / 8 - 1 } else { 1 };
    let tag = format!(
        "L={} n={} metal4={} f16={}",
        case.l, case.n_blk, target.metal4, target.f16
    );
    for qi in (0..case.l).step_by(stride) {
        let (want, want_ids) = cpu_reference(case, qi);
        let got = &out.scores[qi * case.n_blk..][..case.n_blk];
        let err = want
            .iter()
            .zip(got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err <= 0.02, "{tag} qi={qi}: max_abs_err {err}");
        let ids = &out.ids[qi * K..][..K];
        let picked: Vec<i32> = ids.iter().copied().filter(|&i| i >= 0).collect();
        assert!(
            picked.windows(2).all(|w| w[0] < w[1]),
            "{tag}: not ascending"
        );
        let want_set: HashSet<i32> = want_ids.iter().copied().filter(|&i| i >= 0).collect();
        let hits = picked.iter().filter(|i| want_set.contains(i)).count();
        let recall = hits as f64 / want_set.len().max(1) as f64;
        assert!(recall >= 0.995, "{tag} qi={qi}: recall {recall}");
        if exact_ties {
            assert_eq!(ids, &want_ids[..], "{tag}: tie order");
        }
    }
    assert_eq!(out.ids, out.legacy, "{tag}: parity with legacy Top-K");
}

#[test]
fn nax_selection_matches_cpu_reference_and_legacy_topk() {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !oxil_metal::probe_caps().has_metal4_nax {
        return;
    }
    // `n_blk` below `k`, non-divisible by 64, chunked with a merge (`L < 8`) and whole rows.
    for l in [1usize, 2, 4, 5, 8, 16, 20, 32, 128, 256] {
        for n_blk in [300usize, 1_001, 4_097, 9_000] {
            check(&random_case(l, n_blk), M4_BF16, false);
        }
    }
    for l in [1usize, 5, 16, 32] {
        for (metal4, f16) in [(false, false), (true, true), (false, true)] {
            check(&random_case(l, 4_097), Target { metal4, f16 }, false);
        }
    }
    // A row past 65,536 blocks, the decode route's ceiling.
    check(&random_case(1, 70_003), M4_BF16, false);
}

/// Keys along `e0` with few distinct magnitudes: scores in `[0.5, 4.0]` with huge exact ties.
fn tie_case(l: usize, n_blk: usize, levels: &[f32]) -> Case {
    let mut q = vec![0.0; 4 * l * 128];
    for qi in 0..l {
        q[qi * 128] = 1.0;
    }
    let mut keys = vec![0.0; n_blk * 128];
    for b in 0..n_blk {
        keys[b * 128] = levels[(b * 7 + b / 13) % levels.len()];
    }
    Case {
        l,
        n_blk,
        past: n_blk * 4,
        q,
        keys,
    }
}

#[test]
fn nax_topk_dense_ties_stay_exact() {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !oxil_metal::probe_caps().has_metal4_nax {
        return;
    }
    for (l, n_blk) in [(1, 65_536), (16, 20_000), (1, 70_003)] {
        check(
            &tie_case(l, n_blk, &[6.0, 8.0, 16.0, 23.0, 32.0, 45.0]),
            M4_BF16,
            true,
        );
        check(&tie_case(l, n_blk, &[23.0]), M4_BF16, true);
        // Distinct scores one `BF16` step apart crowd a single first-pass bin.
        check(
            &tie_case(l, n_blk, &[44.75, 45.0, 44.5, 0.5]),
            M4_BF16,
            true,
        );
    }
}

/// Median of 9 ten-layer command buffers. Each mode warms the GPU clock itself first: CPU-side
/// setup between cases lets it drop, which would only penalize whichever mode runs first.
fn warm_ms(case: &Case, mode: u32, metal4: bool, bounds: &[u16]) -> f64 {
    let target = Target { metal4, f16: false };
    run(case, mode, 10, 30, target, bounds);
    run(case, mode, 10, 9, target, bounds).gpu_ms
}

/// Metal 4 command buffers only report GPU time with feedback on:
/// `OXIL_M4_FEEDBACK=1 cargo test --release -p oxil-models nax_microbench -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark"]
fn nax_microbench() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    // Sub-millisecond command buffers need a warm GPU clock to be comparable.
    let warm = run(&random_case(16, 65_536), NAX, 10, 100, M4_BF16, &[]);
    assert!(warm.gpu_ms > 0.0, "no GPU time: set OXIL_M4_FEEDBACK=1");
    for (tokens_k, l) in [
        (4, 1),
        (4, 16),
        (32, 1),
        (32, 16),
        (128, 1),
        (128, 16),
        (256, 16),
        (1_024, 16),
    ] {
        let n_blk = tokens_k * 256;
        let case = Case {
            past: n_blk * 4,
            ..random_case(l, n_blk)
        };
        let pooled: Vec<u16> = case.keys.iter().map(|&v| bf16(v)).collect();
        let pooled: Tensor =
            backend.tensor_from_u16_act(&pooled, &[1, 1, i32::try_from(n_blk)?, 128], false)?;
        let pages = i32::try_from(n_blk / 16)?;
        let bounds = backend.qsa_build_quest_pages(&pooled, 0, pages, 16)?;
        let bounds: Vec<u16> = bounds.to_vec_f32()?.into_iter().map(bf16).collect();
        for metal4 in [true, false] {
            let [nax, exact] = [NAX, EXACT].map(|mode| warm_ms(&case, mode, metal4, &[]));
            // Quest only differs from exact once its page budget is below the page count.
            let quest = if n_blk > 10_240 {
                format!("{:.3} ms", warm_ms(&case, QUEST, metal4, &bounds))
            } else {
                "-".into()
            };
            println!(
                "{tokens_k}K tokens L={l} metal{}: nax {nax:.3} ms | legacy exact {exact:.3} ms | quest {quest}",
                if metal4 { 4 } else { 3 }
            );
        }
    }
    Ok(())
}
