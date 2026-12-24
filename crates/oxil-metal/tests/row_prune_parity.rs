//! Exact GPU-vs-CPU candidate parity of the in-command-buffer row pruner on Metal 3 and Metal 4.

use std::error::Error;

use oxil_metal::ffi_row_prune::{PrunedRows, RowPrune, prune_dense};
use oxil_metal::ffi_sampling::{DTYPE_BF16, DTYPE_F16, DTYPE_F32};

type TestResult = Result<(), Box<dyn Error>>;

/// Larger than the 4096-candidate capacity, so a flat row overflows.
const VOCAB: u32 = 9_000;
/// Index of the flat row kind in [`PLANS`].
const FLAT: usize = 4;

/// `(cutoff, top_k)`: sampled, `presence_penalty`-padded sampled (`top_k + seen`), penalized greedy,
/// skipped, overflow, and an unbounded `top_k` over a narrow window.
const PLANS: [(f32, u32); 6] = [
    (4.2, 20),
    (11.3, 20 + 300),
    (1.501, 1 + 40),
    (-1.0, 0),
    (9.8, 0),
    (0.5, 0),
];

/// Multiples of 1/8 within `[-16, 16]`: exact in BF16, F16 and F32, with many ties.
fn row_values(kind: usize, row: usize) -> Vec<f32> {
    let mut x = 0x2545_F491_u32 ^ u32::try_from(row * 7 + 1).unwrap_or(1);
    (0..VOCAB)
        .map(|id| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if kind == FLAT {
                1.0
            } else if id % 997 == 5 {
                // Peaks on a few ids.
                f32::from(i16::try_from(x % 24).unwrap_or(0) + 104) / 8.0
            } else {
                f32::from(i16::try_from(x % 96).unwrap_or(0) - 64) / 8.0
            }
        })
        .collect()
}

fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if b.trailing_zeros() >= 31 {
        return u16::try_from(b >> 16).unwrap_or(0);
    }
    let exp = ((b >> 23) & 0xFF) + 15 - 127;
    u16::try_from(((b >> 16) & 0x8000) | (exp << 10) | ((b >> 13) & 0x3FF)).unwrap_or(0)
}

fn encode(values: &[f32], dtype: u32) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| match dtype {
            DTYPE_BF16 => v.to_le_bytes()[2..].to_vec(),
            DTYPE_F16 => f16_bits(v).to_le_bytes().to_vec(),
            _ => v.to_le_bytes().to_vec(),
        })
        .collect()
}

/// The candidates a sampler keeps: within `cutoff` of the maximum, best `top_k` by
/// `(logit desc, id asc)`.
fn top(mut cands: Vec<(u32, f32)>, cutoff: f32, top_k: u32) -> Vec<(u32, f32)> {
    let max = cands.iter().map(|c| c.1).fold(f32::MIN, f32::max);
    cands.retain(|c| c.1 >= max - cutoff);
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if top_k > 0 {
        cands.truncate(top_k as usize);
    }
    cands
}

fn assert_rows(got: &PrunedRows, kinds: &[usize], values: &[Vec<f32>], tag: &str) {
    assert_eq!(got.len(), kinds.len(), "{tag}");
    for (r, row) in got.iter().enumerate() {
        let label = format!("{tag} row={r}");
        let (cutoff, top_k) = PLANS[kinds[r]];
        if kinds[r] == FLAT {
            assert_eq!(*row, None, "{label}: overflow");
            continue;
        }
        assert!(row.is_some(), "{label}: unexpected overflow");
        let row = row.clone().unwrap_or_default();
        if cutoff < 0.0 {
            assert!(row.is_empty(), "{label}: skipped row has candidates");
            continue;
        }
        assert!(row.windows(2).all(|w| w[0].0 < w[1].0), "{label}: order");
        assert!(
            row.iter()
                .all(|&(id, v)| v.to_bits() == values[r][id as usize].to_bits()),
            "{label}: values"
        );
        let full: Vec<(u32, f32)> = (0u32..).zip(values[r].iter().copied()).collect();
        assert_eq!(
            top(row, cutoff, top_k),
            top(full, cutoff, top_k),
            "{label}: top-k"
        );
    }
}

fn check(rows: usize, dtype: u32, metal4: bool) -> TestResult {
    // Every row count starts at another plan, so each plan appears at every small `M` overall.
    let kinds: Vec<usize> = (0..rows).map(|r| (r + rows) % PLANS.len()).collect();
    let values: Vec<Vec<f32>> = kinds
        .iter()
        .enumerate()
        .map(|(r, &k)| row_values(k, r))
        .collect();
    let cutoffs: Vec<f32> = kinds.iter().map(|&k| PLANS[k].0).collect();
    let top_ks: Vec<u32> = kinds.iter().map(|&k| PLANS[k].1).collect();
    let request = RowPrune {
        cutoffs: &cutoffs,
        top_ks: &top_ks,
    };
    let bytes = encode(&values.concat(), dtype);
    let got = prune_dense(&bytes, VOCAB, dtype, request, metal4)?;
    let tag = format!("M={rows} dtype={dtype} metal4={metal4}");
    assert_rows(&got, &kinds, &values, &tag);
    Ok(())
}

#[test]
fn pruned_rows_match_the_cpu_top_k_on_metal3_and_metal4() -> TestResult {
    for metal4 in [false, true] {
        for rows in [1, 2, 4, 8, 16, 32] {
            for dtype in [DTYPE_BF16, DTYPE_F16, DTYPE_F32] {
                check(rows, dtype, metal4)?;
            }
        }
    }
    Ok(())
}

#[test]
fn mismatched_requests_are_rejected() {
    let logits = vec![0u8; 16 * 2];
    let request = RowPrune {
        cutoffs: &[1.0, 1.0],
        top_ks: &[1],
    };
    assert!(prune_dense(&logits, 16, DTYPE_BF16, request, false).is_err());
}
