//! Multi-tile prefill coverage (`T >= 16`): more rows per expert than one 32-row tile, partial
//! last tiles, and every trellis code. Runs the Metal 4 tensor-unit kernels where available and
//! the `simdgroup_matrix` kernels otherwise (`OXIL_NO_METAL4_NAX=1`).

use super::*;

const DIM: usize = 128;

const ALL_CODES: [TrellisCode; 8] = [
    TrellisCode::T1p5,
    TrellisCode::T2,
    TrellisCode::T2p5,
    TrellisCode::T3,
    TrellisCode::T3p5,
    TrellisCode::T4,
    TrellisCode::T5,
    TrellisCode::T6,
];

/// Every token carries the same activation row and routes to expert 0, so any dependence of the
/// result on the tile or the position inside a tile shows up as a differing output row.
fn assert_rows_independent_of_tile(prep: &PreparedFitqExperts, t: usize) {
    let row: Vec<u16> = (0..DIM)
        .map(|i| f32_to_bf16((((i * 37 + 11) % 97) as f32 / 97.0 - 0.5) * 1.5))
        .collect();
    let x_bf16 = row.repeat(t);
    let topk_ids = vec![0u32; t];
    let topk_weights = vec![0.75_f32; t];
    let code = u32::try_from(prep.code.code_id()).expect("code_id >= 0");
    let mut out = vec![0u16; t * DIM];
    verify_fitq_moe(
        t as u32,
        prep.num_experts as u32,
        1,
        DIM as u32,
        DIM as u32,
        code,
        code,
        prep.w1_rot_in as u32,
        prep.w2_rot_in as u32,
        false,
        16.0,
        &x_bf16,
        &topk_ids,
        &topk_weights,
        &prep.w1_words,
        &prep.w1_rscale,
        &prep.w1_isign,
        &prep.w1_osign,
        &prep.w2_words,
        &prep.w2_rscale,
        &prep.w2_isign,
        &prep.w2_osign,
        &mut out,
    )
    .expect("FITQ MoE execution failed");
    let first = &out[..DIM];
    assert!(first.iter().any(|&v| v != 0), "all-zero output row");
    for (tok, got) in out.as_chunks::<DIM>().0.iter().enumerate() {
        assert_eq!(
            got.as_slice(),
            first,
            "code={} T={t}: row {tok} differs",
            prep.code.as_str()
        );
    }
}

#[test]
fn mistral5_fitq_prefill_multi_tile_all_codes_parity() {
    for &code in &ALL_CODES {
        // One expert takes every row: tiles of 32 rows plus partial last tiles.
        let hot = prepare_fitq_experts(1, DIM, DIM, code, DIM, DIM, false);
        for t in [16, 33, 64, 256] {
            run_fitq_moe_parity_on(&hot, t, 1, false);
        }
        assert_rows_independent_of_tile(&hot, 97);
        // Uneven buckets over 3 experts, homogeneous and mixed-code dispatch.
        let few = prepare_fitq_experts(3, DIM, DIM, code, DIM, DIM, false);
        run_fitq_moe_parity_on(&few, 128, 2, false);
        run_fitq_moe_parity_on(&few, 100, 2, true);
    }
}

#[test]
fn mistral5_fitq_prefill_long_block_parity() {
    for code in [TrellisCode::T2, TrellisCode::T4] {
        let hot = prepare_fitq_experts(1, DIM, DIM, code, DIM, DIM, false);
        run_fitq_moe_parity_on(&hot, 1024, 1, false);
        assert_rows_independent_of_tile(&hot, 4096);
    }
}
