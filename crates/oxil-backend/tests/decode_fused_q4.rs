//! GPU numerical parity tests for generalized Q4/Q8 affine Metal `HC`, `MoE` (including Q8 router
//! + Q4 shared experts as used by `lmstudio-community/Qwen4-35B-A3B-MLX-4bit`), and `qmv_q6_l2`.

use oxil_backend::{
    BackendError, ComputeBackend, HcDecodeWeights, HcPendingWrite, MlxBackend, MoeDecodeWeights,
    QuantArgs, Tensor, TensorShape,
};

fn make_tensor(
    backend: &MlxBackend,
    len: usize,
    shape: Vec<usize>,
    seed: usize,
    bf16: bool,
) -> Result<Tensor, BackendError> {
    #[allow(clippy::cast_precision_loss)]
    let vals: Vec<f32> = (0..len)
        .map(|i| {
            let mut h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(seed as u64);
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (((h >> 24) % 257) as f32 - 128.0) * 0.004
        })
        .collect();
    let f = backend.tensor_from_f32(&vals, &TensorShape::new(shape))?;
    if bf16 { backend.cast_bf16(&f) } else { Ok(f) }
}

fn unfused_moe_ref(
    backend: &MlxBackend,
    x: &Tensor,
    w: &MoeDecodeWeights<'_>,
) -> Result<Tensor, BackendError> {
    let logits = match w.router_quant {
        Some((s, b, bits, group_size)) => backend.quantized_matmul(
            x,
            w.router_w,
            s,
            Some(b),
            QuantArgs {
                group_size,
                bits,
                mode: "affine",
            },
        )?,
        None => backend.linear_dense(x, w.router_w)?,
    };
    let gates = backend.softmax(&logits, -1, true)?;
    let indices = backend.topk_indices(&gates, w.top_k)?;
    let raw_scores = backend.take_along_axis(&gates, &indices, -1)?;
    let scores = backend.div(&raw_scores, &backend.sum_axis(&raw_scores, -1, true)?)?;
    let x_exp = backend.expand_dims(&backend.expand_dims(x, -2)?, -3)?;
    let routed_gu_q = QuantArgs {
        group_size: w.gs_routed,
        bits: w.bits_routed,
        mode: "affine",
    };
    let routed_dn_q = QuantArgs {
        group_size: w.gs_routed_down,
        bits: w.bits_routed_down,
        mode: "affine",
    };
    let shared_gu_q = QuantArgs {
        group_size: w.gs_shared,
        bits: w.bits_shared,
        mode: "affine",
    };
    let shared_dn_q = QuantArgs {
        group_size: w.gs_shared_down,
        bits: w.bits_shared_down,
        mode: "affine",
    };
    let gate_q = QuantArgs {
        group_size: w.gs_gate,
        bits: w.bits_gate,
        mode: "affine",
    };
    let r_gu = backend.gather_qmm(
        &x_exp,
        w.routed_gate_up_w,
        w.routed_gate_up_s,
        Some(w.routed_gate_up_b),
        &indices,
        routed_gu_q,
        false,
    )?;
    let r_act = backend.swiglu_split(&r_gu)?;
    let r_out = backend.squeeze(
        &backend.gather_qmm(
            &r_act,
            w.routed_down_w,
            w.routed_down_s,
            Some(w.routed_down_b),
            &indices,
            routed_dn_q,
            false,
        )?,
        -2,
    )?;
    let routed = backend.sum_axis(
        &backend.mul(&r_out, &backend.expand_dims(&scores, -1)?)?,
        -2,
        false,
    )?;
    let sh_act = backend.swiglu_split(&backend.quantized_matmul(
        x,
        w.shared_gate_up_w,
        w.shared_gate_up_s,
        Some(w.shared_gate_up_b),
        shared_gu_q,
    )?)?;
    let sh_out = backend.quantized_matmul(
        &sh_act,
        w.shared_down_w,
        w.shared_down_s,
        Some(w.shared_down_b),
        shared_dn_q,
    )?;
    let sh_scale = backend.sigmoid(&backend.quantized_matmul(
        x,
        w.shared_gate_w,
        w.shared_gate_s,
        Some(w.shared_gate_b),
        gate_q,
    )?)?;
    backend.add(&routed, &backend.mul(&sh_scale, &sh_out)?)
}

#[test]
fn metal_hc_decode_fused_q4_matches_unfused_for_l1_l2_bf16() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    for &(seq_len, h, gs, bf16, tol) in &[
        (1_usize, 512_usize, 64_i32, false, 1e-5_f32),
        (2, 512, 32, false, 1e-5),
        (2, 2048, 64, true, 1e-2),
    ] {
        let (r, hc) = (256_usize, 4_usize);
        let k = hc * h;
        let x = make_tensor(
            &backend,
            seq_len * k,
            vec![1, seq_len, k],
            21 + seq_len,
            bf16,
        )?;
        let pb = make_tensor(
            &backend,
            seq_len * h,
            vec![1, seq_len, h],
            22 + seq_len,
            bf16,
        )?;
        let pi = make_tensor(
            &backend,
            seq_len * hc,
            vec![1, seq_len, hc],
            23 + seq_len,
            bf16,
        )?;
        let nw = make_tensor(&backend, k, vec![k], 24 + seq_len, bf16)?;
        let dq = backend.quantize_affine(
            &make_tensor(&backend, (r + hc) * k, vec![r + hc, k], 25 + seq_len, bf16)?,
            gs,
            4,
        )?;
        let uq = backend.quantize_affine(
            &make_tensor(&backend, k * r, vec![k, r], 26 + seq_len, bf16)?,
            gs,
            4,
        )?;
        let weights = HcDecodeWeights {
            hc_norm: &nw,
            down_w: &dq.weight,
            down_s: &dq.scales,
            down_b: &dq.biases,
            up_w: &uq.weight,
            up_s: &uq.scales,
            up_b: &uq.biases,
            hidden_size: i32::try_from(h).map_err(|_| BackendError::InvalidShape("h".into()))?,
            lowrank_dim: 256,
            has_inject: true,
            eps: 1e-6,
            bits_down: 4,
            gs_down: gs,
            bits_up: 4,
            gs_up: gs,
        };
        let pw = HcPendingWrite {
            branch: &pb,
            injection_weights: &pi,
            emit_updated_hyper: true,
        };
        let out = backend.hc_decode_fused(&x, Some(&pw), &weights)?;
        let qargs = QuantArgs {
            group_size: gs,
            bits: 4,
            mode: "affine",
        };
        let eh = backend.hc_inject(&x, &pb, &pi)?;
        let en = backend.zero_centered_rms_norm(&eh, &nw, weights.hidden_size, 1e-6)?;
        let ed = backend.quantized_matmul(&en, &dq.weight, &dq.scales, Some(&dq.biases), qargs)?;
        let (ea, ei) = backend.hc_down_silu_inject(&ed, 256, 4)?;
        let eu = backend.quantized_matmul(&ea, &uq.weight, &uq.scales, Some(&uq.biases), qargs)?;
        let em = backend.hc_mix_streams(&eu, &en, 4)?;
        assert!(backend.rel_l2_diff(&out.updated_hyper, &eh)? < tol);
        assert!(backend.rel_l2_diff(&out.injection_weights, &ei)? < tol);
        assert!(backend.rel_l2_diff(&out.mixed_input, &em)? < tol);
    }
    Ok(())
}

#[test]
fn metal_moe_decode_fused_q4_shared_and_q8_router_matches_unfused() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (k, ne, ni, ns, n) = (512_usize, 256_usize, 512_usize, 512_usize, 128_usize);
    // Test both `lmstudio-community 4bit` (rt=Q8, r=Q4, sh=Q4, g=Q8) and uniform `8bit` (all Q8).
    for &(bits_rt, bits_r, bits_s, bits_g, gs) in
        &[(8_i32, 4_i32, 4_i32, 8_i32, 64_i32), (8, 8, 8, 8, 64)]
    {
        let rt = backend.quantize_affine(
            &make_tensor(&backend, ne * k, vec![ne, k], 31, false)?,
            gs,
            bits_rt,
        )?;
        let r_gu = backend.quantize_affine(
            &make_tensor(&backend, ne * 2 * ni * k, vec![ne, 2 * ni, k], 32, false)?,
            gs,
            bits_r,
        )?;
        let r_d = backend.quantize_affine(
            &make_tensor(&backend, ne * n * ni, vec![ne, n, ni], 33, false)?,
            gs,
            bits_r,
        )?;
        let sh_gu = backend.quantize_affine(
            &make_tensor(&backend, 2 * ns * k, vec![2 * ns, k], 34, false)?,
            gs,
            bits_s,
        )?;
        let sh_d = backend.quantize_affine(
            &make_tensor(&backend, n * ns, vec![n, ns], 35, false)?,
            gs,
            bits_s,
        )?;
        let sh_g = backend.quantize_affine(
            &make_tensor(&backend, k, vec![1, k], 36, false)?,
            gs,
            bits_g,
        )?;
        let weights = MoeDecodeWeights {
            router_w: &rt.weight,
            router_quant: Some((&rt.scales, &rt.biases, bits_rt, gs)),
            routed_gate_up_w: &r_gu.weight,
            routed_gate_up_s: &r_gu.scales,
            routed_gate_up_b: &r_gu.biases,
            routed_down_w: &r_d.weight,
            routed_down_s: &r_d.scales,
            routed_down_b: &r_d.biases,
            shared_gate_up_w: &sh_gu.weight,
            shared_gate_up_s: &sh_gu.scales,
            shared_gate_up_b: &sh_gu.biases,
            shared_down_w: &sh_d.weight,
            shared_down_s: &sh_d.scales,
            shared_down_b: &sh_d.biases,
            shared_gate_w: &sh_g.weight,
            shared_gate_s: &sh_g.scales,
            shared_gate_b: &sh_g.biases,
            top_k: 8,
            bits_routed: bits_r,
            gs_routed: gs,
            bits_routed_down: bits_r,
            gs_routed_down: gs,
            bits_shared: bits_s,
            gs_shared: gs,
            bits_shared_down: bits_s,
            gs_shared_down: gs,
            bits_gate: bits_g,
            gs_gate: gs,
        };
        for &seq_len in &[1_usize, 2, 8] {
            let x = make_tensor(
                &backend,
                seq_len * k,
                vec![1, seq_len, k],
                50 + seq_len,
                false,
            )?;
            let fused = backend.moe_decode_fused(&x, &weights)?;
            let ref_out = unfused_moe_ref(&backend, &x, &weights)?;
            let diff = backend.rel_l2_diff(&fused, &ref_out)?;
            assert!(
                diff < 1e-5,
                "moe bits=({bits_rt},{bits_r},{bits_s},{bits_g}) L={seq_len} rel_l2={diff}"
            );
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn metal_qmv_q6_l2_matches_mlx_quantized_matmul_exact() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (n, k) = (256_usize, 2048_usize);
    let mk = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 29 + seed * 17 + 7) % 101) as f32 / 101.0 - 0.5) * 0.4)
            .collect()
    };
    let x = backend
        .cast_bf16(&backend.tensor_from_f32(&mk(2 * k, 1), &TensorShape::new(vec![1, 2, k]))?)?;
    let w_dense = backend
        .cast_bf16(&backend.tensor_from_f32(&mk(n * k, 2), &TensorShape::new(vec![n, k]))?)?;
    let q = backend.quantize_affine(&w_dense, 64, 6)?;
    let ref_out = backend.quantized_matmul(
        &x,
        &q.weight,
        &q.scales,
        Some(&q.biases),
        QuantArgs {
            group_size: 64,
            bits: 6,
            mode: "affine",
        },
    )?;
    let fast_out = backend.qmv_q6_l2(&x, &q.weight, &q.scales, &q.biases)?;
    assert!(backend.rel_l2_diff(&fast_out, &ref_out)? < 1e-3);

    let x_f = backend.tensor_from_f32(&mk(2 * k, 3), &TensorShape::new(vec![1, 2, k]))?;
    let w_f = backend.tensor_from_f32(&mk(n * k, 4), &TensorShape::new(vec![n, k]))?;
    let q6f = backend.quantize_affine(&w_f, 64, 6)?;
    let r6f = backend.quantized_matmul(
        &x_f,
        &q6f.weight,
        &q6f.scales,
        Some(&q6f.biases),
        QuantArgs {
            group_size: 64,
            bits: 6,
            mode: "affine",
        },
    )?;
    let f6f = backend.qmv_q6_l2(&x_f, &q6f.weight, &q6f.scales, &q6f.biases)?;
    assert!(backend.rel_l2_diff(&f6f, &r6f)? < 1e-5);
    Ok(())
}

struct MoeCase {
    label: &'static str,
    b_rt: i32,
    b_rgu: i32,
    b_rdn: i32,
    b_sgu: i32,
    b_sdn: i32,
    b_g: i32,
    gs_rgu: i32,
    gs_rdn: i32,
    gs_s: i32,
}

/// Verifies GPU numerical parity across ALL MLX affine bit-widths `{2, 3, 5, 6}` (plus `32/64/128`
/// group sizes and mixed `rgu != rdn` layouts matching `oQ2.5e`, `oQ3e`, `unsloth 4b/5b`, `6-bit`).
#[test]
#[allow(clippy::many_single_char_names)]
fn metal_moe_and_hc_multibit_2_3_5_6_and_mixed_layouts_match_unfused() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (ne, k, ni, ns, n) = (128_usize, 512_usize, 512_usize, 512_usize, 512_usize);

    let moe_cases = [
        MoeCase {
            label: "pure-2bit-gs64",
            b_rt: 2,
            b_rgu: 2,
            b_rdn: 2,
            b_sgu: 2,
            b_sdn: 2,
            b_g: 2,
            gs_rgu: 64,
            gs_rdn: 64,
            gs_s: 64,
        },
        MoeCase {
            label: "pure-3bit-gs32",
            b_rt: 3,
            b_rgu: 3,
            b_rdn: 3,
            b_sgu: 3,
            b_sdn: 3,
            b_g: 3,
            gs_rgu: 32,
            gs_rdn: 32,
            gs_s: 32,
        },
        MoeCase {
            label: "oq2.5e-2b-3b",
            b_rt: 2,
            b_rgu: 2,
            b_rdn: 3,
            b_sgu: 8,
            b_sdn: 8,
            b_g: 8,
            gs_rgu: 64,
            gs_rdn: 64,
            gs_s: 128,
        },
        MoeCase {
            label: "oq3e-3b-8b",
            b_rt: 3,
            b_rgu: 3,
            b_rdn: 3,
            b_sgu: 8,
            b_sdn: 8,
            b_g: 8,
            gs_rgu: 64,
            gs_rdn: 64,
            gs_s: 128,
        },
        MoeCase {
            label: "unsloth-4b-5b",
            b_rt: 4,
            b_rgu: 4,
            b_rdn: 5,
            b_sgu: 8,
            b_sdn: 8,
            b_g: 8,
            gs_rgu: 64,
            gs_rdn: 64,
            gs_s: 64,
        },
        MoeCase {
            label: "pure-5bit-gs64",
            b_rt: 5,
            b_rgu: 5,
            b_rdn: 5,
            b_sgu: 5,
            b_sdn: 5,
            b_g: 5,
            gs_rgu: 64,
            gs_rdn: 64,
            gs_s: 64,
        },
        MoeCase {
            label: "pure-6bit-gs64",
            b_rt: 6,
            b_rgu: 6,
            b_rdn: 6,
            b_sgu: 6,
            b_sdn: 6,
            b_g: 6,
            gs_rgu: 64,
            gs_rdn: 64,
            gs_s: 64,
        },
        MoeCase {
            label: "mixed-gs-3b",
            b_rt: 8,
            b_rgu: 3,
            b_rdn: 3,
            b_sgu: 6,
            b_sdn: 6,
            b_g: 8,
            gs_rgu: 128,
            gs_rdn: 64,
            gs_s: 64,
        },
    ];

    for MoeCase {
        label,
        b_rt,
        b_rgu,
        b_rdn,
        b_sgu,
        b_sdn,
        b_g,
        gs_rgu,
        gs_rdn,
        gs_s,
    } in moe_cases
    {
        let rt = backend.quantize_affine(
            &make_tensor(&backend, ne * k, vec![ne, k], 101, false)?,
            64,
            b_rt,
        )?;
        let r_gu = backend.quantize_affine(
            &make_tensor(&backend, ne * 2 * ni * k, vec![ne, 2 * ni, k], 102, false)?,
            gs_rgu,
            b_rgu,
        )?;
        let r_d = backend.quantize_affine(
            &make_tensor(&backend, ne * n * ni, vec![ne, n, ni], 103, false)?,
            gs_rdn,
            b_rdn,
        )?;
        let sh_gu = backend.quantize_affine(
            &make_tensor(&backend, 2 * ns * k, vec![2 * ns, k], 104, false)?,
            gs_s,
            b_sgu,
        )?;
        let sh_d = backend.quantize_affine(
            &make_tensor(&backend, n * ns, vec![n, ns], 105, false)?,
            gs_s,
            b_sdn,
        )?;
        let sh_g =
            backend.quantize_affine(&make_tensor(&backend, k, vec![1, k], 106, false)?, 64, b_g)?;
        let weights = MoeDecodeWeights {
            router_w: &rt.weight,
            router_quant: Some((&rt.scales, &rt.biases, b_rt, 64)),
            routed_gate_up_w: &r_gu.weight,
            routed_gate_up_s: &r_gu.scales,
            routed_gate_up_b: &r_gu.biases,
            routed_down_w: &r_d.weight,
            routed_down_s: &r_d.scales,
            routed_down_b: &r_d.biases,
            shared_gate_up_w: &sh_gu.weight,
            shared_gate_up_s: &sh_gu.scales,
            shared_gate_up_b: &sh_gu.biases,
            shared_down_w: &sh_d.weight,
            shared_down_s: &sh_d.scales,
            shared_down_b: &sh_d.biases,
            shared_gate_w: &sh_g.weight,
            shared_gate_s: &sh_g.scales,
            shared_gate_b: &sh_g.biases,
            top_k: 8,
            bits_routed: b_rgu,
            gs_routed: gs_rgu,
            bits_routed_down: b_rdn,
            gs_routed_down: gs_rdn,
            bits_shared: b_sgu,
            gs_shared: gs_s,
            bits_shared_down: b_sdn,
            gs_shared_down: gs_s,
            bits_gate: b_g,
            gs_gate: 64,
        };
        for &seq_len in &[1_usize, 2, 8] {
            let x = make_tensor(
                &backend,
                seq_len * k,
                vec![1, seq_len, k],
                120 + seq_len,
                false,
            )?;
            let fused = backend.moe_decode_fused(&x, &weights)?;
            let ref_out = unfused_moe_ref(&backend, &x, &weights)?;
            let diff = backend.rel_l2_diff(&fused, &ref_out)?;
            assert!(
                diff < 1e-5,
                "moe {label} L={seq_len} rel_l2={diff} exceeded 1e-5"
            );
        }
    }

    // Hyper-Connections across L=1, L=2 (kernels_hc.cpp) and L=8 (kernels_hc_l8.cpp):
    // covers pure 2/3/5/6-bit plus oQ3e's mixed (down=3b, up=5b/6b) and gs=32/64/128.
    let hc_cases: &[(usize, i32, i32, i32, i32)] = &[
        (1, 2, 64, 8, 64),
        (2, 3, 32, 3, 32),
        (8, 3, 64, 5, 64),
        (8, 3, 64, 6, 64),
        (2, 5, 64, 6, 128),
        (8, 6, 64, 6, 64),
        (8, 2, 64, 2, 64),
    ];
    let (h, r, hc) = (512_usize, 256_usize, 4_usize);
    let hk = hc * h;
    for &(seq_len, bd, gsd, bu, gsu) in hc_cases {
        let x = make_tensor(&backend, seq_len * hk, vec![1, seq_len, hk], 201, false)?;
        let pb = make_tensor(&backend, seq_len * h, vec![1, seq_len, h], 202, false)?;
        let pi = make_tensor(&backend, seq_len * hc, vec![1, seq_len, hc], 203, false)?;
        let nw = make_tensor(&backend, hk, vec![hk], 204, false)?;
        let dq = backend.quantize_affine(
            &make_tensor(&backend, (r + hc) * hk, vec![r + hc, hk], 205, false)?,
            gsd,
            bd,
        )?;
        let uq = backend.quantize_affine(
            &make_tensor(&backend, hk * r, vec![hk, r], 206, false)?,
            gsu,
            bu,
        )?;
        let out = backend.hc_decode_fused(
            &x,
            Some(&HcPendingWrite {
                branch: &pb,
                injection_weights: &pi,
                emit_updated_hyper: true,
            }),
            &HcDecodeWeights {
                hc_norm: &nw,
                down_w: &dq.weight,
                down_s: &dq.scales,
                down_b: &dq.biases,
                up_w: &uq.weight,
                up_s: &uq.scales,
                up_b: &uq.biases,
                hidden_size: i32::try_from(h).unwrap_or(512),
                lowrank_dim: i32::try_from(r).unwrap_or(256),
                has_inject: true,
                eps: 1e-6,
                bits_down: bd,
                gs_down: gsd,
                bits_up: bu,
                gs_up: gsu,
            },
        )?;

        // Unfused reference matching `GatedResidual::forward_with_inject`.
        let y_ref = backend.hc_inject(&x, &pb, &pi)?;
        let xn_ref = backend.zero_centered_rms_norm(&y_ref, &nw, 512, 1e-6)?;
        let ed = backend.quantized_matmul(
            &xn_ref,
            &dq.weight,
            &dq.scales,
            Some(&dq.biases),
            QuantArgs {
                group_size: gsd,
                bits: bd,
                mode: "affine",
            },
        )?;
        let (act, inj_ref) = backend.hc_down_silu_inject(&ed, 256, 4)?;
        let up = backend.quantized_matmul(
            &act,
            &uq.weight,
            &uq.scales,
            Some(&uq.biases),
            QuantArgs {
                group_size: gsu,
                bits: bu,
                mode: "affine",
            },
        )?;
        let mixed_ref = backend.hc_mix_streams(&up, &xn_ref, 4)?;

        let dm = backend.rel_l2_diff(&out.mixed_input, &mixed_ref)?;
        let di = backend.rel_l2_diff(&out.injection_weights, &inj_ref)?;
        let dy = backend.rel_l2_diff(&out.updated_hyper, &y_ref)?;
        assert!(
            dm < 1e-5 && di < 1e-5 && dy < 1e-5,
            "hc L={seq_len} bd={bd}/g{gsd} bu={bu}/g{gsu}: mixed={dm} inj={di} hyper={dy}"
        );
    }
    Ok(())
}
