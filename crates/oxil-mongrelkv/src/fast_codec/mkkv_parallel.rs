//! Parallel token-striped `MKKV` plane dequantization, RoPE rebasing, and transpose helpers.

use mongrelkv::{KvQuantKind, PartialRopeDeltaTable, bf16_is_non_finite, f16_is_non_finite};

use super::mkkv_plane::{
    apply_rope_table_checked, dequant_mkkv_vec_to_f32, dequant_transpose_mkkv_plane,
};
use super::{
    KvPlaneMut, PLANE_STRIPE_MIN_TOKENS, bf16_to_f16_lut, collect_unit_handles, f16_to_f32_lut,
    f32_to_bf16_checked, f32_to_f16_checked,
};
use crate::OxilMongrelKvError;

/// Helper to run a parallel token-striped MKKV plane dequant+RoPE+transpose across multiple
/// threads when a plane has many tokens (e.g. 4-layer Bolt E4B on a 16-core CPU).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_transpose_mkkv_plane_parallel(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    src_tokens: usize,
    dst_total_tokens: usize,
    dst_t_offset: usize,
    n_kv: usize,
    hd: usize,
    rope_table: Option<&PartialRopeDeltaTable>,
    dst: KvPlaneMut<'_>,
    max_sub_threads: usize,
) -> Result<(), OxilMongrelKvError> {
    if max_sub_threads <= 1 || src_tokens < PLANE_STRIPE_MIN_TOKENS * 2 {
        return dequant_transpose_mkkv_plane(
            data,
            scales_f16,
            quant,
            src_tokens,
            dst_total_tokens,
            dst_t_offset,
            n_kv,
            hd,
            rope_table,
            dst,
        );
    }

    // Split along head dimension first (`n_kv` completely disjoint slices in `[n_kv, dst_total_t, hd]`),
    // and within each head split along token stripes (`t0..t1` completely disjoint!).
    let f16_lut = f16_to_f32_lut();
    let bf16_to_f16 = bf16_to_f16_lut();
    let stripes_per_head = (max_sub_threads.div_ceil(n_kv.max(1)))
        .min(src_tokens / PLANE_STRIPE_MIN_TOKENS)
        .max(1);
    let stripe_tokens = src_tokens.div_ceil(stripes_per_head);

    match dst {
        KvPlaneMut::F32(dst_f32) => {
            let head_stride = dst_total_tokens * hd;
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (h, head_slice) in dst_f32.chunks_exact_mut(head_stride).enumerate() {
                    let t_sub =
                        &mut head_slice[dst_t_offset * hd..(dst_t_offset + src_tokens) * hd];
                    let mut t_start = 0usize;
                    for chunk in t_sub.chunks_mut(stripe_tokens * hd) {
                        let t_len = chunk.len() / hd;
                        let t0 = t_start;
                        t_start += t_len;
                        handles.push(s.spawn(move || {
                            dequant_mkkv_head_stripe_f32(
                                data, scales_f16, quant, h, n_kv, hd, t0, t_len, rope_table,
                                f16_lut, chunk,
                            )
                        }));
                    }
                }
                collect_unit_handles(handles)
            })
        }
        KvPlaneMut::F16(dst_bytes) => {
            let head_stride = dst_total_tokens * hd * 2;
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (h, head_slice) in dst_bytes.chunks_exact_mut(head_stride).enumerate() {
                    let t_sub = &mut head_slice
                        [dst_t_offset * hd * 2..(dst_t_offset + src_tokens) * hd * 2];
                    let mut t_start = 0usize;
                    for chunk in t_sub.chunks_mut(stripe_tokens * hd * 2) {
                        let t_len = chunk.len() / (hd * 2);
                        let t0 = t_start;
                        t_start += t_len;
                        handles.push(s.spawn(move || {
                            dequant_mkkv_head_stripe_u16(
                                data,
                                scales_f16,
                                quant,
                                h,
                                n_kv,
                                hd,
                                t0,
                                t_len,
                                rope_table,
                                true,
                                f16_lut,
                                bf16_to_f16,
                                chunk,
                            )
                        }));
                    }
                }
                collect_unit_handles(handles)
            })
        }
        KvPlaneMut::Bf16(dst_bytes) => {
            let head_stride = dst_total_tokens * hd * 2;
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (h, head_slice) in dst_bytes.chunks_exact_mut(head_stride).enumerate() {
                    let t_sub = &mut head_slice
                        [dst_t_offset * hd * 2..(dst_t_offset + src_tokens) * hd * 2];
                    let mut t_start = 0usize;
                    for chunk in t_sub.chunks_mut(stripe_tokens * hd * 2) {
                        let t_len = chunk.len() / (hd * 2);
                        let t0 = t_start;
                        t_start += t_len;
                        handles.push(s.spawn(move || {
                            dequant_mkkv_head_stripe_u16(
                                data,
                                scales_f16,
                                quant,
                                h,
                                n_kv,
                                hd,
                                t0,
                                t_len,
                                rope_table,
                                false,
                                f16_lut,
                                bf16_to_f16,
                                chunk,
                            )
                        }));
                    }
                }
                collect_unit_handles(handles)
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dequant_mkkv_head_stripe_f32(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    h: usize,
    n_kv: usize,
    hd: usize,
    t0: usize,
    t_len: usize,
    rope_table: Option<&PartialRopeDeltaTable>,
    f16_lut: &[f32],
    dst_chunk: &mut [f32],
) -> Result<(), OxilMongrelKvError> {
    let groups_per_vec = hd / 32;
    for dt in 0..t_len {
        let vec_idx = (t0 + dt) * n_kv + h;
        let out_row = &mut dst_chunk[dt * hd..(dt + 1) * hd];
        dequant_mkkv_vec_to_f32(
            data,
            scales_f16,
            quant,
            vec_idx,
            hd,
            groups_per_vec,
            f16_lut,
            out_row,
        )?;
        if let Some(table) = rope_table {
            apply_rope_table_checked(out_row, table)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dequant_mkkv_head_stripe_u16(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    h: usize,
    n_kv: usize,
    hd: usize,
    t0: usize,
    t_len: usize,
    rope_table: Option<&PartialRopeDeltaTable>,
    target_f16: bool,
    f16_lut: &[f32],
    bf16_to_f16: &[u16],
    dst_chunk: &mut [u8],
) -> Result<(), OxilMongrelKvError> {
    let groups_per_vec = hd / 32;
    let dst_row_bytes = hd * 2;
    if let Some(table) = rope_table {
        let mut scratch = vec![0.0_f32; hd];
        for dt in 0..t_len {
            let vec_idx = (t0 + dt) * n_kv + h;
            dequant_mkkv_vec_to_f32(
                data,
                scales_f16,
                quant,
                vec_idx,
                hd,
                groups_per_vec,
                f16_lut,
                &mut scratch,
            )?;
            apply_rope_table_checked(&mut scratch, table)?;
            let out_row = &mut dst_chunk[dt * dst_row_bytes..(dt + 1) * dst_row_bytes];
            if target_f16 {
                for (&v, dc) in scratch.iter().zip(out_row.as_chunks_mut::<2>().0) {
                    *dc = f32_to_f16_checked(v)?.to_le_bytes();
                }
            } else {
                for (&v, dc) in scratch.iter().zip(out_row.as_chunks_mut::<2>().0) {
                    *dc = f32_to_bf16_checked(v)?.to_le_bytes();
                }
            }
        }
        return Ok(());
    }

    match (quant, target_f16) {
        (KvQuantKind::Bf16, false) => {
            for dt in 0..t_len {
                let vec_idx = (t0 + dt) * n_kv + h;
                let src_row = &data[vec_idx * dst_row_bytes..(vec_idx + 1) * dst_row_bytes];
                for &chunk in src_row.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    if bf16_is_non_finite(bits) {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                        )));
                    }
                }
                dst_chunk[dt * dst_row_bytes..(dt + 1) * dst_row_bytes].copy_from_slice(src_row);
            }
        }
        (KvQuantKind::Bf16, true) => {
            for dt in 0..t_len {
                let vec_idx = (t0 + dt) * n_kv + h;
                let src_row = &data[vec_idx * dst_row_bytes..(vec_idx + 1) * dst_row_bytes];
                let out_row = &mut dst_chunk[dt * dst_row_bytes..(dt + 1) * dst_row_bytes];
                for (&sc, dc) in src_row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out_row.as_chunks_mut::<2>().0)
                {
                    let bits = u16::from_le_bytes(sc);
                    if bf16_is_non_finite(bits) {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                        )));
                    }
                    let h_bits = bf16_to_f16[usize::from(bits)];
                    if f16_is_non_finite(h_bits) {
                        return Err(OxilMongrelKvError::Validation(
                            "MKKV BF16 value overflows FP16 finite range".into(),
                        ));
                    }
                    *dc = h_bits.to_le_bytes();
                }
            }
        }
        (KvQuantKind::Int8Group32, _) => {
            for dt in 0..t_len {
                let vec_idx = (t0 + dt) * n_kv + h;
                let g0 = vec_idx * groups_per_vec;
                let src_row = &data[vec_idx * hd..(vec_idx + 1) * hd];
                let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
                let out_row = &mut dst_chunk[dt * dst_row_bytes..(dt + 1) * dst_row_bytes];
                for ((grp, &sb), dst_grp) in src_row
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(s_row.as_chunks::<2>().0)
                    .zip(out_row.as_chunks_mut::<64>().0)
                {
                    let s_bits = u16::from_le_bytes(sb);
                    if (s_bits & 0x8000) != 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                        )));
                    }
                    if f16_is_non_finite(s_bits) {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_lut[usize::from(s_bits)];
                    for (&b, dc) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                        let q = b.cast_signed();
                        if q == i8::MIN {
                            return Err(OxilMongrelKvError::Validation(
                                "MKKV int8_g32 contains non-canonical quantized value -128".into(),
                            ));
                        }
                        if s_bits == 0 && q != 0 {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                            )));
                        }
                        let v = f32::from(q) * scale;
                        let bits = if target_f16 {
                            f32_to_f16_checked(v)?
                        } else {
                            f32_to_bf16_checked(v)?
                        };
                        *dc = bits.to_le_bytes();
                    }
                }
            }
        }
        (KvQuantKind::Int4Group32, _) => {
            let src_row_bytes = hd / 2;
            for dt in 0..t_len {
                let vec_idx = (t0 + dt) * n_kv + h;
                let g0 = vec_idx * groups_per_vec;
                let src_row = &data[vec_idx * src_row_bytes..(vec_idx + 1) * src_row_bytes];
                let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
                let out_row = &mut dst_chunk[dt * dst_row_bytes..(dt + 1) * dst_row_bytes];
                for ((grp, &sb), dst_grp) in src_row
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(s_row.as_chunks::<2>().0)
                    .zip(out_row.as_chunks_mut::<64>().0)
                {
                    let s_bits = u16::from_le_bytes(sb);
                    if f16_is_non_finite(s_bits) {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_lut[usize::from(s_bits)];
                    for (&packed, dc) in grp.iter().zip(dst_grp.as_chunks_mut::<4>().0) {
                        let s = packed.cast_signed();
                        let lo = (s << 4) >> 4;
                        let hi = s >> 4;
                        let v0 = f32::from(lo) * scale;
                        let v1 = f32::from(hi) * scale;
                        let (b0, b1) = if target_f16 {
                            (
                                f32_to_f16_checked(v0)?.to_le_bytes(),
                                f32_to_f16_checked(v1)?.to_le_bytes(),
                            )
                        } else {
                            (
                                f32_to_bf16_checked(v0)?.to_le_bytes(),
                                f32_to_bf16_checked(v1)?.to_le_bytes(),
                            )
                        };
                        dc[0] = b0[0];
                        dc[1] = b0[1];
                        dc[2] = b1[0];
                        dc[3] = b1[1];
                    }
                }
            }
        }
    }
    Ok(())
}
