//! Single-plane `MKKV` fused validate + dequant + RoPE-rebase + transpose helpers.

use mongrelkv::{
    KvQuantKind, PartialRopeDeltaTable, RopeStyle, bf16_is_non_finite, bf16_to_f32,
    f16_is_non_finite,
};

use super::{KvPlaneMut, bf16_to_f16_lut, f16_to_f32_lut, f32_to_bf16_checked, f32_to_f16_checked};
use crate::OxilMongrelKvError;

/// Applies precomputed FP64 RoPE rotation in place to one `[head_dim]` vector, bit-exact with
/// [`PartialRopeDeltaTable::apply_in_place`].
#[inline]
pub(super) fn apply_rope_table_checked(
    key: &mut [f32],
    table: &PartialRopeDeltaTable,
) -> Result<(), OxilMongrelKvError> {
    if table.delta_pos == 0 || table.rope_dim == 0 {
        return Ok(());
    }
    let f32_max = f64::from(f32::MAX);
    let pairs = table.cos.len();
    let head_half = table.head_dim / 2;
    let rope_half = table.rope_dim / 2;
    match table.style {
        RopeStyle::Gemma4Proportional => {
            for j in 0..pairs {
                let i1 = j + head_half;
                let x0 = f64::from(key[j]);
                let x1 = f64::from(key[i1]);
                let c = table.cos[j];
                let s = table.sin[j];
                let y0 = x0 * c - x1 * s;
                let y1 = x0 * s + x1 * c;
                if !y0.is_finite() || y0.abs() > f32_max || !y1.is_finite() || y1.abs() > f32_max {
                    return Err(OxilMongrelKvError::Validation(
                        "RoPE rebase produced out-of-range or non-finite FP32 value".into(),
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    key[j] = y0 as f32;
                    key[i1] = y1 as f32;
                }
            }
        }
        RopeStyle::NeoX => {
            for j in 0..pairs {
                let i1 = j + rope_half;
                let x0 = f64::from(key[j]);
                let x1 = f64::from(key[i1]);
                let c = table.cos[j];
                let s = table.sin[j];
                let y0 = x0 * c - x1 * s;
                let y1 = x0 * s + x1 * c;
                if !y0.is_finite() || y0.abs() > f32_max || !y1.is_finite() || y1.abs() > f32_max {
                    return Err(OxilMongrelKvError::Validation(
                        "RoPE rebase produced out-of-range or non-finite FP32 value".into(),
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    key[j] = y0 as f32;
                    key[i1] = y1 as f32;
                }
            }
        }
        RopeStyle::Norm => {
            for j in 0..pairs {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let x0 = f64::from(key[i0]);
                let x1 = f64::from(key[i1]);
                let c = table.cos[j];
                let s = table.sin[j];
                let y0 = x0 * c - x1 * s;
                let y1 = x0 * s + x1 * c;
                if !y0.is_finite() || y0.abs() > f32_max || !y1.is_finite() || y1.abs() > f32_max {
                    return Err(OxilMongrelKvError::Validation(
                        "RoPE rebase produced out-of-range or non-finite FP32 value".into(),
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    key[i0] = y0 as f32;
                    key[i1] = y1 as f32;
                }
            }
        }
    }
    Ok(())
}

/// Fused single-pass validate + dequant + optional FP64 RoPE rebase + transpose of ONE MKKV
/// plane from `[src_tokens, n_kv, hd]` wire bytes into `[n_kv, dst_total_tokens, hd]` starting
/// at `dst_t_offset`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_transpose_mkkv_plane(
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
) -> Result<(), OxilMongrelKvError> {
    let f16_lut = f16_to_f32_lut();
    let bf16_to_f16 = bf16_to_f16_lut();

    // Fast path: no RoPE rebasing -> direct wire-to-target transpose without scratch buffer.
    if rope_table.is_none() {
        return dequant_transpose_mkkv_plane_no_rope(
            data,
            scales_f16,
            quant,
            src_tokens,
            dst_total_tokens,
            dst_t_offset,
            n_kv,
            hd,
            f16_lut,
            bf16_to_f16,
            dst,
        );
    }

    let Some(table) = rope_table else {
        return Ok(());
    };
    let mut scratch = vec![0.0_f32; hd];
    let groups_per_vec = hd / 32;

    match dst {
        KvPlaneMut::F32(dst_f32) => {
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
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
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * hd;
                    dst_f32[dst_off..dst_off + hd].copy_from_slice(&scratch);
                }
            }
        }
        KvPlaneMut::F16(dst_bytes) => {
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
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
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * hd * 2;
                    let out_row = &mut dst_bytes[dst_off..dst_off + hd * 2];
                    for (&v, out) in scratch.iter().zip(out_row.as_chunks_mut::<2>().0) {
                        *out = f32_to_f16_checked(v)?.to_le_bytes();
                    }
                }
            }
        }
        KvPlaneMut::Bf16(dst_bytes) => {
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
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
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * hd * 2;
                    let out_row = &mut dst_bytes[dst_off..dst_off + hd * 2];
                    for (&v, out) in scratch.iter().zip(out_row.as_chunks_mut::<2>().0) {
                        *out = f32_to_bf16_checked(v)?.to_le_bytes();
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dequant_mkkv_vec_to_f32(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    vec_idx: usize,
    hd: usize,
    groups_per_vec: usize,
    f16_lut: &[f32],
    out: &mut [f32],
) -> Result<(), OxilMongrelKvError> {
    match quant {
        KvQuantKind::Bf16 => {
            let src_row = &data[vec_idx * hd * 2..(vec_idx + 1) * hd * 2];
            for (&chunk, dst) in src_row.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                let bits = u16::from_le_bytes(chunk);
                if bf16_is_non_finite(bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                    )));
                }
                *dst = bf16_to_f32(bits);
            }
        }
        KvQuantKind::Int8Group32 => {
            let g0 = vec_idx * groups_per_vec;
            let src_row = &data[vec_idx * hd..(vec_idx + 1) * hd];
            let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
            for ((grp, &sb), dst_grp) in src_row
                .as_chunks::<32>()
                .0
                .iter()
                .zip(s_row.as_chunks::<2>().0)
                .zip(out.as_chunks_mut::<32>().0)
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
                for (&b, dst) in grp.iter().zip(dst_grp.iter_mut()) {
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
                    if !v.is_finite() {
                        return Err(OxilMongrelKvError::Validation(
                            "MKKV int8_g32 dequantized non-finite value".into(),
                        ));
                    }
                    *dst = v;
                }
            }
        }
        KvQuantKind::Int4Group32 => {
            let g0 = vec_idx * groups_per_vec;
            let row_bytes = hd / 2;
            let src_row = &data[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
            let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
            for ((grp, &sb), dst_grp) in src_row
                .as_chunks::<16>()
                .0
                .iter()
                .zip(s_row.as_chunks::<2>().0)
                .zip(out.as_chunks_mut::<32>().0)
            {
                let s_bits = u16::from_le_bytes(sb);
                if f16_is_non_finite(s_bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_lut[usize::from(s_bits)];
                for (&packed, dst_pair) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                    let s = packed.cast_signed();
                    let lo = (s << 4) >> 4;
                    let hi = s >> 4;
                    let v0 = f32::from(lo) * scale;
                    let v1 = f32::from(hi) * scale;
                    if !v0.is_finite() || !v1.is_finite() {
                        return Err(OxilMongrelKvError::Validation(
                            "MKKV int4_g32 dequantized non-finite value".into(),
                        ));
                    }
                    dst_pair[0] = v0;
                    dst_pair[1] = v1;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dequant_transpose_mkkv_plane_no_rope(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    src_tokens: usize,
    dst_total_tokens: usize,
    dst_t_offset: usize,
    n_kv: usize,
    hd: usize,
    f16_lut: &[f32],
    bf16_to_f16: &[u16],
    dst: KvPlaneMut<'_>,
) -> Result<(), OxilMongrelKvError> {
    let groups_per_vec = hd / 32;
    match (quant, dst) {
        (KvQuantKind::Bf16, KvPlaneMut::Bf16(dst_bytes)) => {
            // Direct validated BF16 -> BF16 copy+transpose with zero FP32 roundtrip.
            let row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let src_row = &data[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
                    for &chunk in src_row.as_chunks::<2>().0 {
                        let bits = u16::from_le_bytes(chunk);
                        if bf16_is_non_finite(bits) {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                            )));
                        }
                    }
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * row_bytes;
                    dst_bytes[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
                }
            }
        }
        (KvQuantKind::Bf16, KvPlaneMut::F16(dst_bytes)) => {
            let row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let src_row = &data[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * row_bytes;
                    let out_row = &mut dst_bytes[dst_off..dst_off + row_bytes];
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
        }
        (KvQuantKind::Bf16, KvPlaneMut::F32(dst_f32)) => {
            let row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let src_row = &data[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * hd;
                    let out_row = &mut dst_f32[dst_off..dst_off + hd];
                    for (&sc, d) in src_row.as_chunks::<2>().0.iter().zip(out_row.iter_mut()) {
                        let bits = u16::from_le_bytes(sc);
                        if bf16_is_non_finite(bits) {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                            )));
                        }
                        *d = bf16_to_f32(bits);
                    }
                }
            }
        }
        (KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32, KvPlaneMut::F32(dst_f32)) => {
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * hd;
                    dequant_mkkv_vec_to_f32(
                        data,
                        scales_f16,
                        quant,
                        vec_idx,
                        hd,
                        groups_per_vec,
                        f16_lut,
                        &mut dst_f32[dst_off..dst_off + hd],
                    )?;
                }
            }
        }
        (KvQuantKind::Int8Group32, KvPlaneMut::F16(dst_bytes)) => {
            let row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let g0 = vec_idx * groups_per_vec;
                    let src_row = &data[vec_idx * hd..(vec_idx + 1) * hd];
                    let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * row_bytes;
                    let out_row = &mut dst_bytes[dst_off..dst_off + row_bytes];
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
                                    "MKKV int8_g32 contains non-canonical quantized value -128"
                                        .into(),
                                ));
                            }
                            if s_bits == 0 && q != 0 {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                                )));
                            }
                            *dc = f32_to_f16_checked(f32::from(q) * scale)?.to_le_bytes();
                        }
                    }
                }
            }
        }
        (KvQuantKind::Int8Group32, KvPlaneMut::Bf16(dst_bytes)) => {
            let row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let g0 = vec_idx * groups_per_vec;
                    let src_row = &data[vec_idx * hd..(vec_idx + 1) * hd];
                    let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * row_bytes;
                    let out_row = &mut dst_bytes[dst_off..dst_off + row_bytes];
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
                                    "MKKV int8_g32 contains non-canonical quantized value -128"
                                        .into(),
                                ));
                            }
                            if s_bits == 0 && q != 0 {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                                )));
                            }
                            *dc = f32_to_bf16_checked(f32::from(q) * scale)?.to_le_bytes();
                        }
                    }
                }
            }
        }
        (KvQuantKind::Int4Group32, KvPlaneMut::F16(dst_bytes)) => {
            let src_row_bytes = hd / 2;
            let dst_row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let g0 = vec_idx * groups_per_vec;
                    let src_row = &data[vec_idx * src_row_bytes..(vec_idx + 1) * src_row_bytes];
                    let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * dst_row_bytes;
                    let out_row = &mut dst_bytes[dst_off..dst_off + dst_row_bytes];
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
                            let b0 = f32_to_f16_checked(f32::from(lo) * scale)?.to_le_bytes();
                            let b1 = f32_to_f16_checked(f32::from(hi) * scale)?.to_le_bytes();
                            dc[0] = b0[0];
                            dc[1] = b0[1];
                            dc[2] = b1[0];
                            dc[3] = b1[1];
                        }
                    }
                }
            }
        }
        (KvQuantKind::Int4Group32, KvPlaneMut::Bf16(dst_bytes)) => {
            let src_row_bytes = hd / 2;
            let dst_row_bytes = hd * 2;
            for t in 0..src_tokens {
                for h in 0..n_kv {
                    let vec_idx = t * n_kv + h;
                    let g0 = vec_idx * groups_per_vec;
                    let src_row = &data[vec_idx * src_row_bytes..(vec_idx + 1) * src_row_bytes];
                    let s_row = &scales_f16[g0 * 2..(g0 + groups_per_vec) * 2];
                    let dst_off = (h * dst_total_tokens + dst_t_offset + t) * dst_row_bytes;
                    let out_row = &mut dst_bytes[dst_off..dst_off + dst_row_bytes];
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
                            let b0 = f32_to_bf16_checked(f32::from(lo) * scale)?.to_le_bytes();
                            let b1 = f32_to_bf16_checked(f32::from(hi) * scale)?.to_le_bytes();
                            dc[0] = b0[0];
                            dc[1] = b0[1];
                            dc[2] = b1[0];
                            dc[3] = b1[1];
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
