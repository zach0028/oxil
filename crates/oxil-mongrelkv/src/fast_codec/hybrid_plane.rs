//! Hybrid (`MHSP` / `CHSP`) KV plane dequant/transpose and recurrent-state decoding helpers.

use mongrelkv::{
    HYBRID_RECURRENT_GROUP_SIZE, HybridRecurrentQuant, bf16_is_non_finite, bf16_to_f32,
    f16_is_non_finite,
};

use super::{
    KvPlaneBuffer, KvPlaneMut, Q8_0_BLOCK_BYTES, f16_to_bf16_lut, f16_to_f32_lut,
    f32_to_bf16_checked, f32_to_f16_checked,
};
use crate::OxilMongrelKvError;
use crate::hydrate::HydrationDType;

/// Fused single-pass validate + dequant + transpose of ONE hybrid (`MHSP` / `CHSP`) KV plane
/// (`F16` or `Q8_0`) directly into `[n_kv, n_pos, hd]` in target `dtype` (`F32`, `F16`, or `Bf16`).
pub(crate) fn dequant_transpose_hybrid_kv_plane(
    src: &[u8],
    is_q8_0: bool,
    n_pos: usize,
    n_kv: usize,
    hd: usize,
    dtype: HydrationDType,
    what: &str,
) -> Result<KvPlaneBuffer, OxilMongrelKvError> {
    let total_elems = n_kv
        .checked_mul(n_pos)
        .and_then(|v| v.checked_mul(hd))
        .ok_or_else(|| OxilMongrelKvError::Validation(format!("{what} element count overflow")))?;
    let mut buf = KvPlaneBuffer::alloc(dtype, total_elems)?;
    if total_elems == 0 {
        return Ok(buf);
    }

    let f16_lut = f16_to_f32_lut();
    let f16_bf16_lut = f16_to_bf16_lut();

    if is_q8_0 {
        let blocks_per_vec = hd / 32;
        let src_row_bytes = blocks_per_vec * Q8_0_BLOCK_BYTES;
        match buf.as_mut_view() {
            KvPlaneMut::F32(dst_f32) => {
                for h in 0..n_kv {
                    let head_dst = &mut dst_f32[h * n_pos * hd..(h + 1) * n_pos * hd];
                    for t in 0..n_pos {
                        let vec_idx = t * n_kv + h;
                        let src_row = &src[vec_idx * src_row_bytes..(vec_idx + 1) * src_row_bytes];
                        let out_row = &mut head_dst[t * hd..(t + 1) * hd];
                        for (blk, dst_grp) in src_row
                            .as_chunks::<Q8_0_BLOCK_BYTES>()
                            .0
                            .iter()
                            .zip(out_row.as_chunks_mut::<32>().0)
                        {
                            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                            if f16_is_non_finite(s_bits) {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "{what} contains non-finite FP16 scale (0x{s_bits:04x})"
                                )));
                            }
                            let scale = f16_lut[usize::from(s_bits)];
                            for (&raw_q, d) in blk[2..].iter().zip(dst_grp.iter_mut()) {
                                let v = f32::from(raw_q.cast_signed()) * scale;
                                if !v.is_finite() {
                                    return Err(OxilMongrelKvError::Validation(format!(
                                        "{what} Q8_0 decoded non-finite FP32 value"
                                    )));
                                }
                                *d = v;
                            }
                        }
                    }
                }
            }
            KvPlaneMut::F16(dst_bytes) => {
                let dst_row_bytes = hd * 2;
                let head_bytes = n_pos * dst_row_bytes;
                for h in 0..n_kv {
                    let head_dst = &mut dst_bytes[h * head_bytes..(h + 1) * head_bytes];
                    for t in 0..n_pos {
                        let vec_idx = t * n_kv + h;
                        let src_row = &src[vec_idx * src_row_bytes..(vec_idx + 1) * src_row_bytes];
                        let out_row = &mut head_dst[t * dst_row_bytes..(t + 1) * dst_row_bytes];
                        for (blk, dst_grp) in src_row
                            .as_chunks::<Q8_0_BLOCK_BYTES>()
                            .0
                            .iter()
                            .zip(out_row.as_chunks_mut::<64>().0)
                        {
                            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                            if f16_is_non_finite(s_bits) {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "{what} contains non-finite FP16 scale (0x{s_bits:04x})"
                                )));
                            }
                            let scale = f16_lut[usize::from(s_bits)];
                            for (&raw_q, dc) in blk[2..].iter().zip(dst_grp.as_chunks_mut::<2>().0)
                            {
                                *dc = f32_to_f16_checked(f32::from(raw_q.cast_signed()) * scale)?
                                    .to_le_bytes();
                            }
                        }
                    }
                }
            }
            KvPlaneMut::Bf16(dst_bytes) => {
                let dst_row_bytes = hd * 2;
                let head_bytes = n_pos * dst_row_bytes;
                for h in 0..n_kv {
                    let head_dst = &mut dst_bytes[h * head_bytes..(h + 1) * head_bytes];
                    for t in 0..n_pos {
                        let vec_idx = t * n_kv + h;
                        let src_row = &src[vec_idx * src_row_bytes..(vec_idx + 1) * src_row_bytes];
                        let out_row = &mut head_dst[t * dst_row_bytes..(t + 1) * dst_row_bytes];
                        for (blk, dst_grp) in src_row
                            .as_chunks::<Q8_0_BLOCK_BYTES>()
                            .0
                            .iter()
                            .zip(out_row.as_chunks_mut::<64>().0)
                        {
                            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                            if f16_is_non_finite(s_bits) {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "{what} contains non-finite FP16 scale (0x{s_bits:04x})"
                                )));
                            }
                            let scale = f16_lut[usize::from(s_bits)];
                            for (&raw_q, dc) in blk[2..].iter().zip(dst_grp.as_chunks_mut::<2>().0)
                            {
                                *dc = f32_to_bf16_checked(f32::from(raw_q.cast_signed()) * scale)?
                                    .to_le_bytes();
                            }
                        }
                    }
                }
            }
        }
    } else {
        let row_bytes = hd * 2;
        match buf.as_mut_view() {
            KvPlaneMut::F16(dst_bytes) => {
                // Direct validated F16 -> F16 copy+transpose with ZERO FP32 roundtrip!
                let head_bytes = n_pos * row_bytes;
                for h in 0..n_kv {
                    let head_dst = &mut dst_bytes[h * head_bytes..(h + 1) * head_bytes];
                    for t in 0..n_pos {
                        let vec_idx = t * n_kv + h;
                        let src_row = &src[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
                        for &chunk in src_row.as_chunks::<2>().0 {
                            let bits = u16::from_le_bytes(chunk);
                            if f16_is_non_finite(bits) {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "{what} contains non-finite FP16 value (0x{bits:04x})"
                                )));
                            }
                        }
                        head_dst[t * row_bytes..(t + 1) * row_bytes].copy_from_slice(src_row);
                    }
                }
            }
            KvPlaneMut::Bf16(dst_bytes) => {
                let head_bytes = n_pos * row_bytes;
                for h in 0..n_kv {
                    let head_dst = &mut dst_bytes[h * head_bytes..(h + 1) * head_bytes];
                    for t in 0..n_pos {
                        let vec_idx = t * n_kv + h;
                        let src_row = &src[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
                        let out_row = &mut head_dst[t * row_bytes..(t + 1) * row_bytes];
                        for (&sc, dc) in src_row
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(out_row.as_chunks_mut::<2>().0)
                        {
                            let bits = u16::from_le_bytes(sc);
                            if f16_is_non_finite(bits) {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "{what} contains non-finite FP16 value (0x{bits:04x})"
                                )));
                            }
                            *dc = f16_bf16_lut[usize::from(bits)].to_le_bytes();
                        }
                    }
                }
            }
            KvPlaneMut::F32(dst_f32) => {
                for h in 0..n_kv {
                    let head_dst = &mut dst_f32[h * n_pos * hd..(h + 1) * n_pos * hd];
                    for t in 0..n_pos {
                        let vec_idx = t * n_kv + h;
                        let src_row = &src[vec_idx * row_bytes..(vec_idx + 1) * row_bytes];
                        let out_row = &mut head_dst[t * hd..(t + 1) * hd];
                        for (&sc, d) in src_row.as_chunks::<2>().0.iter().zip(out_row.iter_mut()) {
                            let bits = u16::from_le_bytes(sc);
                            if f16_is_non_finite(bits) {
                                return Err(OxilMongrelKvError::Validation(format!(
                                    "{what} contains non-finite FP16 value (0x{bits:04x})"
                                )));
                            }
                            *d = f16_lut[usize::from(bits)];
                        }
                    }
                }
            }
        }
    }
    Ok(buf)
}

/// Validates raw hybrid KV bytes in-place (used by `page_store` PUT validation without allocating).
pub(crate) fn validate_hybrid_kv_slice(
    data: &[u8],
    is_q8_0: bool,
    what: &str,
) -> Result<(), OxilMongrelKvError> {
    if is_q8_0 {
        let f16_lut = f16_to_f32_lut();
        for blk in data.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
            if f16_is_non_finite(s_bits) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "{what} contains non-finite FP16 scale (0x{s_bits:04x})"
                )));
            }
            let scale = f16_lut[usize::from(s_bits)];
            for &raw_q in &blk[2..] {
                if !(f32::from(raw_q.cast_signed()) * scale).is_finite() {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} Q8_0 decoded non-finite FP32 value"
                    )));
                }
            }
        }
    } else {
        for &chunk in data.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(chunk);
            if f16_is_non_finite(bits) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "{what} contains non-finite FP16 value (0x{bits:04x})"
                )));
            }
        }
    }
    Ok(())
}

/// Decodes little-endian FP32 wire bytes with strict finiteness validation.
pub(crate) fn decode_f32_slice_checked(
    bytes: &[u8],
    what: &str,
) -> Result<Vec<f32>, OxilMongrelKvError> {
    let n = bytes.len() / 4;
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|e| {
        OxilMongrelKvError::Validation(format!("{what} FP32 allocation failed: {e}"))
    })?;
    for &chunk in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(OxilMongrelKvError::Validation(format!(
                "{what} contains a non-finite FP32 value"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

/// Validates little-endian FP32 wire bytes without allocating (for `page_store` PUT).
pub(super) fn validate_f32_slice_only(bytes: &[u8], what: &str) -> Result<(), OxilMongrelKvError> {
    for &chunk in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(OxilMongrelKvError::Validation(format!(
                "{what} contains a non-finite FP32 value"
            )));
        }
    }
    Ok(())
}

/// Decodes a hybrid recurrent state (`Fp32`, `Bf16`, or `Int8Group32`) to finite FP32 using LUTs.
pub(crate) fn decode_recurrent_state_checked(
    bytes: &[u8],
    n_elements: usize,
    quant: HybridRecurrentQuant,
    what: &str,
) -> Result<Vec<f32>, OxilMongrelKvError> {
    match quant {
        HybridRecurrentQuant::Fp32 => decode_f32_slice_checked(bytes, what),
        HybridRecurrentQuant::Bf16 => {
            let mut out = Vec::new();
            out.try_reserve_exact(n_elements).map_err(|e| {
                OxilMongrelKvError::Validation(format!("{what} BF16 allocation failed: {e}"))
            })?;
            for &chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if bf16_is_non_finite(bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} contains a non-finite BF16 value (0x{bits:04x})"
                    )));
                }
                out.push(bf16_to_f32(bits));
            }
            Ok(out)
        }
        HybridRecurrentQuant::Int8Group32 => {
            let f16_lut = f16_to_f32_lut();
            let mut out = Vec::new();
            out.try_reserve_exact(n_elements).map_err(|e| {
                OxilMongrelKvError::Validation(format!("{what} Int8Group32 allocation failed: {e}"))
            })?;
            let mut cursor = 0usize;
            let mut remaining = n_elements;
            while remaining > 0 {
                let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                let s_bits = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                cursor += 2;
                if (s_bits & 0x8000) != 0 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_lut[usize::from(s_bits)];
                for &raw_q in &bytes[cursor..cursor + group_len] {
                    let q = raw_q.cast_signed();
                    if q == i8::MIN {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "{what} Int8Group32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "{what} Int8Group32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    let v = f32::from(q) * scale;
                    if !v.is_finite() {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "{what} Int8Group32 decoded a non-finite FP32 value"
                        )));
                    }
                    out.push(v);
                }
                cursor += group_len;
                remaining -= group_len;
            }
            Ok(out)
        }
    }
}

/// Validates a hybrid recurrent state wire slice without allocating FP32 output.
pub(super) fn validate_recurrent_state_only(
    bytes: &[u8],
    n_elements: usize,
    quant: HybridRecurrentQuant,
    what: &str,
) -> Result<(), OxilMongrelKvError> {
    match quant {
        HybridRecurrentQuant::Fp32 => validate_f32_slice_only(bytes, what),
        HybridRecurrentQuant::Bf16 => {
            for &chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if bf16_is_non_finite(bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} contains a non-finite BF16 value (0x{bits:04x})"
                    )));
                }
            }
            Ok(())
        }
        HybridRecurrentQuant::Int8Group32 => {
            let f16_lut = f16_to_f32_lut();
            let mut cursor = 0usize;
            let mut remaining = n_elements;
            while remaining > 0 {
                let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                let s_bits = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                cursor += 2;
                if (s_bits & 0x8000) != 0 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{what} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_lut[usize::from(s_bits)];
                for &raw_q in &bytes[cursor..cursor + group_len] {
                    let q = raw_q.cast_signed();
                    if q == i8::MIN {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "{what} Int8Group32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "{what} Int8Group32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    if !(f32::from(q) * scale).is_finite() {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "{what} Int8Group32 decoded a non-finite FP32 value"
                        )));
                    }
                }
                cursor += group_len;
                remaining -= group_len;
            }
            Ok(())
        }
    }
}
