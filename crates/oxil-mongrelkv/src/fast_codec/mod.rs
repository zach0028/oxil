//! Zero-copy wire view parsers, LUT-accelerated IEEE-754 conversions, and parallel
//! fused validate + dequant + RoPE-rebase + transpose + target-dtype packing helpers.

mod hybrid_parse;
mod hybrid_plane;
mod mkkv_parallel;
mod mkkv_parse;
mod mkkv_plane;

use std::num::NonZeroUsize;
use std::sync::OnceLock;

use mongrelkv::{
    bf16_is_non_finite, bf16_to_f32, f16_is_non_finite, f16_to_f32, f32_to_bf16, f32_to_f16,
};

use crate::OxilMongrelKvError;
use crate::hydrate::HydrationDType;

pub(crate) use self::hybrid_parse::{ParsedChspView, ParsedMhspLayerView, ParsedMhspView};
pub(crate) use self::hybrid_plane::{
    decode_f32_slice_checked, decode_recurrent_state_checked, dequant_transpose_hybrid_kv_plane,
};
pub(crate) use self::mkkv_parallel::dequant_transpose_mkkv_plane_parallel;
pub(crate) use self::mkkv_parse::{ParsedMkkvLayerView, ParsedMkkvView};

/// Canonical wire scope ID for architecture-agnostic global-only MKKV pages (`"generic_global"`).
pub(crate) const MKKV_SCOPE_ID_GENERIC_GLOBAL: u8 = 8;
/// Maximum layer count permitted for `scope_id = 8` (`"generic_global"`).
pub(super) const MKKV_GENERIC_GLOBAL_MAX_LAYERS: usize = 64;

/// Byte length of one Q8_0 block (2-byte FP16 scale + 32 signed int8 elements).
pub(super) const Q8_0_BLOCK_BYTES: usize = 34;
/// Minimum byte workload before spawning worker threads (keeps tiny pages inline).
const PARALLEL_MIN_BYTES: usize = 64 * 1024;
/// Target element-stripe size when splitting a single large plane across threads.
pub(super) const PLANE_STRIPE_MIN_TOKENS: usize = 256;

/// Precomputed exact IEEE-754 `F16 -> F32` table (256 KiB, initialized lazily once).
pub(crate) fn f16_to_f32_lut() -> &'static [f32] {
    static LUT: OnceLock<Box<[f32]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = vec![0.0_f32; 65_536].into_boxed_slice();
        for (i, slot) in arr.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let bits = i as u16;
            *slot = f16_to_f32(bits);
        }
        arr
    })
}

/// Precomputed exact IEEE-754 `F16 -> BF16` table (128 KiB, bit-exact with `f32_to_bf16(f16_to_f32)`).
pub(crate) fn f16_to_bf16_lut() -> &'static [u16] {
    static LUT: OnceLock<Box<[u16]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = vec![0_u16; 65_536].into_boxed_slice();
        for (i, slot) in arr.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let bits = i as u16;
            *slot = f32_to_bf16(f16_to_f32(bits));
        }
        arr
    })
}

/// Precomputed exact IEEE-754 `BF16 -> F16` table (128 KiB, bit-exact with `f32_to_f16(bf16_to_f32)`).
pub(crate) fn bf16_to_f16_lut() -> &'static [u16] {
    static LUT: OnceLock<Box<[u16]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = vec![0_u16; 65_536].into_boxed_slice();
        for (i, slot) in arr.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let bits = i as u16;
            *slot = f32_to_f16(bf16_to_f32(bits));
        }
        arr
    })
}

#[inline]
pub(crate) fn worker_threads(work_items: usize, work_bytes: usize) -> usize {
    if work_items <= 1 || work_bytes < PARALLEL_MIN_BYTES {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    avail.min(work_items).max(1)
}

#[inline]
pub(super) fn f32_to_f16_checked(v: f32) -> Result<u16, OxilMongrelKvError> {
    if !v.is_finite() {
        return Err(OxilMongrelKvError::Validation(
            "non-finite FP32 value before FP16 narrowing".into(),
        ));
    }
    let bits = f32_to_f16(v);
    if f16_is_non_finite(bits) {
        return Err(OxilMongrelKvError::Validation(format!(
            "FP32 value {v} overflows FP16 finite range"
        )));
    }
    Ok(bits)
}

#[inline]
pub(super) fn f32_to_bf16_checked(v: f32) -> Result<u16, OxilMongrelKvError> {
    if !v.is_finite() {
        return Err(OxilMongrelKvError::Validation(
            "non-finite FP32 value before BF16 narrowing".into(),
        ));
    }
    let bits = f32_to_bf16(v);
    if bf16_is_non_finite(bits) {
        return Err(OxilMongrelKvError::Validation(format!(
            "FP32 value {v} overflows BF16 finite range"
        )));
    }
    Ok(bits)
}

/// Fast checked FP32 -> F16/BF16 byte narrowing, parallelized for large buffers.
pub(crate) fn f32_to_act_bytes_checked_fast(
    values: &[f32],
    act_is_f16: bool,
) -> Result<Vec<u8>, OxilMongrelKvError> {
    let byte_len = values
        .len()
        .checked_mul(2)
        .ok_or_else(|| OxilMongrelKvError::Validation("activation byte length overflow".into()))?;
    let mut raw = vec![0_u8; byte_len];
    if values.is_empty() {
        return Ok(raw);
    }

    let n_threads = worker_threads(values.len().div_ceil(32_768), byte_len);
    if n_threads <= 1 {
        convert_f32_slice_to_act_bytes(values, &mut raw, 0, act_is_f16)?;
        return Ok(raw);
    }

    let chunk_elems = values.len().div_ceil(n_threads);
    let chunk_bytes = chunk_elems * 2;
    let first_err: Result<(), OxilMongrelKvError> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut base = 0usize;
        for (src_chunk, dst_chunk) in values.chunks(chunk_elems).zip(raw.chunks_mut(chunk_bytes)) {
            let start_idx = base;
            base += src_chunk.len();
            handles.push(s.spawn(move || {
                convert_f32_slice_to_act_bytes(src_chunk, dst_chunk, start_idx, act_is_f16)
            }));
        }
        let mut err: Option<OxilMongrelKvError> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if err.is_none() {
                        err = Some(e);
                    }
                }
                Err(_) => {
                    if err.is_none() {
                        err = Some(OxilMongrelKvError::Validation(
                            "activation conversion worker thread panicked".into(),
                        ));
                    }
                }
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    });
    first_err?;
    Ok(raw)
}

fn convert_f32_slice_to_act_bytes(
    values: &[f32],
    dst: &mut [u8],
    base_idx: usize,
    act_is_f16: bool,
) -> Result<(), OxilMongrelKvError> {
    if act_is_f16 {
        for (i, (&v, out)) in values.iter().zip(dst.as_chunks_mut::<2>().0).enumerate() {
            if !v.is_finite() {
                return Err(OxilMongrelKvError::Validation(format!(
                    "non-finite FP32 value at index {} before FP16 narrowing",
                    base_idx + i
                )));
            }
            let bits = f32_to_f16(v);
            if f16_is_non_finite(bits) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "FP32 value {v} at index {} overflows FP16 finite range",
                    base_idx + i
                )));
            }
            *out = bits.to_le_bytes();
        }
    } else {
        for (i, (&v, out)) in values.iter().zip(dst.as_chunks_mut::<2>().0).enumerate() {
            let u = v.to_bits();
            if (u & 0x7F80_0000) == 0x7F80_0000 {
                return Err(OxilMongrelKvError::Validation(format!(
                    "non-finite FP32 value at index {} before BF16 narrowing",
                    base_idx + i
                )));
            }
            let rounding_bias = 0x7FFF_u32.wrapping_add((u >> 16) & 1);
            #[allow(clippy::cast_possible_truncation)]
            let bits = (u.wrapping_add(rounding_bias) >> 16) as u16;
            if bf16_is_non_finite(bits) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "FP32 value {v} at index {} overflows BF16 finite range",
                    base_idx + i
                )));
            }
            *out = bits.to_le_bytes();
        }
    }
    Ok(())
}

/// Target storage buffer for fused dequant + transpose output (`[n_kv, total_t, head_dim]`).
pub(crate) enum KvPlaneBuffer {
    F32(Vec<f32>),
    F16(Vec<u8>),
    Bf16(Vec<u8>),
}

impl KvPlaneBuffer {
    pub(crate) fn alloc(
        dtype: HydrationDType,
        total_elems: usize,
    ) -> Result<Self, OxilMongrelKvError> {
        match dtype {
            HydrationDType::F32 => {
                let mut v = Vec::new();
                v.try_reserve_exact(total_elems).map_err(|e| {
                    OxilMongrelKvError::Validation(format!("KV FP32 allocation failed: {e}"))
                })?;
                v.resize(total_elems, 0.0_f32);
                Ok(Self::F32(v))
            }
            HydrationDType::F16 | HydrationDType::Bf16 => {
                let nbytes = total_elems.checked_mul(2).ok_or_else(|| {
                    OxilMongrelKvError::Validation("KV compact byte size overflow".into())
                })?;
                let mut v = Vec::new();
                v.try_reserve_exact(nbytes).map_err(|e| {
                    OxilMongrelKvError::Validation(format!("KV compact allocation failed: {e}"))
                })?;
                v.resize(nbytes, 0_u8);
                Ok(if dtype == HydrationDType::F16 {
                    Self::F16(v)
                } else {
                    Self::Bf16(v)
                })
            }
        }
    }

    pub(crate) fn into_parts(self) -> (Vec<f32>, Option<Vec<u8>>) {
        match self {
            Self::F32(v) => (v, None),
            Self::F16(b) | Self::Bf16(b) => (Vec::new(), Some(b)),
        }
    }
}

/// Borrowed mutable slice into one target KV plane (`[n_kv, dst_total_tokens, head_dim]`).
pub(crate) enum KvPlaneMut<'a> {
    F32(&'a mut [f32]),
    F16(&'a mut [u8]),
    Bf16(&'a mut [u8]),
}

impl KvPlaneBuffer {
    pub(crate) fn as_mut_view(&mut self) -> KvPlaneMut<'_> {
        match self {
            Self::F32(v) => KvPlaneMut::F32(v.as_mut_slice()),
            Self::F16(b) => KvPlaneMut::F16(b.as_mut_slice()),
            Self::Bf16(b) => KvPlaneMut::Bf16(b.as_mut_slice()),
        }
    }
}

pub(super) fn collect_unit_handles(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<(), OxilMongrelKvError>>>,
) -> Result<(), OxilMongrelKvError> {
    let mut first_err: Option<OxilMongrelKvError> = None;
    for h in handles {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some(OxilMongrelKvError::Validation(
                        "MongrelKV worker thread panicked".into(),
                    ));
                }
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_conversions_are_bit_exact_across_all_65536_inputs() {
        let f16_f32 = f16_to_f32_lut();
        let f16_bf16 = f16_to_bf16_lut();
        let bf16_f16 = bf16_to_f16_lut();
        for bits in 0_u16..=u16::MAX {
            let idx = usize::from(bits);
            let ref_f16_f32 = f16_to_f32(bits);
            assert_eq!(f16_f32[idx].to_bits(), ref_f16_f32.to_bits());
            let ref_f16_bf16 = f32_to_bf16(ref_f16_f32);
            assert_eq!(f16_bf16[idx], ref_f16_bf16);
            let ref_bf16_f16 = f32_to_f16(bf16_to_f32(bits));
            assert_eq!(bf16_f16[idx], ref_bf16_f16);
        }
    }
}
