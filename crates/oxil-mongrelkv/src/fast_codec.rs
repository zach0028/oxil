//! Zero-copy wire view parsers, LUT-accelerated IEEE-754 conversions, and parallel
//! fused validate + dequant + RoPE-rebase + transpose + target-dtype packing helpers.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::OnceLock;

use mongrelkv::{
    BoltKvGeometry, CascadeHeader, CascadeKvType, HYBRID_ENVELOPE_BYTES,
    HYBRID_RECURRENT_GROUP_SIZE, HybridEnvelope, HybridFamily, HybridRecurrentQuant, KvQuantKind,
    MAX_HYBRID_PAGE_BYTES, MAX_MKKV_BLOB_BYTES, MHSP_FIXED_HEADER_BYTES, MHSP_LAYER_ROW_BYTES,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, MKKV_HEADER_BYTES, MKKV_MAGIC,
    MKKV_QUANT_MIXED_V2, MKKV_V1_LAYER_DESC_BYTES, MKKV_V2_LAYER_DESC_BYTES, MKKV_VERSION_V1,
    MKKV_VERSION_V2, MemoryPageManifest, MkkvPage, MongrelKvScope, PartialRopeDeltaTable,
    Qwen4Header, Qwen4KvType, Qwen4LayerRow, RopeStyle, bf16_is_non_finite, bf16_to_f32,
    checked_byte_len, constant_time_eq, detect_hybrid_family, f16_is_non_finite, f16_to_f32,
    f32_to_bf16, f32_to_f16, sha256_bytes,
};

/// Canonical wire scope ID for architecture-agnostic global-only MKKV pages (`"generic_global"`).
pub(crate) const MKKV_SCOPE_ID_GENERIC_GLOBAL: u8 = 8;
/// Maximum layer count permitted for `scope_id = 8` (`"generic_global"`).
const MKKV_GENERIC_GLOBAL_MAX_LAYERS: usize = 64;

use crate::OxilMongrelKvError;
use crate::hydrate::HydrationDType;

/// Byte length of one Q8_0 block (2-byte FP16 scale + 32 signed int8 elements).
const Q8_0_BLOCK_BYTES: usize = 34;
/// Minimum byte workload before spawning worker threads (keeps tiny pages inline).
const PARALLEL_MIN_BYTES: usize = 64 * 1024;
/// Target element-stripe size when splitting a single large plane across threads.
const PLANE_STRIPE_MIN_TOKENS: usize = 256;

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
fn f32_to_f16_checked(v: f32) -> Result<u16, OxilMongrelKvError> {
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
fn f32_to_bf16_checked(v: f32) -> Result<u16, OxilMongrelKvError> {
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

/// Zero-copy view of one `MKKV` v1/v2 layer inside a raw page slice.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedMkkvLayerView<'a> {
    pub(crate) layer_id: u16,
    pub(crate) head_dim: u16,
    pub(crate) is_global: bool,
    pub(crate) quant: KvQuantKind,
    pub(crate) k_data: &'a [u8],
    pub(crate) v_data: &'a [u8],
    pub(crate) k_scales_f16: &'a [u8],
    pub(crate) v_scales_f16: &'a [u8],
}

/// Zero-copy validated structural view of an `MKKV` v1/v2 binary page.
#[derive(Debug)]
pub(crate) struct ParsedMkkvView<'a> {
    pub(crate) scope: Option<MongrelKvScope>,
    pub(crate) scope_id: u8,
    pub(crate) quant: KvQuantKind,
    pub(crate) group_size: u16,
    pub(crate) n_tokens: u32,
    pub(crate) n_kv_heads: u16,
    pub(crate) is_mixed_v2: bool,
    pub(crate) layers: Vec<ParsedMkkvLayerView<'a>>,
}

impl<'a> ParsedMkkvView<'a> {
    fn resolve_limit_env(
        var_name: &str,
        default_bytes: usize,
        hard_max: usize,
    ) -> Result<usize, OxilMongrelKvError> {
        match std::env::var(var_name) {
            Ok(raw) => {
                if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{var_name} must be a positive base-10 integer byte count"
                    )));
                }
                let parsed = raw.parse::<usize>().map_err(|_| {
                    OxilMongrelKvError::Validation(format!(
                        "{var_name} value '{raw}' exceeds supported integer range"
                    ))
                })?;
                if parsed == 0 || parsed > hard_max {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "{var_name} ({parsed}) must be in 1..={hard_max}"
                    )));
                }
                Ok(parsed)
            }
            Err(std::env::VarError::NotPresent) => Ok(default_bytes),
            Err(std::env::VarError::NotUnicode(_)) => Err(OxilMongrelKvError::Validation(format!(
                "{var_name} must be valid UTF-8 ASCII digits"
            ))),
        }
    }

    /// Parses and validates all header/descriptor/size/expanded-budget invariants zero-copy.
    ///
    /// Tensor element numeric validation is performed once during fused dequantization or via
    /// [`Self::validate_all_numerics_parallel`].
    pub(crate) fn parse(
        bytes: &'a [u8],
        strict_bolt_geometry: bool,
    ) -> Result<Self, OxilMongrelKvError> {
        let default_blob = (1024usize * 1024 * 1024).max(MAX_MKKV_BLOB_BYTES);
        #[cfg(target_pointer_width = "64")]
        let (default_decoded, hard_blob, hard_decoded) = (
            4usize * 1024 * 1024 * 1024,
            4usize * 1024 * 1024 * 1024,
            16usize * 1024 * 1024 * 1024,
        );
        #[cfg(not(target_pointer_width = "64"))]
        let (default_decoded, hard_blob, hard_decoded) = (usize::MAX, usize::MAX, usize::MAX);
        let max_blob_bytes =
            Self::resolve_limit_env("MONGRELKV_MAX_BLOB_BYTES", default_blob, hard_blob)?;
        let max_decoded_bytes =
            Self::resolve_limit_env("MONGRELKV_MAX_DECODED_BYTES", default_decoded, hard_decoded)?;
        let format_cap_hint = |var_name: &str, required: usize, hard_max: usize| -> String {
            if required > hard_max {
                format!("exceeds hard maximum {hard_max} bytes")
            } else {
                format!("set {var_name} to at least {required} to override")
            }
        };
        if bytes.len() > max_blob_bytes {
            let hint = format_cap_hint("MONGRELKV_MAX_BLOB_BYTES", bytes.len(), hard_blob);
            return Err(OxilMongrelKvError::Validation(format!(
                "MKKV blob length {} exceeds limit {max_blob_bytes} ({hint})",
                bytes.len()
            )));
        }
        if bytes.len() < MKKV_HEADER_BYTES {
            return Err(OxilMongrelKvError::Validation(format!(
                "MKKV blob truncated: {} bytes < {MKKV_HEADER_BYTES}-byte header",
                bytes.len()
            )));
        }
        if bytes[0..4] != MKKV_MAGIC {
            return Err(OxilMongrelKvError::Validation(
                "MKKV magic mismatch (expected 'MKKV')".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let scope_id = bytes[6];
        let is_generic_global = scope_id == MKKV_SCOPE_ID_GENERIC_GLOBAL;
        let scope = if is_generic_global {
            None
        } else {
            Some(MongrelKvScope::from_wire_id(scope_id)?)
        };
        let quant_byte = bytes[7];
        let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
        let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
        let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let n_layers = usize::from(u16::from_le_bytes([bytes[16], bytes[17]]));
        let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
        if flags != 0 {
            return Err(OxilMongrelKvError::Validation(format!(
                "unsupported non-zero MKKV flags 0x{flags:04x}"
            )));
        }
        if n_tokens == 0 || n_kv_heads == 0 {
            return Err(OxilMongrelKvError::Validation(
                "MKKV n_tokens and n_kv_heads must be >= 1".into(),
            ));
        }
        if is_generic_global {
            if strict_bolt_geometry {
                return Err(OxilMongrelKvError::Validation(
                    "MKKV scope_id 8 ('generic_global') is incompatible with strict Bolt geometry"
                        .into(),
                ));
            }
            if n_layers == 0 || n_layers > MKKV_GENERIC_GLOBAL_MAX_LAYERS {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV generic_global n_layers ({n_layers}) must be in 1..={MKKV_GENERIC_GLOBAL_MAX_LAYERS}"
                )));
            }
        } else if let Some(s) = scope {
            let expected_layers = s.layer_ids();
            if n_layers != expected_layers.len() {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV header n_layers ({n_layers}) != expected {} for scope {}",
                    expected_layers.len(),
                    s.as_str()
                )));
            }
        }
        let geom = BoltKvGeometry::bolt_e4b();
        if !is_generic_global && strict_bolt_geometry && usize::from(n_kv_heads) != geom.local_nkv {
            return Err(OxilMongrelKvError::Validation(format!(
                "MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({})",
                geom.local_nkv
            )));
        }

        let take_slice =
            |cursor: &mut usize, len: usize, label: &str| -> Result<&'a [u8], OxilMongrelKvError> {
                let start = *cursor;
                let end = start.checked_add(len).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MKKV slice offset overflow".into())
                })?;
                let sl = bytes.get(start..end).ok_or_else(|| {
                    OxilMongrelKvError::Validation(format!(
                        "MKKV truncated {label}: need {len} bytes at offset {start}"
                    ))
                })?;
                *cursor = end;
                Ok(sl)
            };

        let mut expanded_fp32_bytes = 0usize;
        let accumulate_expanded =
            |expanded_fp32_bytes: &mut usize, head_dim: u16| -> Result<(), OxilMongrelKvError> {
                let n_el = (n_tokens as usize)
                    .checked_mul(usize::from(n_kv_heads))
                    .and_then(|v| v.checked_mul(usize::from(head_dim)))
                    .ok_or_else(|| {
                        OxilMongrelKvError::Validation("MKKV element count overflow".into())
                    })?;
                let layer_fp32 = n_el.checked_mul(8).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MKKV expanded FP32 byte size overflow".into())
                })?;
                *expanded_fp32_bytes =
                    expanded_fp32_bytes.checked_add(layer_fp32).ok_or_else(|| {
                        OxilMongrelKvError::Validation("MKKV total expanded FP32 overflow".into())
                    })?;
                Ok(())
            };

        let mut pos = MKKV_HEADER_BYTES;
        let mut layers = Vec::with_capacity(n_layers);

        match version {
            MKKV_VERSION_V1 => {
                let quant = KvQuantKind::from_v1_u8(quant_byte).ok_or_else(|| {
                    OxilMongrelKvError::Validation(format!("unknown MKKV v1 quant_id {quant_byte}"))
                })?;
                if group_size != quant.group_size() {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV group_size ({group_size}) does not match {} (expected {})",
                        quant.as_str(),
                        quant.group_size()
                    )));
                }
                let mut prev_lid: Option<u16> = None;
                for idx in 0..n_layers {
                    let d = take_slice(&mut pos, MKKV_V1_LAYER_DESC_BYTES, "v1 layer descriptor")?;
                    let layer_id = u16::from_le_bytes([d[0], d[1]]);
                    let head_dim = u16::from_le_bytes([d[2], d[3]]);
                    let is_global_byte = d[4];
                    if head_dim == 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV layer {layer_id} head_dim must be >= 1"
                        )));
                    }
                    if is_global_byte > 1 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV invalid is_global byte {is_global_byte}"
                        )));
                    }
                    let exp_global = if is_generic_global {
                        if let Some(prev) = prev_lid
                            && layer_id <= prev
                        {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
                            )));
                        }
                        prev_lid = Some(layer_id);
                        if is_global_byte != 1 {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV v1 generic_global layer {layer_id} requires is_global=1"
                            )));
                        }
                        true
                    } else if let Some(s) = scope {
                        let exp_id = s.layer_ids()[idx];
                        if layer_id != exp_id {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV layer id ({layer_id}) does not match expected {exp_id} for scope {}",
                                s.as_str()
                            )));
                        }
                        let g = MongrelKvScope::is_global_layer(exp_id);
                        if (is_global_byte == 1) != g {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV layer {exp_id} is_global={} does not match expected {g}",
                                is_global_byte == 1
                            )));
                        }
                        g
                    } else {
                        return Err(OxilMongrelKvError::Validation(
                            "missing legacy scope for non-generic MKKV layer".into(),
                        ));
                    };
                    if d[5] != 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV non-zero reserved descriptor byte 0x{:02x}",
                            d[5]
                        )));
                    }
                    if !is_generic_global && strict_bolt_geometry {
                        let exp_hd = if exp_global {
                            u16::try_from(geom.global_head_dim).unwrap_or(0)
                        } else {
                            u16::try_from(geom.local_head_dim).unwrap_or(0)
                        };
                        if head_dim != exp_hd {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV layer {layer_id} head_dim ({head_dim}) != expected {exp_hd}"
                            )));
                        }
                    }
                    let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
                    let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
                    let k_scale_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
                    let v_scale_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
                    let (exp_data_len, exp_scale_len) =
                        expected_mkkv_layer_lengths(quant, n_tokens, n_kv_heads, head_dim)?;
                    if k_len != exp_data_len
                        || v_len != exp_data_len
                        || k_scale_len != exp_scale_len
                        || v_scale_len != exp_scale_len
                    {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV layer {layer_id} descriptor lengths ({k_len}/{v_len}/{k_scale_len}/{v_scale_len}) != expected ({exp_data_len}/{exp_data_len}/{exp_scale_len}/{exp_scale_len})"
                        )));
                    }
                    accumulate_expanded(&mut expanded_fp32_bytes, head_dim)?;
                    let k_data = take_slice(&mut pos, k_len, "k_data")?;
                    let v_data = take_slice(&mut pos, v_len, "v_data")?;
                    let k_scales_f16 = take_slice(&mut pos, k_scale_len, "k_scales_f16")?;
                    let v_scales_f16 = take_slice(&mut pos, v_scale_len, "v_scales_f16")?;
                    layers.push(ParsedMkkvLayerView {
                        layer_id,
                        head_dim,
                        is_global: exp_global,
                        quant,
                        k_data,
                        v_data,
                        k_scales_f16,
                        v_scales_f16,
                    });
                }
                if pos != bytes.len() {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV trailing bytes after payload: {} unexpected byte(s)",
                        bytes.len() - pos
                    )));
                }
                if expanded_fp32_bytes > max_decoded_bytes {
                    let hint = format_cap_hint(
                        "MONGRELKV_MAX_DECODED_BYTES",
                        expanded_fp32_bytes,
                        hard_decoded,
                    );
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
                    )));
                }
                Ok(Self {
                    scope,
                    scope_id,
                    quant,
                    group_size,
                    n_tokens,
                    n_kv_heads,
                    is_mixed_v2: false,
                    layers,
                })
            }
            MKKV_VERSION_V2 => {
                if quant_byte != MKKV_QUANT_MIXED_V2 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0x{MKKV_QUANT_MIXED_V2:02x}"
                    )));
                }
                if group_size != 0 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV v2 header group_size ({group_size}) must be 0"
                    )));
                }
                let mut prev_lid: Option<u16> = None;
                for idx in 0..n_layers {
                    let d = take_slice(&mut pos, MKKV_V2_LAYER_DESC_BYTES, "v2 layer descriptor")?;
                    let layer_id = u16::from_le_bytes([d[0], d[1]]);
                    let head_dim = u16::from_le_bytes([d[2], d[3]]);
                    if head_dim == 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} head_dim must be >= 1"
                        )));
                    }
                    let exp_global = if is_generic_global {
                        if let Some(prev) = prev_lid
                            && layer_id <= prev
                        {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV v2 generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
                            )));
                        }
                        prev_lid = Some(layer_id);
                        true
                    } else if let Some(s) = scope {
                        let exp_id = s.layer_ids()[idx];
                        if layer_id != exp_id {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV v2 layer id ({layer_id}) does not match expected {exp_id} for scope {}",
                                s.as_str()
                            )));
                        }
                        MongrelKvScope::is_global_layer(exp_id)
                    } else {
                        return Err(OxilMongrelKvError::Validation(
                            "missing legacy scope for non-generic MKKV v2 layer".into(),
                        ));
                    };
                    let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                        OxilMongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} invalid layer_quant_id {} (expected 1=bf16, 2=int8_g32, 3=int4_g32)",
                            d[4]
                        ))
                    })?;
                    let layer_gs = d[5];
                    let exp_gs = u8::try_from(lq.group_size()).unwrap_or(0);
                    if layer_gs != exp_gs {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} layer_group_size ({layer_gs}) != expected {exp_gs} for {}",
                            lq.as_str()
                        )));
                    }
                    if d[6] != 0 || d[7] != 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} non-zero reserved bytes (0x{:02x}, 0x{:02x})",
                            d[6], d[7]
                        )));
                    }
                    if !is_generic_global && strict_bolt_geometry {
                        let exp_hd = if exp_global {
                            u16::try_from(geom.global_head_dim).unwrap_or(0)
                        } else {
                            u16::try_from(geom.local_head_dim).unwrap_or(0)
                        };
                        if head_dim != exp_hd {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MKKV v2 layer {layer_id} head_dim ({head_dim}) != expected {exp_hd}"
                            )));
                        }
                    }
                    let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
                    let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
                    let k_scale_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
                    let v_scale_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
                    let (exp_data_len, exp_scale_len) =
                        expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
                    if k_len != exp_data_len
                        || v_len != exp_data_len
                        || k_scale_len != exp_scale_len
                        || v_scale_len != exp_scale_len
                    {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} descriptor lengths ({k_len}/{v_len}/{k_scale_len}/{v_scale_len}) != expected ({exp_data_len}/{exp_data_len}/{exp_scale_len}/{exp_scale_len})"
                        )));
                    }
                    accumulate_expanded(&mut expanded_fp32_bytes, head_dim)?;
                    let k_data = take_slice(&mut pos, k_len, "k_data")?;
                    let v_data = take_slice(&mut pos, v_len, "v_data")?;
                    let k_scales_f16 = take_slice(&mut pos, k_scale_len, "k_scales_f16")?;
                    let v_scales_f16 = take_slice(&mut pos, v_scale_len, "v_scales_f16")?;
                    layers.push(ParsedMkkvLayerView {
                        layer_id,
                        head_dim,
                        is_global: exp_global,
                        quant: lq,
                        k_data,
                        v_data,
                        k_scales_f16,
                        v_scales_f16,
                    });
                }
                if pos != bytes.len() {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV v2 trailing bytes after payload: {} unexpected byte(s)",
                        bytes.len() - pos
                    )));
                }
                if expanded_fp32_bytes > max_decoded_bytes {
                    let hint = format_cap_hint(
                        "MONGRELKV_MAX_DECODED_BYTES",
                        expanded_fp32_bytes,
                        hard_decoded,
                    );
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
                    )));
                }
                Ok(Self {
                    scope,
                    scope_id,
                    quant: KvQuantKind::Bf16,
                    group_size: 0,
                    n_tokens,
                    n_kv_heads,
                    is_mixed_v2: true,
                    layers,
                })
            }
            other => Err(OxilMongrelKvError::Validation(format!(
                "unsupported MKKV version {other} (expected {MKKV_VERSION_V1} or {MKKV_VERSION_V2})"
            ))),
        }
    }

    /// Lightweight metadata-only `MkkvPage` (zero payload copies) for canonical `verify_page_security`.
    /// Returns `None` for `scope_id = 8` (`"generic_global"`), whose manifest fields are verified
    /// by [`Self::verify_manifest_for_generic_global`].
    pub(crate) fn metadata_page(&self) -> Option<MkkvPage> {
        self.scope.map(|scope| MkkvPage {
            scope,
            quant: self.quant,
            group_size: self.group_size,
            n_tokens: self.n_tokens,
            n_kv_heads: self.n_kv_heads,
            is_mixed_v2: self.is_mixed_v2,
            layers: Vec::new(),
        })
    }

    /// Enforces manifest `layer_set` and `quantization` binding for `scope_id = 8` (`"generic_global"`).
    pub(crate) fn verify_manifest_for_generic_global(
        &self,
        manifest: Option<&MemoryPageManifest>,
    ) -> Result<(), OxilMongrelKvError> {
        if self.scope.is_some() {
            return Ok(());
        }
        let Some(m) = manifest else {
            return Ok(());
        };
        if !m.layer_set.is_empty() {
            let expected: Vec<u16> = self.layers.iter().map(|l| l.layer_id).collect();
            if m.layer_set != expected {
                return Err(OxilMongrelKvError::Security(format!(
                    "manifest layer_set {:?} does not match generic_global MKKV layers {:?}",
                    m.layer_set, expected
                )));
            }
        }
        if !m.quantization.is_empty() {
            let exp_q = if self.is_mixed_v2 {
                "mixed_v2"
            } else {
                self.quant.as_str()
            };
            let quant_matches = m.quantization == exp_q
                || (m.quantization == "none"
                    && !self.is_mixed_v2
                    && self.quant == KvQuantKind::Bf16);
            if !quant_matches {
                return Err(OxilMongrelKvError::Security(format!(
                    "manifest quantization '{}' does not match MKKV '{}'",
                    m.quantization, exp_q
                )));
            }
        }
        Ok(())
    }

    /// Single-pass parallel numeric validation over all layers (used by `page_store` PUT validation).
    pub(crate) fn validate_all_numerics_parallel(&self) -> Result<(), OxilMongrelKvError> {
        let total_bytes: usize = self
            .layers
            .iter()
            .map(|l| l.k_data.len() + l.v_data.len())
            .sum();
        let n_threads = worker_threads(self.layers.len() * 2, total_bytes);
        if n_threads <= 1 {
            for l in &self.layers {
                validate_mkkv_tensor_numeric(l.k_data, l.k_scales_f16, l.quant, l.layer_id, "K")?;
                validate_mkkv_tensor_numeric(l.v_data, l.v_scales_f16, l.quant, l.layer_id, "V")?;
            }
            return Ok(());
        }
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(self.layers.len() * 2);
            for l in &self.layers {
                let lid = l.layer_id;
                let quant = l.quant;
                let kd = l.k_data;
                let ks = l.k_scales_f16;
                let vd = l.v_data;
                let vs = l.v_scales_f16;
                handles
                    .push(s.spawn(move || validate_mkkv_tensor_numeric(kd, ks, quant, lid, "K")));
                handles
                    .push(s.spawn(move || validate_mkkv_tensor_numeric(vd, vs, quant, lid, "V")));
            }
            collect_unit_handles(handles)
        })
    }
}

fn expected_mkkv_layer_lengths(
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<(usize, usize), OxilMongrelKvError> {
    let n_el = (n_tokens as usize)
        .checked_mul(usize::from(n_kv_heads))
        .and_then(|v| v.checked_mul(usize::from(head_dim)))
        .ok_or_else(|| OxilMongrelKvError::Validation("MKKV element count overflow".into()))?;
    match quant {
        KvQuantKind::Bf16 => {
            let data_len = n_el.checked_mul(2).ok_or_else(|| {
                OxilMongrelKvError::Validation("MKKV BF16 byte size overflow".into())
            })?;
            Ok((data_len, 0))
        }
        KvQuantKind::Int8Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV int8_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            let scales_len = (n_el / 32).checked_mul(2).ok_or_else(|| {
                OxilMongrelKvError::Validation("MKKV int8_g32 scales size overflow".into())
            })?;
            Ok((n_el, scales_len))
        }
        KvQuantKind::Int4Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV int4_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            if !n_el.is_multiple_of(2) {
                return Err(OxilMongrelKvError::Validation(
                    "MKKV int4_g32 element count must be even".into(),
                ));
            }
            let scales_len = (n_el / 32).checked_mul(2).ok_or_else(|| {
                OxilMongrelKvError::Validation("MKKV int4_g32 scales size overflow".into())
            })?;
            Ok((n_el / 2, scales_len))
        }
    }
}

fn validate_mkkv_tensor_numeric(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    layer_id: u16,
    plane: &str,
) -> Result<(), OxilMongrelKvError> {
    match quant {
        KvQuantKind::Bf16 => {
            for &chunk in data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if bf16_is_non_finite(bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV layer {layer_id} {plane} contains non-finite BF16 value (0x{bits:04x})"
                    )));
                }
            }
        }
        KvQuantKind::Int8Group32 => {
            for (grp, &sb) in data
                .as_chunks::<32>()
                .0
                .iter()
                .zip(scales_f16.as_chunks::<2>().0)
            {
                let s_bits = u16::from_le_bytes(sb);
                if (s_bits & 0x8000) != 0 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV layer {layer_id} {plane} int8_g32 contains negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV layer {layer_id} {plane} int8_g32 contains non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                for &raw_q in grp {
                    let q = raw_q.cast_signed();
                    if q == i8::MIN {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV layer {layer_id} {plane} int8_g32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MKKV layer {layer_id} {plane} int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                }
            }
        }
        KvQuantKind::Int4Group32 => {
            for &chunk in scales_f16.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if f16_is_non_finite(bits) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MKKV layer {layer_id} {plane} contains non-finite FP16 scale (0x{bits:04x})"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Applies precomputed FP64 RoPE rotation in place to one `[head_dim]` vector, bit-exact with
/// [`PartialRopeDeltaTable::apply_in_place`].
#[inline]
fn apply_rope_table_checked(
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
fn dequant_mkkv_vec_to_f32(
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
fn validate_f32_slice_only(bytes: &[u8], what: &str) -> Result<(), OxilMongrelKvError> {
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
fn validate_recurrent_state_only(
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

/// Zero-copy view of one layer inside an `MHSP` v1/v2 binary page.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedMhspLayerView<'a> {
    pub(crate) row: Qwen4LayerRow,
    pub(crate) k_bytes: Option<&'a [u8]>,
    pub(crate) v_bytes: Option<&'a [u8]>,
    pub(crate) ring_bytes: Option<&'a [u8]>,
    pub(crate) pooled_bytes: Option<&'a [u8]>,
    pub(crate) conv_bytes: Option<&'a [u8]>,
    pub(crate) state_bytes: Option<&'a [u8]>,
}

/// Zero-copy structurally validated view of an `MHSP` v1/v2 binary page.
#[derive(Debug)]
pub(crate) struct ParsedMhspView<'a> {
    pub(crate) envelope: HybridEnvelope,
    pub(crate) header: Qwen4Header,
    pub(crate) recurrent_quant: HybridRecurrentQuant,
    pub(crate) gdn_state_elements: usize,
    pub(crate) layers: Vec<ParsedMhspLayerView<'a>>,
    pub(crate) ple_conv_bytes: &'a [u8],
    pub(crate) tok_hist: Vec<i32>,
    pub(crate) last_h_nextn_bytes: &'a [u8],
}

impl<'a> ParsedMhspView<'a> {
    /// Parses and validates all `MHSP` structural, budget, layer-table, and `tok_hist` SHA-256
    /// invariants without copying KV or recurrent-state tensors.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, OxilMongrelKvError> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Qwen4 {
            return Err(OxilMongrelKvError::Validation(format!(
                "expected an MHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let header_end = envelope.header_bytes as usize;
        let header_bytes = bytes
            .get(HYBRID_ENVELOPE_BYTES..header_end)
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("hybrid-state family header is out of bounds".into())
            })?;
        let payload_end = header_end
            .checked_add(envelope.payload_bytes as usize)
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("hybrid-state payload offset overflow".into())
            })?;
        let payload = bytes.get(header_end..payload_end).ok_or_else(|| {
            OxilMongrelKvError::Validation("hybrid-state payload is out of bounds".into())
        })?;

        if header_bytes.len() != MHSP_FIXED_HEADER_BYTES {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {}",
                header_bytes.len()
            )));
        }
        let mut u32s = [0_u32; 18];
        for (idx, slot) in u32s.iter_mut().enumerate() {
            let off = idx * 4;
            *slot = u32::from_le_bytes([
                header_bytes[off],
                header_bytes[off + 1],
                header_bytes[off + 2],
                header_bytes[off + 3],
            ]);
        }
        let header = Qwen4Header {
            hidden: u32s[0],
            n_layers: u32s[1],
            n_qsa: u32s[2],
            n_gdn: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            idx_hd: u32s[6],
            idx_kpool: u32s[7],
            ple_index: u32s[8],
            hc: u32s[9],
            gdn_nk: u32s[10],
            gdn_nv: u32s[11],
            gdn_dk: u32s[12],
            gdn_dv: u32s[13],
            gdn_dconv: u32s[14],
            ple_conv_k: u32s[15],
            ple_ngram: u32s[16],
            vocab: u32s[17],
            kv_type: Qwen4KvType::from_u8(header_bytes[72])?,
            has_mtp: header_bytes[73],
            enable_thinking: header_bytes[74],
            reserved: header_bytes[75],
        };
        header.validate()?;

        let n_pos = envelope.n_pos;
        let kv_bytes = header.kv_tensor_bytes(n_pos)?;
        let kv_f32_bytes = header.kv_f32_bytes(n_pos)?;
        let ring_el = header.indexer_ring_elements()?;
        let conv_el = header.gdn_conv_elements()?;
        let state_el = header.gdn_state_elements()?;

        let expected_rows = (header.n_layers as usize)
            .checked_add(usize::from(header.has_mtp))
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("MHSP n_layers + has_mtp overflow".into())
            })?;
        let max_rows = payload.len() / MHSP_LAYER_ROW_BYTES;
        if expected_rows > max_rows {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP per-layer table declares {expected_rows} rows but only {max_rows} fit in {} remaining bytes",
                payload.len()
            )));
        }

        let mut pos = 0usize;
        let mut rows = Vec::with_capacity(expected_rows);
        for _ in 0..expected_rows {
            let r = &payload[pos..pos + MHSP_LAYER_ROW_BYTES];
            pos += MHSP_LAYER_ROW_BYTES;
            let row = Qwen4LayerRow {
                layer_id: u16::from_le_bytes([r[0], r[1]]),
                layer_type: r[2],
                presence: r[3],
                pool_stride: u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
                n_pool: u32::from_le_bytes([r[8], r[9], r[10], r[11]]),
                reserved: u32::from_le_bytes([r[12], r[13], r[14], r[15]]),
            };
            row.validate(n_pos)?;
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                if header.idx_hd == 0 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP layer {} has PRESENCE_INDEXER set but header idx_hd == 0",
                        row.layer_id
                    )));
                }
                if row.pool_stride != header.idx_kpool {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP layer {} indexer pool_stride {} != header idx_kpool {}",
                        row.layer_id, row.pool_stride, header.idx_kpool
                    )));
                }
            }
            rows.push(row);
        }

        // Validate row counts, layer_id uniqueness, and MTP layer_id.
        let mut qsa_rows = 0_u32;
        let mut gdn_rows = 0_u32;
        let mut mtp_rows = 0_u32;
        let mut seen_ids = BTreeSet::new();
        for row in &rows {
            match row.layer_type {
                MHSP_LAYER_TYPE_QSA | MHSP_LAYER_TYPE_GDN => {
                    if row.layer_type == MHSP_LAYER_TYPE_QSA {
                        qsa_rows += 1;
                    } else {
                        gdn_rows += 1;
                    }
                    if u32::from(row.layer_id) >= header.n_layers {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MHSP layer {} must have layer_id < n_layers {}",
                            row.layer_id, header.n_layers
                        )));
                    }
                    if !seen_ids.insert(row.layer_id) {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MHSP duplicate layer_id {}",
                            row.layer_id
                        )));
                    }
                }
                MHSP_LAYER_TYPE_MTP => {
                    mtp_rows += 1;
                    if u32::from(row.layer_id) != header.n_layers {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MHSP MTP layer_id {} != n_layers {}",
                            row.layer_id, header.n_layers
                        )));
                    }
                }
                other => {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP layer {} unknown layer_type {other}",
                        row.layer_id
                    )));
                }
            }
        }
        if qsa_rows != header.n_qsa {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP QSA row count {qsa_rows} != n_qsa {}",
                header.n_qsa
            )));
        }
        if gdn_rows != header.n_gdn {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP GDN row count {gdn_rows} != n_gdn {}",
                header.n_gdn
            )));
        }
        if mtp_rows != u32::from(header.has_mtp) {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP MTP row count {mtp_rows} != has_mtp {}",
                header.has_mtp
            )));
        }

        let ple_bytes = checked_byte_len(
            &[header.ple_conv_elements()? as u64, 4],
            "MHSP PLE conv bytes",
        )?;
        let tok_hist_bytes = checked_byte_len(&[u64::from(n_pos), 4], "MHSP tok_hist bytes")?;
        let nextn_bytes = checked_byte_len(
            &[header.nextn_elements()? as u64, 4],
            "MHSP last_h_nextn bytes",
        )?;
        let ring_bytes = checked_byte_len(&[ring_el as u64, 4], "MHSP indexer ring bytes")?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "MHSP GDN conv bytes")?;
        let wire_state_bytes =
            recurrent_quant.encoded_byte_len(state_el, "MHSP GDN state bytes")?;
        let fp32_state_bytes =
            checked_byte_len(&[state_el as u64, 4], "MHSP expanded FP32 GDN state bytes")?;
        let kv_pair_bytes = checked_byte_len(&[2, kv_bytes as u64], "MHSP KV pair bytes")?;
        let kv_f32_pair_bytes = checked_byte_len(
            &[2, kv_f32_bytes as u64],
            "MHSP materialized FP32 KV pair bytes",
        )?;

        let mut expected_body = 0usize;
        let mut expanded_body = 0usize;
        for row in &rows {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                expected_body = expected_body.checked_add(kv_pair_bytes).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MHSP payload overflow".into())
                })?;
                expanded_body = expanded_body
                    .checked_add(kv_f32_pair_bytes)
                    .ok_or_else(|| {
                        OxilMongrelKvError::Validation("MHSP expanded overflow".into())
                    })?;
            }
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let pooled_bytes = checked_byte_len(
                    &[u64::from(row.n_pool), u64::from(header.idx_hd), 4],
                    "MHSP pooled indexer bytes",
                )?;
                expected_body = expected_body
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| {
                        OxilMongrelKvError::Validation("MHSP payload overflow".into())
                    })?;
                expanded_body = expanded_body
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| {
                        OxilMongrelKvError::Validation("MHSP expanded overflow".into())
                    })?;
            }
            if row.presence & MHSP_PRESENCE_CONV != 0 {
                expected_body = expected_body.checked_add(conv_bytes).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MHSP payload overflow".into())
                })?;
                expanded_body = expanded_body.checked_add(conv_bytes).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MHSP expanded overflow".into())
                })?;
            }
            if row.presence & MHSP_PRESENCE_GDN != 0 {
                expected_body = expected_body.checked_add(wire_state_bytes).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MHSP payload overflow".into())
                })?;
                expanded_body = expanded_body.checked_add(fp32_state_bytes).ok_or_else(|| {
                    OxilMongrelKvError::Validation("MHSP expanded overflow".into())
                })?;
            }
        }
        expected_body = expected_body
            .checked_add(ple_bytes)
            .and_then(|v| v.checked_add(tok_hist_bytes))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| OxilMongrelKvError::Validation("MHSP payload overflow".into()))?;
        let remaining = payload.len().saturating_sub(pos);
        if expected_body != remaining {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP payload body length {remaining} != expected {expected_body}"
            )));
        }
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(expected_rows * MHSP_LAYER_ROW_BYTES)
            .and_then(|v| v.checked_add(expanded_body))
            .and_then(|v| v.checked_add(ple_bytes))
            .and_then(|v| v.checked_add(tok_hist_bytes))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| OxilMongrelKvError::Validation("MHSP expanded FP32 overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let mut layers: Vec<ParsedMhspLayerView<'a>> = rows
            .into_iter()
            .map(|row| ParsedMhspLayerView {
                row,
                k_bytes: None,
                v_bytes: None,
                ring_bytes: None,
                pooled_bytes: None,
                conv_bytes: None,
                state_bytes: None,
            })
            .collect();

        // Section 1: KV slices (zero-copy!)
        for l in &mut layers {
            if l.row.presence & MHSP_PRESENCE_KV != 0 {
                l.k_bytes = Some(&payload[pos..pos + kv_bytes]);
                pos += kv_bytes;
                l.v_bytes = Some(&payload[pos..pos + kv_bytes]);
                pos += kv_bytes;
            }
        }
        // Section 2: Indexer slices (zero-copy!)
        for l in &mut layers {
            if l.row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let pooled_bytes = (l.row.n_pool as usize) * (header.idx_hd as usize) * 4;
                l.ring_bytes = Some(&payload[pos..pos + ring_bytes]);
                pos += ring_bytes;
                l.pooled_bytes = Some(&payload[pos..pos + pooled_bytes]);
                pos += pooled_bytes;
            }
        }
        // Section 3: GDN slices (zero-copy!)
        for l in &mut layers {
            if l.row.presence & MHSP_PRESENCE_CONV != 0 {
                l.conv_bytes = Some(&payload[pos..pos + conv_bytes]);
                pos += conv_bytes;
            }
            if l.row.presence & MHSP_PRESENCE_GDN != 0 {
                l.state_bytes = Some(&payload[pos..pos + wire_state_bytes]);
                pos += wire_state_bytes;
            }
        }
        // Section 4: PLE conv, tok_hist, last_h_nextn
        let ple_conv_bytes = &payload[pos..pos + ple_bytes];
        pos += ple_bytes;
        let tok_hist_slice = &payload[pos..pos + tok_hist_bytes];
        pos += tok_hist_bytes;
        let last_h_nextn_bytes = &payload[pos..pos + nextn_bytes];
        pos += nextn_bytes;
        if pos != payload.len() {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP payload has {} trailing unparsed bytes",
                payload.len() - pos
            )));
        }

        // Validate tok_hist bounds & SHA-256 directly over the little-endian wire slice!
        let mut tok_hist = Vec::with_capacity(n_pos as usize);
        let vocab_i64 = i64::from(header.vocab);
        for (idx, &chunk) in tok_hist_slice.as_chunks::<4>().0.iter().enumerate() {
            let tok = i32::from_le_bytes(chunk);
            if i64::from(tok) < 0 || i64::from(tok) >= vocab_i64 {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MHSP tok_hist[{idx}] = {tok} outside [0, vocab={})",
                    header.vocab
                )));
            }
            tok_hist.push(tok);
        }
        let computed_prefix_sha = sha256_bytes(tok_hist_slice);
        if !constant_time_eq(&computed_prefix_sha, &envelope.prefix_token_sha256) {
            return Err(OxilMongrelKvError::Validation(
                "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))".into(),
            ));
        }

        Ok(Self {
            envelope,
            header,
            recurrent_quant,
            gdn_state_elements: state_el,
            layers,
            ple_conv_bytes,
            tok_hist,
            last_h_nextn_bytes,
        })
    }

    /// Single-pass parallel numeric validation over all sections without allocating tensors.
    pub(crate) fn validate_all_numerics_parallel(&self) -> Result<(), OxilMongrelKvError> {
        let is_q8 = self.header.kv_type.is_q8_0();
        let rquant = self.recurrent_quant;
        let state_el = self.gdn_state_elements;
        let total_bytes = self.envelope.payload_bytes as usize;
        let n_threads = worker_threads(self.layers.len() + 2, total_bytes);
        if n_threads <= 1 {
            for l in &self.layers {
                validate_mhsp_layer_numeric(l, is_q8, rquant, state_el)?;
            }
            validate_f32_slice_only(self.ple_conv_bytes, "MHSP PLE conv state")?;
            validate_f32_slice_only(self.last_h_nextn_bytes, "MHSP last_h_nextn")?;
            return Ok(());
        }
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(self.layers.len() + 1);
            for l in &self.layers {
                let layer = *l;
                handles.push(
                    s.spawn(move || validate_mhsp_layer_numeric(&layer, is_q8, rquant, state_el)),
                );
            }
            let ple = self.ple_conv_bytes;
            let nextn = self.last_h_nextn_bytes;
            handles.push(s.spawn(move || {
                validate_f32_slice_only(ple, "MHSP PLE conv state")?;
                validate_f32_slice_only(nextn, "MHSP last_h_nextn")
            }));
            collect_unit_handles(handles)
        })
    }
}

fn validate_mhsp_layer_numeric(
    l: &ParsedMhspLayerView<'_>,
    is_q8: bool,
    rquant: HybridRecurrentQuant,
    state_el: usize,
) -> Result<(), OxilMongrelKvError> {
    if let (Some(k), Some(v)) = (l.k_bytes, l.v_bytes) {
        validate_hybrid_kv_slice(k, is_q8, "MHSP K")?;
        validate_hybrid_kv_slice(v, is_q8, "MHSP V")?;
    }
    if let Some(ring) = l.ring_bytes {
        validate_f32_slice_only(ring, "MHSP indexer ring")?;
    }
    if let Some(pooled) = l.pooled_bytes {
        validate_f32_slice_only(pooled, "MHSP pooled indexer keys")?;
    }
    if let Some(conv) = l.conv_bytes {
        validate_f32_slice_only(conv, "MHSP GDN conv")?;
    }
    if let Some(st) = l.state_bytes {
        validate_recurrent_state_only(st, state_el, rquant, "MHSP GDN state")?;
    }
    Ok(())
}

/// Zero-copy structurally validated view of a `CHSP` v1/v2 binary page.
#[derive(Debug)]
pub(crate) struct ParsedChspView<'a> {
    pub(crate) envelope: HybridEnvelope,
    pub(crate) header: CascadeHeader,
    pub(crate) recurrent_quant: HybridRecurrentQuant,
    pub(crate) ssm_elements: usize,
    pub(crate) mamba_layers: Vec<(&'a [u8], &'a [u8])>,
    pub(crate) attn_layers: Vec<(&'a [u8], &'a [u8])>,
    pub(crate) last_hidden_bytes: &'a [u8],
}

impl<'a> ParsedChspView<'a> {
    /// Parses and validates all `CHSP` structural and budget invariants zero-copy.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, OxilMongrelKvError> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Cascade {
            return Err(OxilMongrelKvError::Validation(format!(
                "expected a CHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let header_end = envelope.header_bytes as usize;
        let header_bytes = bytes
            .get(HYBRID_ENVELOPE_BYTES..header_end)
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("hybrid-state family header is out of bounds".into())
            })?;
        let payload_end = header_end
            .checked_add(envelope.payload_bytes as usize)
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("hybrid-state payload offset overflow".into())
            })?;
        let payload = bytes.get(header_end..payload_end).ok_or_else(|| {
            OxilMongrelKvError::Validation("hybrid-state payload is out of bounds".into())
        })?;

        if header_bytes.len() < mongrelkv::CHSP_FIXED_HEADER_BYTES {
            return Err(OxilMongrelKvError::Validation(
                "CHSP family header truncated".into(),
            ));
        }
        let mut u32s = [0_u32; 13];
        for (idx, slot) in u32s.iter_mut().enumerate() {
            let off = idx * 4;
            *slot = u32::from_le_bytes([
                header_bytes[off],
                header_bytes[off + 1],
                header_bytes[off + 2],
                header_bytes[off + 3],
            ]);
        }
        let kv_type = CascadeKvType::from_u8(header_bytes[52])?;
        let last_hidden_valid = header_bytes[53];
        let contract_len = usize::from(u16::from_le_bytes([header_bytes[54], header_bytes[55]]));
        let pattern_len = usize::from(u16::from_le_bytes([header_bytes[56], header_bytes[57]]));
        let expected_hdr_len = mongrelkv::CHSP_FIXED_HEADER_BYTES
            .checked_add(contract_len)
            .and_then(|v| v.checked_add(pattern_len))
            .ok_or_else(|| OxilMongrelKvError::Validation("CHSP header length overflow".into()))?;
        if header_bytes.len() != expected_hdr_len {
            return Err(OxilMongrelKvError::Validation(format!(
                "CHSP family header length {} != expected {expected_hdr_len}",
                header_bytes.len()
            )));
        }
        let contract_start = mongrelkv::CHSP_FIXED_HEADER_BYTES;
        let pattern_start = contract_start + contract_len;
        let header = CascadeHeader {
            hidden: u32s[0],
            n_mamba: u32s[1],
            n_attn: u32s[2],
            n_heads: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            rope_dim: u32s[6],
            ssm_conv_kernel: u32s[7],
            ssm_inner_size: u32s[8],
            ssm_n_groups: u32s[9],
            ssm_state_size: u32s[10],
            ssm_n_heads: u32s[11],
            ssm_head_dim: u32s[12],
            kv_type,
            last_hidden_valid,
            position_contract: header_bytes[contract_start..pattern_start].to_vec(),
            layer_pattern: header_bytes[pattern_start..expected_hdr_len].to_vec(),
        };
        header.validate()?;

        let conv_el = header.conv_elements()?;
        let ssm_el = header.ssm_elements()?;
        let tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = recurrent_quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_bytes = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| OxilMongrelKvError::Validation("CHSP mamba byte overflow".into()))?;
        let total_mamba_bytes = checked_byte_len(
            &[u64::from(header.n_mamba), mamba_layer_bytes as u64],
            "CHSP total mamba payload bytes",
        )?;
        let total_attn_bytes = checked_byte_len(
            &[u64::from(header.n_attn), 2, tensor_bytes as u64],
            "CHSP total attention payload bytes",
        )?;
        let last_hidden_bytes_len =
            checked_byte_len(&[u64::from(header.hidden), 4], "CHSP last_hidden bytes")?;
        let expected_payload_bytes = total_mamba_bytes
            .checked_add(total_attn_bytes)
            .and_then(|v| v.checked_add(last_hidden_bytes_len))
            .ok_or_else(|| OxilMongrelKvError::Validation("CHSP payload overflow".into()))?;
        if expected_payload_bytes != payload.len() {
            return Err(OxilMongrelKvError::Validation(format!(
                "CHSP payload length {} does not match header geometry ({expected_payload_bytes} bytes expected)",
                payload.len()
            )));
        }

        let expanded_mamba_layer = checked_byte_len(
            &[
                (conv_el as u64).checked_add(ssm_el as u64).ok_or_else(|| {
                    OxilMongrelKvError::Validation("CHSP expanded mamba overflow".into())
                })?,
                4,
            ],
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_attn_bytes = checked_byte_len(
            &[
                u64::from(header.n_attn),
                2,
                header.attn_f32_tensor_bytes(envelope.n_pos)? as u64,
            ],
            "CHSP materialized FP32 attention payload",
        )?;
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(checked_byte_len(
                &[u64::from(header.n_mamba), expanded_mamba_layer as u64],
                "CHSP expanded FP32 mamba payload",
            )?)
            .and_then(|v| v.checked_add(expanded_attn_bytes))
            .and_then(|v| v.checked_add(last_hidden_bytes_len))
            .ok_or_else(|| OxilMongrelKvError::Validation("CHSP expanded FP32 overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(OxilMongrelKvError::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let mut pos = 0usize;
        let mut mamba_layers = Vec::with_capacity(header.n_mamba as usize);
        for _ in 0..header.n_mamba {
            let conv = &payload[pos..pos + conv_bytes];
            pos += conv_bytes;
            let ssm = &payload[pos..pos + ssm_bytes];
            pos += ssm_bytes;
            mamba_layers.push((conv, ssm));
        }
        let mut attn_layers = Vec::with_capacity(header.n_attn as usize);
        for _ in 0..header.n_attn {
            let k = &payload[pos..pos + tensor_bytes];
            pos += tensor_bytes;
            let v = &payload[pos..pos + tensor_bytes];
            pos += tensor_bytes;
            attn_layers.push((k, v));
        }
        let last_hidden_bytes = &payload[pos..pos + last_hidden_bytes_len];
        pos += last_hidden_bytes_len;
        if pos != payload.len() {
            return Err(OxilMongrelKvError::Validation(format!(
                "CHSP payload has {} trailing unparsed bytes",
                payload.len() - pos
            )));
        }

        Ok(Self {
            envelope,
            header,
            recurrent_quant,
            ssm_elements: ssm_el,
            mamba_layers,
            attn_layers,
            last_hidden_bytes,
        })
    }

    /// Single-pass parallel numeric validation over all Mamba + attention layers without copying.
    pub(crate) fn validate_all_numerics_parallel(&self) -> Result<(), OxilMongrelKvError> {
        let is_q8 = self.header.kv_type.is_q8_0();
        let rquant = self.recurrent_quant;
        let ssm_el = self.ssm_elements;
        let work_items = self.mamba_layers.len() + self.attn_layers.len() + 1;
        let n_threads = worker_threads(work_items, self.envelope.payload_bytes as usize);
        if n_threads <= 1 {
            for &(conv, ssm) in &self.mamba_layers {
                validate_f32_slice_only(conv, "CHSP conv")?;
                validate_recurrent_state_only(ssm, ssm_el, rquant, "CHSP ssm")?;
            }
            for &(k, v) in &self.attn_layers {
                validate_hybrid_kv_slice(k, is_q8, "CHSP K")?;
                validate_hybrid_kv_slice(v, is_q8, "CHSP V")?;
            }
            validate_f32_slice_only(self.last_hidden_bytes, "CHSP last_hidden")?;
            return Ok(());
        }
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(work_items);
            for &(conv, ssm) in &self.mamba_layers {
                handles.push(s.spawn(move || {
                    validate_f32_slice_only(conv, "CHSP conv")?;
                    validate_recurrent_state_only(ssm, ssm_el, rquant, "CHSP ssm")
                }));
            }
            for &(k, v) in &self.attn_layers {
                handles.push(s.spawn(move || {
                    validate_hybrid_kv_slice(k, is_q8, "CHSP K")?;
                    validate_hybrid_kv_slice(v, is_q8, "CHSP V")
                }));
            }
            let last_h = self.last_hidden_bytes;
            handles.push(s.spawn(move || validate_f32_slice_only(last_h, "CHSP last_hidden")));
            collect_unit_handles(handles)
        })
    }
}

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

fn collect_unit_handles(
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
