//! Zero-copy structural and numeric validation for `MKKV` v1/v2 binary pages.

use mongrelkv::{
    BoltKvGeometry, KvQuantKind, MAX_MKKV_BLOB_BYTES, MKKV_HEADER_BYTES, MKKV_MAGIC,
    MKKV_QUANT_MIXED_V2, MKKV_V1_LAYER_DESC_BYTES, MKKV_V2_LAYER_DESC_BYTES, MKKV_VERSION_V1,
    MKKV_VERSION_V2, MemoryPageManifest, MkkvPage, MongrelKvScope, bf16_is_non_finite,
    f16_is_non_finite,
};

use super::{
    MKKV_GENERIC_GLOBAL_MAX_LAYERS, MKKV_SCOPE_ID_GENERIC_GLOBAL, collect_unit_handles,
    worker_threads,
};
use crate::OxilMongrelKvError;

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
