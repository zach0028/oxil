//! Zero-copy structural and numeric validation for `MHSP` and `CHSP` hybrid pages.

use std::collections::BTreeSet;

use mongrelkv::{
    CascadeHeader, CascadeKvType, HYBRID_ENVELOPE_BYTES, HybridEnvelope, HybridFamily,
    HybridRecurrentQuant, MAX_HYBRID_PAGE_BYTES, MHSP_FIXED_HEADER_BYTES, MHSP_LAYER_ROW_BYTES,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, Qwen4Header, Qwen4KvType,
    Qwen4LayerRow, checked_byte_len, constant_time_eq, detect_hybrid_family, sha256_bytes,
};

use super::hybrid_plane::{
    validate_f32_slice_only, validate_hybrid_kv_slice, validate_recurrent_state_only,
};
use super::{collect_unit_handles, worker_threads};
use crate::OxilMongrelKvError;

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
