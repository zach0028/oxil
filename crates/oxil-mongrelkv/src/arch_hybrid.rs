//! Hybrid recurrent-state architecture descriptors for Qwen4 (`MHSP`) and Cascade 3 (`CHSP`).

use std::collections::BTreeSet;

use mongrelkv::{
    CascadeHeader, CascadeStatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA,
    MHSP_PRESENCE_INDEXER, Qwen4Header, Qwen4LayerRow, Qwen4StatePage,
};

use crate::OxilMongrelKvError;

/// Decoder layer kind inside an OXIL `Qwen4` hybrid model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Linear-attention `GatedDeltaNet` recurrent layer.
    Gdn,
    /// Full softmax QSA attention layer.
    Qsa,
}

/// Geometry descriptor matching OXIL's `Qwen4MoeTextConfig` against `MHSP` v1/v2 pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4TargetGeometry {
    /// Hidden width `H`.
    pub hidden: u32,
    /// Total decoder layers (`n_qsa + n_gdn`).
    pub n_layers: u32,
    /// Number of full-attention QSA layers.
    pub n_qsa: u32,
    /// Number of linear-attention GDN layers.
    pub n_gdn: u32,
    /// Number of QSA KV heads.
    pub n_kv_heads: u32,
    /// Per-head QSA dimension.
    pub head_dim: u32,
    /// QSA indexer head dimension.
    pub idx_hd: u32,
    /// QSA indexer pool compression stride.
    pub idx_kpool: u32,
    /// Zero-based layer index hosting PLE dilated conv (`ple_index`).
    pub ple_index: u32,
    /// Hyper-connection stream count (`hc_count`).
    pub hc: u32,
    /// GDN key head count.
    pub gdn_nk: u32,
    /// GDN value head count.
    pub gdn_nv: u32,
    /// GDN key head dimension.
    pub gdn_dk: u32,
    /// GDN value head dimension.
    pub gdn_dv: u32,
    /// GDN causal depthwise conv kernel size.
    pub gdn_dconv: u32,
    /// PLE dilated conv kernel size.
    pub ple_conv_k: u32,
    /// PLE n-gram order.
    pub ple_ngram: u32,
    /// Vocabulary size.
    pub vocab: u32,
    /// Ordered per-layer kind table (`len == n_layers`).
    pub layer_types: Vec<Qwen4LayerKind>,
    /// Maximum supported context window.
    pub max_context_tokens: usize,
}

impl Qwen4TargetGeometry {
    /// Builds a matching `Qwen4TargetGeometry` directly from an `MHSP` page header.
    #[must_use]
    pub fn from_mhsp_page(page: &Qwen4StatePage) -> Self {
        let mut slots: Vec<Option<Qwen4LayerKind>> = vec![None; page.header.n_layers as usize];
        for l in &page.layers {
            let kind = match l.row.layer_type {
                MHSP_LAYER_TYPE_GDN => Qwen4LayerKind::Gdn,
                MHSP_LAYER_TYPE_QSA => Qwen4LayerKind::Qsa,
                _ => continue,
            };
            if let Some(slot) = slots.get_mut(usize::from(l.row.layer_id)) {
                *slot = Some(kind);
            }
        }
        let layer_types: Vec<Qwen4LayerKind> = slots
            .into_iter()
            .map(|k| k.unwrap_or(Qwen4LayerKind::Gdn))
            .collect();
        Self {
            hidden: page.header.hidden,
            n_layers: page.header.n_layers,
            n_qsa: page.header.n_qsa,
            n_gdn: page.header.n_gdn,
            n_kv_heads: page.header.n_kv_heads,
            head_dim: page.header.head_dim,
            idx_hd: page.header.idx_hd,
            idx_kpool: page.header.idx_kpool,
            ple_index: page.header.ple_index,
            hc: page.header.hc,
            gdn_nk: page.header.gdn_nk,
            gdn_nv: page.header.gdn_nv,
            gdn_dk: page.header.gdn_dk,
            gdn_dv: page.header.gdn_dv,
            gdn_dconv: page.header.gdn_dconv,
            ple_conv_k: page.header.ple_conv_k,
            ple_ngram: page.header.ple_ngram,
            vocab: page.header.vocab,
            layer_types,
            max_context_tokens: usize::try_from(page.envelope.tmax)
                .unwrap_or(1_048_576)
                .max(page.envelope.n_pos as usize),
        }
    }

    /// Validates an `MHSP` v1/v2 page strictly against this `Qwen4` target geometry.
    pub fn validate_mhsp_page(&self, page: &Qwen4StatePage) -> Result<(), OxilMongrelKvError> {
        let rows: Vec<Qwen4LayerRow> = page.layers.iter().map(|l| l.row).collect();
        self.validate_mhsp_parts(&page.header, page.envelope.n_pos, &rows, &page.tok_hist)
    }

    pub(crate) fn validate_mhsp_parts(
        &self,
        h: &Qwen4Header,
        n_pos: u32,
        rows: &[Qwen4LayerRow],
        tok_hist: &[i32],
    ) -> Result<(), OxilMongrelKvError> {
        let checks = [
            ("hidden", h.hidden, self.hidden),
            ("n_layers", h.n_layers, self.n_layers),
            ("n_qsa", h.n_qsa, self.n_qsa),
            ("n_gdn", h.n_gdn, self.n_gdn),
            ("n_kv_heads", h.n_kv_heads, self.n_kv_heads),
            ("head_dim", h.head_dim, self.head_dim),
            ("idx_hd", h.idx_hd, self.idx_hd),
            ("idx_kpool", h.idx_kpool, self.idx_kpool),
            ("ple_index", h.ple_index, self.ple_index),
            ("hc", h.hc, self.hc),
            ("gdn_nk", h.gdn_nk, self.gdn_nk),
            ("gdn_nv", h.gdn_nv, self.gdn_nv),
            ("gdn_dk", h.gdn_dk, self.gdn_dk),
            ("gdn_dv", h.gdn_dv, self.gdn_dv),
            ("gdn_dconv", h.gdn_dconv, self.gdn_dconv),
            ("ple_conv_k", h.ple_conv_k, self.ple_conv_k),
            ("ple_ngram", h.ple_ngram, self.ple_ngram),
            ("vocab", h.vocab, self.vocab),
        ];
        for (name, actual, expected) in checks {
            if actual != expected {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MHSP header {name}={actual} does not match Qwen4 target {name}={expected}"
                )));
            }
        }
        if self.layer_types.len() != self.n_layers as usize {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "Qwen4 target layer_types len ({}) != n_layers ({})",
                self.layer_types.len(),
                self.n_layers
            )));
        }
        if n_pos as usize > self.max_context_tokens {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP n_pos ({n_pos}) exceeds Qwen4 max_context_tokens ({})",
                self.max_context_tokens
            )));
        }
        if self.vocab > 0 {
            let vocab_i64 = i64::from(self.vocab);
            for &tok in tok_hist {
                if i64::from(tok) < 0 || i64::from(tok) >= vocab_i64 {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP tok_hist token id {tok} out of [0, {}) bounds",
                        self.vocab
                    )));
                }
            }
        }
        let mut seen_layers = BTreeSet::new();
        let mut seen_qsa = 0u32;
        let mut seen_gdn = 0u32;
        let mut seen_mtp = 0u32;
        for row in rows {
            if row.layer_type == MHSP_LAYER_TYPE_MTP {
                if h.has_mtp == 0 {
                    return Err(OxilMongrelKvError::Validation(
                        "MHSP contains MTP layer row while header.has_mtp == 0".into(),
                    ));
                }
                if (row.presence & MHSP_PRESENCE_INDEXER) != 0 {
                    return Err(OxilMongrelKvError::Validation(
                        "MHSP MTP layer must not carry PRESENCE_INDEXER".into(),
                    ));
                }
                seen_mtp += 1;
                if seen_mtp > 1 {
                    return Err(OxilMongrelKvError::Validation(
                        "MHSP contains duplicate MTP layer rows".into(),
                    ));
                }
                continue;
            }
            if !seen_layers.insert(row.layer_id) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MHSP contains duplicate layer_id {}",
                    row.layer_id
                )));
            }
            let idx = usize::from(row.layer_id);
            let Some(&expected_kind) = self.layer_types.get(idx) else {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MHSP layer_id {} out of range for Qwen4 target (n_layers={})",
                    row.layer_id, self.n_layers
                )));
            };
            match expected_kind {
                Qwen4LayerKind::Gdn if row.layer_type == MHSP_LAYER_TYPE_GDN => {
                    seen_gdn += 1;
                }
                Qwen4LayerKind::Qsa if row.layer_type == MHSP_LAYER_TYPE_QSA => {
                    if (row.presence & MHSP_PRESENCE_INDEXER) != 0 {
                        if row.pool_stride == 0 || row.pool_stride > 64 {
                            return Err(OxilMongrelKvError::Validation(format!(
                                "MHSP QSA layer {} indexer pool_stride={} outside [1, 64]",
                                row.layer_id, row.pool_stride
                            )));
                        }
                        if row.pool_stride != self.idx_kpool {
                            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                                "MHSP QSA layer {} pool_stride={} disagrees with target idx_kpool={}",
                                row.layer_id, row.pool_stride, self.idx_kpool
                            )));
                        }
                    }
                    seen_qsa += 1;
                }
                _ => {
                    return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP layer {} type {} does not match Qwen4 target {:?}",
                        row.layer_id, row.layer_type, expected_kind
                    )));
                }
            }
        }
        if seen_qsa != self.n_qsa || seen_gdn != self.n_gdn {
            return Err(OxilMongrelKvError::Validation(format!(
                "MHSP layer counts (qsa={seen_qsa}, gdn={seen_gdn}) do not match target (qsa={}, gdn={})",
                self.n_qsa, self.n_gdn
            )));
        }
        Ok(())
    }
}

/// Geometry descriptor for a Cascade 3 hybrid Mamba-2 + attention/NoPE target (`CHSP` v1/v2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeTargetGeometry {
    /// Hidden width.
    pub hidden: u32,
    /// Number of Mamba-2 SSM layers.
    pub n_mamba: u32,
    /// Number of attention layers.
    pub n_attn: u32,
    /// Number of query attention heads.
    pub n_heads: u32,
    /// Number of KV heads.
    pub n_kv_heads: u32,
    /// Attention per-head dimension.
    pub head_dim: u32,
    /// Rotated RoPE dimensions (`0` denotes pure-NoPE attention layers).
    pub rope_dim: u32,
    /// Mamba-2 causal conv kernel size.
    pub ssm_conv_kernel: u32,
    /// Mamba-2 inner projection width.
    pub ssm_inner_size: u32,
    /// Mamba-2 group count.
    pub ssm_n_groups: u32,
    /// Mamba-2 state dimension.
    pub ssm_state_size: u32,
    /// Mamba-2 head count.
    pub ssm_n_heads: u32,
    /// Mamba-2 per-head dimension.
    pub ssm_head_dim: u32,
    /// Exact ASCII layer pattern (e.g. `b"M-M-*-..."`).
    pub layer_pattern: Vec<u8>,
    /// Maximum supported context window.
    pub max_context_tokens: usize,
}

impl CascadeTargetGeometry {
    /// Builds a matching `CascadeTargetGeometry` from a decoded `CHSP` page.
    #[must_use]
    pub fn from_chsp_page(page: &CascadeStatePage) -> Self {
        Self {
            hidden: page.header.hidden,
            n_mamba: page.header.n_mamba,
            n_attn: page.header.n_attn,
            n_heads: page.header.n_heads,
            n_kv_heads: page.header.n_kv_heads,
            head_dim: page.header.head_dim,
            rope_dim: page.header.rope_dim,
            ssm_conv_kernel: page.header.ssm_conv_kernel,
            ssm_inner_size: page.header.ssm_inner_size,
            ssm_n_groups: page.header.ssm_n_groups,
            ssm_state_size: page.header.ssm_state_size,
            ssm_n_heads: page.header.ssm_n_heads,
            ssm_head_dim: page.header.ssm_head_dim,
            layer_pattern: page.header.layer_pattern.clone(),
            max_context_tokens: usize::try_from(page.envelope.tmax)
                .unwrap_or(1_048_576)
                .max(page.envelope.n_pos as usize),
        }
    }

    /// Validates a `CHSP` v1/v2 page strictly against this Cascade 3 target geometry.
    pub fn validate_chsp_page(&self, page: &CascadeStatePage) -> Result<(), OxilMongrelKvError> {
        self.validate_chsp_parts(
            &page.header,
            page.envelope.n_pos,
            page.mamba_layers.len(),
            page.attn_layers.len(),
        )
    }

    pub(crate) fn validate_chsp_parts(
        &self,
        h: &CascadeHeader,
        n_pos: u32,
        mamba_len: usize,
        attn_len: usize,
    ) -> Result<(), OxilMongrelKvError> {
        let checks = [
            ("hidden", h.hidden, self.hidden),
            ("n_mamba", h.n_mamba, self.n_mamba),
            ("n_attn", h.n_attn, self.n_attn),
            ("n_heads", h.n_heads, self.n_heads),
            ("n_kv_heads", h.n_kv_heads, self.n_kv_heads),
            ("head_dim", h.head_dim, self.head_dim),
            ("rope_dim", h.rope_dim, self.rope_dim),
            ("ssm_conv_kernel", h.ssm_conv_kernel, self.ssm_conv_kernel),
            ("ssm_inner_size", h.ssm_inner_size, self.ssm_inner_size),
            ("ssm_n_groups", h.ssm_n_groups, self.ssm_n_groups),
            ("ssm_state_size", h.ssm_state_size, self.ssm_state_size),
            ("ssm_n_heads", h.ssm_n_heads, self.ssm_n_heads),
            ("ssm_head_dim", h.ssm_head_dim, self.ssm_head_dim),
        ];
        for (name, actual, expected) in checks {
            if actual != expected {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "CHSP header {name}={actual} does not match Cascade 3 target {name}={expected}"
                )));
            }
        }
        if h.layer_pattern != self.layer_pattern {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(
                "CHSP layer_pattern does not match Cascade 3 target".into(),
            ));
        }
        if mamba_len != self.n_mamba as usize || attn_len != self.n_attn as usize {
            return Err(OxilMongrelKvError::Validation(format!(
                "CHSP payload counts (mamba={mamba_len}, attn={attn_len}) do not match target (mamba={}, attn={})",
                self.n_mamba, self.n_attn
            )));
        }
        if n_pos as usize > self.max_context_tokens {
            return Err(OxilMongrelKvError::Validation(format!(
                "CHSP n_pos ({n_pos}) exceeds Cascade 3 max_context_tokens ({})",
                self.max_context_tokens
            )));
        }
        Ok(())
    }
}
