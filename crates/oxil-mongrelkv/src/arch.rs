//! Target model architecture descriptors and fail-closed `MKKV` compatibility validation.

use std::collections::BTreeSet;

use mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, BOLT_KV_HEADS,
    BOLT_LOCAL_HEAD_DIM, BOLT_SLIDING_WINDOW_TOKENS, MkkvPage, MongrelKvScope, RopeStyle,
};

use crate::OxilMongrelKvError;
pub use crate::arch_hybrid::{CascadeTargetGeometry, Qwen4LayerKind, Qwen4TargetGeometry};

/// Attention window kind for a layer inside an OXIL `Universal` Transformer target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerAttentionKind {
    /// Global full causal attention layer (populated by sparse `MKKV` global-only pages).
    Global,
    /// Local sliding-window attention layer (left strictly unpolluted by sparse global-only pages).
    SlidingWindow {
        /// Sliding window size in tokens.
        window: u32,
    },
}

/// Geometry descriptor for an OXIL `Universal` Transformer target (Bolt / Gemma3 / Llama / Qwen3 / etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct UniversalTargetGeometry {
    /// Family label (`"gemma3"`, `"bolt_e4b"`, `"llama"`, `"qwen3"`, `"muse_glimmer"`, `"mistral"`).
    pub family: String,
    /// Total decoder layer count.
    pub num_layers: u16,
    /// Number of key/value heads.
    pub num_kv_heads: u16,
    /// Per-head dimension on global full-attention layers.
    pub global_head_dim: u16,
    /// Per-head dimension on local sliding-window layers.
    pub local_head_dim: u16,
    /// Number of rotated RoPE dimensions on global layers (`0` = NoPE).
    pub global_rope_dim: usize,
    /// Global layer RoPE base frequency (`theta`).
    pub global_rope_base: f64,
    /// RoPE pairing convention for global layer key rebasing.
    pub rope_style: RopeStyle,
    /// Per-layer global vs sliding-window schedule (length == `num_layers`).
    pub layer_kinds: Vec<LayerAttentionKind>,
    /// True if K-norm is applied after RoPE (disallows non-zero RoPE rebasing fail-closed).
    pub has_k_norm_after_rope: bool,
    /// Maximum supported context window in tokens.
    pub max_context_tokens: usize,
}

impl UniversalTargetGeometry {
    /// Canonical Bolt E4B hybrid Global+SWA target geometry (`fa_5_11_17_23` global layers).
    #[must_use]
    pub fn bolt_e4b_default() -> Self {
        let layer_kinds = (0u16..24)
            .map(|id| {
                if MongrelKvScope::is_global_layer(id) {
                    LayerAttentionKind::Global
                } else {
                    LayerAttentionKind::SlidingWindow {
                        window: u32::try_from(BOLT_SLIDING_WINDOW_TOKENS).unwrap_or(512),
                    }
                }
            })
            .collect();
        Self {
            family: "bolt_e4b".to_owned(),
            num_layers: 24,
            num_kv_heads: BOLT_KV_HEADS,
            global_head_dim: BOLT_GLOBAL_HEAD_DIM,
            local_head_dim: BOLT_LOCAL_HEAD_DIM,
            global_rope_dim: BOLT_GLOBAL_ROPE_DIM,
            global_rope_base: BOLT_GLOBAL_ROPE_BASE,
            rope_style: RopeStyle::Gemma4Proportional,
            layer_kinds,
            has_k_norm_after_rope: false,
            max_context_tokens: 131_072,
        }
    }

    /// Validates that `page` is structurally compatible with this Universal target under RoPE
    /// shift `delta_pos = target_pos_offset - captured_token_origin` and returns the ordered list
    /// of SWA layer indices left intentionally unpopulated by sparse injection.
    pub fn validate_mkkv_page(
        &self,
        page: &MkkvPage,
        delta_pos: i128,
    ) -> Result<Vec<u16>, OxilMongrelKvError> {
        let layers: Vec<(u16, u16, bool)> = page
            .layers
            .iter()
            .map(|l| (l.layer_id, l.head_dim, l.is_global))
            .collect();
        self.validate_mkkv_meta(Some(page.scope), page.n_kv_heads, &layers, delta_pos)
    }

    pub(crate) fn validate_mkkv_meta(
        &self,
        scope: Option<MongrelKvScope>,
        n_kv_heads: u16,
        layers: &[(u16, u16, bool)],
        delta_pos: i128,
    ) -> Result<Vec<u16>, OxilMongrelKvError> {
        if usize::from(self.num_layers) != self.layer_kinds.len() {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "Universal target '{}' has inconsistent layer_kinds ({}) vs num_layers ({})",
                self.family,
                self.layer_kinds.len(),
                self.num_layers
            )));
        }
        if n_kv_heads != self.num_kv_heads {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "MKKV n_kv_heads ({n_kv_heads}) does not match target '{}' n_kv_heads ({})",
                self.family, self.num_kv_heads
            )));
        }
        let mut populated_ids = BTreeSet::new();
        let mut covered_global = 0usize;
        let mut covered_swa = 0usize;
        for &(layer_id, head_dim, is_global) in layers {
            if !populated_ids.insert(layer_id) {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV page contains duplicate layer_id {layer_id}"
                )));
            }
            let idx = usize::from(layer_id);
            let Some(&kind) = self.layer_kinds.get(idx) else {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV layer_id {layer_id} is out of range for target '{}' (num_layers={})",
                    self.family, self.num_layers
                )));
            };
            let target_is_global = matches!(kind, LayerAttentionKind::Global);
            if is_global != target_is_global {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV layer {layer_id} is_global={is_global} disagrees with target '{}' schedule ({kind:?})",
                    self.family
                )));
            }
            let expected_hd = if target_is_global {
                self.global_head_dim
            } else {
                self.local_head_dim
            };
            if head_dim != expected_hd {
                return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV layer {layer_id} head_dim ({head_dim}) does not match target '{}' head_dim ({expected_hd})",
                    self.family
                )));
            }
            if !target_is_global && delta_pos != 0 {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV local SWA layer {layer_id} cannot be RoPE-rebased with non-zero delta_pos={delta_pos}"
                )));
            }
            if target_is_global && delta_pos != 0 && self.has_k_norm_after_rope {
                return Err(OxilMongrelKvError::Validation(format!(
                    "MKKV global layer {layer_id} cannot be RoPE-rebased (delta_pos={delta_pos}) when target '{}' applies K-norm after RoPE",
                    self.family
                )));
            }
            if target_is_global {
                covered_global += 1;
            } else {
                covered_swa += 1;
            }
        }
        let expected_global = self
            .layer_kinds
            .iter()
            .filter(|k| matches!(k, LayerAttentionKind::Global))
            .count();
        let expected_swa = self.layer_kinds.len().saturating_sub(expected_global);
        if covered_global != expected_global {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "MKKV page covers {covered_global}/{expected_global} global layers for target '{}' (complete global coverage required)",
                self.family
            )));
        }
        if covered_swa != 0
            && covered_swa != expected_swa
            && scope != Some(MongrelKvScope::FaPlus22)
        {
            return Err(OxilMongrelKvError::UnsupportedArchitecture(format!(
                "MKKV page covers {covered_swa}/{expected_swa} SWA layers for target '{}' (must be 0%, 100%, or fa_plus_22)",
                self.family
            )));
        }
        let unpopulated_swa_layers: Vec<u16> = self
            .layer_kinds
            .iter()
            .enumerate()
            .filter_map(|(idx, &kind)| {
                let lid = u16::try_from(idx).ok()?;
                if matches!(kind, LayerAttentionKind::SlidingWindow { .. })
                    && !populated_ids.contains(&lid)
                {
                    Some(lid)
                } else {
                    None
                }
            })
            .collect();
        Ok(unpopulated_swa_layers)
    }
}

/// Active OXIL serving architecture against which incoming MongrelKV pages are validated.
#[derive(Debug, Clone, PartialEq)]
pub enum OxilTargetArchitecture {
    /// OXIL `Qwen4` hybrid GDN + QSA + PLE checkpoint (supports `MHSP` v1/v2 only).
    Qwen4Moe(Qwen4TargetGeometry),
    /// OXIL `Universal` Direct Metal Transformer checkpoint (supports `MKKV` v1/v2 only).
    Universal(UniversalTargetGeometry),
    /// OXIL `Mistral 5` DSA checkpoint (rejects all MongrelKV formats fail-closed).
    Mistral5 {
        /// Loaded checkpoint identifier.
        model_id: String,
    },
    /// Cascade 3 hybrid Mamba-2 + NoPE/attention target (supports `CHSP` v1/v2 only).
    Cascade3(CascadeTargetGeometry),
}

impl OxilTargetArchitecture {
    /// Human-readable target label for error messages and telemetry.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Qwen4Moe(_) => "qwen4_moe",
            Self::Universal(u) => u.family.as_str(),
            Self::Mistral5 { .. } => "mistral5",
            Self::Cascade3(_) => "cascade3",
        }
    }
}
