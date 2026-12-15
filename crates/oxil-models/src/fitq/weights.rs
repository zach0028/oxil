//! Runtime GPU tensor representations for FITQ trellis and `plain8` projections.
//!
//! Kept in `fitq::weights` and boxed inside [`crate::LinearWeights`] /
//! [`crate::SwitchLinearWeights`] so affine and dense hot paths incur zero enum bloat.

use oxil_backend::{EvalBatch, Tensor};

use crate::ModelError;
use crate::fitq::code::TrellisCode;

/// Computes a 32-byte `blake3` digest over a slice of little-endian `u32` sign words.
#[must_use]
pub fn hash_u32_slice_blake3(words: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for &w in words {
        hasher.update(&w.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Computes a 32-byte `blake3` digest over an MLX `U32` sign tensor (typically `<= 512` bytes).
pub fn hash_sign_tensor_blake3(tensor: &Tensor) -> Result<[u8; 32], ModelError> {
    let vals = tensor.to_vec_i64()?;
    let mut hasher = blake3::Hasher::new();
    for v in vals {
        let w = u32::try_from(v).map_err(|_| {
            ModelError::InvalidShape(format!("sign tensor element {v} outside u32 range"))
        })?;
        hasher.update(&w.to_le_bytes());
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Dense FITQ trellis-coded linear projection (`oQh` v2 or native `.fitq` `packed`).
pub struct TrellisLinear {
    /// FITQ trellis code (`t2`..`t6`).
    pub code: TrellisCode,
    /// Output feature dimension `N`.
    pub out_features: usize,
    /// Input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`, `1` = unrotated).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`, `1` = unrotated).
    pub rot_out: u16,
    /// `U32` kernel-repacked trellis words (`[N, K*W/256]` when divisible, else flat `[N/16 * K/16 * W]`).
    pub words: Tensor,
    /// `F32` `[N]` effective row scale (`f16_to_f32(s_row) * unit`, no `rsqrt(rot)` folded).
    pub rscale: Tensor,
    /// `U32` LSB-first input sign words (`None` when `rot_in == 1`).
    pub isign: Option<Tensor>,
    /// `U32` LSB-first output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// 32-byte `blake3` digest of `isign` bytes (`[0; 32]` when `isign` is `None`) for safe row fusion.
    pub isign_digest: [u8; 32],
}

impl TrellisLinear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.words);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }
}

/// Dense FITQ `plain8` rotated unsigned-8-bit linear projection (`s_row * (u8 - 128)`, §5.2).
pub struct Plain8Linear {
    /// Output feature dimension `N`.
    pub out_features: usize,
    /// Input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`).
    pub rot_out: u16,
    /// `U8` `[N, K]` quantized rotated weights.
    pub q: Tensor,
    /// `F32` `[N]` row scale (`f16_to_f32(s_row)`).
    pub rscale: Tensor,
    /// `U32` LSB-first input sign words (`None` when `rot_in == 1`).
    pub isign: Option<Tensor>,
    /// `U32` LSB-first output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// 32-byte `blake3` digest of `isign` bytes for safe row fusion.
    pub isign_digest: [u8; 32],
}

impl Plain8Linear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.q);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }
}

/// Homogeneous stacked `MoE` trellis projection (all `E` experts share one [`TrellisCode`], e.g. `oQh` v2).
pub struct TrellisSwitchLinear {
    /// Shared FITQ trellis code across all `num_experts`.
    pub code: TrellisCode,
    /// Number of routed experts `E`.
    pub num_experts: usize,
    /// Per-expert output feature dimension `N`.
    pub out_features: usize,
    /// Per-expert input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`).
    pub rot_out: u16,
    /// `U32` `[E, N, K*W/256]` pre-repacked trellis words.
    pub words: Tensor,
    /// `F32` `[E, N]` effective row scales.
    pub rscale: Tensor,
    /// `U32` input sign words: 2D `[K/rot_in, rot_in/32]` when `shared_isign`, else 3D `[E, K/rot_in, rot_in/32]`.
    pub isign: Option<Tensor>,
    /// `U32` `[E, N/rot_out, rot_out/32]` output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// `true` when one 2D `isign` is shared across all `E` experts (e.g. `gate_up_proj`).
    pub shared_isign: bool,
    /// 32-byte `blake3` digest of `isign` bytes for safe switch-linear row fusion.
    pub isign_digest: [u8; 32],
}

impl TrellisSwitchLinear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.words);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }
}

/// Heterogeneous stacked `MoE` trellis projection where individual experts may use different FITQ
/// codes (`t2`..`t6`, FITQ §8.2 `--quality max`).
pub struct TrellisMixedSwitchLinear {
    /// Number of routed experts `E`.
    pub num_experts: usize,
    /// Per-expert output feature dimension `N`.
    pub out_features: usize,
    /// Per-expert input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`).
    pub rot_out: u16,
    /// Per-expert FITQ code (`len == num_experts`).
    pub expert_codes: Vec<TrellisCode>,
    /// Prefix-sum offsets in `u32` elements into `words` (`len == num_experts + 1`).
    pub word_offsets: Vec<u64>,
    /// Flat `U32` slab holding repacked words for all `E` experts contiguously.
    pub words: Tensor,
    /// `F32` `[E, N]` effective row scales.
    pub rscale: Tensor,
    /// `U32` input sign words (2D shared or 3D per-expert).
    pub isign: Option<Tensor>,
    /// `U32` `[E, N/rot_out, rot_out/32]` output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// `true` when `isign` is 2D shared across all experts.
    pub shared_isign: bool,
}

impl TrellisMixedSwitchLinear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.words);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }
}
