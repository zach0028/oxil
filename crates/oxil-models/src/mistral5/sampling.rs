//! Deterministic `SplitMix64` PRNG and exact `top_k` / `min_p` / `top_p` / MTP rejection sampling
//! for Mistral 5 (`NemoChonk`).

use crate::mistral5::Mistral5SampleParams;

/// Deterministic `SplitMix64` PRNG preserved across single-stream and continuous-batching transitions.
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Creates a new `SplitMix64` generator seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

fn filtered_probs(logits: &[f32], sample: Mistral5SampleParams) -> Vec<(u32, f32)> {
    let inv_t = 1.0 / sample.temperature.max(1e-6);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }
    let log_cut = if sample.min_p > 0.0 {
        sample.min_p.ln()
    } else {
        -16.0
    };
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(128);
    let mut sum_exp = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let s = (v - max_l) * inv_t;
        let e = s.exp();
        sum_exp += e;
        if s >= log_cut {
            cands.push((u32::try_from(i).unwrap_or(0), e));
        }
    }
    if cands.is_empty() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return vec![(u32::try_from(best_i).unwrap_or(0), 1.0)];
    }
    let inv_sum = 1.0 / sum_exp.max(1e-30);
    for (_, p) in &mut cands {
        *p *= inv_sum;
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if sample.top_k > 0 && cands.len() > sample.top_k {
        cands.truncate(sample.top_k);
    }
    if sample.min_p > 0.0 {
        let p_max = cands[0].1;
        let thresh = p_max * sample.min_p;
        cands.retain(|&(_, p)| p >= thresh);
        if cands.is_empty() {
            return vec![(0, 1.0)];
        }
    }
    if sample.top_p < 1.0 {
        let mut acc = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            acc += p;
            keep += 1;
            if acc >= sample.top_p {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let renorm: f32 = cands.iter().map(|&(_, p)| p).sum();
    let inv_r = 1.0 / renorm.max(1e-30);
    for (_, p) in &mut cands {
        *p *= inv_r;
    }
    cands
}

pub(crate) fn sample_from_logits(
    logits: &[f32],
    sample: Mistral5SampleParams,
    rng: &mut SplitMix64,
) -> u32 {
    let probs = filtered_probs(logits, sample);
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if u <= acc {
            return id;
        }
    }
    probs.first().map_or(0, |&(id, _)| id)
}

/// Exact zero-bias rejection sampling for deterministic MTP draft `cand`:
/// accepts with probability `p_target(cand)`, else samples from `p_target(x | x != cand)`.
pub(crate) fn verify_sampled_draft(
    logits: &[f32],
    cand: u32,
    sample: Mistral5SampleParams,
    rng: &mut SplitMix64,
) -> Result<(), u32> {
    let probs = filtered_probs(logits, sample);
    let p_cand = probs
        .iter()
        .find(|&&(id, _)| id == cand)
        .map_or(0.0f32, |&(_, p)| p);
    if rng.next_f32() < p_cand {
        return Ok(());
    }
    let rem_mass = (1.0 - p_cand).max(0.0);
    if rem_mass <= 1e-7 {
        return Ok(());
    }
    let target = rng.next_f32() * rem_mass;
    let mut acc = 0.0f32;
    let mut fallback = probs.first().map_or(cand, |&(id, _)| id);
    for &(id, p) in &probs {
        if id == cand {
            continue;
        }
        fallback = id;
        acc += p;
        if target <= acc {
            return Err(id);
        }
    }
    Err(fallback)
}
