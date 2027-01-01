//! Brick 3 — `EVICT`: MoE unique-expert cost and HYPREX SSD miss-rate speculative pruner.
//!
//! Sparse MoE verification of `L` speculative tokens activates
//! `E_unique(L) = N * (1 - (1 - k / N)^L)` distinct experts per layer:
//! - On full-RAM models (`hyprex_active == false`), every expert lives in unified GPU RAM and
//!   `EvictController` is an O(1) pass-through with zero restriction.
//! - Under HYPREX SSD-tiering (`hyprex_active == true`), each extra unique expert that misses the
//!   GPU LRU arena triggers an NVMe `pread` across every tiered layer. `EvictController` observes
//!   rolling per-step `(hits, misses)` deltas and smoothly clamps speculative depth `L` when the
//!   rolling SSD miss rate climbs, preventing speculative SSD thrashing while preserving full
//!   depth whenever the active expert working set is arena-hot (`miss_rate <= 2%`).
//!
//! Env kill-switch for A/B benchmarking:
//! - `OXIL_NO_EVICT=1`: disables EVICT pruning (always returns unconstrained `max_drafts`).

use std::sync::OnceLock;

/// Returns `true` when `OXIL_NO_EVICT=1|true|on` disables EVICT pruning for A/B tests.
#[must_use]
pub fn evict_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("OXIL_NO_EVICT").is_ok_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        })
    })
}

/// Expected number of distinct MoE experts activated by a batch/verify pass of `tokens` tokens
/// under uniform top-`top_k` routing over `num_experts` total experts.
#[must_use]
pub fn expected_unique_experts(num_experts: usize, top_k: usize, tokens: usize) -> f64 {
    if num_experts == 0 || top_k == 0 || tokens == 0 {
        return 0.0;
    }
    if top_k >= num_experts {
        #[allow(clippy::cast_precision_loss)]
        return num_experts as f64;
    }
    #[allow(clippy::cast_precision_loss)]
    let n = num_experts as f64;
    #[allow(clippy::cast_precision_loss)]
    let k = top_k as f64;
    let p_miss_one = (1.0 - k / n).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let pow = p_miss_one.powi(tokens.min(i32::MAX as usize) as i32);
    n * (1.0 - pow)
}

/// Per-request MoE/HYPREX-aware speculative depth controller.
#[derive(Debug, Clone)]
pub struct EvictController {
    active: bool,
    disabled: bool,
    num_experts: usize,
    top_k: usize,
    prev_hits: u64,
    prev_misses: u64,
    has_baseline: bool,
    miss_rate_ema: f64,
    observed_steps: u32,
}

impl EvictController {
    /// Creates a controller tied to the engine's HYPREX state and MoE routing geometry.
    #[must_use]
    pub fn new(hyprex_active: bool, num_experts: usize, top_k: usize) -> Self {
        Self::with_disabled(hyprex_active, num_experts, top_k, evict_disabled())
    }

    /// Deterministic constructor for unit tests (bypasses process env cache).
    #[must_use]
    pub const fn with_disabled(
        hyprex_active: bool,
        num_experts: usize,
        top_k: usize,
        disabled: bool,
    ) -> Self {
        Self {
            active: hyprex_active,
            disabled,
            num_experts,
            top_k,
            prev_hits: 0,
            prev_misses: 0,
            has_baseline: false,
            miss_rate_ema: 0.0,
            observed_steps: 0,
        }
    }

    /// Returns `true` when HYPREX monitoring is enabled (i.e. HYPREX is active and not killed).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active && !self.disabled
    }

    /// Seeds the cumulative HYPREX counters before the first decode step so prefill misses do not
    /// skew decode's initial miss-rate estimate.
    pub const fn seed_baseline(&mut self, hits: u64, misses: u64) {
        self.prev_hits = hits;
        self.prev_misses = misses;
        self.has_baseline = true;
    }

    /// Records cumulative HYPREX `(hits, misses)` counters after a decode verify step.
    pub fn observe_hyprex(&mut self, hits: u64, misses: u64) {
        if !self.is_active() {
            return;
        }
        if !self.has_baseline {
            self.seed_baseline(hits, misses);
            return;
        }
        let d_hits = hits.saturating_sub(self.prev_hits);
        let d_misses = misses.saturating_sub(self.prev_misses);
        self.prev_hits = hits;
        self.prev_misses = misses;
        let total = d_hits.saturating_add(d_misses);
        if total == 0 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let step_mr = (d_misses as f64) / (total as f64);
        let alpha = if self.observed_steps < 3 { 0.45 } else { 0.25 };
        self.miss_rate_ema = if self.observed_steps == 0 {
            step_mr
        } else {
            (1.0 - alpha) * self.miss_rate_ema + alpha * step_mr
        };
        self.observed_steps = self.observed_steps.saturating_add(1);
    }

    /// Current smoothed HYPREX SSD miss rate in `[0.0, 1.0]`.
    #[must_use]
    pub const fn miss_rate_ema(&self) -> f64 {
        self.miss_rate_ema
    }

    /// Expected extra unique MoE experts activated by verifying `1 + drafts` tokens vs `L = 1`.
    #[must_use]
    pub fn extra_unique_experts(&self, drafts: usize) -> f64 {
        if drafts == 0 {
            return 0.0;
        }
        let u_spec = expected_unique_experts(self.num_experts, self.top_k, 1 + drafts);
        let u_base = expected_unique_experts(self.num_experts, self.top_k, 1);
        (u_spec - u_base).max(0.0)
    }

    /// Returns the maximum permitted speculative draft count (`0..=max_drafts`) given the current
    /// HYPREX SSD miss rate.
    ///
    /// When `high_confidence_sam` is `true` (verbatim `>= 12`-token SAM match with ~95%+ acceptance),
    /// thresholds shift by `+0.05` so high-yield verbatim bursts keep deeper windows while still
    /// throttling under severe SSD thrash.
    #[must_use]
    pub fn cap_drafts(&self, max_drafts: usize, high_confidence_sam: bool) -> usize {
        if !self.is_active() || self.observed_steps < 2 || max_drafts == 0 {
            return max_drafts;
        }
        let grace = if high_confidence_sam { 0.05 } else { 0.0 };
        let mr = (self.miss_rate_ema - grace).max(0.0);
        // Scale sensitivity slightly for higher-sparsity MoE pools (`N / k >= 32`, e.g. Qwen4
        // 256/8 = 32 or Mistral 5 512/8 = 64) where L=8 activates ~7x more unique experts.
        let sparsity_mult = if self.top_k > 0 && self.num_experts / self.top_k >= 24 {
            1.0
        } else {
            0.75
        };
        let eff_mr = mr * sparsity_mult;
        let limit = if eff_mr <= 0.02 {
            max_drafts
        } else if eff_mr <= 0.08 {
            7
        } else if eff_mr <= 0.18 {
            3
        } else if eff_mr <= 0.32 {
            2
        } else if eff_mr <= 0.45 {
            1
        } else {
            0
        };
        max_drafts.min(limit)
    }

    /// Convenience helper returning the maximum verification tree node budget (`1 + cap_drafts`,
    /// bounded to `2..=max_nodes` unless severe thrashing drops drafts to `0`).
    #[must_use]
    pub fn cap_tree_nodes(&self, max_nodes: usize, high_confidence_sam: bool) -> usize {
        if max_nodes <= 1 {
            return max_nodes;
        }
        let drafts = self.cap_drafts(max_nodes - 1, high_confidence_sam);
        1 + drafts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_expert_formula_matches_qwen4_and_mistral5_sparsity() {
        let u1 = expected_unique_experts(256, 8, 1);
        let u4 = expected_unique_experts(256, 8, 4);
        let u8 = expected_unique_experts(256, 8, 8);
        let u16 = expected_unique_experts(256, 8, 16);
        assert!((u1 - 8.0).abs() < 1e-6);
        assert!(
            u4 > 29.0 && u4 < 32.0,
            "expected ~30.5 unique experts at L=4, got {u4}"
        );
        assert!(
            u8 > 55.0 && u8 < 60.0,
            "expected ~57.4 unique experts at L=8, got {u8}"
        );
        assert!(
            u16 > 99.0 && u16 < 106.0,
            "expected ~102.0 unique experts at L=16, got {u16}"
        );
    }

    #[test]
    fn evict_is_passthrough_on_full_ram_and_when_disabled() {
        let mut full_ram = EvictController::with_disabled(false, 256, 8, false);
        full_ram.seed_baseline(0, 0);
        for step in 1..=5 {
            full_ram.observe_hyprex(0, step * 100);
        }
        assert_eq!(full_ram.cap_drafts(15, false), 15);
        assert_eq!(full_ram.cap_tree_nodes(16, false), 16);

        let mut killed = EvictController::with_disabled(true, 256, 8, true);
        killed.seed_baseline(0, 0);
        for step in 1..=5 {
            killed.observe_hyprex(0, step * 100);
        }
        assert_eq!(killed.cap_drafts(15, false), 15);
    }

    #[test]
    fn evict_shrinks_spec_depth_smoothly_under_hyprex_ssd_misses_and_recovers() {
        let mut ctrl = EvictController::with_disabled(true, 256, 8, false);
        // Seed post-prefill counters so prefill misses do not pollute decode step 0.
        ctrl.seed_baseline(10_000, 5_000);
        // Hot arena (< 1% miss rate) -> stays unconstrained at 15 drafts (L=16).
        ctrl.observe_hyprex(10_200, 5_001);
        ctrl.observe_hyprex(10_400, 5_002);
        assert_eq!(ctrl.cap_drafts(15, false), 15);
        assert_eq!(ctrl.cap_tree_nodes(16, false), 16);

        // Moderate SSD miss pressure (~15% miss rate) -> clamps to <= 3 drafts (L=4).
        let (mut h, mut m) = (10_400u64, 5_002u64);
        for _ in 0..8 {
            h += 170;
            m += 30;
            ctrl.observe_hyprex(h, m);
        }
        assert_eq!(ctrl.cap_drafts(15, false), 3);
        assert_eq!(ctrl.cap_tree_nodes(16, false), 4);
        // High-confidence verbatim SAM gets +5% grace (~10% eff -> still capped at 3).
        assert!(ctrl.cap_drafts(15, true) >= 3);

        // Severe SSD thrash (~55% miss rate) -> drops to 0 (forces L=1) so zero speculative SSD
        // reads are wasted!
        for _ in 0..10 {
            h += 90;
            m += 110;
            ctrl.observe_hyprex(h, m);
        }
        assert_eq!(ctrl.cap_drafts(15, false), 0);
        assert_eq!(ctrl.cap_tree_nodes(16, false), 1);

        // Arena warms back up (100% hits) -> smoothly recovers full depth!
        for _ in 0..20 {
            h += 200;
            ctrl.observe_hyprex(h, m);
        }
        assert_eq!(ctrl.cap_drafts(15, false), 15);
    }
}
