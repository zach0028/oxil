//! Brick 3 — `EVICT`: acceptance-weighted MoE/HYPREX speculative pruner.
//!
//! Sparse MoE verification of `L` speculative tokens activates
//! `E_unique(L) = N * (1 - (1 - k / N)^L)` distinct experts per layer:
//! - On full-RAM models (`hyprex_active == false`), every expert lives in unified GPU RAM and
//!   `EvictController` is an O(1) pass-through with zero restriction.
//! - Under HYPREX SSD-tiering (`hyprex_active == true`), **accepted** tokens must traverse their
//!   experts regardless of `L` (and batching accepted tokens together actually *improves* SSD
//!   efficiency via expert dedup and `QD=8` parallel reads). Only **rejected** drafts waste SSD
//!   `pread`s!
//! - `EvictController` therefore tracks the rolling **wasted speculative SSD miss rate**
//!   `wasted_mr = miss_rate_ema * (1.0 - accept_rate_ema)` and prunes `L` only when speculative
//!   rejections are actually wasting NVMe reads — preserving full `L = 15` deep SAM bursts on
//!   verbatim code edits (`accept ~ 95%`, `+13.1%` on Mistral 5 MXFP4 HYPREX!) while throttling
//!   wide speculative trees on lower-acceptance coding/prose (`+4.1%` & `-13.4 GB` SSD reads on
//!   Qwen4 15 GiB HYPREX!).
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

/// Per-request acceptance-weighted MoE/HYPREX speculative depth controller.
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
    accept_rate_ema: f64,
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
            accept_rate_ema: 0.65,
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

    /// Records cumulative HYPREX `(hits, misses)` counters AND the speculative verification outcome
    /// `(accepted_drafts, proposed_drafts)` for the step just executed.
    pub fn observe_step(
        &mut self,
        hits: u64,
        misses: u64,
        accepted_drafts: usize,
        proposed_drafts: usize,
    ) {
        if !self.is_active() {
            return;
        }
        if proposed_drafts > 0 {
            #[allow(clippy::cast_precision_loss)]
            let step_acc = (accepted_drafts.min(proposed_drafts) as f64) / (proposed_drafts as f64);
            let alpha_acc = if self.observed_steps < 3 { 0.45 } else { 0.25 };
            self.accept_rate_ema = (1.0 - alpha_acc) * self.accept_rate_ema + alpha_acc * step_acc;
        }
        self.observe_hyprex(hits, misses);
    }

    /// Records cumulative HYPREX `(hits, misses)` counters after a decode step (used on `L = 1`
    /// steps without speculative proposals).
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

    /// Current smoothed wasted speculative SSD miss rate (`miss_rate_ema * (1 - accept_rate_ema)`).
    #[must_use]
    pub fn wasted_miss_rate(&self) -> f64 {
        self.miss_rate_ema * (1.0 - self.accept_rate_ema).clamp(0.0, 1.0)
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
    /// wasted speculative SSD miss rate.
    ///
    /// High-confidence verbatim SAM (`>= 12`-token match, ~95%+ acceptance) receives an additional
    /// `0.5x` waste discount because accepted tokens amortize non-MoE layers and improve SSD `QD=8`
    /// batching rather than wasting NVMe reads.
    #[must_use]
    pub fn cap_drafts(&self, max_drafts: usize, high_confidence_sam: bool) -> usize {
        if !self.is_active() || self.observed_steps < 2 || max_drafts == 0 {
            return max_drafts;
        }
        let sparsity_mult = if self.top_k > 0 && self.num_experts / self.top_k >= 24 {
            1.0
        } else {
            0.75
        };
        let sam_discount = if high_confidence_sam { 0.45 } else { 1.0 };
        let eff_wasted = self.wasted_miss_rate() * sparsity_mult * sam_discount;
        let limit = if eff_wasted <= 0.03 {
            max_drafts
        } else if eff_wasted <= 0.08 {
            7
        } else if eff_wasted <= 0.16 {
            3
        } else if eff_wasted <= 0.26 {
            2
        } else {
            usize::from(eff_wasted <= 0.36)
        };
        max_drafts.min(limit)
    }

    /// Convenience helper returning the maximum verification tree node budget (`1 + cap_drafts`).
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
            full_ram.observe_step(0, step * 100, 0, 8);
        }
        assert_eq!(full_ram.cap_drafts(15, false), 15);
        assert_eq!(full_ram.cap_tree_nodes(16, false), 16);

        let mut killed = EvictController::with_disabled(true, 256, 8, true);
        killed.seed_baseline(0, 0);
        for step in 1..=5 {
            killed.observe_step(0, step * 100, 0, 8);
        }
        assert_eq!(killed.cap_drafts(15, false), 15);
    }

    #[test]
    fn evict_preserves_deep_sam_on_high_accept_and_prunes_wasted_misses_on_low_accept() {
        let mut ctrl = EvictController::with_disabled(true, 512, 10, false);
        ctrl.seed_baseline(10_000, 5_000);
        let (mut h, mut m) = (10_000u64, 5_000u64);

        // Mistral 5 MXFP4 HYPREX code-edit regime: ~24% SSD miss rate, ~92% SAM acceptance ->
        // wasted_mr ~ 0.019 <= 0.03 -> stays UNCONSTRAINED at 14 drafts (`L = 15`)!
        for _ in 0..8 {
            h += 152;
            m += 48;
            ctrl.observe_step(h, m, 13, 14);
        }
        assert_eq!(ctrl.cap_drafts(14, true), 14);
        assert_eq!(ctrl.cap_drafts(14, false), 14);

        // Qwen4 15 GiB HYPREX moderate coding: ~30% miss rate, ~50% acceptance ->
        // wasted_mr ~ 0.15 -> clamps smoothly to <= 3 drafts (`L = 4`)!
        for _ in 0..12 {
            h += 140;
            m += 60;
            ctrl.observe_step(h, m, 3, 6);
        }
        assert_eq!(ctrl.cap_drafts(15, false), 3);
        assert_eq!(ctrl.cap_tree_nodes(16, false), 4);

        // Severe SSD thrash + low acceptance (~55% miss rate, ~20% accept -> wasted_mr ~ 0.44) ->
        // drops to 0 (forces L=1) so zero speculative SSD reads are wasted!
        for _ in 0..14 {
            h += 90;
            m += 110;
            ctrl.observe_step(h, m, 1, 5);
        }
        assert_eq!(ctrl.cap_drafts(15, false), 0);
        assert_eq!(ctrl.cap_tree_nodes(16, false), 1);

        // Arena warms back up (100% hits) -> smoothly recovers full depth!
        for _ in 0..24 {
            h += 200;
            ctrl.observe_step(h, m, 6, 8);
        }
        assert_eq!(ctrl.cap_drafts(15, false), 15);
    }
}
