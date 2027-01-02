//! Brick 2 — Deep `SAM` (`8..15` tokens), hybrid `MTP + SAM` extension, and lossless Inkling 2
//! prompt-copy speculative controller.
//!
//! Pure-Rust policy layer shared across engines:
//! - **Mistral 5 (`DeepSamGovernor`)**: unlocks deep `8..15`-token lossless verification on strong
//!   verbatim prompt/output matches (`match_len >= 8` -> `7` drafts / `T = 8`, `match_len >= 12`
//!   -> `14` drafts / `T = 15` inside Mistral 5's `T <= 15` fast decode/FITQ/Mode-A boundary!),
//!   while keeping short `6..=7`-token matches on the zero-overhead `T <= 4` concurrent path and
//!   appending verbatim SAM continuations onto MTP drafts (`MTP + SAM` hybrid) when the MTP prefix
//!   completes a `>= 8`-token suffix match.
//! - **Inkling 2 (`InklingSamController`)**: 100% `0-ULP` lossless greedy SAM lookup with an online
//!   wall-clock speed guard (`sam_ms_per_tok < l1_ms * 0.95`) so eager multi-token verify never
//!   regresses against the compiled `L = 1` `DecodeRunner`.
//!
//! Env flags for A/B benchmarking:
//! - `OXIL_NO_DEEP_SAM=1`: reverts Mistral 5 SAM to legacy `v0.3.13` `max_props = 3` (no deep SAM,
//!   no hybrid MTP+SAM).
//! - `OXIL_INKLING_SAM=1`: opts into experimental 0-ULP Inkling 2 SAM decode (off by default until
//!   Inkling 2 gains a compiled multi-token `L > 1` + direct multi-row `lm_head` path, as eager
//!   `L > 1` measured 33.9 vs 41.2 tok/s on M1 Max).

use std::sync::OnceLock;

use crate::boost::evict::EvictController;
use crate::qwen4::prompt_lookup::SuffixLookup;

/// Maximum trailing prompt tokens seeded into Mistral 5's online `SAM` prompt-copy drafter.
pub(crate) const M5_SAM_MAX_SEED_TOKENS: usize = 131_072;

/// Returns `true` unless `OXIL_M5_SAM=0|false|off` disables Mistral 5 SAM lookup.
#[must_use]
pub(crate) fn m5_sam_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXIL_M5_SAM").map_or(true, |v| {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        })
    })
}

/// Seeds Mistral 5's online `SuffixLookup` automaton from the slot token history + `cur_tok`.
#[must_use]
pub(crate) fn seed_m5_sam(
    slot_tokens: &[u32],
    cur_tok: u32,
    max_tokens: usize,
) -> Option<SuffixLookup> {
    if !m5_sam_enabled() {
        return None;
    }
    let seed_start = slot_tokens.len().saturating_sub(M5_SAM_MAX_SEED_TOKENS);
    let seed = &slot_tokens[seed_start..];
    let mut s = SuffixLookup::with_capacity(seed.len() + max_tokens.min(4096) + 1);
    for &tok in seed {
        s.extend(tok);
    }
    s.extend(cur_tok);
    Some(s)
}

/// Maximum speculative verify sequence length (`1 + 14 = 15`) supported by Mistral 5's decode
/// fast-paths (`sk = 16`, `dedup T = 2..15`, FITQ `t_fitq_rot <= 15`, Mode-A HYPREX `T < 16`).
pub const M5_MAX_SPEC_VERIFY_LEN: usize = 15;
/// Maximum draft count (`14`, giving `T = 15`) for Mistral 5 deep SAM.
pub const M5_MAX_DEEP_SAM_DRAFTS: usize = M5_MAX_SPEC_VERIFY_LEN - 1;

/// Returns `true` when `OXIL_NO_DEEP_SAM=1|true|on` restores legacy 3-draft Mistral 5 SAM.
#[must_use]
pub fn deep_sam_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("OXIL_NO_DEEP_SAM").is_ok_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        })
    })
}

/// Returns `true` when `OXIL_INKLING_SAM=1|true|on` explicitly opts into Inkling 2 SAM decode.
#[must_use]
pub fn inkling_sam_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXIL_INKLING_SAM").is_ok_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        })
    })
}

/// Per-request adaptive deep-SAM governor (`3 -> 7 -> 14` drafts) for Mistral 5.
#[derive(Debug, Clone)]
pub struct DeepSamGovernor {
    deep_enabled: bool,
    max_drafts: usize,
    cooldown: usize,
    deep_cooldown: usize,
    ewma_accept: f64,
    attempts: usize,
    consec_full: u32,
}

impl DeepSamGovernor {
    /// Creates a new governor for Mistral 5 honoring `OXIL_NO_DEEP_SAM`.
    #[must_use]
    pub fn for_mistral5() -> Self {
        Self::with_config(!deep_sam_disabled(), M5_MAX_DEEP_SAM_DRAFTS)
    }

    /// Deterministic constructor for unit tests.
    #[must_use]
    pub const fn with_config(deep_enabled: bool, max_drafts: usize) -> Self {
        Self {
            deep_enabled,
            max_drafts,
            cooldown: 0,
            deep_cooldown: 0,
            ewma_accept: 3.0,
            attempts: 0,
            consec_full: 0,
        }
    }

    /// Returns `true` when deep (`> 3` drafts) and hybrid `MTP + SAM` extensions are active.
    #[must_use]
    pub const fn deep_enabled(&self) -> bool {
        self.deep_enabled
    }

    /// Attempts to propose a zero-GPU-cost SAM continuation from `sam`, scaling depth across
    /// `3 -> 7 -> 14` drafts based on match strength, sampling mode, and the `EVICT` HYPREX cap.
    #[must_use]
    pub(crate) fn try_propose(
        &mut self,
        sam: &mut SuffixLookup,
        remaining_after_cur: usize,
        stochastic: bool,
        evict_max_drafts: usize,
    ) -> Option<Vec<u32>> {
        let hard_cap = remaining_after_cur.min(evict_max_drafts);
        if hard_cap == 0 {
            return None;
        }
        if !self.deep_enabled {
            return sam.try_propose_short(3.min(hard_cap));
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let match_len = sam.match_len();
        let min_req = if self.attempts >= 2 && self.ewma_accept < 1.8 {
            8
        } else {
            6
        };
        if match_len < min_req {
            return None;
        }

        let allow_deep = if self.deep_cooldown > 0 {
            self.deep_cooldown -= 1;
            false
        } else {
            true
        };

        let target = if !allow_deep {
            3
        } else if stochastic {
            if match_len >= 12 && (self.attempts < 2 || self.ewma_accept >= 3.5) {
                self.max_drafts
            } else if match_len >= 8 && (self.attempts < 2 || self.ewma_accept >= 2.2) {
                7.min(self.max_drafts)
            } else {
                3
            }
        } else if match_len >= 12 || (match_len >= 8 && self.consec_full >= 1) {
            self.max_drafts
        } else if match_len >= 8 {
            7.min(self.max_drafts)
        } else {
            3
        };

        let cap = target.min(hard_cap).min(self.max_drafts);
        let (_, toks) = sam.peek_u32(cap)?;
        let min_avail = cap.min(2);
        if toks.len() < min_avail {
            return None;
        }
        Some(toks)
    }

    /// Hybrid `MTP + SAM`: given a neural MTP draft prefix (e.g. `1..=3` tokens), walks `sam`
    /// read-only without mutating the automaton. If the MTP prefix completes a strong verbatim
    /// `>= 8`-token match (greedy) or `>= 10`-token match (stochastic), appends exact SAM tail
    /// tokens up to `min(max_drafts, remaining_after_cur, evict_max_drafts)`.
    ///
    /// Returns the number of SAM extension tokens appended to `drafts`.
    pub(crate) fn try_extend_mtp_with_sam(
        &self,
        sam: &SuffixLookup,
        drafts: &mut Vec<u32>,
        remaining_after_cur: usize,
        stochastic: bool,
        evict_max_drafts: usize,
    ) -> usize {
        if !self.deep_enabled || self.cooldown > 0 || self.deep_cooldown > 0 || drafts.is_empty() {
            return 0;
        }
        let total_cap = remaining_after_cur
            .min(evict_max_drafts)
            .min(self.max_drafts);
        if total_cap <= drafts.len() {
            return 0;
        }
        let max_ext = total_cap - drafts.len();
        let Some((matched_len, ext)) = sam.walk_continuation(drafts, max_ext) else {
            return 0;
        };
        let req_len = if stochastic { 10 } else { 8 };
        if matched_len < req_len || ext.len() < 2 {
            return 0;
        }
        // Keep extension bounded to `<= 4` on `8..11` matches and full `max_ext` on `>= 12`.
        let take = if matched_len >= 12 {
            ext.len()
        } else {
            ext.len().min(4)
        };
        drafts.extend_from_slice(&ext[..take]);
        take
    }

    /// Convenience wrapper for Mistral 5 that queries `evict` for the live HYPREX cap and
    /// proposes `3..=14` drafts when `sam` has a strong suffix match.
    #[must_use]
    pub(crate) fn propose_m5_sam(
        &mut self,
        sam: &mut Option<SuffixLookup>,
        rem_after: usize,
        stochastic: bool,
        evict: &EvictController,
    ) -> Option<Vec<u32>> {
        let s = sam.as_mut()?;
        let cap = evict.cap_drafts(M5_MAX_DEEP_SAM_DRAFTS, s.match_len() >= 12);
        self.try_propose(s, rem_after, stochastic, cap)
    }

    /// Convenience wrapper for Mistral 5 hybrid `MTP + SAM` extension with `evict` gating.
    pub(crate) fn extend_m5_mtp(
        &self,
        sam: Option<&SuffixLookup>,
        drafts: &mut Vec<u32>,
        rem_after: usize,
        stochastic: bool,
        evict: &EvictController,
    ) -> usize {
        let Some(s) = sam else {
            return 0;
        };
        let cap = evict.cap_drafts(M5_MAX_DEEP_SAM_DRAFTS, true);
        self.try_extend_mtp_with_sam(s, drafts, rem_after, stochastic, cap)
    }

    /// Builds an [`EvictController`] seeded from an optional `M5HyprexStats` snapshot.
    #[must_use]
    pub(crate) fn new_m5_evict(
        hyprex_stats: Option<(bool, u64, u64)>,
        num_experts: usize,
        top_k: usize,
    ) -> EvictController {
        let enabled = hyprex_stats.is_some_and(|(e, _, _)| e);
        let mut ctrl = EvictController::new(enabled, num_experts, top_k);
        if let Some((true, hits, misses)) = hyprex_stats {
            ctrl.seed_baseline(hits, misses);
        }
        ctrl
    }

    /// Updates adaptive deep-SAM statistics and backoff cooldowns after verification.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn observe(
        &mut self,
        sam: &mut SuffixLookup,
        accepted: usize,
        proposed: usize,
        stochastic: bool,
    ) {
        if !self.deep_enabled {
            sam.observe_outcome_short(accepted, proposed, stochastic);
            return;
        }
        self.attempts += 1;
        let acc_f = accepted as f64;
        self.ewma_accept = if self.attempts == 1 {
            acc_f
        } else {
            0.7 * self.ewma_accept + 0.3 * acc_f
        };
        if proposed >= 3 && accepted == proposed {
            self.consec_full = self.consec_full.saturating_add(1);
        } else {
            self.consec_full = 0;
        }
        if proposed >= 2 && accepted == 0 {
            self.cooldown = if stochastic { 4 } else { 2 };
            self.deep_cooldown = 4;
        } else if proposed > 3 && accepted < 3 {
            // Deep verify didn't pay off over `T <= 4`: drop back to short SAM for 4 attempts.
            self.deep_cooldown = 4;
        } else if stochastic && proposed >= 3 && accepted < 2 {
            self.cooldown = 2;
        }
    }
}

/// Lossless (`0-ULP`) greedy SAM controller for Inkling 2 with an online wall-clock guard.
///
/// Inkling 2 runs `L = 1` through a compiled `DecodeRunner` and `L > 1` through eager
/// `layer_forward` (plus `snapshot()`/`restore()` replay on partial accepts). This controller
/// measures the actual `L = 1` latency and disables SAM for the remainder of the request if
/// multi-token eager verify fails to beat `L = 1` wall-clock ms/token — guaranteeing zero
/// regressions while unlocking multi-token bursts on verbatim code/text copies.
pub struct InklingSamController {
    enabled: bool,
    sam: SuffixLookup,
    l1_ms_ema: f64,
    l1_samples: u32,
    sam_ms_per_tok_ema: f64,
    sam_samples: u32,
    cooldown: usize,
    disabled_by_speed_guard: bool,
}

impl InklingSamController {
    /// Seeds a lossless SAM controller from the prompt tail and first generated token.
    /// Opt-in via `OXIL_INKLING_SAM=1` until Inkling 2 has a compiled `L > 1` verify kernel.
    #[must_use]
    pub fn new(prompt_ids: &[u32], first_tok: u32, max_tokens: usize, greedy: bool) -> Self {
        Self::with_enabled(
            prompt_ids,
            first_tok,
            max_tokens,
            greedy && inkling_sam_enabled(),
        )
    }

    /// Deterministic constructor for unit tests.
    #[must_use]
    pub fn with_enabled(
        prompt_ids: &[u32],
        first_tok: u32,
        max_tokens: usize,
        enabled: bool,
    ) -> Self {
        let sam = if enabled {
            let seed_start = prompt_ids.len().saturating_sub(65_536);
            let seed = &prompt_ids[seed_start..];
            let mut s = SuffixLookup::with_capacity(seed.len() + max_tokens.min(4_096) + 1);
            for &t in seed {
                s.extend(t);
            }
            s.extend(first_tok);
            s
        } else {
            SuffixLookup::with_capacity(0)
        };
        Self {
            enabled,
            sam,
            l1_ms_ema: 0.0,
            l1_samples: 0,
            sam_ms_per_tok_ema: 0.0,
            sam_samples: 0,
            cooldown: 0,
            disabled_by_speed_guard: false,
        }
    }

    /// Returns `true` when Inkling SAM is currently active and passed the speed guard.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.enabled && !self.disabled_by_speed_guard
    }

    /// Records a committed token in the online suffix automaton.
    pub fn observe_token(&mut self, tok: u32) {
        if self.enabled && !self.disabled_by_speed_guard {
            self.sam.extend(tok);
        }
    }

    /// Records wall-clock latency (ms) of a baseline `L = 1` decode step.
    pub fn observe_l1_ms(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.05 || ms > 5_000.0 {
            return;
        }
        self.l1_ms_ema = if self.l1_samples == 0 {
            ms
        } else {
            0.75 * self.l1_ms_ema + 0.25 * ms
        };
        self.l1_samples = self.l1_samples.saturating_add(1);
    }

    /// Proposes `4..=12` verbatim continuation tokens when `l1_samples >= 2` (baseline calibrated)
    /// and a high-confidence `>= 8`-token suffix match is present.
    #[must_use]
    pub fn try_propose(&mut self, remaining_after_cur: usize) -> Option<Vec<u32>> {
        if !self.is_active() || self.l1_samples < 2 || remaining_after_cur < 4 {
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let match_len = self.sam.match_len();
        if match_len < 8 {
            return None;
        }
        let target = if match_len >= 12 { 12 } else { 7 };
        let cap = target.min(remaining_after_cur);
        let (_, toks) = self.sam.peek_u32(cap)?;
        if toks.len() < 4 {
            return None;
        }
        Some(toks)
    }

    /// Updates wall-clock efficiency after an Inkling SAM verify (+ optional replay) step.
    /// Automatically disables SAM for the rest of the request if eager `L > 1` is slower per
    /// emitted token than compiled `L = 1` `DecodeRunner`.
    #[allow(clippy::cast_precision_loss)]
    pub fn observe_sam_step(
        &mut self,
        accepted_drafts: usize,
        proposed: usize,
        total_step_ms: f64,
    ) {
        let emitted = (accepted_drafts + 1).max(1) as f64;
        if total_step_ms.is_finite() && total_step_ms > 0.05 {
            let ms_per_tok = total_step_ms / emitted;
            self.sam_ms_per_tok_ema = if self.sam_samples == 0 {
                ms_per_tok
            } else {
                0.60 * self.sam_ms_per_tok_ema + 0.40 * ms_per_tok
            };
            self.sam_samples = self.sam_samples.saturating_add(1);
            // If even a full/high-accept step is slower per token than compiled L=1, shut off SAM
            // immediately for this request (hardware-adaptive zero-regression safety net!).
            if self.l1_samples >= 2
                && ((accepted_drafts * 2 >= proposed && ms_per_tok >= self.l1_ms_ema * 0.98)
                    || (self.sam_samples >= 2 && self.sam_ms_per_tok_ema >= self.l1_ms_ema * 0.95))
            {
                self.disabled_by_speed_guard = true;
                return;
            }
        }
        if accepted_drafts < 2 {
            self.cooldown = 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed_sam(tokens: &[u32]) -> SuffixLookup {
        let mut s = SuffixLookup::with_capacity(tokens.len() + 32);
        for &t in tokens {
            s.extend(t);
        }
        s
    }

    #[test]
    fn deep_sam_scales_3_7_14_and_respects_evict_cap() {
        let mut prompt: Vec<u32> = (1..=12).collect();
        prompt.extend(101..=120);
        prompt.extend([999, 998]);
        // 6-token match `[7..=12]` -> stays at short 3 drafts (`T = 4` concurrent path).
        prompt.extend(7..=12);
        let mut sam = seed_sam(&prompt);
        let mut gov = DeepSamGovernor::with_config(true, M5_MAX_DEEP_SAM_DRAFTS);

        let p6 = gov.try_propose(&mut sam, 64, false, 14);
        assert_eq!(p6.as_ref().map(Vec::len), Some(3));

        // 8-token match `[5..=12]` -> scales to 7 drafts (`T = 8`).
        sam.extend(997);
        for t in 5..=12 {
            sam.extend(t);
        }
        let p8 = gov.try_propose(&mut sam, 64, false, 14);
        assert_eq!(p8.as_ref().map(Vec::len), Some(7));

        // 12-token match `[1..=12]` -> scales to full 14 drafts (`T = 15`).
        sam.extend(996);
        for t in 1..=12 {
            sam.extend(t);
        }
        let p12 = gov.try_propose(&mut sam, 64, false, 14);
        assert_eq!(p12.as_ref().map(Vec::len), Some(14));
        assert_eq!(p12.as_ref().map(|v| (v[0], v[13])), Some((101, 114)));

        // EVICT cap = 3 smoothly clamps even a 12-token match down to 3 drafts.
        let p_evict = gov.try_propose(&mut sam, 64, false, 3);
        assert_eq!(p_evict.as_ref().map(Vec::len), Some(3));

        // Legacy mode (`deep_enabled = false`) always stays capped at 3 drafts.
        let mut legacy = DeepSamGovernor::with_config(false, M5_MAX_DEEP_SAM_DRAFTS);
        let p_leg = legacy.try_propose(&mut sam, 64, false, 14);
        assert_eq!(p_leg.as_ref().map(Vec::len), Some(3));
    }

    #[test]
    fn hybrid_mtp_plus_sam_extends_mtp_prefix_without_mutating_sam() {
        let mut prompt: Vec<u32> = (1..=12).collect();
        prompt.extend(201..=215);
        prompt.extend([999, 998]);
        // Only 5-token trailing match `[5..=9]` -> standalone SAM stays silent (< 6).
        prompt.extend(5..=9);
        let mut sam = seed_sam(&prompt);
        let mut gov = DeepSamGovernor::with_config(true, M5_MAX_DEEP_SAM_DRAFTS);
        assert!(gov.try_propose(&mut sam, 64, false, 14).is_none());

        // MTP drafts `[10, 11, 12]`, completing the 8-token match `[5..=12]`!
        let mut mtp_drafts = vec![10, 11, 12];
        let added = gov.try_extend_mtp_with_sam(&sam, &mut mtp_drafts, 64, false, 14);
        assert_eq!(added, 4);
        assert_eq!(mtp_drafts, vec![10, 11, 12, 201, 202, 203, 204]);
        // Automaton must NOT have been mutated by read-only walk.
        assert_eq!(sam.match_len(), 5);
    }

    #[test]
    fn inkling_sam_controller_proposes_after_l1_calibration_and_guards_wall_clock() {
        let mut prompt: Vec<u32> = (1..=12).collect();
        prompt.extend(301..=315);
        prompt.extend([888, 887]);
        prompt.extend(1..=11);
        // `first_tok = 12` completes a 12-token exact match!
        let mut ctrl = InklingSamController::with_enabled(&prompt, 12, 128, true);

        // Before 2 L=1 calibration samples, stays silent.
        assert!(ctrl.try_propose(64).is_none());
        ctrl.observe_l1_ms(10.0);
        assert!(ctrl.try_propose(64).is_none());
        ctrl.observe_l1_ms(10.0);

        // Calibrated: proposes 12 verbatim tokens `[301..=312]`.
        let prop = ctrl.try_propose(64);
        assert_eq!(prop.as_ref().map(Vec::len), Some(12));

        // Fast step (25 ms for 13 emitted tokens = 1.9 ms/tok << 10 ms/tok L1) stays active!
        ctrl.observe_sam_step(12, 12, 25.0);
        assert!(ctrl.is_active());

        // Slow step (130 ms for 13 tokens = 10.0 ms/tok >= 9.8 ms/tok) triggers speed guard!
        ctrl.observe_sam_step(12, 12, 130.0);
        assert!(!ctrl.is_active());
        assert!(ctrl.try_propose(64).is_none());
    }
}
