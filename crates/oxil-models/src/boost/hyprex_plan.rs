//! Boost Brick 1: Arena-first HYPREX MoE tiering planner and prefill chunk sizer (Issue #112).
//!
//! Fine-grained MoE checkpoints with many small experts (`Qwen4 35B-A3B`: `40` layers × `256`
//! experts × `~1.77 MiB`) follow a steep Zipfian activation curve across every layer. Pinning
//! `24` full layers wastes multi-GiB of RAM on cold tail experts in early layers while starving
//! the shared global arena on late layers (`33%` coverage -> heavy SSD thrashing).
//!
//! [`HyprexSplitStrategy::ArenaFirst`] instead puts the expert budget into the shared global
//! arena first, pinning at most `2` high-entropy early layers once the global arena achieves
//! `>= 62%` residency across tiered layers, and only pinning additional layers once arena
//! residency reaches `>= 78%`.

/// Allocation policy for dividing an MoE expert RAM budget between pinned layers and global arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HyprexSplitStrategy {
    /// Legacy Step 0B law (`>= 33%` arena floor per tiered layer, pin early layers first).
    /// Optimal for heavy-expert checkpoints like Mistral 5 (`512` experts, `~3.3 MiB/slot`).
    AsymmetricEarlyPin,
    /// Arena-first policy (Issue #112): favor shared global arena slots over pinned layers for
    /// fine-grained MoE checkpoints (`Qwen4 35B-A3B`, `256` experts, `~1.77 MiB/slot`).
    ArenaFirst,
}

/// Inputs describing an MoE checkpoint and its available expert RAM budget.
#[derive(Debug, Clone, Copy)]
pub struct HyprexPlanInput {
    /// Total MoE layers in the model.
    pub total_moe_layers: u32,
    /// Routed experts per MoE layer.
    pub experts_per_layer: u32,
    /// Aligned GPU byte size of one expert slot.
    pub expert_slot_bytes: u64,
    /// Total RAM budget available for MoE experts (pinned + global arena).
    pub total_expert_budget_bytes: u64,
    /// Split policy (`ArenaFirst` for Qwen4, `AsymmetricEarlyPin` for Mistral 5).
    pub strategy: HyprexSplitStrategy,
}

/// Computed HYPREX split between fully pinned early layers and SSD-tiered arena layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HyprexSplitResult {
    /// Number of early MoE layers (`0..pinned_layers`) kept 100% resident in RAM.
    pub pinned_layers: u32,
    /// Number of remaining MoE layers streamed via `HyprexArena`.
    pub tiered_layers: u32,
    /// Total expert cache slots allocated in the shared Tier-1 global arena.
    pub arena_slots: u32,
    /// Total bytes consumed by the Tier-1 global arena (`arena_slots * expert_slot_bytes`).
    pub arena_bytes: u64,
}

/// Maximum early layers pinned before the global arena reaches high (`>= 78%`) saturation.
pub const ARENA_FIRST_EARLY_PIN_CAP: u32 = 2;
/// Minimum per-tiered-layer arena coverage (%) required before pinning early layers `0..=1`.
pub const ARENA_FIRST_BASE_COV_PCT: u64 = 62;
/// Per-tiered-layer arena coverage (%) threshold above which surplus RAM pins extra layers.
pub const ARENA_FIRST_HIGH_COV_PCT: u64 = 78;

/// Direct Metal prefill chunk caps (`M`) for full-RAM vs HYPREX SSD-tiered execution.
pub const DIRECT_PREFILL_FULL_RAM_TIGHT_CHUNK: usize = 256;
/// Standard full-RAM Direct Metal prefill chunk cap (`>= 20 GiB` working set).
pub const DIRECT_PREFILL_FULL_RAM_CHUNK: usize = 512;
/// HYPREX SSD-tiered Direct Metal prefill chunk cap (`~148 MiB` bounded private scratch; cuts
/// SSD expert re-reads by `4x` vs `M = 256` on 24 GB Macs).
pub const DIRECT_PREFILL_HYPREX_CHUNK: usize = 1024;
/// Minimum GPU working set (`12 GiB`, covering 16 GB & 24 GB+ Macs) for `M = 1024` HYPREX prefill.
pub const HYPREX_LARGE_CHUNK_MIN_WS_BYTES: u64 = 12 * 1024 * 1024 * 1024;

/// Computes the deterministic HYPREX pinned-layer vs global-arena split.
///
/// Mirrors `hyprex_plan_asymmetric_split` and `hyprex_plan_arena_first_split` in `oxil_hyprex.mm`
/// bit-for-bit.
#[must_use]
pub fn plan_hyprex_split(input: HyprexPlanInput) -> HyprexSplitResult {
    let l = input.total_moe_layers;
    let e = u64::from(input.experts_per_layer);
    if l == 0 || e == 0 || input.expert_slot_bytes == 0 {
        return HyprexSplitResult::default();
    }
    let total_all = u64::from(l).saturating_mul(e);
    let total_slots = input.total_expert_budget_bytes / input.expert_slot_bytes;
    if total_slots >= total_all {
        return HyprexSplitResult {
            pinned_layers: l,
            tiered_layers: 0,
            arena_slots: 0,
            arena_bytes: 0,
        };
    }

    let pinned: u32 = match input.strategy {
        HyprexSplitStrategy::AsymmetricEarlyPin => {
            let min_per_tiered = if e > 1 {
                ((e * 33) / 100).clamp(1, e - 1)
            } else {
                0
            };
            let floor_all = u64::from(l).saturating_mul(min_per_tiered);
            if total_slots > floor_all && e > min_per_tiered {
                let p_raw = (total_slots - floor_all) / (e - min_per_tiered);
                u32::try_from(p_raw.min(u64::from(l - 1))).unwrap_or(l - 1)
            } else {
                0
            }
        }
        HyprexSplitStrategy::ArenaFirst => {
            let base_per_tiered = if e > 1 {
                ((e * ARENA_FIRST_BASE_COV_PCT) / 100).clamp(1, e - 1)
            } else {
                0
            };
            let high_per_tiered = if e > 1 {
                ((e * ARENA_FIRST_HIGH_COV_PCT) / 100).clamp(1, e - 1)
            } else {
                0
            };
            let mut p = 0u32;
            let early_cap = ARENA_FIRST_EARLY_PIN_CAP.min(l - 1);
            for cand in (1..=early_cap).rev() {
                let need = u64::from(cand)
                    .saturating_mul(e)
                    .saturating_add(u64::from(l - cand).saturating_mul(base_per_tiered));
                if total_slots >= need {
                    p = cand;
                    break;
                }
            }
            let high_floor = u64::from(l).saturating_mul(high_per_tiered);
            if total_slots > high_floor && e > high_per_tiered {
                let p_high = (total_slots - high_floor) / (e - high_per_tiered);
                let p_high_u32 = u32::try_from(p_high.min(u64::from(l - 1))).unwrap_or(l - 1);
                p = p.max(p_high_u32);
            }
            p
        }
    };

    let pinned_slots = u64::from(pinned).saturating_mul(e);
    let arena_slots_raw = total_slots.saturating_sub(pinned_slots);
    let tiered = l - pinned;
    let max_tiered = u64::from(tiered).saturating_mul(e);
    let clamped_arena = u32::try_from(arena_slots_raw.min(max_tiered)).unwrap_or(u32::MAX);
    HyprexSplitResult {
        pinned_layers: pinned,
        tiered_layers: tiered,
        arena_slots: clamped_arena,
        arena_bytes: u64::from(clamped_arena).saturating_mul(input.expert_slot_bytes),
    }
}

/// Chooses the Direct Metal prefill micro-chunk cap (`M`) for full-RAM vs HYPREX execution.
#[must_use]
pub const fn choose_direct_prefill_chunk(
    working_set_bytes: u64,
    hyprex_active: bool,
    env_override: Option<usize>,
) -> usize {
    const TIGHT_WS: u64 = 20 * 1024 * 1024 * 1024;
    if let Some(v) = env_override
        && v > 0
    {
        return if v > DIRECT_PREFILL_HYPREX_CHUNK {
            DIRECT_PREFILL_HYPREX_CHUNK
        } else {
            v
        };
    }
    if hyprex_active {
        if working_set_bytes == 0 || working_set_bytes >= HYPREX_LARGE_CHUNK_MIN_WS_BYTES {
            DIRECT_PREFILL_HYPREX_CHUNK
        } else {
            DIRECT_PREFILL_FULL_RAM_CHUNK
        }
    } else if working_set_bytes > 0 && working_set_bytes < TIGHT_WS {
        DIRECT_PREFILL_FULL_RAM_TIGHT_CHUNK
    } else {
        DIRECT_PREFILL_FULL_RAM_CHUNK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_first_matches_issue_112_qwen4_24gb_sweet_spot() {
        // Swift-Qwen4-35B-A3B-MLX-4bit: 40 layers x 256 experts x ~1.77 MiB/slot.
        // At 15 GiB total budget (~11.8 GiB expert budget ≈ 6,812 slots), the old planner pinned
        // 24 layers and left only 1,376 arena slots; ArenaFirst pins 2 layers and allocates ~6,300
        // shared global arena slots (~65% coverage across 38 tiered layers).
        let slot_b: u64 = 1_855_000;
        let res = plan_hyprex_split(HyprexPlanInput {
            total_moe_layers: 40,
            experts_per_layer: 256,
            expert_slot_bytes: slot_b,
            total_expert_budget_bytes: 6_812 * slot_b,
            strategy: HyprexSplitStrategy::ArenaFirst,
        });
        assert_eq!(res.pinned_layers, 2);
        assert_eq!(res.tiered_layers, 38);
        assert_eq!(res.arena_slots, 6_300);
        assert_eq!(res.arena_bytes, 6_300 * slot_b);

        // Tighter budget (5,200 slots): pins 0 layers so 100% goes to the shared arena.
        let tight = plan_hyprex_split(HyprexPlanInput {
            total_moe_layers: 40,
            experts_per_layer: 256,
            expert_slot_bytes: slot_b,
            total_expert_budget_bytes: 5_200 * slot_b,
            strategy: HyprexSplitStrategy::ArenaFirst,
        });
        assert_eq!(tight.pinned_layers, 0);
        assert_eq!(tight.tiered_layers, 40);
        assert_eq!(tight.arena_slots, 5_200);

        // Generous near-full-RAM budget (9,100 slots): exceeds 78% arena saturation -> pins more.
        let generous = plan_hyprex_split(HyprexPlanInput {
            total_moe_layers: 40,
            experts_per_layer: 256,
            expert_slot_bytes: slot_b,
            total_expert_budget_bytes: 9_100 * slot_b,
            strategy: HyprexSplitStrategy::ArenaFirst,
        });
        assert!(generous.pinned_layers > 2);
        assert_eq!(generous.pinned_layers + generous.tiered_layers, 40);
        assert_eq!(
            u64::from(generous.pinned_layers) * 256 + u64::from(generous.arena_slots),
            9_100
        );
    }

    #[test]
    fn asymmetric_early_pin_preserves_mistral5_step0b_optima() {
        let slot_b: u64 = 3_342_336;
        let p73 = plan_hyprex_split(HyprexPlanInput {
            total_moe_layers: 28,
            experts_per_layer: 512,
            expert_slot_bytes: slot_b,
            total_expert_budget_bytes: 10_465 * slot_b,
            strategy: HyprexSplitStrategy::AsymmetricEarlyPin,
        });
        assert_eq!(p73.pinned_layers, 16);
        assert_eq!(p73.tiered_layers, 12);
        assert_eq!(p73.arena_slots, 2_273);

        let p50 = plan_hyprex_split(HyprexPlanInput {
            total_moe_layers: 28,
            experts_per_layer: 512,
            expert_slot_bytes: slot_b,
            total_expert_budget_bytes: 7_168 * slot_b,
            strategy: HyprexSplitStrategy::AsymmetricEarlyPin,
        });
        assert_eq!(p50.pinned_layers, 7);
        assert_eq!(p50.tiered_layers, 21);
        assert_eq!(p50.arena_slots, 3_584);
    }

    #[test]
    fn direct_prefill_chunk_scales_to_1024_under_hyprex_and_preserves_full_ram_caps() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(choose_direct_prefill_chunk(16 * GIB, true, None), 1024);
        assert_eq!(choose_direct_prefill_chunk(8 * GIB, true, None), 512);
        assert_eq!(choose_direct_prefill_chunk(16 * GIB, false, None), 256);
        assert_eq!(choose_direct_prefill_chunk(36 * GIB, false, None), 512);
        assert_eq!(choose_direct_prefill_chunk(16 * GIB, true, Some(512)), 512);
        assert_eq!(
            choose_direct_prefill_chunk(16 * GIB, true, Some(4096)),
            1024
        );
    }
}
