//! `cxx` FFI bridge for HYPREX tiered MoE expert caching on Qwen4 Direct Metal 3/4.

use crate::MetalError;

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub mod raw_q4_hyprex {
    /// Result of HYPREX memory-budget planning for a Qwen4 MoE model.
    #[derive(Debug, Clone, Copy, Default)]
    struct Q4HyprexPlanOut {
        enabled: bool,
        pinned_layers: u32,
        tiered_layers: u32,
        arena_slots: u32,
        arena_budget_bytes: u64,
        max_slab_bytes_override: u64,
    }

    /// One raw byte span inside a safetensors shard belonging to a single expert slot.
    #[derive(Debug, Clone, Copy, Default)]
    struct Q4HyprexSubTensor {
        shard_idx: u32,
        file_off: u64,
        bytes: u32,
        dst_off: u32,
    }

    /// Complete sub-tensor layout for one expert inside a tiered Qwen4 layer.
    #[derive(Debug, Clone, Default)]
    struct Q4HyprexExpertSpec {
        slot_bytes: u32,
        subs: Vec<Q4HyprexSubTensor>,
    }

    /// Per-tiered-layer quantization metadata and expert offset specs for Qwen4 HYPREX.
    #[derive(Debug, Clone, Default)]
    struct Q4HyprexLayerSpec {
        gu_bits: u32,
        gu_group_size: u32,
        gu_is_f16: bool,
        dn_bits: u32,
        dn_group_size: u32,
        dn_is_f16: bool,
        o_gu_s: u32,
        o_gu_b: u32,
        o_dn_w: u32,
        o_dn_s: u32,
        o_dn_b: u32,
        experts: Vec<Q4HyprexExpertSpec>,
    }

    /// Initialization descriptor for a Qwen4 HYPREX arena handle.
    #[derive(Debug, Clone, Default)]
    struct Q4HyprexInitDesc {
        shard_paths: Vec<String>,
        pinned_layers: u32,
        experts_per_layer: u32,
        arena_budget_bytes: u64,
        max_slab_bytes_override: u64,
        dense_resident_bytes: u64,
        layers: Vec<Q4HyprexLayerSpec>,
    }

    /// Live HYPREX tiered expert cache telemetry for Qwen4 (matches `M5HyprexStats` JSON schema).
    #[derive(Debug, Clone, Copy, Default)]
    struct Q4HyprexStats {
        active: bool,
        pinned_layers: u32,
        tiered_layers: u32,
        arena_slots: u32,
        total_tiered_experts: u32,
        arena_bytes: u64,
        bypass_bytes: u64,
        resident_weight_bytes: u64,
        hits: u64,
        misses: u64,
        prefill_bypass_loads: u64,
        ssd_read_bytes: u64,
        ssd_read_ms: f64,
    }

    unsafe extern "C++" {
        include!("oxil_qwen4_hyprex.hpp");

        fn oxil_metal_hyprex_set_policy(disabled: bool, budget_bytes: u64);

        fn oxil_metal_hyprex_set_split_overrides(pinned_layers: i32, arena_slots: i32);

        fn oxil_metal_hyprex_is_disabled() -> bool;

        fn oxil_metal_q4_hyprex_plan(
            total_moe_layers: u32,
            experts_per_layer: u32,
            expert_slot_bytes: u64,
            est_dense_bytes: u64,
            has_dflash: bool,
        ) -> Q4HyprexPlanOut;

        fn oxil_metal_q4_hyprex_create(desc: &Q4HyprexInitDesc) -> Result<u64>;

        fn oxil_metal_q4_hyprex_destroy(handle: u64);

        fn oxil_metal_q4_hyprex_stats(handle: u64) -> Q4HyprexStats;
    }
}

pub use raw_q4_hyprex::{
    Q4HyprexExpertSpec, Q4HyprexInitDesc, Q4HyprexLayerSpec, Q4HyprexPlanOut, Q4HyprexStats,
    Q4HyprexSubTensor,
};

/// Configures process-wide HYPREX policy from CLI flags (`--hyprex auto|off`, `--hyprex-budget-gb`).
/// Applies uniformly to both Mistral 5 and Qwen 4 engines; `budget_bytes = 0` keeps auto sizing.
pub fn set_hyprex_policy(disabled: bool, budget_bytes: u64) {
    raw_q4_hyprex::oxil_metal_hyprex_set_policy(disabled, budget_bytes);
}

/// Configures explicit HYPREX split overrides (`--hyprex-pinned-layers`, `--hyprex-arena-slots`).
/// `None` preserves env-var / automatic planner behavior.
pub fn set_hyprex_split_overrides(pinned_layers: Option<u32>, arena_slots: Option<u32>) {
    let p = pinned_layers.map_or(-1, |v| i32::try_from(v).unwrap_or(i32::MAX));
    let s = arena_slots.map_or(-1, |v| i32::try_from(v).unwrap_or(i32::MAX));
    raw_q4_hyprex::oxil_metal_hyprex_set_split_overrides(p, s);
}

/// Returns `true` when HYPREX SSD tiering is disabled via `--hyprex off` or `OXIL_NO_HYPREX=1`.
#[must_use]
pub fn hyprex_is_disabled() -> bool {
    raw_q4_hyprex::oxil_metal_hyprex_is_disabled()
}

/// Plans whether Qwen4 MoE experts should stay 100% resident in RAM or activate HYPREX tiering.
#[must_use]
pub fn qwen4_hyprex_plan(
    total_moe_layers: u32,
    experts_per_layer: u32,
    expert_slot_bytes: u64,
    est_dense_bytes: u64,
    has_dflash: bool,
) -> Q4HyprexPlanOut {
    raw_q4_hyprex::oxil_metal_q4_hyprex_plan(
        total_moe_layers,
        experts_per_layer,
        expert_slot_bytes,
        est_dense_bytes,
        has_dflash,
    )
}

/// RAII handle owning a live Qwen4 [`HyprexArena`] and GPU expert pointer tables.
pub struct Qwen4HyprexHandle(u64);

impl Qwen4HyprexHandle {
    /// Creates a live Qwen4 HYPREX arena from safetensors shard paths and per-expert byte spans.
    pub fn create(desc: &Q4HyprexInitDesc) -> Result<Self, MetalError> {
        let raw = raw_q4_hyprex::oxil_metal_q4_hyprex_create(desc)
            .map_err(|e| MetalError::Runtime(e.what().to_owned()))?;
        Ok(Self(raw))
    }

    /// Raw opaque pointer passed into `Qwen4PlanDesc::hyprex_handle`.
    #[must_use]
    pub const fn raw(&self) -> u64 {
        self.0
    }

    /// Returns a lock-free snapshot of live HYPREX arena hits, misses, and SSD bandwidth.
    #[must_use]
    pub fn stats(&self) -> Q4HyprexStats {
        raw_q4_hyprex::oxil_metal_q4_hyprex_stats(self.0)
    }
}

impl Drop for Qwen4HyprexHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            raw_q4_hyprex::oxil_metal_q4_hyprex_destroy(self.0);
            self.0 = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyprex_cli_policy_controls_disabled_and_budget_override() {
        // Explicit `--hyprex off` disables planning even when model exceeds working set.
        set_hyprex_policy(true, 0);
        assert!(hyprex_is_disabled());
        let off_plan = qwen4_hyprex_plan(40, 256, 4 * 1024 * 1024, 10 * 1024 * 1024 * 1024, true);
        assert!(!off_plan.enabled);

        // Explicit `--hyprex-budget-gb 8` activates HYPREX even on a 64 GB Mac where a 26 GiB
        // model would otherwise stay full-RAM.
        set_hyprex_policy(false, 8 * 1024 * 1024 * 1024);
        let budgeted = qwen4_hyprex_plan(40, 256, 2_560_000, 2 * 1024 * 1024 * 1024, true);
        assert!(budgeted.enabled);
        assert!(budgeted.tiered_layers > 0);
        assert!(budgeted.arena_slots > 0);

        // Explicit split overrides (`--hyprex-pinned-layers 2 --hyprex-arena-slots 6300`) win.
        set_hyprex_split_overrides(Some(2), Some(6300));
        let overridden = qwen4_hyprex_plan(40, 256, 1_855_000, 2 * 1024 * 1024 * 1024, true);
        assert!(overridden.enabled);
        assert_eq!(overridden.pinned_layers, 2);
        assert_eq!(overridden.tiered_layers, 38);
        assert_eq!(overridden.arena_slots, 6300);

        // Restore auto default so subsequent tests in this process see normal env/auto behavior.
        set_hyprex_split_overrides(None, None);
        set_hyprex_policy(false, 0);
    }
}
