#pragma once

#include "rust/cxx.h"

#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import "oxil_arena.hpp"
#import "oxil_encoder.hpp"
#import "oxil_hyprex.hpp"
#endif

namespace oxil::metal {

struct Q4HyprexPlanOut;
struct Q4HyprexInitDesc;
struct Q4HyprexStats;
struct Qwen4PlanDesc;
struct Qwen4LayerDesc;
struct Qwen4LayerCacheDesc;
struct Qwen4PrefillCapDesc;
struct Qwen4ScratchRefs;
struct Qwen4PrefillScratch;
struct Qwen4Runtime;

// FFI entrypoints invoked from `oxil-metal/src/ffi_q4_hyprex.rs`.
void oxil_metal_hyprex_set_policy(bool disabled, std::uint64_t budget_bytes) noexcept;
void oxil_metal_hyprex_set_split_overrides(
    std::int32_t pinned_layers, std::int32_t arena_slots) noexcept;
bool oxil_metal_hyprex_is_disabled() noexcept;

Q4HyprexPlanOut oxil_metal_q4_hyprex_plan(
    std::uint32_t total_moe_layers,
    std::uint32_t experts_per_layer,
    std::uint64_t expert_slot_bytes,
    std::uint64_t est_dense_bytes,
    bool has_dflash) noexcept;

std::uint64_t oxil_metal_q4_hyprex_create(const Q4HyprexInitDesc& desc);
void oxil_metal_q4_hyprex_destroy(std::uint64_t handle) noexcept;
Q4HyprexStats oxil_metal_q4_hyprex_stats(std::uint64_t handle) noexcept;

#ifdef __OBJC__

// Appends Tier-1 immutable HYPREX arena slabs and GPU expert pointer tables for weight pinning.
void q4_hyprex_append_pinned_buffers(std::uint64_t handle, std::vector<id<MTLBuffer>>& dst);

// Appends lazy `PrefillBypass` slabs for Tier-2 transient residency (Metal 4) / `useResource` (Metal 3).
void q4_hyprex_append_bypass_buffers(std::uint64_t handle, std::vector<id<MTLBuffer>>& dst);

// Reclaims oversized `PrefillBypass` slabs on decode steps; returns true if residency changed.
bool q4_hyprex_maybe_shrink_bypass(std::uint64_t handle) noexcept;

// Executes one tiered Qwen4 MoE layer during decode/verify (`1 <= L <= 16`, AR + DFlash2):
// commits up to `route_pack` + shared expert, resolves misses via `HyprexArena`, resumes stream,
// and dispatches `oxil_q4_moe_hyprex_{gu,down}_any` + `oxil_q4_moe_combine`.
void run_q4_moe_hyprex_decode(
    Qwen4Runtime& rt,
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    std::uint64_t step_ple_buf,
    std::uint64_t logits_out_buf,
    std::uint64_t oracle_out_buf,
    std::uint64_t hidden_out_buf,
    std::uint64_t slot_info_shared_off,
    std::uint64_t meta_s_shared_off,
    std::uint64_t meta_b_shared_off,
    std::uint64_t meta_b16_shared_off);

// Executes one tiered Qwen4 MoE layer during chunked prefill (`2 <= M <= 512`):
// commits up to `prefill_route` + `prefill_bucket` + shared expert, resolves misses via
// `HyprexArena` (`is_prefill=true` -> `PrefillBypass`), resumes stream, and dispatches
// `oxil_q4_moe_hyprex_prefill_{gu,down}_mma` + `oxil_q4_moe_prefill_combine`.
void run_q4_moe_hyprex_prefill(
    Qwen4Runtime& rt,
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const Qwen4PrefillCapDesc> caps,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M,
    std::uint64_t step_ple_buf,
    std::uint64_t logits_out_buf,
    std::uint64_t hidden_out_buf,
    std::uint64_t taps_out_buf,
    std::uint64_t topk_ids_shared_off);

#endif

}  // namespace oxil::metal
