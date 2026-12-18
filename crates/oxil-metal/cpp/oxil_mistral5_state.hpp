#pragma once

#include <cstdint>

#include "rust/cxx.h"

namespace oxil::metal {

struct M5StateLayout;

/// Allocates a new isolated `M5SessionSlot` (32 GDP states + 8 DSA KV caches + optional MTP KV).
std::uint32_t oxil_metal_m5_slot_create(std::uint64_t handle, std::uint32_t initial_kv_cap);

/// Destroys a previously allocated slot (`slot_id != 0`) and immediately releases its Metal buffers.
void oxil_metal_m5_slot_destroy(std::uint64_t handle, std::uint32_t slot_id);

/// Binds `slot_id` as the active session slot for `forward` / `mtp_draft` / `commit_spec`.
void oxil_metal_m5_slot_bind(std::uint64_t handle, std::uint32_t slot_id);

/// Returns the currently bound active `slot_id`.
std::uint32_t oxil_metal_m5_slot_active(std::uint64_t handle);

/// Returns the current DSA KV position (`kv_pos`) of `slot_id`.
std::uint32_t oxil_metal_m5_slot_kv_pos(std::uint64_t handle, std::uint32_t slot_id);

/// Returns the current MTP DSA KV position (`mtp_kv_pos`) of `slot_id`.
std::uint32_t oxil_metal_m5_slot_mtp_kv_pos(std::uint64_t handle, std::uint32_t slot_id);

/// Returns exact live GPU/unified RAM bytes owned by `slot_id` (GDP + DSA KV + MTP KV + hidden).
std::uint64_t oxil_metal_m5_slot_mem_bytes(std::uint64_t handle, std::uint32_t slot_id);

/// Resets `slot_id`'s GDP recurrent/conv states and DSA/MTP KV positions to `0`.
void oxil_metal_m5_slot_reset(std::uint64_t handle, std::uint32_t slot_id);

/// Clones `0..prefix_tokens` of DSA/MTP KV from `src_slot` into `dst_slot` (HotFork).
/// If `prefix_tokens == src.kv_pos`, also copies all 32 GDP states + `saved_hidden_buf`.
void oxil_metal_m5_slot_clone_prefix(
    std::uint64_t handle,
    std::uint32_t src_slot,
    std::uint32_t dst_slot,
    std::uint32_t prefix_tokens);

/// Returns exact byte layout of GDP snapshot & per-token DSA KV rows for NVMe `M5S1` & HYPIC.
M5StateLayout oxil_metal_m5_state_layout(std::uint64_t handle);

/// Snapshots all 32 GDP `conv_state` + `ssm_state` + `saved_hidden_buf` (`27.10 MiB`) into `out_gdp`.
void oxil_metal_m5_snapshot_gdp(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<std::uint8_t> out_gdp);

/// Restores all 32 GDP states + `saved_hidden_buf` and sets `(kv_pos, mtp_kv_pos)` (`< 0.5 ms` Esc rewind).
void oxil_metal_m5_restore_gdp(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> in_gdp,
    std::uint32_t kv_pos,
    std::uint32_t mtp_kv_pos);

/// Copies `[tok_start .. tok_start + tok_len)` of all DSA layers (+ optional MTP layer) into flat slices.
void oxil_metal_m5_slice_kv_copy(
    std::uint64_t handle,
    std::uint32_t slot_id,
    std::uint32_t tok_start,
    std::uint32_t tok_len,
    bool include_mtp,
    rust::Slice<std::uint8_t> out_kv,
    rust::Slice<std::uint8_t> out_idx);

/// Loads flat slices into `[tok_dst .. tok_dst + tok_len)` of all DSA layers (+ optional MTP layer).
/// Zero RoPE re-rotation (Mistral 5 DSA is NoPE), shared by NVMe `M5S1` cold restore & HYPIC-M5 stitch!
void oxil_metal_m5_slice_kv_load(
    std::uint64_t handle,
    std::uint32_t slot_id,
    std::uint32_t tok_dst,
    std::uint32_t tok_len,
    bool include_mtp,
    rust::Slice<const std::uint8_t> in_kv,
    rust::Slice<const std::uint8_t> in_idx);

}  // namespace oxil::metal
