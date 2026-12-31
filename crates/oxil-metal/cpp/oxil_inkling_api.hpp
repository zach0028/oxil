#pragma once

#include <cstdint>

#include "oxil_external_encoder.hpp"

namespace oxil::metal {

// Decode-time Inkling 2 attention descriptor (B=1, L=1, D=128, d_rel=16).
// All buffers are raw `id<MTLBuffer>` handles + byte offsets into unified memory.
struct InklingAttnDesc {
  std::uint64_t q_buf = 0;
  std::uint64_t q_off = 0;
  std::uint64_t k_buf = 0;
  std::uint64_t k_off = 0;
  std::uint64_t v_buf = 0;
  std::uint64_t v_off = 0;
  std::uint64_t r_buf = 0;
  std::uint64_t r_off = 0;
  std::uint64_t gate_buf = 0;
  std::uint64_t gate_off = 0;
  std::uint64_t sinks_buf = 0;
  std::uint64_t sinks_off = 0;
  std::uint64_t q_scale_buf = 0;
  std::uint64_t q_scale_off = 0;
  std::uint64_t r_scale_buf = 0;
  std::uint64_t r_scale_off = 0;
  std::uint64_t rel_proj_buf = 0;
  std::uint64_t rel_proj_off = 0;
  std::uint64_t old_k_buf = 0;
  std::uint64_t old_k_off = 0;
  std::uint64_t old_v_buf = 0;
  std::uint64_t old_v_off = 0;
  std::uint64_t new_k_buf = 0;
  std::uint64_t new_k_off = 0;
  std::uint64_t new_v_buf = 0;
  std::uint64_t new_v_off = 0;
  std::uint64_t out_buf = 0;
  std::uint64_t out_off = 0;
  std::uint32_t n_heads = 0;
  std::uint32_t n_kv = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t d_rel = 0;
  std::uint32_t old_s = 0;
  std::uint32_t new_s = 0;
  // Allocated rows per K/V head, i.e. the distance between heads. At least old_s / new_s.
  std::uint32_t old_cap = 0;
  std::uint32_t new_cap = 0;
  std::uint32_t rel_extent = 0;
  std::uint32_t window = 0;
  std::uint32_t sliding = 0;
  std::uint32_t ring = 0;
  std::uint32_t ring_start = 0;
  float qk_clip = 0.0f;
  float r_clip = 0.0f;
  float eps = 0.0f;
  float scale = 0.0f;
  float tau = 1.0f;
  std::uint32_t reuse_cache = 0;
};

// Executes fused Inkling QKV preparation + cache append + relative-bias attention + output gate
// through OxilCommandStream on `slot` (0..63), redirecting dispatches into an external Metal
// compute encoder (MLX's active CommandEncoder) with zero extra command buffers or events.
void oxil_metal_inkling_attn_step_external(
    const InklingAttnDesc& desc,
    std::uint32_t slot,
    const OxilExternalEncoder& ext);


// Decode-time Inkling lm_head Q4 affine GEMV descriptor (M=1, BF16, gs=64, bits=4).
struct InklingLmHeadQ4Desc {
  std::uint64_t w_buf = 0;
  std::uint64_t w_off = 0;
  std::uint64_t s_buf = 0;
  std::uint64_t s_off = 0;
  std::uint64_t b_buf = 0;
  std::uint64_t b_off = 0;
  std::uint64_t x_buf = 0;
  std::uint64_t x_off = 0;
  std::uint64_t y_buf = 0;
  std::uint64_t y_off = 0;
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t bits = 4;
  std::uint32_t group_size = 64;
};

// Encodes MLX's private-metallib `affine_qmv` BF16 gs64 bits4 kernel through the existing
// external Metal encoder path. `pipeline_ptr` is an MLX-owned MTL::ComputePipelineState*.
void oxil_metal_inkling_lmhead_q4_external(
    const InklingLmHeadQ4Desc& desc,
    const OxilExternalEncoder& ext,
    std::uint64_t pipeline_ptr);




// Whether the direct Inkling attention slice is enabled on this host (Apple7/8 default; env
// overrides `OXIL_INKLING_DIRECT_METAL=1|0` / `OXIL_NO_INKLING_DIRECT_METAL=1`).
bool oxil_metal_inkling_direct_enabled();

// Monotonic count of direct Inkling attention dispatches (diagnostics / benchmark activation).
std::uint64_t oxil_metal_inkling_direct_steps();



}  // namespace oxil::metal
