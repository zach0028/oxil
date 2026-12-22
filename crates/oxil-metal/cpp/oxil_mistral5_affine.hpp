#pragma once

// General MLX affine (2/3/4/5/6/8-bit, group_size 32/64/128) support for Mistral 5.
// Included by `oxil_mistral5_runtime.hpp` once `Mistral5PsoTable` dependencies are declared.

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

#ifdef __OBJC__

// `M5LinearDesc.format = kM5LinearAffineFlag | bits | log2(gs) << 4`.
inline constexpr std::uint32_t kM5LinearAffineFlag = 0x100u;
inline constexpr std::uint8_t kM5GpuLinearAffine = 4u;
inline constexpr std::uint8_t kM5ExpertAffine = 3u;

struct M5AffinePsos {
  id<MTLComputePipelineState> gemm = nil;
  id<MTLComputePipelineState> relu2 = nil;
  id<MTLComputePipelineState> lm_head_argmax = nil;
  id<MTLComputePipelineState> w1 = nil;
  id<MTLComputePipelineState> w2_par = nil;
  id<MTLComputePipelineState> w1_dedup = nil;
  id<MTLComputePipelineState> w2_dedup = nil;
  id<MTLComputePipelineState> w1_grp = nil;
  id<MTLComputePipelineState> w2_grp = nil;
};

// Shortcut MoE expert pipelines for one non-FITQ `expert_format`.
struct M5MoePsos {
  id<MTLComputePipelineState> w1, w2_par, w1_dedup, w2_dedup, w1_grp, w2_grp;
};

#endif

// GPU vs FP32 CPU reference over every affine width, group size and dispatch path.
// Returns the worst relative L2 error (`1.0` on any failure).
float oxil_metal_m5_verify_affine();

}  // namespace oxil::metal
