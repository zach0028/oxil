#pragma once

#include "ggml_dequant.hpp"

namespace oxil::metal {

inline std::string build_univ_ggml_decode_source(int type, std::uint32_t tokens) {
  std::string src;
  // Q4_K and Q5_K blocks have 16-byte strides and aligned q/h payloads;
  // Q6_K and IQ3_S have only 2-byte block alignment.
  if (type == 12 || type == 13) src += "#define OXIL_UNIV_GGML_ALIGNED_K45 1\n";
  src += build_ggml_dequant_source(type);
  src += "\n#define UNIV_DECODE_T " + std::to_string(tokens) + "\n";
  src += R"(
kernel void oxil_univ_ggml_decode(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device ushort* y [[buffer(2)]],
    constant uint2& shape [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint gt = OXIL_GGML_FIXED_TYPE;
  constexpr uint T = UNIV_DECODE_T;
  const uint N = shape.x, K = shape.y;
  OXIL_GGML_SETUP_LUT(gt, tid, 128u);
  const uint row = (group * 4u + sg) * (T == 1u ? 2u : 1u);
  const ulong stride = ggml_row_bytes(gt, K);
  const device uint8_t* wr = w + ulong(row) * stride;
  const uint l = lane & 3u;
#if UNIV_DECODE_T == 1
  float a = 0.0f, b = 0.0f;
  for (uint b32 = lane >> 2u; b32 < (K >> 5u); b32 += 8u) {
    const uint k = b32 * 32u + l * 8u;
    const float4 lo = ggml_ld_x4(x + k), hi = ggml_ld_x4(x + k + 4u);
    a += ggml_dot8_x1(gt, wr, b32, l, tg_lut, tg_signs, lo, hi);
    b += ggml_dot8_x1(gt, wr + stride, b32, l, tg_lut, tg_signs, lo, hi);
  }
  a = simd_sum(a);
  b = simd_sum(b);
  if (lane == 0u) {
    y[row] = m5_bf16_st(a);
    y[row + 1u] = m5_bf16_st(b);
  }
#else
  float acc[T] = {};
  for (uint b32 = lane >> 2u; b32 < (K >> 5u); b32 += 8u) {
    const uint k = b32 * 32u + l * 8u;
#pragma unroll
    for (uint t = 0; t < T; ++t) {
      const device ushort* xp = x + t * K + k;
      acc[t] += ggml_dot8_x1(gt, wr, b32, l, tg_lut, tg_signs,
                              ggml_ld_x4(xp), ggml_ld_x4(xp + 4u));
    }
  }
#pragma unroll
  for (uint t = 0; t < T; ++t) {
    const float v = simd_sum(acc[t]);
    if (lane == 0u) y[t * N + row] = m5_bf16_st(v);
  }
#endif
}
)";
  return src;
}

}  // namespace oxil::metal
