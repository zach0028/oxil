#pragma once

#include "ggml/ggml_dequant.hpp"

namespace oxil::metal {

inline std::string build_univ_ggml_embed_prefix(std::uint32_t type, std::uint32_t vocab) {
  return build_ggml_dequant_source(static_cast<int>(type), true) +
      "\n#define UNIV_GGML_VOCAB " + std::to_string(vocab) + R"(u
inline float univ_ggml_embed_row(const device uint8_t* w, uint token, uint H, uint tid,
                                 device ushort* dst, float scale) {
  const uint type = OXIL_GGML_FIXED_TYPE;
  const device uint8_t* row = w + size_t(min(token, UNIV_GGML_VOCAB - 1u)) * ggml_row_bytes(type, H);
  float ss = 0.0f;
  for (uint c = tid * 8u; c < H; c += 256u * 8u) {
    float4 lo, hi;
    ggml_decode_8(type, row, c / 32u, (c / 8u) & 3u, nullptr, nullptr, lo, hi);
    for (uint i = 0u; i < 8u; ++i) {
      const float v = (i < 4u ? lo[i] : hi[i - 4u]) * scale;
      dst[c + i] = m5_bf16_st(v);
      ss = fma(v, v, ss);
    }
  }
  return ss;
}
)";
}

}  // namespace oxil::metal
