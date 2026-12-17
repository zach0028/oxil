#pragma once

#include "qgemm_m3_argmax.hpp"
#include "qgemm_m3_qmv.hpp"

#include <string>

namespace oxil::metal {

// Clean-room ultra-high-bandwidth Apple Silicon QGEMM + QMV + fused lm_head+argmax.
inline std::string build_qgemm_m3_source(bool use_bf16_mma, int bits, int gs, bool is_l16 = false) {
  std::string hdr = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";
  hdr += "#define OXIL_BITS " + std::to_string(bits) + "\n";
  hdr += "#define OXIL_GS " + std::to_string(gs) + "\n";
  hdr += std::string("#define OXIL_L16 ") + (is_l16 ? "1\n" : "0\n");
  if (use_bf16_mma) {
    hdr += R"(
#define OXIL_USE_BF16_HW 1
using OxilStorageT = ushort;
using OxilMmaT = bfloat;
using OxilSgmMat = simdgroup_bfloat8x8;
inline float oxil_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}
inline float4 oxil_ld16x4(ushort4 v, bool is_f16) {
  return is_f16 ? float4(as_type<half4>(v)) : float4(as_type<bfloat4>(v));
}
inline ushort oxil_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(v)) : as_type<ushort>(bfloat(v));
}
)";
  } else {
    hdr += R"(
#define OXIL_USE_BF16_HW 0
using OxilStorageT = ushort;
using OxilMmaT = half;
using OxilSgmMat = simdgroup_half8x8;
inline float oxil_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : as_type<float>(uint32_t(v) << 16u);
}
inline float4 oxil_ld16x4(ushort4 v, bool is_f16) {
  return is_f16 ? float4(as_type<half4>(v)) : as_type<float4>(uint4(v) << 16u);
}
inline ushort oxil_st16(float v, bool is_f16) {
  if (is_f16) return as_type<ushort>(half(v));
  if (isnan(v)) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
)";
  }

  hdr += R"(
struct QgemmParams {
  uint M;
  uint N;
  uint K;
  uint group_size;
  uint bits;
  uint prefix_rows;
  uint tail_start;
  uint flags;
  uint y_stride;
  uint y_col_off;
  uint pad0;
  uint pad1;
};

inline uint oxil_map_row(uint r, constant QgemmParams& p) {
  if (p.prefix_rows == 0u || r < p.prefix_rows) return r;
  return p.tail_start + (r - p.prefix_rows);
}

// 1-launch pre-scale (8 TGs x 256 threads, ~2 us): converts X [M, K] BF16 -> scaled half [8, K]
// (zero-padding rows M..7 so simdgroup_load never reads OOB for M < 8!) and writes
// `x_unscale[m] = (max_abs / (1024 * 64))` so QGEMM never re-scans or re-converts X!
kernel void oxil_prescale_x(
    const device OxilStorageT* x_in [[buffer(0)]],
    device OxilMmaT* x_mma [[buffer(1)]],
    device float* x_unscale [[buffer(2)]],
    constant uint4& mkf [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint M = mkf.x;
  const uint K = mkf.y;
  const bool x_f16 = (mkf.z != 0u);
  device OxilMmaT* yp = x_mma + size_t(tok) * size_t(K);
  if (tok >= M) {
    if (tid == 0u) x_unscale[tok] = 0.0f;
    for (uint k = tid * 4u; k < K; k += 1024u) {
      ((device vec<OxilMmaT, 4>*)(yp + k))[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    return;
  }
  const device OxilStorageT* xp = x_in + size_t(tok) * size_t(K);
#if OXIL_USE_BF16_HW
  if (tid == 0u) x_unscale[tok] = 1.0f;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const ushort4 uv = ((const device ushort4*)(xp + k))[0];
    ((device bfloat4*)(yp + k))[0] = x_f16 ? bfloat4(as_type<half4>(uv)) : as_type<bfloat4>(uv);
  }
#else
  float mx = 0.0f;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const ushort4 uv = ((const device ushort4*)(xp + k))[0];
    const float4 fv = metal::abs(oxil_ld16x4(uv, x_f16));
    mx = metal::max(mx, metal::max(metal::max(fv.x, fv.y), metal::max(fv.z, fv.w)));
  }
  mx = simd_max(mx);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = 0.0f;
  for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
  const float inv = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
  if (tid == 0u) x_unscale[tok] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const ushort4 uv = ((const device ushort4*)(xp + k))[0];
    ((device half4*)(yp + k))[0] = half4(oxil_ld16x4(uv, x_f16) * inv);
  }
#endif
}

// Pure 2x-rate FP16-pipe (Apple7/8) / INT-pipe BF16 (Apple9+) dequant of 16 weights -> SRAM!
inline void oxil_dequant16_fast(
    const device uint8_t* p, float sf_raw, float bf_raw, threadgroup vec<OxilMmaT, 4>* dst) {
#if !OXIL_USE_BF16_HW
  const half sc = half(sf_raw * 64.0f);
  const half bi = half(bf_raw * 64.0f);
#if OXIL_BITS == 4
  const uint2 wv = ((const device uint2*)p)[0];
  {
    const uint32_t u = wv.x;
    const half2 w04 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w15 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w26 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w37 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
  }
  {
    const uint32_t u = wv.y;
    const half2 w04 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w15 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w26 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w37 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    dst[2] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[3] = half4(w04.y, w15.y, w26.y, w37.y);
  }
#elif OXIL_BITS == 8
  const uint4 wv = ((const device uint4*)p)[0];
  dst[0] = fma(half4(as_type<uchar4>(wv.x)), sc, bi);
  dst[1] = fma(half4(as_type<uchar4>(wv.y)), sc, bi);
  dst[2] = fma(half4(as_type<uchar4>(wv.z)), sc, bi);
  dst[3] = fma(half4(as_type<uchar4>(wv.w)), sc, bi);
#elif OXIL_BITS == 6
  const device uint16_t* u = (const device uint16_t*)p;
  for (int h = 0; h < 2; ++h) {
    const uint32_t u0 = u[h * 3], u1 = u[h * 3 + 1], u2 = u[h * 3 + 2];
    dst[h * 2] = fma(half4(half(u0 & 0x3fu), half((u0 >> 6) & 0x3fu),
                           half((u0 >> 12) | ((u1 & 3u) << 4)), half((u1 >> 2) & 0x3fu)), sc, bi);
    dst[h * 2 + 1] = fma(half4(half((u1 >> 8) & 0x3fu), half((u1 >> 14) | ((u2 & 0xfu) << 2)),
                               half((u2 >> 4) & 0x3fu), half((u2 >> 10) & 0x3fu)), sc, bi);
  }
#elif OXIL_BITS == 3
  const device uint16_t* u = (const device uint16_t*)p;
  const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
  const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u);
  const uint32_t v1 = (u1 >> 8u) | (u2 << 8u);
  {
    const half2 w04 = fma(as_type<half2>(((v0 & 0x7u) | (((v0 >> 12u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w15 = fma(as_type<half2>((((v0 >> 3u) & 0x7u) | (((v0 >> 15u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w26 = fma(as_type<half2>((((v0 >> 6u) & 0x7u) | (((v0 >> 18u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w37 = fma(as_type<half2>((((v0 >> 9u) & 0x7u) | (((v0 >> 21u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
  }
  {
    const half2 w04 = fma(as_type<half2>(((v1 & 0x7u) | (((v1 >> 12u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w15 = fma(as_type<half2>((((v1 >> 3u) & 0x7u) | (((v1 >> 15u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w26 = fma(as_type<half2>((((v1 >> 6u) & 0x7u) | (((v1 >> 18u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w37 = fma(as_type<half2>((((v1 >> 9u) & 0x7u) | (((v1 >> 21u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
    dst[2] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[3] = half4(w04.y, w15.y, w26.y, w37.y);
  }
#elif OXIL_BITS == 2
  const uint32_t v = ((const device uint32_t*)p)[0];
  for (int i = 0; i < 4; ++i) {
    const uint32_t s = v >> (i * 8u);
    dst[i] = fma(half4(half(s & 3u), half((s >> 2) & 3u), half((s >> 4) & 3u), half((s >> 6) & 3u)), sc, bi);
  }
#elif OXIL_BITS == 5
  for (int h = 0; h < 2; ++h) {
    const device uint8_t* q = p + h * 5;
    const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8)
                      | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
    const uint32_t hi = uint32_t(q[4]);
    dst[h * 2] = fma(half4(half(lo & 0x1fu), half((lo >> 5) & 0x1fu),
                           half((lo >> 10) & 0x1fu), half((lo >> 15) & 0x1fu)), sc, bi);
    dst[h * 2 + 1] = fma(half4(half((lo >> 20) & 0x1fu), half((lo >> 25) & 0x1fu),
                               half((lo >> 30) | ((hi & 7u) << 2)), half((hi >> 3) & 0x1fu)), sc, bi);
  }
#endif
#else
  // Apple9+ (M3/M4): native HW bfloat with INT-pipe 0x43004300u Q4 decode.
#if OXIL_BITS == 4
  const uint2 wv = ((const device uint2*)p)[0];
  const float bi_adj = fma(-128.0f, sf_raw, bf_raw);
  const uint32_t w0 = wv.x, w1 = wv.y;
  const uint32_t a0 = ((w0 & 0x000Fu) | ((w0 & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t a1 = (((w0 >> 8u) & 0x000Fu) | (((w0 >> 8u) & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t a2 = (((w0 >> 16u) & 0x000Fu) | (((w0 >> 16u) & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t a3 = (((w0 >> 24u) & 0x000Fu) | (((w0 >> 24u) & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t b0 = ((w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t b1 = (((w1 >> 8u) & 0x000Fu) | (((w1 >> 8u) & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t b2 = (((w1 >> 16u) & 0x000Fu) | (((w1 >> 16u) & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t b3 = (((w1 >> 24u) & 0x000Fu) | (((w1 >> 24u) & 0x00F0u) << 12u)) | 0x43004300u;
  dst[0] = bfloat4(fma(float4(bfloat4(as_type<bfloat2>(a0), as_type<bfloat2>(a1))), sf_raw, bi_adj));
  dst[1] = bfloat4(fma(float4(bfloat4(as_type<bfloat2>(a2), as_type<bfloat2>(a3))), sf_raw, bi_adj));
  dst[2] = bfloat4(fma(float4(bfloat4(as_type<bfloat2>(b0), as_type<bfloat2>(b1))), sf_raw, bi_adj));
  dst[3] = bfloat4(fma(float4(bfloat4(as_type<bfloat2>(b2), as_type<bfloat2>(b3))), sf_raw, bi_adj));
#elif OXIL_BITS == 8
  const uint4 wv = ((const device uint4*)p)[0];
  dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sf_raw, bf_raw));
  dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sf_raw, bf_raw));
  dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sf_raw, bf_raw));
  dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sf_raw, bf_raw));
#elif OXIL_BITS == 6
  const device uint16_t* u = (const device uint16_t*)p;
  for (int h = 0; h < 2; ++h) {
    const uint32_t u0 = u[h * 3], u1 = u[h * 3 + 1], u2 = u[h * 3 + 2];
    dst[h * 2] = bfloat4(fma(float4(float(u0 & 0x3fu), float((u0 >> 6) & 0x3fu),
                                    float((u0 >> 12) | ((u1 & 3u) << 4)), float((u1 >> 2) & 0x3fu)), sf_raw, bf_raw));
    dst[h * 2 + 1] = bfloat4(fma(float4(float((u1 >> 8) & 0x3fu), float((u1 >> 14) | ((u2 & 0xfu) << 2)),
                                        float((u2 >> 4) & 0x3fu), float((u2 >> 10) & 0x3fu)), sf_raw, bf_raw));
  }
#elif OXIL_BITS == 3
  const device uint16_t* u = (const device uint16_t*)p;
  const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
  const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u);
  const uint32_t v1 = (u1 >> 8u) | (u2 << 8u);
  const uint32_t v0h = v0 >> 12u, v1h = v1 >> 12u;
  const float4 sc3 = sf_raw * float4(1.0f, 1.0f / 8.0f, 1.0f / 64.0f, 1.0f / 512.0f);
  dst[0] = bfloat4(fma(float4(float(v0  & 0x007u), float(v0  & 0x038u),
                              float(v0  & 0x1C0u), float(v0  & 0xE00u)), sc3, bf_raw));
  dst[1] = bfloat4(fma(float4(float(v0h & 0x007u), float(v0h & 0x038u),
                              float(v0h & 0x1C0u), float(v0h & 0xE00u)), sc3, bf_raw));
  dst[2] = bfloat4(fma(float4(float(v1  & 0x007u), float(v1  & 0x038u),
                              float(v1  & 0x1C0u), float(v1  & 0xE00u)), sc3, bf_raw));
  dst[3] = bfloat4(fma(float4(float(v1h & 0x007u), float(v1h & 0x038u),
                              float(v1h & 0x1C0u), float(v1h & 0xE00u)), sc3, bf_raw));
#elif OXIL_BITS == 2
  const uint32_t v = ((const device uint32_t*)p)[0];
  for (int i = 0; i < 4; ++i) {
    const uint32_t s = v >> (i * 8u);
    dst[i] = bfloat4(fma(float4(float(s & 3u), float((s >> 2) & 3u), float((s >> 4) & 3u), float((s >> 6) & 3u)), sf_raw, bf_raw));
  }
#elif OXIL_BITS == 5
  for (int h = 0; h < 2; ++h) {
    const device uint8_t* q = p + h * 5;
    const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8)
                      | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
    const uint32_t hi = uint32_t(q[4]);
    dst[h * 2] = bfloat4(fma(float4(float(lo & 0x1fu), float((lo >> 5) & 0x1fu),
                                    float((lo >> 10) & 0x1fu), float((lo >> 15) & 0x1fu)), sf_raw, bf_raw));
    dst[h * 2 + 1] = bfloat4(fma(float4(float((lo >> 20) & 0x1fu), float((lo >> 25) & 0x1fu),
                                        float((lo >> 30) | ((hi & 7u) << 2)), float((hi >> 3) & 0x1fu)), sf_raw, bf_raw));
  }
#endif
#endif
}

// Flagship zero-X-SRAM, zero-K-barrier MMA QGEMM (`WK=4, BM=8, BN=8, BK_TG=256 = 64/SG`):
// - `simdgroup_load` reads pre-scaled `x_mma` DIRECTLY from L1 cache (0 bytes X SRAM!)
// - Pure FP16-pipe `0x64006400u` Q4/Q8 unpack into ONLY 4.6 KB W SRAM -> max occupancy!
// - ZERO `threadgroup_barrier`s in the entire K-loop (1 single epilogue reduction barrier!).
// Grid: {1, ceil(N/8), 1}, TG: {128, 1, 1}.
kernel void oxil_qgemm_mma_fast(
    const device OxilMmaT* x_mma [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK_SG = 64u;
  constexpr uint BK_TG = 256u;
  constexpr uint W_STRIDE = 72u;
  const uint n_base = tgp.y * 8u;
  if (n_base >= p.N) return;
  const uint m_lo = min(8u, p.M);
  const uint m_hi = (p.M > 8u) ? min(8u, p.M - 8u) : 0u;

  // ONLY 4.6 KB SRAM total -> maximum simdgroup occupancy!
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint r_loc = lane >> 2u;   // 0..7
  const uint c16 = lane & 3u;      // 0..3 (16 elems/lane = 64 elems/row)
  const uint out_row = n_base + r_loc;
  const bool row_ok = (out_row < p.N);
  const uint src_row = row_ok ? oxil_map_row(out_row, p) : 0u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* w_ptr = w + size_t(src_row) * w_row_bytes;
  const device OxilStorageT* s_ptr = scales + size_t(src_row) * n_groups;
  const device OxilStorageT* b_ptr = biases + size_t(src_row) * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  for (uint k_base = sg * BK_SG; k_base < p.K; k_base += BK_TG) {
    const uint k0 = k_base + c16 * 16u;
    if (row_ok) {
      const uint g = k0 / uint(OXIL_GS);
      oxil_dequant16_fast(
          w_ptr + size_t(k0) * size_t(OXIL_BITS) / 8u,
          oxil_ld16(s_ptr[g], w_f16), oxil_ld16(b_ptr[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, x_mma + size_t(k_base + uint(c) * 8u), size_t(p.K));
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm, acc0);
#if OXIL_L16
      if (m_hi > 0u) {
        simdgroup_load(xm, x_mma + 8u * size_t(p.K) + size_t(k_base + uint(c) * 8u), size_t(p.K));
        simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
      }
#endif
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Wait for ALL 4 simdgroups to finish reading `sg_w` before aliasing `sg_w` as `red`!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, red + sg * 64u, 8u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, red + 256u + sg * 64u, 8u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  if (sg == 0u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_lo && (n_base + c) < p.N) {
        const float sum = (red[e] + red[64u + e] + red[128u + e] + red[192u + e]) * x_unscale[r];
        y[size_t(r) * y_stride + y_col_off + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
#if OXIL_L16
  else if (m_hi > 0u && sg == 1u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_hi && (n_base + c) < p.N) {
        const float sum =
            (red[256u + e] + red[320u + e] + red[384u + e] + red[448u + e]) * x_unscale[8u + r];
        y[size_t(8u + r) * y_stride + y_col_off + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
#endif
}

// Zero-threadgroup-barrier SG-private SRAM MMA QGEMM (`TG=64, 2 SGs`):
// - Each SG owns private `my_xs` + `my_ws` (`4.6 KB` at L<=8, `6.9 KB` at L=9..16) -> ZERO `threadgroup_barrier`!
// - `OXIL_L16 == 0` (`M <= 8`): `BN_TG = 32` (`16` rows/SG = 2 `acc`s/SG reusing `my_xs` 2x).
// - `OXIL_L16 == 1` (`M = 9..16`): `BN_TG = 16` (`8` rows/SG = 2 M-tiles reusing `my_ws` 2x).
// - Apple9+ (`OXIL_USE_BF16_HW=1`): reads raw `x` directly as `bfloat4` (ZERO `prescale_x`!).
// - Apple7/8 (`OXIL_USE_BF16_HW=0`): reads pre-scaled `x_mma` (`half4`) + `x_unscale`.
kernel void oxil_qgemm_mma_wn4(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;
  const uint m_lo = min(8u, p.M);
#if OXIL_L16
  const uint m_hi = (p.M > 8u) ? min(8u, p.M - 8u) : 0u;
  const uint n_sg = tgp.y * 16u + sg * 8u;
  alignas(16) threadgroup OxilMmaT x_s[2 * 16 * X_STRIDE];
  threadgroup OxilMmaT* my_xs = x_s + sg * (16u * X_STRIDE);
#else
  const uint n_sg = tgp.y * 32u + sg * 16u;
  alignas(16) threadgroup OxilMmaT x_s[2 * 8 * X_STRIDE];
  threadgroup OxilMmaT* my_xs = x_s + sg * (8u * X_STRIDE);
#endif
  alignas(16) threadgroup OxilMmaT sg_w[2 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t W_STEP = size_t(BK) * size_t(OXIL_BITS) / 8u;
  const size_t c16_off = size_t(c16 * 16u) * size_t(OXIL_BITS) / 8u;

  const uint out_r0 = n_sg + r_loc;
  const bool ok0 = (out_r0 < p.N);
  const uint src_r0 = ok0 ? oxil_map_row(out_r0, p) : 0u;
  const device uint8_t* wp0 = w + size_t(src_r0) * w_row_bytes + c16_off;
  const device OxilStorageT* sp0 = scales + size_t(src_r0) * n_groups;
  const device OxilStorageT* bp0 = biases + size_t(src_r0) * n_groups;
#if !OXIL_L16
  const uint out_r1 = n_sg + 8u + r_loc;
  const bool ok1 = (out_r1 < p.N);
  const uint src_r1 = ok1 ? oxil_map_row(out_r1, p) : 0u;
  const device uint8_t* wp1 = w + size_t(src_r1) * w_row_bytes + c16_off;
  const device OxilStorageT* sp1 = scales + size_t(src_r1) * n_groups;
  const device OxilStorageT* bp1 = biases + size_t(src_r1) * n_groups;
#endif

  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#if OXIL_USE_BF16_HW
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const device ushort* x_raw = reinterpret_cast<const device ushort*>(x_in);
#endif
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint xr = r_loc;
  const uint xc16 = c16 * 16u;

  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_xs + xr * X_STRIDE + xc16);
#if OXIL_USE_BF16_HW
    if (xr < p.M) {
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(xr) * size_t(p.K) + size_t(k_base + xc16));
      if (x_f16) {
        xd[0] = bfloat4(as_type<half4>(xp[0])); xd[1] = bfloat4(as_type<half4>(xp[1]));
        xd[2] = bfloat4(as_type<half4>(xp[2])); xd[3] = bfloat4(as_type<half4>(xp[3]));
      } else {
        xd[0] = as_type<bfloat4>(xp[0]); xd[1] = as_type<bfloat4>(xp[1]);
        xd[2] = as_type<bfloat4>(xp[2]); xd[3] = as_type<bfloat4>(xp[3]);
      }
    } else {
      xd[0] = bfloat4(0.0bf); xd[1] = bfloat4(0.0bf); xd[2] = bfloat4(0.0bf); xd[3] = bfloat4(0.0bf);
    }
#else
    const device half4* xp = reinterpret_cast<const device half4*>(
        x_in + size_t(xr) * size_t(p.K) + size_t(k_base + xc16));
    xd[0] = xp[0]; xd[1] = xp[1]; xd[2] = xp[2]; xd[3] = xp[3];
#endif
#if OXIL_L16
    threadgroup vec<OxilMmaT, 4>* xd1 =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_xs + (8u + xr) * X_STRIDE + xc16);
#if OXIL_USE_BF16_HW
    if (8u + xr < p.M) {
      const device ushort4* xp1 = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(8u + xr) * size_t(p.K) + size_t(k_base + xc16));
      if (x_f16) {
        xd1[0] = bfloat4(as_type<half4>(xp1[0])); xd1[1] = bfloat4(as_type<half4>(xp1[1]));
        xd1[2] = bfloat4(as_type<half4>(xp1[2])); xd1[3] = bfloat4(as_type<half4>(xp1[3]));
      } else {
        xd1[0] = as_type<bfloat4>(xp1[0]); xd1[1] = as_type<bfloat4>(xp1[1]);
        xd1[2] = as_type<bfloat4>(xp1[2]); xd1[3] = as_type<bfloat4>(xp1[3]);
      }
    } else {
      xd1[0] = bfloat4(0.0bf); xd1[1] = bfloat4(0.0bf); xd1[2] = bfloat4(0.0bf); xd1[3] = bfloat4(0.0bf);
    }
#else
    const device half4* xp1 = reinterpret_cast<const device half4*>(
        x_in + size_t(8u + xr) * size_t(p.K) + size_t(k_base + xc16));
    xd1[0] = xp1[0]; xd1[1] = xp1[1]; xd1[2] = xp1[2]; xd1[3] = xp1[3];
#endif
#endif

    const uint g = (k_base + xc16) / uint(OXIL_GS);
    if (ok0) {
      oxil_dequant16_fast(wp0, oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, my_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm, acc0);
#if OXIL_L16
      if (m_hi > 0u) {
        simdgroup_load(xm, my_xs + 8u * X_STRIDE + uint(c) * 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
      }
#endif
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#if !OXIL_L16
    if (ok1) {
      oxil_dequant16_fast(wp1, oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, my_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    wp1 += W_STEP;
#endif
    wp0 += W_STEP;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  simdgroup_store(acc0, out_s, 8u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u;
    const uint c = e & 7u;
    if (r < m_lo && (n_sg + c) < p.N) {
#if OXIL_USE_BF16_HW
      const float val = out_s[e];
#else
      const float val = out_s[e] * x_unscale[r];
#endif
      y[size_t(r) * y_stride + y_col_off + size_t(n_sg + c)] = oxil_st16(val, y_f16);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
#if OXIL_L16
  if (m_hi > 0u) {
    simdgroup_store(acc1, out_s, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_hi && (n_sg + c) < p.N) {
#if OXIL_USE_BF16_HW
        const float val = out_s[e];
#else
        const float val = out_s[e] * x_unscale[8u + r];
#endif
        y[size_t(8u + r) * y_stride + y_col_off + size_t(n_sg + c)] = oxil_st16(val, y_f16);
      }
    }
  }
#else
  simdgroup_store(acc1, out_s, 8u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u;
    const uint c = e & 7u;
    if (r < m_lo && (n_sg + 8u + c) < p.N) {
#if OXIL_USE_BF16_HW
      const float val = out_s[e];
#else
      const float val = out_s[e] * x_unscale[r];
#endif
      y[size_t(r) * y_stride + y_col_off + size_t(n_sg + 8u + c)] = oxil_st16(val, y_f16);
    }
  }
#endif
}
)";
  hdr += build_qgemm_m3_argmax_source();
  hdr += build_qgemm_m3_qmv_source();
  return hdr;
}

}  // namespace oxil::metal
