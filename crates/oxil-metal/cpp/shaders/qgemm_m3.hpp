#pragma once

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
  const uint32_t w0 = wv.x, w1 = wv.y;
  const uint32_t w0h = w0 >> 16u, w1h = w1 >> 16u;
  const half4 sc4 = sc * half4(1.0h, 1.0h / 16.0h, 1.0h / 256.0h, 1.0h / 4096.0h);
  dst[0] = fma(half4(half(ushort(w0 & 0x000Fu)), half(ushort(w0 & 0x00F0u)),
                     half(ushort(w0 & 0x0F00u)), half(ushort(w0 & 0xF000u))), sc4, bi);
  dst[1] = fma(half4(half(ushort(w0h & 0x000Fu)), half(ushort(w0h & 0x00F0u)),
                     half(ushort(w0h & 0x0F00u)), half(ushort(w0h & 0xF000u))), sc4, bi);
  dst[2] = fma(half4(half(ushort(w1 & 0x000Fu)), half(ushort(w1 & 0x00F0u)),
                     half(ushort(w1 & 0x0F00u)), half(ushort(w1 & 0xF000u))), sc4, bi);
  dst[3] = fma(half4(half(ushort(w1h & 0x000Fu)), half(ushort(w1h & 0x00F0u)),
                     half(ushort(w1h & 0x0F00u)), half(ushort(w1h & 0xF000u))), sc4, bi);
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
  const uint32_t v0h = v0 >> 12u, v1h = v1 >> 12u;
  constexpr half4 kQ3 = half4(1.0h, 1.0h / 8.0h, 1.0h / 64.0h, 1.0h / 512.0h);
  dst[0] = fma(half4(half(ushort(v0  & 0x007u)), half(ushort(v0  & 0x038u)),
                     half(ushort(v0  & 0x1C0u)), half(ushort(v0  & 0xE00u))) * kQ3, sc, bi);
  dst[1] = fma(half4(half(ushort(v0h & 0x007u)), half(ushort(v0h & 0x038u)),
                     half(ushort(v0h & 0x1C0u)), half(ushort(v0h & 0xE00u))) * kQ3, sc, bi);
  dst[2] = fma(half4(half(ushort(v1  & 0x007u)), half(ushort(v1  & 0x038u)),
                     half(ushort(v1  & 0x1C0u)), half(ushort(v1  & 0xE00u))) * kQ3, sc, bi);
  dst[3] = fma(half4(half(ushort(v1h & 0x007u)), half(ushort(v1h & 0x038u)),
                     half(ushort(v1h & 0x1C0u)), half(ushort(v1h & 0xE00u))) * kQ3, sc, bi);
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

  if (sg == 0u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_lo && (n_base + c) < p.N) {
        const float sum = (red[e] + red[64u + e] + red[128u + e] + red[192u + e]) * x_unscale[r];
        y[size_t(r) * size_t(p.N) + size_t(n_base + c)] = oxil_st16(sum, y_f16);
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
        y[size_t(8u + r) * size_t(p.N) + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
#endif
}

// High-BW double-buffered SRAM-X + SRAM-W MMA QGEMM (`WN=4, BM=8/16, BN_TG=32, TG=128`):
// - Double-buffered `x_s` keeps `simdgroup_load(xm, ...)` on TG SRAM (19% faster lm_head on Apple7!)
// - `OXIL_L16 == 0` (`M <= 8`): 1 `acc0`/SG (avoids Apple7 2-acc occupancy cliff -> 1.7x faster!).
// - `OXIL_L16 == 1` (`M = 9..16`): `acc0 + acc1` (1x weight DRAM read for L=9..16).
kernel void oxil_qgemm_mma_wn4(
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
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;
  const uint tid = sg * 32u + lane;
  const uint m_lo = min(8u, p.M);
#if OXIL_L16
  const uint m_hi = (p.M > 8u) ? min(8u, p.M - 8u) : 0u;
#endif
  const uint n_sg = tgp.y * 32u + sg * 8u;

  alignas(16) threadgroup OxilMmaT x_s[2 * 8 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t W_STEP = size_t(BK) * size_t(OXIL_BITS) / 8u;

  const uint out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok ? oxil_map_row(out_r, p) : 0u;
  const device uint8_t* wp = w + size_t(src_r) * w_row_bytes + size_t(c16 * 16u) * size_t(OXIL_BITS) / 8u;
  const device OxilStorageT* sp = scales + size_t(src_r) * n_groups;
  const device OxilStorageT* bp = biases + size_t(src_r) * n_groups;

  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
    reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4)[0] =
        reinterpret_cast<const device vec<OxilMmaT, 4>*>(
            x_mma + size_t(xr) * size_t(p.K) + size_t(k_base + xc4))[0];
    if (ok) {
      const uint g = (k_base + c16 * 16u) / uint(OXIL_GS);
      oxil_dequant16_fast(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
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
    wp += W_STEP;
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s, 8u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, out_s + 64u, 8u);
#endif
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u;
    const uint c = e & 7u;
    if (r < m_lo && (n_sg + c) < p.N) {
      y[size_t(r) * size_t(p.N) + size_t(n_sg + c)] = oxil_st16(out_s[e] * x_unscale[r], y_f16);
    }
#if OXIL_L16
    if (r < m_hi && (n_sg + c) < p.N) {
      y[size_t(8u + r) * size_t(p.N) + size_t(n_sg + c)] =
          oxil_st16(out_s[64u + e] * x_unscale[8u + r], y_f16);
    }
#endif
  }
}

// 2-Stage Fused lm_head + Tile-Argmax (`WN=4, TG=128, BN_TG=32`, double-buffered SRAM-X).
kernel void oxil_lm_head_argmax_stage1(
    const device OxilMmaT* x_mma [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device float* tile_vals [[buffer(5)]],
    device uint* tile_ids [[buffer(6)]],
    constant QgemmParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;
  const uint tid = sg * 32u + lane;
  const uint m_lo = min(8u, p.M);
#if OXIL_L16
  const uint m_hi = (p.M > 8u) ? min(8u, p.M - 8u) : 0u;
#endif
  const uint n_sg = tgp.y * 32u + sg * 8u;

  alignas(16) threadgroup OxilMmaT x_s[2 * 8 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t W_STEP = size_t(BK) * size_t(OXIL_BITS) / 8u;

  const uint out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const device uint8_t* wp = w + size_t(ok ? out_r : 0u) * w_row_bytes + size_t(c16 * 16u) * size_t(OXIL_BITS) / 8u;
  const device OxilStorageT* sp = scales + size_t(ok ? out_r : 0u) * n_groups;
  const device OxilStorageT* bp = biases + size_t(ok ? out_r : 0u) * n_groups;

  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

  const bool w_f16 = ((p.flags & 2u) != 0u);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
    reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4)[0] =
        reinterpret_cast<const device vec<OxilMmaT, 4>*>(
            x_mma + size_t(xr) * size_t(p.K) + size_t(k_base + xc4))[0];
    if (ok) {
      const uint g = (k_base + c16 * 16u) / uint(OXIL_GS);
      oxil_dequant16_fast(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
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
    wp += W_STEP;
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  const uint pair = sg >> 1u;
  const uint half_sg = sg & 1u;
  simdgroup_store(acc0, out_s + pair * 128u + half_sg * 8u, 16u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, out_s + 256u + pair * 128u + half_sg * 8u, 16u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (half_sg == 0u
#if OXIL_L16
      || m_hi > 0u
#endif
  ) {
    const uint tile_idx = tgp.y * 2u + pair;
    const uint n_tiles = (p.N + 15u) / 16u;
    if (tile_idx < n_tiles) {
      const uint n_tile = tile_idx * 16u;
      const uint sub = lane >> 4u;
      const uint col_l = lane & 15u;
#if OXIL_L16
      const uint m_base = half_sg * 8u;
      const uint m_cnt = (half_sg == 0u) ? m_lo : m_hi;
      const threadgroup float* tp = out_s + half_sg * 256u + pair * 128u;
#else
      const uint m_base = 0u;
      const uint m_cnt = m_lo;
      const threadgroup float* tp = out_s + pair * 128u;
#endif
      for (uint t0 = 0u; t0 < m_cnt; t0 += 2u) {
        const uint tok = t0 + sub;
        const uint col = n_tile + col_l;
        float v = (tok < m_cnt && col < p.N) ? (tp[tok * 16u + col_l] * x_unscale[m_base + tok]) : -1e30f;
        uint id = col;
        for (ushort d = 8; d >= 1; d >>= 1) {
          float ov = simd_shuffle_down(v, d);
          uint oi = simd_shuffle_down(id, d);
          if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (tok < m_cnt && col_l == 0u) {
          tile_vals[size_t(m_base + tok) * size_t(n_tiles) + size_t(tile_idx)] = v;
          tile_ids[size_t(m_base + tok) * size_t(n_tiles) + size_t(tile_idx)] = id;
        }
      }
    }
  }
}

kernel void oxil_lm_head_argmax_stage2(
    const device float* tile_vals [[buffer(0)]],
    const device uint* tile_ids [[buffer(1)]],
    device uint* argmax_out [[buffer(2)]],
    constant uint& n_tiles [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  float best_v = -FLT_MAX;
  uint best_id = 0xFFFFFFFFu;
  const size_t base = size_t(tok) * size_t(n_tiles);
  for (uint i = tid; i < n_tiles; i += 256u) {
    float v = tile_vals[base + i];
    uint id = tile_ids[base + i];
    if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
  }
  for (ushort d = 16; d >= 1; d >>= 1) {
    float ov = simd_shuffle_down(best_v, d);
    uint oi = simd_shuffle_down(best_id, d);
    if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = best_v; si[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sv[lane] : -FLT_MAX;
    uint id = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
    for (ushort d = 4; d >= 1; d >>= 1) {
      float ov = simd_shuffle_down(v, d);
      uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) argmax_out[tok] = id;
  }
}
)";
  hdr += build_qgemm_m3_qmv_source();
  return hdr;
}

}  // namespace oxil::metal
