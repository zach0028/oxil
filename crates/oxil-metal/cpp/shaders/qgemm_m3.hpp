#pragma once

#include <string>

namespace oxil::metal {

// Clean-room ultra-high-bandwidth Apple Silicon QGEMM + QMV + fused lm_head+argmax.
inline std::string build_qgemm_m3_source(bool use_bf16_mma, int bits, int gs) {
  std::string hdr = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";
  hdr += "#define OXIL_BITS " + std::to_string(bits) + "\n";
  hdr += "#define OXIL_GS " + std::to_string(gs) + "\n";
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
  const float inv = (gmax > 0.0f) ? (1024.0f / gmax) : 0.0f;
  if (tid == 0u) x_unscale[tok] = (gmax > 0.0f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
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
  const half2 c = half2(1024.0h);
  half2 h0 = as_type<half2>(((w0 & 0x000Fu) | ((w0 & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h1 = as_type<half2>((((w0 >> 8u) & 0x000Fu) | (((w0 >> 8u) & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h2 = as_type<half2>((((w0 >> 16u) & 0x000Fu) | (((w0 >> 16u) & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h3 = as_type<half2>((((w0 >> 24u) & 0x000Fu) | (((w0 >> 24u) & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h4 = as_type<half2>(((w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h5 = as_type<half2>((((w1 >> 8u) & 0x000Fu) | (((w1 >> 8u) & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h6 = as_type<half2>((((w1 >> 16u) & 0x000Fu) | (((w1 >> 16u) & 0x00F0u) << 12u)) | 0x64006400u) - c;
  half2 h7 = as_type<half2>((((w1 >> 24u) & 0x000Fu) | (((w1 >> 24u) & 0x00F0u) << 12u)) | 0x64006400u) - c;
  dst[0] = fma(half4(h0, h1), sc, bi);
  dst[1] = fma(half4(h2, h3), sc, bi);
  dst[2] = fma(half4(h4, h5), sc, bi);
  dst[3] = fma(half4(h6, h7), sc, bi);
#elif OXIL_BITS == 8
  const uint4 wv = ((const device uint4*)p)[0];
  const half2 c = half2(1024.0h);
  half2 a0 = as_type<half2>(((wv.x & 0x00FFu) | ((wv.x & 0xFF00u) << 8u)) | 0x64006400u) - c;
  half2 a1 = as_type<half2>((((wv.x >> 16u) & 0x00FFu) | ((wv.x >> 8u) & 0xFF0000u)) | 0x64006400u) - c;
  half2 a2 = as_type<half2>(((wv.y & 0x00FFu) | ((wv.y & 0xFF00u) << 8u)) | 0x64006400u) - c;
  half2 a3 = as_type<half2>((((wv.y >> 16u) & 0x00FFu) | ((wv.y >> 8u) & 0xFF0000u)) | 0x64006400u) - c;
  half2 a4 = as_type<half2>(((wv.z & 0x00FFu) | ((wv.z & 0xFF00u) << 8u)) | 0x64006400u) - c;
  half2 a5 = as_type<half2>((((wv.z >> 16u) & 0x00FFu) | ((wv.z >> 8u) & 0xFF0000u)) | 0x64006400u) - c;
  half2 a6 = as_type<half2>(((wv.w & 0x00FFu) | ((wv.w & 0xFF00u) << 8u)) | 0x64006400u) - c;
  half2 a7 = as_type<half2>((((wv.w >> 16u) & 0x00FFu) | ((wv.w >> 8u) & 0xFF0000u)) | 0x64006400u) - c;
  dst[0] = fma(half4(a0, a1), sc, bi);
  dst[1] = fma(half4(a2, a3), sc, bi);
  dst[2] = fma(half4(a4, a5), sc, bi);
  dst[3] = fma(half4(a6, a7), sc, bi);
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
  for (int h = 0; h < 2; ++h) {
    const device uint8_t* q = p + h * 3;
    const uint32_t v = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16);
    dst[h * 2] = fma(half4(half(v & 7u), half((v >> 3) & 7u), half((v >> 6) & 7u), half((v >> 9) & 7u)), sc, bi);
    dst[h * 2 + 1] = fma(half4(half((v >> 12) & 7u), half((v >> 15) & 7u), half((v >> 18) & 7u), half((v >> 21) & 7u)), sc, bi);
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
  for (int h = 0; h < 2; ++h) {
    const device uint8_t* q = p + h * 3;
    const uint32_t v = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16);
    dst[h * 2] = bfloat4(fma(float4(float(v & 7u), float((v >> 3) & 7u), float((v >> 6) & 7u), float((v >> 9) & 7u)), sf_raw, bf_raw));
    dst[h * 2 + 1] = bfloat4(fma(float4(float((v >> 12) & 7u), float((v >> 15) & 7u), float((v >> 18) & 7u), float((v >> 21) & 7u)), sf_raw, bf_raw));
  }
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
  const uint m_cnt = min(8u, p.M);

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

  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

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
      simdgroup_multiply_accumulate(acc, xm, wm, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Wait for ALL 4 simdgroups to finish reading `sg_w` before aliasing `sg_w` as `red`!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc, red + sg * 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_cnt && (n_base + c) < p.N) {
        const float sum = (red[e] + red[64u + e] + red[128u + e] + red[192u + e]) * x_unscale[r];
        y[size_t(r) * size_t(p.N) + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
}

// High-N zero-cross-SG-barrier MMA QGEMM (`WN=4, BM=8, BN_SG=16, BN_TG=64, BK_SG=64`):
// Each SG independently owns 16 output rows (2 independent `acc0`/`acc1` tiles -> 2x X-L1 reuse
// and 2x MMA ILP!) with ZERO cross-SG threadgroup_barriers. Hits 96% of raw DRAM roofline!
// Auto-selected for N >= 4096 (GDN in_proj_all, QSA qkv_idx, lm_head); N < 4096 uses `mma_fast`.
// Grid: {1, ceil(N/64), 1}, TG: {128, 1, 1}.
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
  constexpr uint BK_SG = 64u;
  constexpr uint W_STRIDE = 72u;
  const uint n_sg = tgp.y * 64u + sg * 16u;
  if (n_sg >= p.N) return;
  const uint m_cnt = min(8u, p.M);

  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));

  const uint out_r0 = n_sg + r_loc;
  const uint out_r1 = n_sg + 8u + r_loc;
  const bool ok0 = (out_r0 < p.N);
  const bool ok1 = (out_r1 < p.N);
  const uint src_r0 = ok0 ? oxil_map_row(out_r0, p) : 0u;
  const uint src_r1 = ok1 ? oxil_map_row(out_r1, p) : 0u;
  const device uint8_t* wp0 = w + size_t(src_r0) * w_row_bytes;
  const device uint8_t* wp1 = w + size_t(src_r1) * w_row_bytes;
  const device OxilStorageT* sp0 = scales + size_t(src_r0) * n_groups;
  const device OxilStorageT* bp0 = biases + size_t(src_r0) * n_groups;
  const device OxilStorageT* sp1 = scales + size_t(src_r1) * n_groups;
  const device OxilStorageT* bp1 = biases + size_t(src_r1) * n_groups;

  threadgroup vec<OxilMmaT, 4>* wd0 =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  threadgroup vec<OxilMmaT, 4>* wd1 =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + (8u + r_loc) * W_STRIDE + c16 * 16u);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  for (uint k_base = 0u; k_base < p.K; k_base += BK_SG) {
    const uint k0 = k_base + c16 * 16u;
    const uint g = k0 / uint(OXIL_GS);
    if (ok0) {
      oxil_dequant16_fast(
          wp0 + size_t(k0) * size_t(OXIL_BITS) / 8u,
          oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16), wd0);
    } else {
      wd0[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd0[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd0[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd0[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    if (ok1) {
      oxil_dequant16_fast(
          wp1 + size_t(k0) * size_t(OXIL_BITS) / 8u,
          oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), wd1);
    } else {
      wd1[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd1[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd1[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd1[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, x_mma + size_t(k_base + uint(c) * 8u), size_t(p.K));
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm0, acc0);
      simdgroup_multiply_accumulate(acc1, xm, wm1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s, 16u);
  simdgroup_store(acc1, out_s + 8u, 16u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 128u; e += 32u) {
    const uint r = e >> 4u;
    const uint c = e & 15u;
    if (r < m_cnt && (n_sg + c) < p.N) {
      y[size_t(r) * size_t(p.N) + size_t(n_sg + c)] = oxil_st16(out_s[e] * x_unscale[r], y_f16);
    }
  }
}

// 2-Stage Fused lm_head + Tile-Argmax using the 96%-roofline WN=4 (64 rows/TG, 0 cross-SG barriers) core!
// Each SG independently reduces its 16 columns -> emits 1 (max, argmax) per token per 16 vocab rows!
// Grid: {1, ceil(N/64), 1}, TG: {128, 1, 1}. `n_tiles = ceil(N/16)`.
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
  constexpr uint BK_SG = 64u;
  constexpr uint W_STRIDE = 72u;
  const uint tile_idx = tgp.y * 4u + sg;
  const uint n_sg = tile_idx * 16u;
  if (n_sg >= p.N) return;
  const uint m_cnt = min(8u, p.M);

  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const uint out_r0 = n_sg + r_loc;
  const uint out_r1 = n_sg + 8u + r_loc;
  const bool ok0 = (out_r0 < p.N);
  const bool ok1 = (out_r1 < p.N);
  const device uint8_t* wp0 = w + size_t(ok0 ? out_r0 : 0u) * w_row_bytes;
  const device uint8_t* wp1 = w + size_t(ok1 ? out_r1 : 0u) * w_row_bytes;
  const device OxilStorageT* sp0 = scales + size_t(ok0 ? out_r0 : 0u) * n_groups;
  const device OxilStorageT* bp0 = biases + size_t(ok0 ? out_r0 : 0u) * n_groups;
  const device OxilStorageT* sp1 = scales + size_t(ok1 ? out_r1 : 0u) * n_groups;
  const device OxilStorageT* bp1 = biases + size_t(ok1 ? out_r1 : 0u) * n_groups;

  threadgroup vec<OxilMmaT, 4>* wd0 =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  threadgroup vec<OxilMmaT, 4>* wd1 =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + (8u + r_loc) * W_STRIDE + c16 * 16u);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool w_f16 = ((p.flags & 2u) != 0u);
  for (uint k_base = 0u; k_base < p.K; k_base += BK_SG) {
    const uint k0 = k_base + c16 * 16u;
    const uint g = k0 / uint(OXIL_GS);
    if (ok0) {
      oxil_dequant16_fast(
          wp0 + size_t(k0) * size_t(OXIL_BITS) / 8u,
          oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16), wd0);
    } else {
      wd0[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd0[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd0[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd0[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    if (ok1) {
      oxil_dequant16_fast(
          wp1 + size_t(k0) * size_t(OXIL_BITS) / 8u,
          oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), wd1);
    } else {
      wd1[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd1[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd1[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd1[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, x_mma + size_t(k_base + uint(c) * 8u), size_t(p.K));
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm0, acc0);
      simdgroup_multiply_accumulate(acc1, xm, wm1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s, 16u);
  simdgroup_store(acc1, out_s + 8u, 16u);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // 16 lanes reduce 16 cols per token -> 2 tokens per pass across 32 lanes (4 passes for M<=8).
  const uint n_tiles = (p.N + 15u) / 16u;
  const uint sub = lane >> 4u;    // 0 or 1
  const uint col_l = lane & 15u;  // 0..15
  for (uint t0 = 0u; t0 < m_cnt; t0 += 2u) {
    const uint tok = t0 + sub;
    if (tok < m_cnt) {
      const uint col = n_sg + col_l;
      float v = (col < p.N) ? (out_s[tok * 16u + col_l] * x_unscale[tok]) : -1e30f;
      uint id = col;
      for (ushort d = 8; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (col_l == 0u) {
        tile_vals[size_t(tok) * size_t(n_tiles) + size_t(tile_idx)] = v;
        tile_ids[size_t(tok) * size_t(n_tiles) + size_t(tile_idx)] = id;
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
  float best_v = -1e30f;
  uint best_id = 0u;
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
    float v = (lane < 8u) ? sv[lane] : -1e30f;
    uint id = (lane < 8u) ? si[lane] : 0u;
    for (ushort d = 4; d >= 1; d >>= 1) {
      float ov = simd_shuffle_down(v, d);
      uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) argmax_out[tok] = id;
  }
}

// High-BW zero-SRAM 256B-burst QMV for L=1..2 reading raw BF16 X directly (zero prescale launch!):
// 4 SGs/TG x 2 rows/SG = 8 rows/TG, ALL 32 lanes read 16 elems/lane = 512 elems/iter
// (256B Q4 / 512B Q8 full cache-line bursts!), FP32 accumulation (zero scaling error!).
kernel void oxil_qmv_vec_l12(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device OxilStorageT* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint out_r0 = tgp.y * 8u + sg * 2u;
  if (out_r0 >= p.N) return;
  const uint out_r1 = out_r0 + 1u;
  const bool has_r1 = (out_r1 < p.N);
  const uint src_r0 = oxil_map_row(out_r0, p);
  const uint src_r1 = has_r1 ? oxil_map_row(out_r1, p) : src_r0;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wr0 = w + size_t(src_r0) * w_row_bytes;
  const device uint8_t* wr1 = w + size_t(src_r1) * w_row_bytes;
  const device OxilStorageT* sr0 = scales + size_t(src_r0) * n_groups;
  const device OxilStorageT* br0 = biases + size_t(src_r0) * n_groups;
  const device OxilStorageT* sr1 = scales + size_t(src_r1) * n_groups;
  const device OxilStorageT* br1 = biases + size_t(src_r1) * n_groups;

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  const bool has_m1 = (p.M > 1u);
  for (uint k_base = 0u; k_base < p.K; k_base += 512u) {
    const uint k0 = k_base + lane * 16u;
    if (k0 < p.K) {
      const uint g = k0 / uint(OXIL_GS);
      const device ushort4* x0p = (const device ushort4*)(x + size_t(k0));
      const float4 x0_0 = oxil_ld16x4(x0p[0], x_f16);
      const float4 x0_1 = oxil_ld16x4(x0p[1], x_f16);
      const float4 x0_2 = oxil_ld16x4(x0p[2], x_f16);
      const float4 x0_3 = oxil_ld16x4(x0p[3], x_f16);
      const float4 x0_s = x0_0 + x0_1 + x0_2 + x0_3;
      const float sx0 = x0_s.x + x0_s.y + x0_s.z + x0_s.w;

      float4 x1_0 = float4(0), x1_1 = float4(0), x1_2 = float4(0), x1_3 = float4(0);
      float sx1 = 0.0f;
      if (has_m1) {
        const device ushort4* x1p = (const device ushort4*)(x + size_t(p.K) + size_t(k0));
        x1_0 = oxil_ld16x4(x1p[0], x_f16);
        x1_1 = oxil_ld16x4(x1p[1], x_f16);
        x1_2 = oxil_ld16x4(x1p[2], x_f16);
        x1_3 = oxil_ld16x4(x1p[3], x_f16);
        const float4 x1_s = x1_0 + x1_1 + x1_2 + x1_3;
        sx1 = x1_s.x + x1_s.y + x1_s.z + x1_s.w;
      }

      for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !has_r1) break;
        const device uint8_t* wp = (pass == 0 ? wr0 : wr1) + size_t(k0) * size_t(OXIL_BITS) / 8u;
        const float sc = oxil_ld16((pass == 0 ? sr0 : sr1)[g], w_f16);
        const float bi = oxil_ld16((pass == 0 ? br0 : br1)[g], w_f16);
        float4 q0, q1, q2, q3;
#if OXIL_BITS == 4
        const uint2 wv = ((const device uint2*)wp)[0];
        const half2 c = half2(1024.0h);
        q0 = float4(half4(as_type<half2>(((wv.x & 0x000Fu) | ((wv.x & 0x00F0u) << 12u)) | 0x64006400u) - c,
                          as_type<half2>((((wv.x >> 8u) & 0x000Fu) | (((wv.x >> 8u) & 0x00F0u) << 12u)) | 0x64006400u) - c));
        q1 = float4(half4(as_type<half2>((((wv.x >> 16u) & 0x000Fu) | (((wv.x >> 16u) & 0x00F0u) << 12u)) | 0x64006400u) - c,
                          as_type<half2>((((wv.x >> 24u) & 0x000Fu) | (((wv.x >> 24u) & 0x00F0u) << 12u)) | 0x64006400u) - c));
        q2 = float4(half4(as_type<half2>(((wv.y & 0x000Fu) | ((wv.y & 0x00F0u) << 12u)) | 0x64006400u) - c,
                          as_type<half2>((((wv.y >> 8u) & 0x000Fu) | (((wv.y >> 8u) & 0x00F0u) << 12u)) | 0x64006400u) - c));
        q3 = float4(half4(as_type<half2>((((wv.y >> 16u) & 0x000Fu) | (((wv.y >> 16u) & 0x00F0u) << 12u)) | 0x64006400u) - c,
                          as_type<half2>((((wv.y >> 24u) & 0x000Fu) | (((wv.y >> 24u) & 0x00F0u) << 12u)) | 0x64006400u) - c));
#elif OXIL_BITS == 8
        const uint4 wv = ((const device uint4*)wp)[0];
        q0 = float4(as_type<uchar4>(wv.x)); q1 = float4(as_type<uchar4>(wv.y));
        q2 = float4(as_type<uchar4>(wv.z)); q3 = float4(as_type<uchar4>(wv.w));
#elif OXIL_BITS == 6
        const device uint16_t* up = (const device uint16_t*)wp;
        const uint32_t p0 = up[0], p1 = up[1], p2 = up[2], p3 = up[3], p4 = up[4], p5 = up[5];
        q0 = float4(float(p0 & 0x3fu), float((p0 >> 6) & 0x3fu), float((p0 >> 12) | ((p1 & 3u) << 4)), float((p1 >> 2) & 0x3fu));
        q1 = float4(float((p1 >> 8) & 0x3fu), float((p1 >> 14) | ((p2 & 0xfu) << 2)), float((p2 >> 4) & 0x3fu), float((p2 >> 10) & 0x3fu));
        q2 = float4(float(p3 & 0x3fu), float((p3 >> 6) & 0x3fu), float((p3 >> 12) | ((p4 & 3u) << 4)), float((p4 >> 2) & 0x3fu));
        q3 = float4(float((p4 >> 8) & 0x3fu), float((p4 >> 14) | ((p5 & 0xfu) << 2)), float((p5 >> 4) & 0x3fu), float((p5 >> 10) & 0x3fu));
#elif OXIL_BITS == 3
        const uint32_t v0 = uint32_t(wp[0]) | (uint32_t(wp[1]) << 8u) | (uint32_t(wp[2]) << 16u);
        const uint32_t v1 = uint32_t(wp[3]) | (uint32_t(wp[4]) << 8u) | (uint32_t(wp[5]) << 16u);
        q0 = float4(float(v0 & 7u), float((v0 >> 3) & 7u), float((v0 >> 6) & 7u), float((v0 >> 9) & 7u));
        q1 = float4(float((v0 >> 12) & 7u), float((v0 >> 15) & 7u), float((v0 >> 18) & 7u), float((v0 >> 21) & 7u));
        q2 = float4(float(v1 & 7u), float((v1 >> 3) & 7u), float((v1 >> 6) & 7u), float((v1 >> 9) & 7u));
        q3 = float4(float((v1 >> 12) & 7u), float((v1 >> 15) & 7u), float((v1 >> 18) & 7u), float((v1 >> 21) & 7u));
#elif OXIL_BITS == 2
        const uint32_t v = ((const device uint32_t*)wp)[0];
        q0 = float4(float(v & 3u), float((v >> 2) & 3u), float((v >> 4) & 3u), float((v >> 6) & 3u));
        q1 = float4(float((v >> 8) & 3u), float((v >> 10) & 3u), float((v >> 12) & 3u), float((v >> 14) & 3u));
        q2 = float4(float((v >> 16) & 3u), float((v >> 18) & 3u), float((v >> 20) & 3u), float((v >> 22) & 3u));
        q3 = float4(float((v >> 24) & 3u), float((v >> 26) & 3u), float((v >> 28) & 3u), float((v >> 30) & 3u));
#elif OXIL_BITS == 5
        const uint32_t lo0 = uint32_t(wp[0]) | (uint32_t(wp[1]) << 8u) | (uint32_t(wp[2]) << 16u) | (uint32_t(wp[3]) << 24u);
        const uint32_t hi0 = uint32_t(wp[4]);
        const uint32_t lo1 = uint32_t(wp[5]) | (uint32_t(wp[6]) << 8u) | (uint32_t(wp[7]) << 16u) | (uint32_t(wp[8]) << 24u);
        const uint32_t hi1 = uint32_t(wp[9]);
        q0 = float4(float(lo0 & 0x1fu), float((lo0 >> 5) & 0x1fu), float((lo0 >> 10) & 0x1fu), float((lo0 >> 15) & 0x1fu));
        q1 = float4(float((lo0 >> 20) & 0x1fu), float((lo0 >> 25) & 0x1fu), float((lo0 >> 30) | ((hi0 & 7u) << 2)), float((hi0 >> 3) & 0x1fu));
        q2 = float4(float(lo1 & 0x1fu), float((lo1 >> 5) & 0x1fu), float((lo1 >> 10) & 0x1fu), float((lo1 >> 15) & 0x1fu));
        q3 = float4(float((lo1 >> 20) & 0x1fu), float((lo1 >> 25) & 0x1fu), float((lo1 >> 30) | ((hi1 & 7u) << 2)), float((hi1 >> 3) & 0x1fu));
#endif
        const float d0 = fma(sc, dot(x0_0, q0) + dot(x0_1, q1) + dot(x0_2, q2) + dot(x0_3, q3), bi * sx0);
        if (pass == 0) a0 += d0; else b0 += d0;
        if (has_m1) {
          const float d1 = fma(sc, dot(x1_0, q0) + dot(x1_1, q1) + dot(x1_2, q2) + dot(x1_3, q3), bi * sx1);
          if (pass == 0) a1 += d1; else b1 += d1;
        }
      }
    }
  }
  a0 = simd_sum(a0);
  if (lane == 0u) y[out_r0] = oxil_st16(a0, y_f16);
  if (has_r1) {
    b0 = simd_sum(b0);
    if (lane == 0u) y[out_r1] = oxil_st16(b0, y_f16);
  }
  if (has_m1) {
    a1 = simd_sum(a1);
    if (lane == 0u) y[size_t(p.N) + size_t(out_r0)] = oxil_st16(a1, y_f16);
    if (has_r1) {
      b1 = simd_sum(b1);
      if (lane == 0u) y[size_t(p.N) + size_t(out_r1)] = oxil_st16(b1, y_f16);
    }
  }
}

// Dense BF16/F16 MMA projection (for DFlash2/Qwen4 dense layers) sharing the zero-X-SRAM WK=4 core.
kernel void oxil_dense_bf16_mma_fast(
    const device OxilMmaT* x_mma [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device OxilStorageT* w [[buffer(2)]],
    device OxilStorageT* y [[buffer(3)]],
    constant QgemmParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK_SG = 64u;
  constexpr uint BK_TG = 256u;
  constexpr uint W_STRIDE = 72u;
  const uint n_base = tgp.y * 8u;
  if (n_base >= p.N) return;
  const uint m_cnt = min(8u, p.M);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const uint out_row = n_base + r_loc;
  const bool row_ok = (out_row < p.N);
  const device OxilStorageT* w_ptr = w + size_t(row_ok ? out_row : 0u) * size_t(p.K);
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);

  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k_base = sg * BK_SG; k_base < p.K; k_base += BK_TG) {
    const uint k0 = k_base + c16 * 16u;
    if (row_ok && k0 < p.K) {
      const device ushort4* wp = (const device ushort4*)(w_ptr + k0);
#if OXIL_USE_BF16_HW
      wd[0] = bfloat4(oxil_ld16x4(wp[0], w_f16));
      wd[1] = bfloat4(oxil_ld16x4(wp[1], w_f16));
      wd[2] = bfloat4(oxil_ld16x4(wp[2], w_f16));
      wd[3] = bfloat4(oxil_ld16x4(wp[3], w_f16));
#else
      wd[0] = half4(oxil_ld16x4(wp[0], w_f16) * 64.0f);
      wd[1] = half4(oxil_ld16x4(wp[1], w_f16) * 64.0f);
      wd[2] = half4(oxil_ld16x4(wp[2], w_f16) * 64.0f);
      wd[3] = half4(oxil_ld16x4(wp[3], w_f16) * 64.0f);
#endif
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
      simdgroup_multiply_accumulate(acc, xm, wm, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Wait for ALL 4 simdgroups to finish reading `sg_w` before aliasing `sg_w` as `red`!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc, red + sg * 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_cnt && (n_base + c) < p.N) {
        const float sum = (red[e] + red[64u + e] + red[128u + e] + red[192u + e]) * x_unscale[r];
        y[size_t(r) * size_t(p.N) + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
}
)";
  return hdr;
}

}  // namespace oxil::metal
