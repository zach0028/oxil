#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators!
// Hardware `matmul2d_descriptor(TM, 32, 64)` covering `TM in {8, 16, 32}` (1-pass up to `B=32`!)
// across 4-bit (`uint4b_format`), 6-bit & 8-bit (cooperative 4 KB SRAM dequant -> `threadgroup tensor`
// -> hardware NAX `multiply_accumulate`), AND dense `bfloat`/`half`, for both BF16 & F16 checkpoints!
inline const char* kQgemmM4NaxSource = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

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

inline float nax_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}

inline ushort nax_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(v)) : as_type<ushort>(bfloat(v));
}

template <typename XT, ushort TM>
inline void qgemm_q4_nax_impl(
    device XT* x,
    device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device ushort* y,
    constant QgemmParams& p,
    uint2 tgp,
    uint tid,
    threadgroup float* x_sum_s) {
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const uint n_groups = p.K / BK;
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
      w + ulong(col0) * (p.K / 2u),
      dextents<int, 2>{int(p.K), n_rem},
      array<int, 2>{1, int(p.K)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto b0 = tb.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  const uint xr = tid >> 4u;
  const uint xc = (tid & 15u) * 4u;
  constexpr uint M_REPS = TM / 8u;

  for (uint g = 0u; g < n_groups; ++g) {
    const uint k = g * BK;
    for (uint mr = 0u; mr < M_REPS; ++mr) {
      const uint r = xr + mr * 8u;
      float ps = 0.0f;
      if (r < uint(m_rem)) {
        const device XT* xp = x + ulong(row0 + r) * p.K + k + xc;
        ps = (float(xp[0]) + float(xp[1])) + (float(xp[2]) + float(xp[3]));
      }
      ps += simd_shuffle_xor(ps, 1);
      ps += simd_shuffle_xor(ps, 2);
      ps += simd_shuffle_xor(ps, 4);
      ps += simd_shuffle_xor(ps, 8);
      if ((tid & 15u) == 0u) x_sum_s[r] = ps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    auto sb = tb.template slice<BK, dynamic_extent>(int(k), 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
    op.run(sa, sb, part);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint lr = uint(idx[1]);
      const uint c = col0 + uint(idx[0]);
      if (lr < uint(m_rem) && c < p.N) {
        const float sc = nax_ld16(scales[ulong(c) * n_groups + g], w_f16);
        const float bi = nax_ld16(biases[ulong(c) * n_groups + g], w_f16);
        acc[i] = fma(part[i], sc, fma(x_sum_s[lr], bi, acc[i]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(acc[i], y_f16);
    }
  }
}

// Hardware NAX for 6-bit (`oQ6e` / `MLX-6bit`) and 8-bit (`oQ8e` / GDN / QSA / `lm_head` Q8):
// Cooperatively dequantizes `[32 x 64]` affine weights into 4 KB threadgroup SRAM (fusing scale
// and bias ONCE per weight element) and runs native `matmul2d` hardware `multiply_accumulate`!
template <typename XT, uint BITS, ushort TM>
inline void qgemm_q68_nax_impl(
    device XT* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device ushort* y,
    constant QgemmParams& p,
    uint2 tgp,
    uint tid,
    threadgroup XT* wb) {
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  const uint r_loc = tid >> 2u;
  const uint c16 = tid & 3u;
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok
      ? ((p.prefix_rows == 0u || out_r < p.prefix_rows) ? out_r : (p.tail_start + (out_r - p.prefix_rows)))
      : 0u;
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K / p.group_size);
  const device uint8_t* w_row = w + ulong(src_r) * w_row_bytes;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup vec<XT, 4>* dst =
      reinterpret_cast<threadgroup vec<XT, 4>*>(wb + r_loc * BK + c16 * 16u);

  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  for (uint k = 0u; k < p.K; k += BK) {
    const uint k0 = k + c16 * 16u;
    if (ok) {
      const uint g = k0 / p.group_size;
      const float sc = nax_ld16(s_row[g], w_f16);
      const float bi = nax_ld16(b_row[g], w_f16);
      if constexpr (BITS == 8u) {
        const uint4 wv = reinterpret_cast<const device uint4*>(w_row + ulong(k0))[0];
        dst[0] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
        dst[1] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
        dst[2] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
        dst[3] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
      } else {
        const device uint32_t* up =
            reinterpret_cast<const device uint32_t*>(w_row + ulong(k0) * 3ULL / 4ULL);
        const uint32_t a0w = up[0], a1w = up[1], a2w = up[2];
        const uint32_t tv[4] = {
            a0w, (a0w >> 24u) | (a1w << 8u), (a1w >> 16u) | (a2w << 16u), a2w >> 8u};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t t = tv[i];
          const float4 qf = float4(
              float(t & 0x3Fu), float((t >> 6u) & 0x3Fu),
              float((t >> 12u) & 0x3Fu), float((t >> 18u) & 0x3Fu));
          dst[i] = vec<XT, 4>(fma(qf, sc, bi));
        }
      }
    } else {
      dst[0] = vec<XT, 4>(XT(0.0f)); dst[1] = vec<XT, 4>(XT(0.0f));
      dst[2] = vec<XT, 4>(XT(0.0f)); dst[3] = vec<XT, 4>(XT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, tb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(acc[i], y_f16);
    }
  }
}

template <typename AT, ushort TM>
inline void dense_nax_impl(
    device AT* x,
    device AT* w,
    device ushort* y,
    constant QgemmParams& p,
    uint2 tgp) {
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool y_f16 = ((p.flags & 4u) != 0u);
  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor(w + ulong(col0) * p.K, dextents<int, 2>{int(p.K), n_rem}, array<int, 2>{1, int(p.K)});
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto b0 = tb.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }
  for (uint k = 0u; k < p.K; k += BK) {
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    auto sb = tb.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, sb, acc);
    threadgroup_barrier(mem_flags::mem_none);
  }
  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(acc[i], y_f16);
    }
  }
}

#define OXIL_NAX_Q4_KERNEL(NAME, XT, TM)                                                        \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], device uint8_t* w [[buffer(1)]],                                \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  threadgroup float x_sum_s[TM];                                                                \
  qgemm_q4_nax_impl<XT, TM>(x, w, scales, biases, y, p, tgp, tid, x_sum_s);                     \
}

#define OXIL_NAX_Q68_KERNEL(NAME, XT, BITS, TM)                                                 \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup XT wb[32 * 64];                                                       \
  qgemm_q68_nax_impl<XT, BITS, TM>(x, w, scales, biases, y, p, tgp, tid, wb);                   \
}

OXIL_NAX_Q4_KERNEL(oxil_qgemm_q4_nax_m4, bfloat, 8)
OXIL_NAX_Q4_KERNEL(oxil_qgemm_q4_nax_m4_l16, bfloat, 16)
OXIL_NAX_Q4_KERNEL(oxil_qgemm_q4_nax_m4_l32, bfloat, 32)
OXIL_NAX_Q4_KERNEL(oxil_qgemm_q4_f16_nax_m4, half, 8)
OXIL_NAX_Q4_KERNEL(oxil_qgemm_q4_f16_nax_m4_l16, half, 16)
OXIL_NAX_Q4_KERNEL(oxil_qgemm_q4_f16_nax_m4_l32, half, 32)

OXIL_NAX_Q68_KERNEL(oxil_qgemm_q6_nax_m4, bfloat, 6u, 8)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q6_nax_m4_l16, bfloat, 6u, 16)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q6_nax_m4_l32, bfloat, 6u, 32)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q6_f16_nax_m4, half, 6u, 8)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q6_f16_nax_m4_l16, half, 6u, 16)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q6_f16_nax_m4_l32, half, 6u, 32)

OXIL_NAX_Q68_KERNEL(oxil_qgemm_q8_nax_m4, bfloat, 8u, 8)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q8_nax_m4_l16, bfloat, 8u, 16)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q8_nax_m4_l32, bfloat, 8u, 32)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q8_f16_nax_m4, half, 8u, 8)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q8_f16_nax_m4_l16, half, 8u, 16)
OXIL_NAX_Q68_KERNEL(oxil_qgemm_q8_f16_nax_m4_l32, half, 8u, 32)

#undef OXIL_NAX_Q4_KERNEL
#undef OXIL_NAX_Q68_KERNEL

kernel void oxil_dense_bf16_nax_m4(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat, 16>(x, w, y, p, tgp);
}

kernel void oxil_dense_bf16_nax_m4_l32(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat, 32>(x, w, y, p, tgp);
}

kernel void oxil_dense_f16_nax_m4(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half, 16>(x, w, y, p, tgp);
}

kernel void oxil_dense_f16_nax_m4_l32(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half, 32>(x, w, y, p, tgp);
}
)";

}  // namespace oxil::metal
