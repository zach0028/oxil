#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators!
// Hardware `matmul2d_descriptor(TM, 32, 64)` over `tensor<device bfloat|half>` x
// `tensor<device metal::uint4b_format>` (and dense `bfloat|half`) covering BOTH BF16 & F16 checkpoints
// (`Swift-Qwen4-4bit`, `oQ4e`, etc.) AND single-pass `TM = 16` for `M = 9..=16`!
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

template <typename AT>
inline void dense_nax_impl(
    device AT* x,
    device AT* w,
    device ushort* y,
    constant QgemmParams& p,
    uint2 tgp) {
  constexpr ushort TM = 16;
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

kernel void oxil_qgemm_q4_nax_m4(
    device bfloat* x [[buffer(0)]], device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float x_sum_s[8];
  qgemm_q4_nax_impl<bfloat, 8>(x, w, scales, biases, y, p, tgp, tid, x_sum_s);
}

kernel void oxil_qgemm_q4_nax_m4_l16(
    device bfloat* x [[buffer(0)]], device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float x_sum_s[16];
  qgemm_q4_nax_impl<bfloat, 16>(x, w, scales, biases, y, p, tgp, tid, x_sum_s);
}

kernel void oxil_qgemm_q4_f16_nax_m4(
    device half* x [[buffer(0)]], device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float x_sum_s[8];
  qgemm_q4_nax_impl<half, 8>(x, w, scales, biases, y, p, tgp, tid, x_sum_s);
}

kernel void oxil_qgemm_q4_f16_nax_m4_l16(
    device half* x [[buffer(0)]], device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float x_sum_s[16];
  qgemm_q4_nax_impl<half, 16>(x, w, scales, biases, y, p, tgp, tid, x_sum_s);
}

kernel void oxil_dense_bf16_nax_m4(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat>(x, w, y, p, tgp);
}

kernel void oxil_dense_f16_nax_m4(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half>(x, w, y, p, tgp);
}
)";

}  // namespace oxil::metal
