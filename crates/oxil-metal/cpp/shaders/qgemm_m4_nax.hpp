#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators!
// Uses hardware `matmul2d_descriptor(8, 32, 64)` over `tensor<device bfloat>` x
// `tensor<device metal::uint4b_format>` with zero software bit-unpacking, dynamic edge slicing
// (zero OOB reads on unaligned M/N), and threadgroup-cached per-group `x_sum` (eliminates 32x DRAM reload).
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
};

// Hardware uint4b_format M=8, N=32, K=64 NAX affine Q4 matmul (group_size == 64, K % 256 == 0).
kernel void oxil_qgemm_q4_nax_m4(
    device bfloat* x [[buffer(0)]],
    device uint8_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr ushort TM = 8;
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const uint n_groups = p.K / BK;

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

  threadgroup float x_sum_s[8];
  const uint xr = tid >> 4u;
  const uint xc = (tid & 15u) * 4u;
  threadgroup float x_part[128];

  for (uint g = 0u; g < n_groups; ++g) {
    const uint k = g * BK;
    // Precompute per-row activation sum for this K=64 group ONCE in SRAM across all 128 threads.
    float ps = 0.0f;
    if (xr < uint(m_rem)) {
      const device bfloat* xp = x + ulong(row0 + xr) * p.K + k + xc;
      ps = (float(xp[0]) + float(xp[1])) + (float(xp[2]) + float(xp[3]));
    }
    x_part[tid] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
      float s = 0.0f;
      const uint base = tid * 16u;
      for (uint t = 0u; t < 16u; ++t) s += x_part[base + t];
      x_sum_s[tid] = s;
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
        const float sc = float(scales[ulong(c) * n_groups + g]);
        const float bi = float(biases[ulong(c) * n_groups + g]);
        acc[i] = fma(part[i], sc, fma(x_sum_s[lr], bi, acc[i]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * p.N + c] = bfloat(acc[i]);
    }
  }
}

// Universal dense BF16 M=16, N=32, K=64 NAX matmul (decode & small-batch, bounds-checked edges).
kernel void oxil_dense_bf16_nax_m4(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  constexpr ushort TM = 16;
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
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
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * p.N + c] = bfloat(acc[i]);
    }
  }
}
)";

}  // namespace oxil::metal
