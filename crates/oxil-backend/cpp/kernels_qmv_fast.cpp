#include "kernels_pillar_c.hpp"
#include "kernels_qmv.hpp"

#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kFastQmvCommon = R"(
using namespace metal;

template <typename T>
inline float4 oxil_to_f4(vec<T, 4> v) {
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}
)";

const std::string kSmallBatchQmvHeader = kQmvHeader + R"(
template <typename T>
inline float4 oxil_to_f4(vec<T, 4> v) {
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}
)";

// Zero-spill Weight-Outer FP32 affine QMV for small batches (`2 <= SEQ_L <= 8`, `K % 512 == 0`,
// `BITS in {2,3,4,5,6,8}`, `GS in {32,64,128}`). Reads every quantized weight matrix ONCE across
// all `SEQ_L` tokens without MLX `qmm_t`'s BM=32 tile padding or BF16 weight-dequant truncation,
// preserving exact FP32 `sc * dot(x, q) + bi * sum(x)` parity with M=1 `qmv_fast`.
const std::string kQmvSmallBatchSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row = threadgroup_position_in_grid.y * 4u + sg;
  if (row >= uint(N)) return;

  constexpr uint SCALE_SHIFT = (GS == 128) ? 3u : ((GS == 64) ? 2u : 1u);
  size_t idx16 = size_t(row) * size_t(K / 16) + size_t(lane);
  size_t g_idx = size_t(row) * size_t(K / GS) + size_t(lane >> SCALE_SHIFT);

  float acc[SEQ_L];
  for (int t = 0; t < SEQ_L; ++t) acc[t] = 0.0f;

  for (int k = 0; k < K; k += 512) {
    const float sc = float(scales[g_idx]);
    const float bi = float(biases[g_idx]);
    float4 q0, q1, q2, q3;
    oxil_load_q16<BITS>((const device uint8_t*)w, idx16, q0, q1, q2, q3);
    const device T* x_base = x + size_t(k) + size_t(lane) * 16u;
    for (int t = 0; t < SEQ_L; ++t) {
      const device vec<T, 4>* xp = (const device vec<T, 4>*)(x_base + size_t(t) * size_t(K));
      const float4 x0 = oxil_to_f4(xp[0]);
      const float4 x1 = oxil_to_f4(xp[1]);
      const float4 x2 = oxil_to_f4(xp[2]);
      const float4 x3 = oxil_to_f4(xp[3]);
      const float4 sv = x0 + x1 + x2 + x3;
      const float sx = sv.x + sv.y + sv.z + sv.w;
      const float d = dot(x0, q0) + dot(x1, q1) + dot(x2, q2) + dot(x3, q3);
      acc[t] += sc * d + bi * sx;
    }
    idx16 += 32u;
    g_idx += size_t(512 / GS);
  }

  for (int t = 0; t < SEQ_L; ++t) {
    const float v = simd_sum(acc[t]);
    if (lane == 0u) {
      out[size_t(t) * size_t(N) + size_t(row)] = T(v);
    }
  }
)";

// Compact-register 6-bit affine QMV for L=2 (MTP k=1 verify) sharing the 413 MB lm_head weight
// read across both tokens. Stores x in native vec<T,4> (half the registers for bf16 -> ~28
// regs/thread!), VPT=16 (BLOCK=512 -> 4 K-iters for K=2048), RPS=4, 2 SGs/TG = 8 rows/TG.
// Verified -0.65 ms/step on real Qwen4-35B-A3B (`2.25 -> 1.58 ms`, 261-274 GB/s vs MLX 184 GB/s).
const std::string kQmvQ6L2Src = R"(
  constexpr int VPT = 16, BLOCK = 512, RPS = 4;
  constexpr size_t ROW_U32 = size_t(K) * 6 / 32;
  constexpr size_t ROW_GRP = size_t(K / 64);

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const size_t row0 = size_t(threadgroup_position_in_grid.y) * 8 + size_t(sg) * size_t(RPS);

  const device uint32_t* wa = w + row0 * ROW_U32 + size_t(lane) * 3;
  const device T* sa = scales + row0 * ROW_GRP + size_t(lane >> 2);
  const device T* ba = biases + row0 * ROW_GRP + size_t(lane >> 2);
  const device vec<T, 4>* x0p = (const device vec<T, 4>*)(x + size_t(lane) * size_t(VPT));
  const device vec<T, 4>* x1p = (const device vec<T, 4>*)(x + size_t(K) + size_t(lane) * size_t(VPT));

  float res0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  float res1[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k = 0; k < K; k += BLOCK) {
    const vec<T, 4> x0_0 = x0p[0], x0_1 = x0p[1], x0_2 = x0p[2], x0_3 = x0p[3];
    const float4 s0v = oxil_to_f4(x0_0) + oxil_to_f4(x0_1) + oxil_to_f4(x0_2) + oxil_to_f4(x0_3);
    const float s0 = s0v.x + s0v.y + s0v.z + s0v.w;

    const vec<T, 4> x1_0 = x1p[0], x1_1 = x1p[1], x1_2 = x1p[2], x1_3 = x1p[3];
    const float4 s1v = oxil_to_f4(x1_0) + oxil_to_f4(x1_1) + oxil_to_f4(x1_2) + oxil_to_f4(x1_3);
    const float s1 = s1v.x + s1v.y + s1v.z + s1v.w;

    for (int r = 0; r < RPS; ++r) {
      const device uint32_t* wr = wa + size_t(r) * ROW_U32;
      const uint32_t w0 = wr[0], w1 = wr[1], w2 = wr[2];
      const float sc = float(sa[size_t(r) * ROW_GRP]);
      const float bi = float(ba[size_t(r) * ROW_GRP]);

      const float4 q0 = float4(
          float(w0 & 0x3fu), float((w0 >> 6) & 0x3fu),
          float((w0 >> 12) & 0x3fu), float((w0 >> 18) & 0x3fu));
      float a0 = dot(oxil_to_f4(x0_0), q0);
      float a1 = dot(oxil_to_f4(x1_0), q0);

      const float4 q1 = float4(
          float((w0 >> 24) & 0x3fu), float((w0 >> 30) | ((w1 & 0xfu) << 2)),
          float((w1 >> 4) & 0x3fu), float((w1 >> 10) & 0x3fu));
      a0 += dot(oxil_to_f4(x0_1), q1);
      a1 += dot(oxil_to_f4(x1_1), q1);

      const float4 q2 = float4(
          float((w1 >> 16) & 0x3fu), float((w1 >> 22) & 0x3fu),
          float((w1 >> 28) | ((w2 & 0x3u) << 4)), float((w2 >> 2) & 0x3fu));
      a0 += dot(oxil_to_f4(x0_2), q2);
      a1 += dot(oxil_to_f4(x1_2), q2);

      const float4 q3 = float4(
          float((w2 >> 8) & 0x3fu), float((w2 >> 14) & 0x3fu),
          float((w2 >> 20) & 0x3fu), float(w2 >> 26));
      a0 += dot(oxil_to_f4(x0_3), q3);
      a1 += dot(oxil_to_f4(x1_3), q3);

      res0[r] += sc * a0 + bi * s0;
      res1[r] += sc * a1 + bi * s1;
    }
    wa += size_t(BLOCK) * 6 / 32;
    sa += size_t(BLOCK / 64);
    ba += size_t(BLOCK / 64);
    x0p += size_t(BLOCK / 4);
    x1p += size_t(BLOCK / 4);
  }

  for (int r = 0; r < RPS; ++r) {
    float v0 = simd_sum(res0[r]);
    float v1 = simd_sum(res1[r]);
    if (lane == 0) {
      out[row0 + size_t(r)] = T(v0);
      out[size_t(N) + row0 + size_t(r)] = T(v1);
    }
  }
)";

}  // namespace

std::unique_ptr<MlxArray> op_qmv_q6_l2(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases) {
  static const auto k_q6_l2 = mx::fast::metal_kernel(
      "oxil_qmv_q6_l2_fast",
      {"x", "w", "scales", "biases"},
      {"out"},
      kQmvQ6L2Src,
      kFastQmvCommon);

  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1 || x.inner.shape(1) != 2) {
    throw std::invalid_argument("op_qmv_q6_l2 expects x shape [1, 2, K]");
  }
  int k = x.inner.shape(2);
  int n = w.inner.shape(0);
  if (k % 512 != 0 || n % 8 != 0) {
    throw std::invalid_argument("op_qmv_q6_l2 requires K % 512 == 0 and N % 8 == 0");
  }
  mx::Dtype dt = x.inner.dtype();
  if (dt != scales.inner.dtype() || dt != biases.inner.dtype()) {
    return std::make_unique<MlxArray>(
        mx::quantized_matmul(x.inner, w.inner, scales.inner, biases.inner, true, 64, 6, "affine"));
  }
  mx::array x_c = mx::contiguous(x.inner);
  auto outs = k_q6_l2(
      {x_c, w.inner, scales.inner, biases.inner},
      {mx::Shape{1, 2, n}},
      {dt},
      {32, (n / 8) * 2, 1},
      {32, 2, 1},
      {{"T", dt}, {"K", k}, {"N", n}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_qmv_small_batch(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits) {
  static const auto k_small = mx::fast::metal_kernel(
      "oxil_qmv_small_batch",
      {"x", "w", "scales", "biases"},
      {"out"},
      kQmvSmallBatchSrc,
      kSmallBatchQmvHeader);

  const int gs = static_cast<int>(group_size);
  const int b = static_cast<int>(bits);
  const bool valid_b = (b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8);
  const bool valid_gs = (gs == 32 || gs == 64 || gs == 128);
  if (!valid_b || !valid_gs) {
    throw std::invalid_argument("op_qmv_small_batch expects bits in {2,3,4,5,6,8} and gs in {32,64,128}");
  }
  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1 || x.inner.shape(1) < 1 || x.inner.shape(1) > 8) {
    throw std::invalid_argument("op_qmv_small_batch expects x shape [1, 1..=8, K]");
  }
  const int seq_len = x.inner.shape(1);
  const int k = x.inner.shape(2);
  const int n = w.inner.shape(0);
  if (k <= 0 || k % 512 != 0 || n <= 0) {
    throw std::invalid_argument("op_qmv_small_batch requires K > 0 (K % 512 == 0) and N > 0");
  }
  mx::Dtype dt = x.inner.dtype();
  const bool dt_ok = (dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32);
  if (!dt_ok || dt != scales.inner.dtype() || dt != biases.inner.dtype() ||
      w.inner.ndim() != 2 || scales.inner.ndim() != 2 || biases.inner.ndim() != 2 ||
      w.inner.dtype() != mx::uint32 || w.inner.shape(1) != (k * b) / 32 ||
      scales.inner.shape(0) != n || scales.inner.shape(1) != k / gs ||
      biases.inner.shape(0) != n || biases.inner.shape(1) != k / gs) {
    return std::make_unique<MlxArray>(mx::quantized_matmul(
        x.inner, w.inner, scales.inner, biases.inner, true, gs, b, "affine"));
  }
  mx::array x_c = mx::contiguous(x.inner);
  mx::array w_c = mx::contiguous(w.inner);
  mx::array s_c = mx::contiguous(scales.inner);
  mx::array b_c = mx::contiguous(biases.inner);
  const int n_grid = ((n + 3) / 4) * 4;
  auto outs = k_small(
      {x_c, w_c, s_c, b_c},
      {mx::Shape{1, seq_len, n}},
      {dt},
      {32, n_grid, 1},
      {32, 4, 1},
      {{"T", dt}, {"K", k}, {"N", n}, {"BITS", b}, {"GS", gs}, {"SEQ_L", seq_len}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

}  // namespace oxil::bridge
