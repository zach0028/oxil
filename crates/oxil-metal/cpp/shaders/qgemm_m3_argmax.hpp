#pragma once

#include <string>

namespace oxil::metal {

// Zero-threadgroup-barrier SG-private fused `lm_head + tile-argmax` (Stage 1 + Stage 2).
// Appended inside `build_qgemm_m3_source` (shares `OxilMmaT`, `oxil_dequant16_fast`, `QgemmParams`).
inline std::string build_qgemm_m3_argmax_source() {
  return R"(
// Zero-threadgroup-barrier Fused lm_head + Tile-Argmax (`TG=64, 2 SGs`, 100% SG-private!).
// - `OXIL_L16 == 0` (`M <= 8`): each SG owns 16 columns (1 tile!), `BN_TG = 32`, ZERO `threadgroup_barrier`!
// - `OXIL_L16 == 1` (`M = 9..16`): each SG owns 8 columns (`acc0` + `acc1`), 1 epilogue TG merge into 16-col tile.
// - Apple9+ (`OXIL_USE_BF16_HW=1`): reads raw `x` directly (ZERO `prescale_x`!).
// - Apple7/8 (`OXIL_USE_BF16_HW=0`): reads pre-scaled `x_mma` + `x_unscale` (1 single 5us prescale across 248K rows!).
kernel void oxil_lm_head_argmax_stage1(
    const device OxilMmaT* x_in [[buffer(0)]],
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
  const uint m_lo = min(8u, p.M);
#if OXIL_L16
  const uint m_hi = (p.M > 8u) ? min(8u, p.M - 8u) : 0u;
  const uint n_sg = tgp.y * 16u + sg * 8u;
  alignas(16) threadgroup OxilMmaT x_s[2 * 16 * X_STRIDE];
  threadgroup OxilMmaT* my_xs = x_s + sg * (16u * X_STRIDE);
#else
  const uint tile_idx = tgp.y * 2u + sg;
  const uint n_sg = tile_idx * 16u;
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
  const device uint8_t* wp0 = w + size_t(ok0 ? out_r0 : 0u) * w_row_bytes + c16_off;
  const device OxilStorageT* sp0 = scales + size_t(ok0 ? out_r0 : 0u) * n_groups;
  const device OxilStorageT* bp0 = biases + size_t(ok0 ? out_r0 : 0u) * n_groups;
#if !OXIL_L16
  const uint out_r1 = n_sg + 8u + r_loc;
  const bool ok1 = (out_r1 < p.N);
  const device uint8_t* wp1 = w + size_t(ok1 ? out_r1 : 0u) * w_row_bytes + c16_off;
  const device OxilStorageT* sp1 = scales + size_t(ok1 ? out_r1 : 0u) * n_groups;
  const device OxilStorageT* bp1 = biases + size_t(ok1 ? out_r1 : 0u) * n_groups;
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

  const uint n_tiles = (p.N + 15u) / 16u;
#if !OXIL_L16
  if (tile_idx < n_tiles) {
    threadgroup float* tp = reinterpret_cast<threadgroup float*>(my_ws);
    simdgroup_store(acc0, tp, 16u);
    simdgroup_store(acc1, tp + 8u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint sub = lane >> 4u;
    const uint col_l = lane & 15u;
    for (uint t0 = 0u; t0 < m_lo; t0 += 2u) {
      const uint tok = t0 + sub;
      const uint col = n_sg + col_l;
#if OXIL_USE_BF16_HW
      float v = (tok < m_lo && col < p.N) ? tp[tok * 16u + col_l] : -FLT_MAX;
#else
      float v = (tok < m_lo && col < p.N) ? (tp[tok * 16u + col_l] * x_unscale[tok]) : -FLT_MAX;
#endif
      uint id = (tok < m_lo && col < p.N) ? col : 0xFFFFFFFFu;
      for (ushort d = 8; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (tok < m_lo && col_l == 0u) {
        tile_vals[size_t(tok) * size_t(n_tiles) + size_t(tile_idx)] = v;
        tile_ids[size_t(tok) * size_t(n_tiles) + size_t(tile_idx)] = id;
      }
    }
  }
#else
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, out_s + sg * 8u, 16u);
  if (m_hi > 0u) simdgroup_store(acc1, out_s + 128u + sg * 8u, 16u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tile_idx = tgp.y;
  if (tile_idx < n_tiles && (sg == 0u || m_hi > 0u)) {
    const uint n_tile = tile_idx * 16u;
    const uint sub = lane >> 4u;
    const uint col_l = lane & 15u;
    const uint m_base = sg * 8u;
    const uint m_cnt = (sg == 0u) ? m_lo : m_hi;
    const threadgroup float* tp = out_s + sg * 128u;
    for (uint t0 = 0u; t0 < m_cnt; t0 += 2u) {
      const uint tok = t0 + sub;
      const uint col = n_tile + col_l;
#if OXIL_USE_BF16_HW
      float v = (tok < m_cnt && col < p.N) ? tp[tok * 16u + col_l] : -FLT_MAX;
#else
      float v = (tok < m_cnt && col < p.N) ? (tp[tok * 16u + col_l] * x_unscale[m_base + tok]) : -FLT_MAX;
#endif
      uint id = (tok < m_cnt && col < p.N) ? col : 0xFFFFFFFFu;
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
#endif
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
}

}  // namespace oxil::metal
