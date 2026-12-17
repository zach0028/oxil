#pragma once

#include "qwen4_moe_common.hpp"

#include <string>

namespace oxil::metal {

// Clean-room Indirect-Dispatch MoE + Shared Expert GPU Pipeline (`L = 1..8`, zero CPU round-trips!):
//  - Launch 1 (`oxil_q4_moe_route_pack` in `qwen4_moe_common.hpp`): router softmax + top-K + bucket partition.
//  - Launch 2a (`oxil_q4_moe_gu_small`) + Launch 2b (`oxil_q4_moe_gu_big`): gate_up + SwiGLU.
//  - Launch 3 L=1 fast path (`oxil_q4_moe_down_combine_l1`): 1 direct launch fusing down_proj + combine!
//  - Launch 3a/3b + 4 (`down_small` + `down_big` + `combine`): multi-token (`L >= 2`) path.
inline std::string build_qwen4_moe_source(
    bool use_bf16_hw, bool act_is_f16, int bits_r, int gs_r, int bits_s, int gs_s) {
  std::string src = build_qwen4_moe_common_source(use_bf16_hw, act_is_f16, bits_r, gs_r, bits_s, gs_s);

  src += R"(
// Launch 2a (Indirect): 2-SG zero-SRAM `ushort4` + pre-scaled Q4 `qdot16` gate_up + SwiGLU (`cnt<=2` & shared L<=2).
// Grid: {1, ceil(NI/4), u_s}, TG: {64, 1, 1}.
kernel void oxil_q4_moe_gu_small(
    const device OxilActT* x [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]],
    const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]],
    const device ushort* sh_s [[buffer(5)]],
    const device ushort* sh_b [[buffer(6)]],
    const device uint* slot_info [[buffer(7)]],
    const device uint* meta_small [[buffer(8)]],
    device OxilActT* act_out [[buffer(9)]],
    constant Q4MoeParams& p [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint u = tgp.z;
  if (u >= meta_small[128u * 3u]) return;
  const uint expert = meta_small[u * 3u + 0u];
  const uint start = meta_small[u * 3u + 1u];
  const uint count = meta_small[u * 3u + 2u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  const size_t e_row = is_shared ? 0u : (size_t(expert) * size_t(2u * p.NI));
  const device uint8_t* w_base = is_shared ? sh_w : rt_w;
  const device ushort* s_base = is_shared ? sh_s : rt_s, *b_base = is_shared ? sh_b : rt_b;
  const uint tok0 = is_shared ? 0u : slot_info[start * 2u];
  const uint tok1 = is_shared ? 1u : ((count == 2u) ? slot_info[(start + 1u) * 2u] : tok0);
  const device OxilActT* x0 = x + size_t(tok0) * size_t(p.H), *x1 = x + size_t(tok1) * size_t(p.H);

  // Dual-row (gate+up paired!) quarter-SIMD uint4: 8 rows/TG, 2x128B bursts, 2x X reuse, 0 shuffle_xor!
  if (p.gu_q4_fast != 0u) {
    const uint q_id = lane >> 3u, q_lane = lane & 7u;
    const uint r = tgp.y * 8u + sg * 4u + q_id;
    if (r >= p.NI) return;
    const size_t rg = e_row + size_t(r), ru = rg + size_t(p.NI);
    const size_t rb = size_t(p.H) >> 1u;
    const uint gs_u = is_shared ? uint(OXIL_GS_S) : uint(OXIL_GS_R);
    const size_t ng = size_t(p.H / gs_u);
    const device uint4* wpg = (const device uint4*)(w_base + rg * rb + size_t(q_lane) * 16u);
    const device uint4* wpu = (const device uint4*)(w_base + ru * rb + size_t(q_lane) * 16u);
    const device ushort* spg = s_base + rg * ng, *bpg = b_base + rg * ng;
    const device ushort* spu = s_base + ru * ng, *bpu = b_base + ru * ng;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    if (count == 1u) {
      for (uint k_base = 0u; k_base < p.H; k_base += 256u) {
        const uint k0 = k_base + q_lane * 32u, g = k0 / gs_u;
        q4_q4_dot32_2x1(wpg[0], wpu[0], x0 + k0,
            w16_ld(spg[g], wf16), w16_ld(bpg[g], wf16),
            w16_ld(spu[g], wf16), w16_ld(bpu[g], wf16), g0, u0);
        wpg += 8u; wpu += 8u;
      }
    } else {
      for (uint k_base = 0u; k_base < p.H; k_base += 256u) {
        const uint k0 = k_base + q_lane * 32u, g = k0 / gs_u;
        q4_q4_dot32_2x2(wpg[0], wpu[0], x0 + k0, x1 + k0,
            w16_ld(spg[g], wf16), w16_ld(bpg[g], wf16),
            w16_ld(spu[g], wf16), w16_ld(bpu[g], wf16), g0, u0, g1, u1);
        wpg += 8u; wpu += 8u;
      }
    }
    g0 += simd_shuffle_down(g0, 4); g0 += simd_shuffle_down(g0, 2); g0 += simd_shuffle_down(g0, 1);
    u0 += simd_shuffle_down(u0, 4); u0 += simd_shuffle_down(u0, 2); u0 += simd_shuffle_down(u0, 1);
    if (q_lane == 0u) act_out[size_t(start) * size_t(p.NI) + size_t(r)] = q4_moe_swiglu_val(g0, u0);
    if (count == 2u) {
      g1 += simd_shuffle_down(g1, 4); g1 += simd_shuffle_down(g1, 2); g1 += simd_shuffle_down(g1, 1);
      u1 += simd_shuffle_down(u1, 4); u1 += simd_shuffle_down(u1, 2); u1 += simd_shuffle_down(u1, 1);
      if (q_lane == 0u) act_out[size_t(start + 1u) * size_t(p.NI) + size_t(r)] = q4_moe_swiglu_val(g1, u1);
    }
    return;
  }

  const uint r0 = tgp.y * 4u + sg * 2u;
  if (r0 >= p.NI) return;
  const bool has_r1 = (r0 + 1u < p.NI);
  float g0_0 = 0.0f, g1_0 = 0.0f, u0_0 = 0.0f, u1_0 = 0.0f;
  float g0_1 = 0.0f, g1_1 = 0.0f, u0_1 = 0.0f, u1_1 = 0.0f;
  const size_t rg0 = e_row + size_t(r0);
  const size_t rg1 = has_r1 ? (rg0 + 1u) : rg0;
  const size_t ru0 = e_row + size_t(p.NI + r0);
  const size_t ru1 = has_r1 ? (ru0 + 1u) : ru0;

  if (!is_shared) {
    const size_t rb = size_t(p.H) * size_t(OXIL_BITS_R) / 8u;
    const size_t ng = size_t(p.H / uint(OXIL_GS_R));
    if (count == 1u) {
      for (uint k_base = 0u; k_base < p.H; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.H) {
          const uint g = k / uint(OXIL_GS_R);
          float xt[16];
          const float sx = q4_load_xt16<OXIL_BITS_R>(x0 + k, xt);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
          g0_0 += q4_qdot16<OXIL_BITS_R>(w_base + rg0 * rb + ko, xt, w16_ld(s_base[rg0 * ng + g], wf16), w16_ld(b_base[rg0 * ng + g], wf16), sx);
          u0_0 += q4_qdot16<OXIL_BITS_R>(w_base + ru0 * rb + ko, xt, w16_ld(s_base[ru0 * ng + g], wf16), w16_ld(b_base[ru0 * ng + g], wf16), sx);
          if (has_r1) {
            g1_0 += q4_qdot16<OXIL_BITS_R>(w_base + rg1 * rb + ko, xt, w16_ld(s_base[rg1 * ng + g], wf16), w16_ld(b_base[rg1 * ng + g], wf16), sx);
            u1_0 += q4_qdot16<OXIL_BITS_R>(w_base + ru1 * rb + ko, xt, w16_ld(s_base[ru1 * ng + g], wf16), w16_ld(b_base[ru1 * ng + g], wf16), sx);
          }
        }
      }
    } else {
      for (uint k_base = 0u; k_base < p.H; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.H) {
          const uint g = k / uint(OXIL_GS_R);
          float xt0[16], xt1[16];
          const float sx0 = q4_load_xt16<OXIL_BITS_R>(x0 + k, xt0);
          const float sx1 = q4_load_xt16<OXIL_BITS_R>(x1 + k, xt1);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
          float sc = w16_ld(s_base[rg0 * ng + g], wf16), bi = w16_ld(b_base[rg0 * ng + g], wf16);
          g0_0 += q4_qdot16<OXIL_BITS_R>(w_base + rg0 * rb + ko, xt0, sc, bi, sx0);
          g0_1 += q4_qdot16<OXIL_BITS_R>(w_base + rg0 * rb + ko, xt1, sc, bi, sx1);
          sc = w16_ld(s_base[ru0 * ng + g], wf16); bi = w16_ld(b_base[ru0 * ng + g], wf16);
          u0_0 += q4_qdot16<OXIL_BITS_R>(w_base + ru0 * rb + ko, xt0, sc, bi, sx0);
          u0_1 += q4_qdot16<OXIL_BITS_R>(w_base + ru0 * rb + ko, xt1, sc, bi, sx1);
          if (has_r1) {
            sc = w16_ld(s_base[rg1 * ng + g], wf16); bi = w16_ld(b_base[rg1 * ng + g], wf16);
            g1_0 += q4_qdot16<OXIL_BITS_R>(w_base + rg1 * rb + ko, xt0, sc, bi, sx0);
            g1_1 += q4_qdot16<OXIL_BITS_R>(w_base + rg1 * rb + ko, xt1, sc, bi, sx1);
            sc = w16_ld(s_base[ru1 * ng + g], wf16); bi = w16_ld(b_base[ru1 * ng + g], wf16);
            u1_0 += q4_qdot16<OXIL_BITS_R>(w_base + ru1 * rb + ko, xt0, sc, bi, sx0);
            u1_1 += q4_qdot16<OXIL_BITS_R>(w_base + ru1 * rb + ko, xt1, sc, bi, sx1);
          }
        }
      }
    }
  } else {
    const size_t rb = size_t(p.H) * size_t(OXIL_BITS_S) / 8u;
    const size_t ng = size_t(p.H / uint(OXIL_GS_S));
    if (count == 1u) {
      for (uint k_base = 0u; k_base < p.H; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.H) {
          const uint g = k / uint(OXIL_GS_S);
          float xt[16];
          const float sx = q4_load_xt16<OXIL_BITS_S>(x0 + k, xt);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_S) / 8u;
          g0_0 += q4_qdot16<OXIL_BITS_S>(w_base + rg0 * rb + ko, xt, w16_ld(s_base[rg0 * ng + g], wf16), w16_ld(b_base[rg0 * ng + g], wf16), sx);
          u0_0 += q4_qdot16<OXIL_BITS_S>(w_base + ru0 * rb + ko, xt, w16_ld(s_base[ru0 * ng + g], wf16), w16_ld(b_base[ru0 * ng + g], wf16), sx);
          if (has_r1) {
            g1_0 += q4_qdot16<OXIL_BITS_S>(w_base + rg1 * rb + ko, xt, w16_ld(s_base[rg1 * ng + g], wf16), w16_ld(b_base[rg1 * ng + g], wf16), sx);
            u1_0 += q4_qdot16<OXIL_BITS_S>(w_base + ru1 * rb + ko, xt, w16_ld(s_base[ru1 * ng + g], wf16), w16_ld(b_base[ru1 * ng + g], wf16), sx);
          }
        }
      }
    } else {
      for (uint k_base = 0u; k_base < p.H; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.H) {
          const uint g = k / uint(OXIL_GS_S);
          float xt0[16], xt1[16];
          const float sx0 = q4_load_xt16<OXIL_BITS_S>(x0 + k, xt0);
          const float sx1 = q4_load_xt16<OXIL_BITS_S>(x1 + k, xt1);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_S) / 8u;
          float sc = w16_ld(s_base[rg0 * ng + g], wf16), bi = w16_ld(b_base[rg0 * ng + g], wf16);
          g0_0 += q4_qdot16<OXIL_BITS_S>(w_base + rg0 * rb + ko, xt0, sc, bi, sx0);
          g0_1 += q4_qdot16<OXIL_BITS_S>(w_base + rg0 * rb + ko, xt1, sc, bi, sx1);
          sc = w16_ld(s_base[ru0 * ng + g], wf16); bi = w16_ld(b_base[ru0 * ng + g], wf16);
          u0_0 += q4_qdot16<OXIL_BITS_S>(w_base + ru0 * rb + ko, xt0, sc, bi, sx0);
          u0_1 += q4_qdot16<OXIL_BITS_S>(w_base + ru0 * rb + ko, xt1, sc, bi, sx1);
          if (has_r1) {
            sc = w16_ld(s_base[rg1 * ng + g], wf16); bi = w16_ld(b_base[rg1 * ng + g], wf16);
            g1_0 += q4_qdot16<OXIL_BITS_S>(w_base + rg1 * rb + ko, xt0, sc, bi, sx0);
            g1_1 += q4_qdot16<OXIL_BITS_S>(w_base + rg1 * rb + ko, xt1, sc, bi, sx1);
            sc = w16_ld(s_base[ru1 * ng + g], wf16); bi = w16_ld(b_base[ru1 * ng + g], wf16);
            u1_0 += q4_qdot16<OXIL_BITS_S>(w_base + ru1 * rb + ko, xt0, sc, bi, sx0);
            u1_1 += q4_qdot16<OXIL_BITS_S>(w_base + ru1 * rb + ko, xt1, sc, bi, sx1);
          }
        }
      }
    }
  }

  g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0);
  if (lane == 0u) act_out[size_t(start) * size_t(p.NI) + size_t(r0)] = q4_moe_swiglu_val(g0_0, u0_0);
  if (has_r1) {
    g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
    if (lane == 0u) act_out[size_t(start) * size_t(p.NI) + size_t(r0 + 1u)] = q4_moe_swiglu_val(g1_0, u1_0);
  }
  if (count == 2u) {
    g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1);
    if (lane == 0u) act_out[size_t(start + 1u) * size_t(p.NI) + size_t(r0)] = q4_moe_swiglu_val(g0_1, u0_1);
    if (has_r1) {
      g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
      if (lane == 0u) act_out[size_t(start + 1u) * size_t(p.NI) + size_t(r0 + 1u)] = q4_moe_swiglu_val(g1_1, u1_1);
    }
  }
}

// Launch 2b (Indirect, L >= 3): ZERO-TG-barrier SG-private BM=8 BN=16 (8 paired gate+up / SG, 2 accs/SG)!
// 4.6 KB SRAM -> 7 TGs/core, 2x fewer TGs, 2x X reuse, ZERO `threadgroup_barrier`!
// Apple9+ (`OXIL_Q4_BF16_MMA=1`): reads raw `mixed_in` directly (ZERO `prescale_x`!).
// Grid: {1, ceil(NI/16), u_b}, TG: {64, 1, 1}.
kernel void oxil_q4_moe_gu_big(
    const device OxilQ4MmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* rt_w [[buffer(2)]],
    const device ushort* rt_s [[buffer(3)]],
    const device ushort* rt_b [[buffer(4)]],
    const device uint8_t* sh_w [[buffer(5)]],
    const device ushort* sh_s [[buffer(6)]],
    const device ushort* sh_b [[buffer(7)]],
    const device uint* slot_info [[buffer(8)]],
    const device uint* meta_big [[buffer(9)]],
    device OxilActT* act_out [[buffer(10)]],
    constant Q4MoeParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, X_STRIDE = 72u, W_STRIDE = 72u;
  const uint u = tgp.z;
  if (u >= meta_big[47u * 3u]) return;
  const uint expert = meta_big[u * 3u + 0u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint start = meta_big[u * 3u + 1u];
  const uint count = meta_big[u * 3u + 2u];
  const uint pair_base = tgp.y * 16u + sg * 8u;

  alignas(16) threadgroup OxilQ4MmaT x_s[2 * 8 * X_STRIDE];
  alignas(16) threadgroup OxilQ4MmaT w_s[2 * 8 * W_STRIDE];
  threadgroup OxilQ4MmaT* my_xs = x_s + sg * (8u * X_STRIDE);
  threadgroup OxilQ4MmaT* my_ws = w_s + sg * (8u * W_STRIDE);
  simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint wr_loc = lane >> 2u, wc16 = lane & 3u;
  const uint xr = wr_loc, xc16 = wc16 * 16u;
  const uint my_tok = (xr < count) ? (is_shared ? ((start - 128u) + xr) : slot_info[(start + xr) * 2u]) : 0u;
#if !OXIL_Q4_BF16_MMA
  const float my_sc = (xr < count) ? x_unscale[my_tok] : 0.0f;
#else
  const device OxilActT* x_raw = reinterpret_cast<const device OxilActT*>(x_in);
#endif
  const bool col_ok = (pair_base + wr_loc < p.NI);
  const size_t e_base = is_shared ? 0u : size_t(expert) * size_t(2u * p.NI);
  const size_t row_g = e_base + size_t(col_ok ? (pair_base + wr_loc) : 0u);
  const size_t row_u = row_g + size_t(p.NI);
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  threadgroup vec<OxilQ4MmaT, 4>* xd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_xs + xr * X_STRIDE + xc16);
  threadgroup vec<OxilQ4MmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + xc16);

  for (uint k_base = 0u; k_base < p.H; k_base += BK) {
    if (xr < count) {
#if !OXIL_Q4_BF16_MMA
      const device half4* xs = reinterpret_cast<const device half4*>(
          x_in + size_t(my_tok) * size_t(p.H) + size_t(k_base + xc16));
      xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
#else
      const device OxilActT* xp = x_raw + size_t(my_tok) * size_t(p.H) + size_t(k_base + xc16);
      xd[0] = bfloat4(q4_act_ld4(xp));      xd[1] = bfloat4(q4_act_ld4(xp + 4u));
      xd[2] = bfloat4(q4_act_ld4(xp + 8u)); xd[3] = bfloat4(q4_act_ld4(xp + 12u));
#endif
    } else {
      xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); xd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      xd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); xd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }

    #define LOAD_GU_ROW(ROW) \
      if (col_ok) { \
        if (is_shared) { \
          const size_t rb = size_t(p.H) * size_t(OXIL_BITS_S) / 8u, ng = size_t(p.H / uint(OXIL_GS_S)); \
          const uint g = (k_base + xc16) / uint(OXIL_GS_S); \
          q4_dequant16_sram<OXIL_BITS_S>( \
              sh_w + (ROW) * rb + size_t(k_base + xc16) * size_t(OXIL_BITS_S) / 8u, \
              w16_ld(sh_s[(ROW) * ng + size_t(g)], wf16), w16_ld(sh_b[(ROW) * ng + size_t(g)], wf16), wd); \
        } else { \
          const size_t rb = size_t(p.H) * size_t(OXIL_BITS_R) / 8u, ng = size_t(p.H / uint(OXIL_GS_R)); \
          const uint g = (k_base + xc16) / uint(OXIL_GS_R); \
          q4_dequant16_sram<OXIL_BITS_R>( \
              rt_w + (ROW) * rb + size_t(k_base + xc16) * size_t(OXIL_BITS_R) / 8u, \
              w16_ld(rt_s[(ROW) * ng + size_t(g)], wf16), w16_ld(rt_b[(ROW) * ng + size_t(g)], wf16), wd); \
        } \
      } else { \
        wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); \
        wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); \
      }

    LOAD_GU_ROW(row_g);
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQ4Sgm xm, wm;
      simdgroup_load(xm, my_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc_g, xm, wm, acc_g);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    LOAD_GU_ROW(row_u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQ4Sgm xm, wm;
      simdgroup_load(xm, my_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc_u, xm, wm, acc_u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #undef LOAD_GU_ROW
  }

  threadgroup float* gp = reinterpret_cast<threadgroup float*>(my_ws);
  threadgroup float* up = gp + 64u;
  simdgroup_store(acc_g, gp, 8u);
  simdgroup_store(acc_u, up, 8u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint m = e >> 3u;
    const uint col = pair_base + (e & 7u);
#if !OXIL_Q4_BF16_MMA
    const float sc = simd_shuffle(my_sc, ushort(m * 4u));
#endif
    if (m < count && col < p.NI) {
#if !OXIL_Q4_BF16_MMA
      act_out[size_t(start + m) * size_t(p.NI) + size_t(col)] = q4_moe_swiglu_val(gp[e] * sc, up[e] * sc);
#else
      act_out[size_t(start + m) * size_t(p.NI) + size_t(col)] = q4_moe_swiglu_val(gp[e], up[e]);
#endif
    }
  }
}

// Launch 3 (Direct, L == 1 && TOPK <= 8): Fused down_proj + weighted routed sum + gated shared expert!
// Eliminates `dispatch_indirect`, `moe_slots` DRAM round-trip, `oxil_q4_moe_combine`, and 40 GPU barriers/step!
// Grid: {1, ceil(H / 4), 1}, TG: {32 * (TOPK + 1), 1, 1}.
kernel void oxil_q4_moe_down_combine_l1(
    const device OxilActT* act [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]],
    const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]],
    const device ushort* sh_s [[buffer(5)]],
    const device ushort* sh_b [[buffer(6)]],
    const device uint* slot_info [[buffer(7)]],
    const device float* slot_w [[buffer(8)]],
    const device OxilActT* sh_gate [[buffer(9)]],
    device OxilActT* mlp_out [[buffer(10)]],
    constant Q4MoeParams& p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = tgp.y * ((p.dn_q4_fast != 0u) ? 8u : 4u);
  if (r0 >= p.H || sg > p.TOPK) return;
  const bool is_shared = (sg == p.TOPK);
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  const uint s_idx = is_shared ? 128u : slot_info[256u + sg];
  const uint expert = is_shared ? 0u : slot_info[384u + sg];
  const device OxilActT* a0 = act + size_t(s_idx) * size_t(p.NI);
  const size_t e_row = is_shared ? 0u : (size_t(expert) * size_t(p.H));
  const device uint8_t* w_base = is_shared ? sh_w : rt_w;
  const device ushort* s_base = is_shared ? sh_s : rt_s;
  const device ushort* b_base = is_shared ? sh_b : rt_b;
  threadgroup float part[9][8];

  if (p.dn_q4_fast != 0u) {
    // 8 rows/TG (4 rows/half x 2 halves) half-SIMD uint4: 2x fewer 9-SG barriers, 4x act reuse!
    const uint h_id = lane >> 4u, h_lane = lane & 15u;
    const uint base_off = h_id * 4u;
    const size_t row_bytes = size_t(p.NI) >> 1u;
    const uint gs_u = is_shared ? uint(OXIL_GS_S) : uint(OXIL_GS_R);
    const size_t ng = size_t(p.NI / gs_u);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool ok[4];
    for (uint i = 0u; i < 4u; ++i) ok[i] = (r0 + base_off + i < p.H);
    const size_t rw0 = e_row + size_t(ok[0] ? (r0 + base_off) : r0);
    const size_t rw1 = e_row + size_t(ok[1] ? (r0 + base_off + 1u) : r0);
    const size_t rw2 = e_row + size_t(ok[2] ? (r0 + base_off + 2u) : r0);
    const size_t rw3 = e_row + size_t(ok[3] ? (r0 + base_off + 3u) : r0);
    const device uint4* wp0 = (const device uint4*)(w_base + rw0 * row_bytes + size_t(h_lane) * 16u);
    const device uint4* wp1 = (const device uint4*)(w_base + rw1 * row_bytes + size_t(h_lane) * 16u);
    const device uint4* wp2 = (const device uint4*)(w_base + rw2 * row_bytes + size_t(h_lane) * 16u);
    const device uint4* wp3 = (const device uint4*)(w_base + rw3 * row_bytes + size_t(h_lane) * 16u);
    for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
      const uint k0 = k_base + h_lane * 32u, g = k0 / gs_u;
      q4_q4_dot32_2x1(wp0[0], wp1[0], a0 + k0,
          w16_ld(s_base[rw0 * ng + g], wf16), w16_ld(b_base[rw0 * ng + g], wf16),
          w16_ld(s_base[rw1 * ng + g], wf16), w16_ld(b_base[rw1 * ng + g], wf16), acc[0], acc[1]);
      q4_q4_dot32_2x1(wp2[0], wp3[0], a0 + k0,
          w16_ld(s_base[rw2 * ng + g], wf16), w16_ld(b_base[rw2 * ng + g], wf16),
          w16_ld(s_base[rw3 * ng + g], wf16), w16_ld(b_base[rw3 * ng + g], wf16), acc[2], acc[3]);
      wp0 += 16u; wp1 += 16u; wp2 += 16u; wp3 += 16u;
    }
    for (uint i = 0u; i < 4u; ++i) {
      acc[i] += simd_shuffle_down(acc[i], 8); acc[i] += simd_shuffle_down(acc[i], 4);
      acc[i] += simd_shuffle_down(acc[i], 2); acc[i] += simd_shuffle_down(acc[i], 1);
    }
    if (h_lane == 0u) {
      float mult;
      if (!is_shared) {
        mult = slot_w[s_idx];
      } else {
        const float g = act_ld(sh_gate[0]);
        mult = act_ld(act_st(oxil_sigmoid(g)));
      }
      for (uint i = 0u; i < 4u; ++i) {
        part[sg][base_off + i] = ok[i] ? act_ld(act_st(act_ld(act_st(acc[i])) * mult)) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u && r0 + lane < p.H) {
      float sum = 0.0f;
      for (uint k = 0u; k < p.TOPK; ++k) sum += part[k][lane];
      mlp_out[r0 + lane] = act_st(act_ld(act_st(sum)) + part[p.TOPK][lane]);
    }
    return;
  }

  const size_t rr0 = e_row + size_t(r0);
  const bool ok1 = (r0 + 1u < p.H), ok2 = (r0 + 2u < p.H), ok3 = (r0 + 3u < p.H);
  float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;

  if (!is_shared) {
    const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_R) / 8u;
    const size_t ng = size_t(p.NI / uint(OXIL_GS_R));
    for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
      const uint k = k_base + lane * 16u;
      if (k < p.NI) {
        const uint g = k / uint(OXIL_GS_R);
        float xt[16];
        const float sx = q4_load_xt16<OXIL_BITS_R>(a0 + k, xt);
        const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
        y0 += q4_qdot16<OXIL_BITS_R>(w_base + rr0 * rb + ko, xt, w16_ld(s_base[rr0 * ng + g], wf16), w16_ld(b_base[rr0 * ng + g], wf16), sx);
        if (ok1) y1 += q4_qdot16<OXIL_BITS_R>(w_base + (rr0 + 1u) * rb + ko, xt, w16_ld(s_base[(rr0 + 1u) * ng + g], wf16), w16_ld(b_base[(rr0 + 1u) * ng + g], wf16), sx);
        if (ok2) y2 += q4_qdot16<OXIL_BITS_R>(w_base + (rr0 + 2u) * rb + ko, xt, w16_ld(s_base[(rr0 + 2u) * ng + g], wf16), w16_ld(b_base[(rr0 + 2u) * ng + g], wf16), sx);
        if (ok3) y3 += q4_qdot16<OXIL_BITS_R>(w_base + (rr0 + 3u) * rb + ko, xt, w16_ld(s_base[(rr0 + 3u) * ng + g], wf16), w16_ld(b_base[(rr0 + 3u) * ng + g], wf16), sx);
      }
    }
  } else {
    const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_S) / 8u;
    const size_t ng = size_t(p.NI / uint(OXIL_GS_S));
    for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
      const uint k = k_base + lane * 16u;
      if (k < p.NI) {
        const uint g = k / uint(OXIL_GS_S);
        float xt[16];
        const float sx = q4_load_xt16<OXIL_BITS_S>(a0 + k, xt);
        const size_t ko = size_t(k) * size_t(OXIL_BITS_S) / 8u;
        y0 += q4_qdot16<OXIL_BITS_S>(w_base + rr0 * rb + ko, xt, w16_ld(s_base[rr0 * ng + g], wf16), w16_ld(b_base[rr0 * ng + g], wf16), sx);
        if (ok1) y1 += q4_qdot16<OXIL_BITS_S>(w_base + (rr0 + 1u) * rb + ko, xt, w16_ld(s_base[(rr0 + 1u) * ng + g], wf16), w16_ld(b_base[(rr0 + 1u) * ng + g], wf16), sx);
        if (ok2) y2 += q4_qdot16<OXIL_BITS_S>(w_base + (rr0 + 2u) * rb + ko, xt, w16_ld(s_base[(rr0 + 2u) * ng + g], wf16), w16_ld(b_base[(rr0 + 2u) * ng + g], wf16), sx);
        if (ok3) y3 += q4_qdot16<OXIL_BITS_S>(w_base + (rr0 + 3u) * rb + ko, xt, w16_ld(s_base[(rr0 + 3u) * ng + g], wf16), w16_ld(b_base[(rr0 + 3u) * ng + g], wf16), sx);
      }
    }
  }

  y0 = simd_sum(y0);
  if (ok1) y1 = simd_sum(y1);
  if (ok2) y2 = simd_sum(y2);
  if (ok3) y3 = simd_sum(y3);

  if (lane == 0u) {
    float mult;
    if (!is_shared) {
      mult = slot_w[s_idx];
    } else {
      const float g = act_ld(sh_gate[0]);
      mult = act_ld(act_st(oxil_sigmoid(g)));
    }
    part[sg][0] = act_ld(act_st(act_ld(act_st(y0)) * mult));
    part[sg][1] = ok1 ? act_ld(act_st(act_ld(act_st(y1)) * mult)) : 0.0f;
    part[sg][2] = ok2 ? act_ld(act_st(act_ld(act_st(y2)) * mult)) : 0.0f;
    part[sg][3] = ok3 ? act_ld(act_st(act_ld(act_st(y3)) * mult)) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < 4u && r0 + lane < p.H) {
    float acc = 0.0f;
    for (uint k = 0u; k < p.TOPK; ++k) acc += part[k][lane];
    mlp_out[r0 + lane] = act_st(act_ld(act_st(acc)) + part[p.TOPK][lane]);
  }
}

// Launch 3a (Indirect): 2-SG (TG=64) zero-SRAM down_proj (`cnt<=2` & shared L<=2).
// For `NI == 512 && Q4`, loads `act[512]` ONCE into pre-scaled registers and reuses 16x across 16 rows/SG (32 rows/TG)!
// Grid: {1, ceil(H/32 or H/8 or H/4), u_s}, TG: {64, 1, 1}.
kernel void oxil_q4_moe_down_small(
    const device OxilActT* act [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]],
    const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]],
    const device ushort* sh_s [[buffer(5)]],
    const device ushort* sh_b [[buffer(6)]],
    const device uint* meta_small [[buffer(7)]],
    device OxilActT* out_slots [[buffer(8)]],
    constant Q4MoeParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint u = tgp.z;
  if (u >= meta_small[128u * 3u]) return;
  const uint expert = meta_small[u * 3u + 0u];
  const uint start = meta_small[u * 3u + 1u];
  const uint count = meta_small[u * 3u + 2u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  const size_t e_row = is_shared ? 0u : (size_t(expert) * size_t(p.H));
  const device uint8_t* w_base = is_shared ? sh_w : rt_w;
  const device ushort* s_base = is_shared ? sh_s : rt_s, *b_base = is_shared ? sh_b : rt_b;
  const device OxilActT* a0 = act + size_t(start) * size_t(p.NI);
  const device OxilActT* a1 = (count == 2u) ? (act + size_t(start + 1u) * size_t(p.NI)) : a0;

  if (p.dn_q4_fast != 0u && p.NI == 512u) {
    const uint h_base = tgp.y * 32u + sg * 16u;
    if (h_base >= p.H) return;
    constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    const uint gs_u = is_shared ? uint(OXIL_GS_S) : uint(OXIL_GS_R);
    const size_t ng = size_t(512u / gs_u);
    const uint g = (lane * 16u) / gs_u;
    const size_t row0 = e_row + size_t(h_base);
    const device uint8_t* wp = w_base + row0 * 256u + size_t(lane) * 8u;
    const device ushort* sp = s_base + row0 * ng + size_t(g);
    const device ushort* bp = b_base + row0 * ng + size_t(g);
    const float4 u0 = q4_act_ld4(a0 + lane * 16u), u1 = q4_act_ld4(a0 + lane * 16u + 4u);
    const float4 u2 = q4_act_ld4(a0 + lane * 16u + 8u), u3 = q4_act_ld4(a0 + lane * 16u + 12u);
    const float4 us = u0 + u1 + u2 + u3;
    const float sx0 = (us.x + us.y) + (us.z + us.w);
    const float4 p0 = u0 * kNib, p1 = u1 * kNib, p2 = u2 * kNib, p3 = u3 * kNib;
    if (count == 1u) {
      device OxilActT* dst0 = out_slots + size_t(start) * size_t(p.H) + size_t(h_base);
      for (uint r = 0u; r < 16u; ++r) {
        if (h_base + r >= p.H) break;
        const uint2 wv = ((const device uint2*)(wp + size_t(r) * 256u))[0];
        const float sc = w16_ld(sp[size_t(r) * ng], wf16), bi = w16_ld(bp[size_t(r) * ng], wf16);
        const float q = q4_nibble_dot8_pre(wv.x, p0, p1) + q4_nibble_dot8_pre(wv.y, p2, p3);
        const float d = simd_sum(fma(sc, q, bi * sx0));
        if (lane == 0u) dst0[r] = act_st(d);
      }
    } else {
      const float4 v0 = q4_act_ld4(a1 + lane * 16u), v1 = q4_act_ld4(a1 + lane * 16u + 4u);
      const float4 v2 = q4_act_ld4(a1 + lane * 16u + 8u), v3 = q4_act_ld4(a1 + lane * 16u + 12u);
      const float4 vs = v0 + v1 + v2 + v3;
      const float sx1 = (vs.x + vs.y) + (vs.z + vs.w);
      const float4 q0 = v0 * kNib, q1 = v1 * kNib, q2 = v2 * kNib, q3 = v3 * kNib;
      device OxilActT* dst0 = out_slots + size_t(start) * size_t(p.H) + size_t(h_base);
      device OxilActT* dst1 = out_slots + size_t(start + 1u) * size_t(p.H) + size_t(h_base);
      for (uint r = 0u; r < 16u; ++r) {
        if (h_base + r >= p.H) break;
        const uint2 wv = ((const device uint2*)(wp + size_t(r) * 256u))[0];
        const float sc = w16_ld(sp[size_t(r) * ng], wf16), bi = w16_ld(bp[size_t(r) * ng], wf16);
        const float d0 = simd_sum(fma(sc, q4_nibble_dot8_pre(wv.x, p0, p1) + q4_nibble_dot8_pre(wv.y, p2, p3), bi * sx0));
        const float d1 = simd_sum(fma(sc, q4_nibble_dot8_pre(wv.x, q0, q1) + q4_nibble_dot8_pre(wv.y, q2, q3), bi * sx1));
        if (lane == 0u) { dst0[r] = act_st(d0); dst1[r] = act_st(d1); }
      }
    }
    return;
  }

  if (p.dn_q4_fast != 0u) {
    const uint h_id = lane >> 4u, h_lane = lane & 15u;
    const uint ra_idx = tgp.y * 8u + sg * 4u + h_id * 2u;
    if (ra_idx >= p.H) return;
    const bool okb = (ra_idx + 1u < p.H);
    const size_t ra = e_row + size_t(ra_idx), rb_row = okb ? (ra + 1u) : ra;
    const size_t rb = size_t(p.NI) >> 1u;
    const uint gs_u = is_shared ? uint(OXIL_GS_S) : uint(OXIL_GS_R);
    const size_t ng = size_t(p.NI / gs_u);
    const device uint4* wpa = (const device uint4*)(w_base + ra * rb + size_t(h_lane) * 16u);
    const device uint4* wpb = (const device uint4*)(w_base + rb_row * rb + size_t(h_lane) * 16u);
    const device ushort* spa = s_base + ra * ng, *bpa = b_base + ra * ng;
    const device ushort* spb = s_base + rb_row * ng, *bpb = b_base + rb_row * ng;
    float y00 = 0.0f, y10 = 0.0f, y01 = 0.0f, y11 = 0.0f;
    if (count == 1u) {
      for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
        const uint k0 = k_base + h_lane * 32u, g = k0 / gs_u;
        q4_q4_dot32_2x1(wpa[0], wpb[0], a0 + k0,
            w16_ld(spa[g], wf16), w16_ld(bpa[g], wf16),
            w16_ld(spb[g], wf16), w16_ld(bpb[g], wf16), y00, y10);
        wpa += 16u; wpb += 16u;
      }
    } else {
      for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
        const uint k0 = k_base + h_lane * 32u, g = k0 / gs_u;
        q4_q4_dot32_2x2(wpa[0], wpb[0], a0 + k0, a1 + k0,
            w16_ld(spa[g], wf16), w16_ld(bpa[g], wf16),
            w16_ld(spb[g], wf16), w16_ld(bpb[g], wf16), y00, y10, y01, y11);
        wpa += 16u; wpb += 16u;
      }
    }
    y00 += simd_shuffle_down(y00, 8); y00 += simd_shuffle_down(y00, 4); y00 += simd_shuffle_down(y00, 2); y00 += simd_shuffle_down(y00, 1);
    y10 += simd_shuffle_down(y10, 8); y10 += simd_shuffle_down(y10, 4); y10 += simd_shuffle_down(y10, 2); y10 += simd_shuffle_down(y10, 1);
    if (h_lane == 0u) {
      out_slots[size_t(start) * size_t(p.H) + size_t(ra_idx)] = act_st(y00);
      if (okb) out_slots[size_t(start) * size_t(p.H) + size_t(ra_idx + 1u)] = act_st(y10);
    }
    if (count == 2u) {
      y01 += simd_shuffle_down(y01, 8); y01 += simd_shuffle_down(y01, 4); y01 += simd_shuffle_down(y01, 2); y01 += simd_shuffle_down(y01, 1);
      y11 += simd_shuffle_down(y11, 8); y11 += simd_shuffle_down(y11, 4); y11 += simd_shuffle_down(y11, 2); y11 += simd_shuffle_down(y11, 1);
      if (h_lane == 0u) {
        out_slots[size_t(start + 1u) * size_t(p.H) + size_t(ra_idx)] = act_st(y01);
        if (okb) out_slots[size_t(start + 1u) * size_t(p.H) + size_t(ra_idx + 1u)] = act_st(y11);
      }
    }
    return;
  }

  const uint r0 = tgp.y * 4u + sg * 2u;
  if (r0 >= p.H) return;
  const bool has_r1 = (r0 + 1u < p.H);
  float y0_0 = 0.0f, y1_0 = 0.0f, y0_1 = 0.0f, y1_1 = 0.0f;
  const size_t rr0 = e_row + size_t(r0);
  const size_t rr1 = has_r1 ? (rr0 + 1u) : rr0;

  if (!is_shared) {
    const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_R) / 8u;
    const size_t ng = size_t(p.NI / uint(OXIL_GS_R));
    if (count == 1u) {
      for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.NI) {
          const uint g = k / uint(OXIL_GS_R);
          float xt[16];
          const float sx = q4_load_xt16<OXIL_BITS_R>(a0 + k, xt);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
          y0_0 += q4_qdot16<OXIL_BITS_R>(w_base + rr0 * rb + ko, xt, w16_ld(s_base[rr0 * ng + g], wf16), w16_ld(b_base[rr0 * ng + g], wf16), sx);
          if (has_r1) {
            y1_0 += q4_qdot16<OXIL_BITS_R>(w_base + rr1 * rb + ko, xt, w16_ld(s_base[rr1 * ng + g], wf16), w16_ld(b_base[rr1 * ng + g], wf16), sx);
          }
        }
      }
    } else {
      for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.NI) {
          const uint g = k / uint(OXIL_GS_R);
          float xt0[16], xt1[16];
          const float sx0 = q4_load_xt16<OXIL_BITS_R>(a0 + k, xt0);
          const float sx1 = q4_load_xt16<OXIL_BITS_R>(a1 + k, xt1);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
          float sc = w16_ld(s_base[rr0 * ng + g], wf16), bi = w16_ld(b_base[rr0 * ng + g], wf16);
          y0_0 += q4_qdot16<OXIL_BITS_R>(w_base + rr0 * rb + ko, xt0, sc, bi, sx0);
          y0_1 += q4_qdot16<OXIL_BITS_R>(w_base + rr0 * rb + ko, xt1, sc, bi, sx1);
          if (has_r1) {
            sc = w16_ld(s_base[rr1 * ng + g], wf16); bi = w16_ld(b_base[rr1 * ng + g], wf16);
            y1_0 += q4_qdot16<OXIL_BITS_R>(w_base + rr1 * rb + ko, xt0, sc, bi, sx0);
            y1_1 += q4_qdot16<OXIL_BITS_R>(w_base + rr1 * rb + ko, xt1, sc, bi, sx1);
          }
        }
      }
    }
  } else {
    const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_S) / 8u;
    const size_t ng = size_t(p.NI / uint(OXIL_GS_S));
    if (count == 1u) {
      for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.NI) {
          const uint g = k / uint(OXIL_GS_S);
          float xt[16];
          const float sx = q4_load_xt16<OXIL_BITS_S>(a0 + k, xt);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_S) / 8u;
          y0_0 += q4_qdot16<OXIL_BITS_S>(w_base + rr0 * rb + ko, xt, w16_ld(s_base[rr0 * ng + g], wf16), w16_ld(b_base[rr0 * ng + g], wf16), sx);
          if (has_r1) {
            y1_0 += q4_qdot16<OXIL_BITS_S>(w_base + rr1 * rb + ko, xt, w16_ld(s_base[rr1 * ng + g], wf16), w16_ld(b_base[rr1 * ng + g], wf16), sx);
          }
        }
      }
    } else {
      for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
        const uint k = k_base + lane * 16u;
        if (k < p.NI) {
          const uint g = k / uint(OXIL_GS_S);
          float xt0[16], xt1[16];
          const float sx0 = q4_load_xt16<OXIL_BITS_S>(a0 + k, xt0);
          const float sx1 = q4_load_xt16<OXIL_BITS_S>(a1 + k, xt1);
          const size_t ko = size_t(k) * size_t(OXIL_BITS_S) / 8u;
          float sc = w16_ld(s_base[rr0 * ng + g], wf16), bi = w16_ld(b_base[rr0 * ng + g], wf16);
          y0_0 += q4_qdot16<OXIL_BITS_S>(w_base + rr0 * rb + ko, xt0, sc, bi, sx0);
          y0_1 += q4_qdot16<OXIL_BITS_S>(w_base + rr0 * rb + ko, xt1, sc, bi, sx1);
          if (has_r1) {
            sc = w16_ld(s_base[rr1 * ng + g], wf16); bi = w16_ld(b_base[rr1 * ng + g], wf16);
            y1_0 += q4_qdot16<OXIL_BITS_S>(w_base + rr1 * rb + ko, xt0, sc, bi, sx0);
            y1_1 += q4_qdot16<OXIL_BITS_S>(w_base + rr1 * rb + ko, xt1, sc, bi, sx1);
          }
        }
      }
    }
  }

  y0_0 = simd_sum(y0_0);
  if (lane == 0u) out_slots[size_t(start) * size_t(p.H) + size_t(r0)] = act_st(y0_0);
  if (has_r1) { y1_0 = simd_sum(y1_0); if (lane == 0u) out_slots[size_t(start) * size_t(p.H) + size_t(r0 + 1u)] = act_st(y1_0); }
  if (count == 2u) {
    y0_1 = simd_sum(y0_1);
    if (lane == 0u) out_slots[size_t(start + 1u) * size_t(p.H) + size_t(r0)] = act_st(y0_1);
    if (has_r1) { y1_1 = simd_sum(y1_1); if (lane == 0u) out_slots[size_t(start + 1u) * size_t(p.H) + size_t(r0 + 1u)] = act_st(y1_1); }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
