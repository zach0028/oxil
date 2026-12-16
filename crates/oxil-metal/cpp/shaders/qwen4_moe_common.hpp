#pragma once

#include "qwen4_hc_ple.hpp"
#include "qwen4_quant_helpers.hpp"

#include <string>

namespace oxil::metal {

// Shared helpers + Launch 1 (`oxil_q4_moe_route_pack`) for direct Metal MoE execution.
inline std::string build_qwen4_moe_common_source(
    bool use_bf16_hw, bool act_is_f16, int bits_r, int gs_r, int bits_s, int gs_s) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_quant_helpers_source(use_bf16_hw);
  src += "#define OXIL_BITS_R " + std::to_string(bits_r) + "\n";
  src += "#define OXIL_GS_R " + std::to_string(gs_r) + "\n";
  src += "#define OXIL_BITS_S " + std::to_string(bits_s) + "\n";
  src += "#define OXIL_GS_S " + std::to_string(gs_s) + "\n";

  src += R"(
struct Q4MoeParams {
  uint L;
  uint H;
  uint NI;
  uint NE;
  uint TOPK;
  uint has_packed_sg;
  uint rt_f16;
  uint sh_f16;
  uint norm_topk_prob;
  uint gu_q4_fast;
  uint dn_q4_fast;
  uint pad2;
};

inline OxilActT q4_moe_swiglu_val(float g_s, float u_s) {
  const float gv = act_ld(act_st(g_s));
  const float uv = act_ld(act_st(u_s));
  const float eg = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
  const float sig = act_ld(act_st((gv < 0.0f) ? eg : (1.0f - eg)));
  return act_st(act_ld(act_st(gv * sig)) * uv);
}

// Launch 1 (1 TG = 256 threads = 8 SGs): router softmax + top-K + bucket partition + indirect args!
// `slot_info[0..128)`: `(tok, k_slot)` per sorted slot; `[128..192)`: `tok_slots`; `[192..256)`: `tok_exps`.
kernel void oxil_q4_moe_route_pack(
    const device OxilActT* router_logits [[buffer(0)]],
    const device OxilActT* sh_gate_in [[buffer(1)]],
    device uint* slot_info [[buffer(2)]],
    device float* slot_w [[buffer(3)]],
    device uint* meta_small [[buffer(4)]],
    device uint* meta_big [[buffer(5)]],
    device OxilActT* sh_gate_out [[buffer(6)]],
    device uint* indirect_args [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane;
  const uint total = p.L * p.TOPK;
  const uint rl_stride = p.NE + p.has_packed_sg;

  threadgroup uint raw_exp[64];
  threadgroup float raw_w[64];
  threadgroup uint sorted_exp[64];
  threadgroup uint sorted_orig[64];

  if (sg < p.L) {
    const device OxilActT* row = router_logits + size_t(sg) * size_t(rl_stride);
    const uint per = (p.NE + 31u) / 32u;
    float vals[16];
    float mx = -1e30f;
    for (uint k = 0u; k < per; ++k) {
      const uint idx = k * 32u + lane;
      const float v = (idx < p.NE) ? act_ld(row[idx]) : -1e30f;
      vals[k] = v;
      mx = metal::max(mx, v);
    }
    const float gmax = simd_max(mx);
    float sm = 0.0f;
    for (uint k = 0u; k < per; ++k) {
      const uint idx = k * 32u + lane;
      const float e = (idx < p.NE) ? metal::precise::exp(vals[k] - gmax) : 0.0f;
      vals[k] = e;
      sm += e;
    }
    const float inv_s = 1.0f / simd_sum(sm);
    bool taken[16];
    for (uint k = 0u; k < per; ++k) {
      vals[k] = act_ld(act_st(vals[k] * inv_s));
      taken[k] = false;
    }

    float sel_p[16], w_sum = 0.0f;
    uint sel_i[16];
    for (uint j = 0u; j < p.TOPK; ++j) {
      float bv = -1e30f;
      uint bi = 0u, bk = 0u;
      bool has = false;
      for (uint k = 0u; k < per; ++k) {
        const uint idx = k * 32u + lane;
        if (idx < p.NE && !taken[k] && (!has || vals[k] >= bv)) {
          bv = vals[k]; bi = idx; bk = k; has = true;
        }
      }
      const float gb = simd_max(bv);
      const uint gbi = simd_max((has && bv == gb) ? bi : 0u);
      if (has && bv == gb && bi == gbi) taken[bk] = true;
      sel_p[j] = (gb > -1e29f) ? gb : 0.0f;
      sel_i[j] = (gb > -1e29f) ? gbi : 0u;
      w_sum += sel_p[j];
    }
    if (lane == 0u) {
      const float inv_w = (p.norm_topk_prob != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
      for (uint j = 0u; j < p.TOPK; ++j) {
        const uint idx = sg * p.TOPK + j;
        raw_exp[idx] = sel_i[j];
        raw_w[idx] = act_ld(act_st(sel_p[j] * inv_w));
      }
      sh_gate_out[sg] = (p.has_packed_sg != 0u) ? row[p.NE] : sh_gate_in[sg];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint my_e = raw_exp[tid];
    uint rank = 0u;
    for (uint j = 0u; j < total; ++j) {
      const uint ej = raw_exp[j];
      if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
    }
    sorted_exp[rank] = my_e;
    sorted_orig[rank] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint orig = sorted_orig[tid];
    const uint tok = orig / p.TOPK;
    const uint k_slot = orig % p.TOPK;
    slot_info[tid * 2u] = tok;
    slot_info[tid * 2u + 1u] = k_slot;
    slot_info[128u + tok * p.TOPK + k_slot] = tid;
    slot_info[192u + tok * p.TOPK + k_slot] = sorted_exp[tid];
    slot_w[tid] = raw_w[orig];
  }
  if (tid == 0u) {
    uint u_s = 0u, u_b = 0u, s = 0u;
    if (p.L <= 2u) {
      meta_small[0] = 0xFFFFFFFFu;
      meta_small[1] = 64u;
      meta_small[2] = p.L;
      u_s = 1u;
    } else {
      meta_big[0] = 0xFFFFFFFFu;
      meta_big[1] = 64u;
      meta_big[2] = p.L;
      u_b = 1u;
    }
    while (s < total) {
      const uint e = sorted_exp[s];
      uint cnt = 1u;
      while (s + cnt < total && sorted_exp[s + cnt] == e) cnt += 1u;
      if (cnt <= 2u) {
        meta_small[u_s * 3u + 0u] = e;
        meta_small[u_s * 3u + 1u] = s;
        meta_small[u_s * 3u + 2u] = cnt;
        u_s += 1u;
      } else {
        meta_big[u_b * 3u + 0u] = e;
        meta_big[u_b * 3u + 1u] = s;
        meta_big[u_b * 3u + 2u] = cnt;
        u_b += 1u;
      }
      s += cnt;
    }
    meta_small[64u * 3u] = u_s;
    meta_big[23u * 3u] = u_b;
    indirect_args[0] = 1u; indirect_args[1] = (p.gu_q4_fast != 0u) ? ((p.NI + 7u) / 8u) : ((p.NI + 3u) / 4u); indirect_args[2] = u_s;
    indirect_args[3] = 1u; indirect_args[4] = (p.NI + 15u) / 16u; indirect_args[5] = u_b;
    indirect_args[6] = 1u; indirect_args[7] = (p.dn_q4_fast != 0u) ? ((p.H + 15u) / 16u) : ((p.H + 7u) / 8u); indirect_args[8] = u_s;
    indirect_args[9] = 1u; indirect_args[10] = (p.H + 31u) / 32u; indirect_args[11] = u_b;
  }
}
)";
  return src;
}

}  // namespace oxil::metal
