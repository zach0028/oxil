#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal shaders for Qwen4 `GatedDeltaNet` (GDN) decode/verify + GPU commit/rollback.
inline std::string build_qwen4_gdn_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += R"(
struct Q4GdnParams {
  uint L;
  uint HK;
  uint HV;
  uint D;
  uint trunk_len;
  uint fork_idx;
  uint has_state;
  uint use_sigmoid_gate;
  float eps;
  uint a_log_dtype; // 0 = BF16, 1 = F16, 2 = F32
};

// 1-launch GDN conv1d(K=4) + SiLU + L2-norm Q/K + decay + beta (linear OR 2-branch tree!).
// Reads `conv_state [3, conv_dim]` WITHOUT mutating it; writes `next_conv_out [3, conv_dim]`.
// Grid: {1, 2*HK + HV, 1}, TG: {D, 1, 1} (D = 128 -> 4 SGs).
kernel void oxil_q4_gdn_prep(
    const device OxilActT* conv_state [[buffer(0)]],
    const device OxilActT* fused [[buffer(1)]],
    const device OxilActT* conv_w [[buffer(2)]],
    const device uint8_t* a_log_raw [[buffer(3)]],
    const device OxilActT* dt_bias [[buffer(4)]],
    device OxilActT* q_out [[buffer(5)]],
    device OxilActT* k_out [[buffer(6)]],
    device OxilActT* v_out [[buffer(7)]],
    device float* g_out [[buffer(8)]],
    device OxilActT* beta_out [[buffer(9)]],
    device OxilActT* next_conv_out [[buffer(10)]],
    constant Q4GdnParams& p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint c = tg * p.D + tid;
  const size_t conv_dim = size_t(2u * p.HK + p.HV) * size_t(p.D);
  const size_t z_dim = size_t(p.HV) * size_t(p.D);
  const size_t f_stride = conv_dim + z_dim + size_t(2u * p.HV);
  const bool has_fork = (p.trunk_len < p.L);

  float s0 = act_ld(conv_state[c]);
  float s1 = act_ld(conv_state[conv_dim + c]);
  float s2 = act_ld(conv_state[2u * conv_dim + c]);
  float fs0 = 0.0f, fs1 = 0.0f, fs2 = 0.0f;
  float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f;

  const size_t w_off = size_t(c) * 4u;
  const float w0 = act_ld(conv_w[w_off]);
  const float w1 = act_ld(conv_w[w_off + 1u]);
  const float w2 = act_ld(conv_w[w_off + 2u]);
  const float w3 = act_ld(conv_w[w_off + 3u]);

  threadgroup float part[4];
  const uint n_sgs = p.D / 32u;

  for (uint step = 0u; step < p.L; ++step) {
    if (has_fork && step == p.trunk_len) {
      ts0 = s0; ts1 = s1; ts2 = s2;
      s0 = fs0; s1 = fs1; s2 = fs2;
    }
    const device OxilActT* f_tok = fused + size_t(step) * f_stride;
    const float x3 = act_ld(f_tok[c]);
    const float y = act_ld(act_st(s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3));
    const float ey = 1.0f / (1.0f + metal::precise::exp(metal::abs(y)));
    const float yt = act_ld(act_st(y * ((y < 0.0f) ? ey : (1.0f - ey))));
    s0 = s1; s1 = s2; s2 = x3;
    if (has_fork && step == p.fork_idx) {
      fs0 = s0; fs1 = s1; fs2 = s2;
    }

    if (tg < p.HK) {
      float ss = simd_sum(yt * yt);
      if (lane == 0u) part[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.0f;
      for (uint i = 0u; i < n_sgs; ++i) tot += part[i];
      const float inv = metal::rsqrt(tot + 1e-6f);
      const float q_unit = act_ld(act_st(yt * inv));
      q_out[(size_t(step) * size_t(p.HK) + size_t(tg)) * size_t(p.D) + size_t(tid)] =
          act_st(q_unit * act_ld(act_st(metal::rsqrt(float(p.D)))));
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (tg < 2u * p.HK) {
      float ss = simd_sum(yt * yt);
      if (lane == 0u) part[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.0f;
      for (uint i = 0u; i < n_sgs; ++i) tot += part[i];
      const float inv = metal::rsqrt(tot + 1e-6f);
      k_out[(size_t(step) * size_t(p.HK) + size_t(tg - p.HK)) * size_t(p.D) + size_t(tid)] =
          act_st(yt * inv);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      v_out[(size_t(step) * size_t(p.HV) + size_t(tg - 2u * p.HK)) * size_t(p.D) + size_t(tid)] =
          act_st(yt);
    }

    if (tg == 0u) {
      for (uint h = tid; h < p.HV; h += p.D) {
        const float b_raw = act_ld(f_tok[conv_dim + z_dim + size_t(h)]);
        const float a_raw = act_ld(f_tok[conv_dim + z_dim + size_t(p.HV) + size_t(h)]);
        const float eb = 1.0f / (1.0f + metal::precise::exp(metal::abs(b_raw)));
        beta_out[size_t(step) * size_t(p.HV) + size_t(h)] = act_st((b_raw < 0.0f) ? eb : (1.0f - eb));
        const float sum_t = act_ld(act_st(a_raw + act_ld(dt_bias[h])));
        const float sp_f = (sum_t > 0.0f)
            ? (sum_t + metal::precise::log(1.0f + metal::precise::exp(-sum_t)))
            : metal::precise::log(1.0f + metal::precise::exp(sum_t));
        const float a_val = (p.a_log_dtype == 2u)
            ? reinterpret_cast<const device float*>(a_log_raw)[h]
            : w16_ld(reinterpret_cast<const device ushort*>(a_log_raw)[h], p.a_log_dtype == 1u);
        g_out[size_t(step) * size_t(p.HV) + size_t(h)] =
            metal::precise::exp(-metal::precise::exp(a_val) * act_ld(act_st(sp_f)));
      }
    }
  }

  if (has_fork) { s0 = ts0; s1 = ts1; s2 = ts2; }
  next_conv_out[c] = act_st(s0);
  next_conv_out[conv_dim + c] = act_st(s1);
  next_conv_out[2u * conv_dim + c] = act_st(s2);
}

// Register-resident FP32 GDN recurrent delta-rule update for L=1..8 (linear OR 2-branch tree, D=128).
// Reads `state_in` and writes trunk-end state into `state_out` (can alias `state_in` ONLY on L=1!).
// Grid: {8, HV, 1}, TG: {128, 1, 1} (4 SGs x 4 rows/SG = 16 rows/TG, float4 coalesced).
kernel void oxil_q4_gdn_verify(
    const device OxilActT* q [[buffer(0)]],
    const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint ROWS_SG = 4u;
  constexpr uint D_FIX = 128u;
  constexpr uint DK4 = 32u;
  const uint tile = tgp.x;
  const uint hv = tgp.y;
  const uint tid = sg * 32u + lane;
  const uint steps = p.L;
  const bool has_fork = (p.trunk_len < steps);
  const uint dv_base = tile * 16u + sg * ROWS_SG;
  const uint kh = hv / (p.HV / p.HK);

  threadgroup float4 tg_q[8 * 32];
  threadgroup float4 tg_k[8 * 32];
  threadgroup float tg_v[8 * 16];
  threadgroup float tg_g[8];
  threadgroup float tg_b[8];

  if (sg == 0u) {
    for (uint t = 0u; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_q[t * 32u + lane] = float4(act_ld(q[qk]), act_ld(q[qk + 1u]), act_ld(q[qk + 2u]), act_ld(q[qk + 3u]));
    }
  } else if (sg == 1u) {
    for (uint t = 0u; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_k[t * 32u + lane] = float4(act_ld(k[qk]), act_ld(k[qk + 1u]), act_ld(k[qk + 2u]), act_ld(k[qk + 3u]));
    }
  } else if (sg == 2u && lane < steps) {
    const size_t gb = size_t(lane) * size_t(p.HV) + size_t(hv);
    tg_g[lane] = g[gb];
    tg_b[lane] = act_ld(beta[gb]);
  }
  if (tid < steps * 16u) {
    const uint vt_idx = tid >> 4u;
    const uint dv_loc = tid & 15u;
    const size_t v_off =
        (size_t(vt_idx) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(tile * 16u + dv_loc);
    tg_v[tid] = act_ld(v[v_off]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t s_head = size_t(hv) * D_FIX * DK4;
  const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;
  device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;

  for (uint r = 0u; r < ROWS_SG; ++r) {
    const uint dv = dv_base + r;
    const uint dv_loc = sg * ROWS_SG + r;
    const size_t row_off = size_t(dv) * DK4 + size_t(lane);
    float4 s = (p.has_state != 0u) ? st_in4[row_off] : float4(0.0f);
    float4 s_fork = float4(0.0f);
    float4 s_trunk_end = float4(0.0f);
    for (uint t = 0u; t < steps; ++t) {
      if (has_fork && t == p.trunk_len) {
        s_trunk_end = s;
        s = s_fork;
      }
      const float4 kt = tg_k[t * 32u + lane];
      s *= tg_g[t];
      const float kv = simd_sum(metal::dot(s, kt));
      s += ((tg_v[t * 16u + dv_loc] - kv) * tg_b[t]) * kt;
      const float o = simd_sum(metal::dot(s, tg_q[t * 32u + lane]));
      if (lane == 0u) {
        out[(size_t(t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv)] = act_st(o);
      }
      if (has_fork && t == p.fork_idx) s_fork = s;
    }
    st_out4[row_off] = has_fork ? s_trunk_end : s;
  }
}

// Fused RMSNorm (`norm_weight`, standard NOT zero-centered!) + SiLU/sigmoid gate reading z directly
// from `fused [L, conv_dim + z_dim + 2*HV]`.
// Grid: {1, L * HV, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_gdn_norm_gate(
    const device OxilActT* x [[buffer(0)]],
    const device OxilActT* w [[buffer(1)]],
    const device OxilActT* fused [[buffer(2)]],
    device OxilActT* out [[buffer(3)]],
    constant Q4GdnParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const uint seq_t = row / p.HV;
  const uint head_h = row % p.HV;
  if (seq_t >= p.L) return;
  const size_t conv_dim = size_t(2u * p.HK + p.HV) * size_t(p.D);
  const size_t f_stride = conv_dim + size_t(p.HV) * size_t(p.D) + size_t(2u * p.HV);
  const device OxilActT* xp = x + size_t(row) * size_t(p.D);
  const device OxilActT* gp = fused + size_t(seq_t) * f_stride + conv_dim + size_t(head_h) * size_t(p.D);
  device OxilActT* op = out + size_t(row) * size_t(p.D);

  float ss = 0.0f;
  for (uint k = tid; k < p.D; k += 128u) {
    const float v = act_ld(xp[k]);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  threadgroup float part[4];
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = part[0] + part[1] + part[2] + part[3];
  const float inv = metal::rsqrt(tot / float(p.D) + p.eps);

  for (uint k = tid; k < p.D; k += 128u) {
    const float y = act_ld(act_st(act_ld(xp[k]) * inv * act_ld(w[k])));
    const float gv = act_ld(gp[k]);
    const float s = 1.0f / (1.0f + metal::exp(-gv));
    const float act = (p.use_sigmoid_gate != 0u) ? s : (gv * s);
    op[k] = act_st(y * act);
  }
}

struct Q4GdnCommitParams {
  uint HK;
  uint HV;
  uint D;
  uint keep;
  uint has_state;
  uint pad0;
  uint pad1;
  uint pad2;
  uint commit_idx[8];
};

// State-only GDN commit/rollback: replays ONLY `commit_idx[0..keep)` in-place into `state`!
// Grid: {8, HV, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_gdn_commit_state(
    const device OxilActT* k [[buffer(0)]],
    const device OxilActT* v [[buffer(1)]],
    const device float* g [[buffer(2)]],
    const device OxilActT* beta [[buffer(3)]],
    device float* state [[buffer(4)]],
    constant Q4GdnCommitParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint ROWS_SG = 4u;
  constexpr uint D_FIX = 128u;
  constexpr uint DK4 = 32u;
  const uint tile = tgp.x;
  const uint hv = tgp.y;
  const uint tid = sg * 32u + lane;
  const uint keep = p.keep;
  const uint dv_base = tile * 16u + sg * ROWS_SG;
  const uint kh = hv / (p.HV / p.HK);

  threadgroup float4 tg_k[8 * 32];
  threadgroup float tg_v[8 * 16];
  threadgroup float tg_g[8];
  threadgroup float tg_b[8];

  if (sg == 0u) {
    for (uint i = 0u; i < keep; ++i) {
      const uint src = p.commit_idx[i];
      const size_t qk = (size_t(src) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_k[i * 32u + lane] = float4(act_ld(k[qk]), act_ld(k[qk + 1u]), act_ld(k[qk + 2u]), act_ld(k[qk + 3u]));
    }
  } else if (sg == 1u && lane < keep) {
    const uint src = p.commit_idx[lane];
    const size_t gb = size_t(src) * size_t(p.HV) + size_t(hv);
    tg_g[lane] = g[gb];
    tg_b[lane] = act_ld(beta[gb]);
  }
  if (tid < keep * 16u) {
    const uint i = tid >> 4u;
    const uint dv_loc = tid & 15u;
    const uint src = p.commit_idx[i];
    const size_t v_off =
        (size_t(src) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(tile * 16u + dv_loc);
    tg_v[tid] = act_ld(v[v_off]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t s_head = size_t(hv) * D_FIX * DK4;
  device float4* st4 = reinterpret_cast<device float4*>(state) + s_head;

  for (uint r = 0u; r < ROWS_SG; ++r) {
    const uint dv = dv_base + r;
    const uint dv_loc = sg * ROWS_SG + r;
    const size_t row_off = size_t(dv) * DK4 + size_t(lane);
    float4 s = (p.has_state != 0u) ? st4[row_off] : float4(0.0f);
    for (uint i = 0u; i < keep; ++i) {
      const float4 kt = tg_k[i * 32u + lane];
      s *= tg_g[i];
      const float kv = simd_sum(metal::dot(s, kt));
      s += ((tg_v[i * 16u + dv_loc] - kv) * tg_b[i]) * kt;
    }
    st4[row_off] = s;
  }
}

// Updates `conv_state [3, conv_dim]` in-place from `[prev_conv | fused_qkv[commit_idx[0..keep)]]`.
// Grid: {ceil(conv_dim / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_gdn_commit_conv(
    device OxilActT* conv_state [[buffer(0)]],
    const device OxilActT* fused_qkv [[buffer(1)]],
    constant Q4GdnCommitParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint conv_dim = (2u * p.HK + p.HV) * p.D;
  const uint c = tgp.x * 256u + tid;
  if (c >= conv_dim) return;
  const size_t f_stride = size_t(conv_dim) + size_t(p.HV) * size_t(p.D) + size_t(2u * p.HV);
  OxilActT s[3];
  for (uint i = 0u; i < 3u; ++i) {
    const uint pos = p.keep + i;
    if (pos < 3u) {
      s[i] = conv_state[size_t(pos) * size_t(conv_dim) + size_t(c)];
    } else {
      const uint src = p.commit_idx[pos - 3u];
      s[i] = fused_qkv[size_t(src) * f_stride + size_t(c)];
    }
  }
  conv_state[c] = s[0];
  conv_state[size_t(conv_dim) + size_t(c)] = s[1];
  conv_state[2u * size_t(conv_dim) + size_t(c)] = s[2];
}
)";
  return src;
}

}  // namespace oxil::metal
