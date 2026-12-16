#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Shared Block-H64 TurboQuant 4-bit KV constants & FWHT-64 helpers (arXiv:2504.19874).
inline std::string build_qwen4_tq4_helpers() {
  return R"(
constant float kQ4Tq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

inline uint8_t q4_tq4_quantize(float w) {
  const float a = metal::abs(w);
  const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                 + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                 + uint(a >= 2.4008034f);
  return uint8_t((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

inline float q4_tq4_sign(uint idx) {
  uint h = idx * 0x9E3779B9u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

inline void q4_fwht64(thread float& a, thread float& b, uint lane) {
  const float t0 = a + b;
  const float t1 = a - b;
  a = t0;
  b = t1;
  for (ushort s = 1; s <= 16; s <<= 1) {
    const float oa = simd_shuffle_xor(a, s);
    const float ob = simd_shuffle_xor(b, s);
    const bool hi = (lane & s) != 0u;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}
)";
}

// Clean-room direct Metal shaders for QSA decode/verify prep, fused TQ4/BF16 KV scatter,
// block pooling, 1-stage & 2-level Quest block scoring + radix Top-K, gate, and alt compaction.
inline std::string build_qwen4_qsa_prep_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_tq4_helpers();
  src += R"(
struct Q4QsaPrepParams {
  uint NQ;
  uint NKV;
  uint D;
  uint N_IDX;
  uint D_IDX;
  uint L;
  uint kv_cap;
  uint past_len;
  int rope_offset;
  uint trunk_len;
  int fork_idx;
  uint kv_is_tq4;
  float neg_log2_step;
  float eps;
};

// 1-launch fused QSA split + Q/K/Q_idx zero-centered norm + NeoX RoPE (rot=64) +
// direct KV cache scatter (either raw BF16/F16 OR fused Block-H64 TQ4 pack!).
// Grid: {1, NQ + 2*NKV + N_IDX + 1, L}, TG: {32, 1, 1}.
kernel void oxil_q4_qsa_prep_scatter(
    const device OxilActT* fused [[buffer(0)]],
    const device OxilActT* q_norm [[buffer(1)]],
    const device OxilActT* k_norm [[buffer(2)]],
    const device OxilActT* q_idx_norm [[buffer(3)]],
    device OxilActT* q_out [[buffer(4)]],
    device OxilActT* q_idx_out [[buffer(5)]],
    device OxilActT* k_idx_out [[buffer(6)]],
    device uint8_t* k_cache_main [[buffer(7)]],
    device half* k_cache_scales [[buffer(8)]],
    device uint8_t* v_cache_main [[buffer(9)]],
    device half* v_cache_scales [[buffer(10)]],
    constant Q4QsaPrepParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const size_t fused_w = size_t(2u * p.NQ + 2u * p.NKV) * size_t(p.D)
                       + size_t(p.N_IDX + 1u) * size_t(p.D_IDX);
  const device OxilActT* f_tok = fused + size_t(tok) * fused_w;
  const int tok_depth = (tok < p.trunk_len) ? int(tok) : (p.fork_idx + 1 + int(tok - p.trunk_len));
  const float pos = float(p.rope_offset + tok_depth);
  const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
  const float cs = metal::precise::cos(angle);
  const float sn = metal::precise::sin(angle);
  const uint n_chunks = p.D / 32u;  // 8 for D=256, 4 for D=128

  threadgroup float tmp_v[256];

  if (tg < p.NQ) {
    const size_t src_off = size_t(tg) * size_t(2u * p.D);
    float v[8];
    float ss = 0.0f;
    for (uint j = 0u; j < n_chunks; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    for (uint j = 0u; j < n_chunks; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(q_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    device OxilActT* dst = q_out + (size_t(tg) * size_t(p.L) + size_t(tok)) * size_t(p.D);
    for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = act_st(v[j]);
  } else if (tg < p.NQ + p.NKV) {
    const uint kh = tg - p.NQ;
    const size_t src_off = size_t(p.NQ * 2u * p.D) + size_t(kh) * size_t(p.D);
    float v[8];
    float ss = 0.0f;
    for (uint j = 0u; j < n_chunks; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    for (uint j = 0u; j < n_chunks; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(k_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    const size_t slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + tok);
    if (p.kv_is_tq4 == 0u) {
      device OxilActT* dst = reinterpret_cast<device OxilActT*>(k_cache_main) + slot * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = act_st(v[j]);
    } else {
      for (uint j = 0u; j < n_chunks; ++j) tmp_v[j * 32u + lane] = act_ld(act_st(v[j]));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint nb = p.D / 64u;
      device uint8_t* c_dst = k_cache_main + slot * size_t(p.D / 2u);
      device half* s_dst = k_cache_scales + slot * size_t(nb);
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        float a = tmp_v[g0], bb = tmp_v[g0 + 1u];
        const float bss = simd_sum(a * a + bb * bb);
        const half sf = half(metal::sqrt(bss / 64.0f) + 1e-8f);
        const float inv_s = 1.0f / metal::max(float(sf), 1e-6f);
        a = a * inv_s * q4_tq4_sign(g0);
        bb = bb * inv_s * q4_tq4_sign(g0 + 1u);
        q4_fwht64(a, bb, lane);
        c_dst[b * 32u + lane] = uint8_t(q4_tq4_quantize(a) | (q4_tq4_quantize(bb) << 4u));
        if (lane == 0u) s_dst[b] = sf;
      }
    }
  } else if (tg < p.NQ + 2u * p.NKV) {
    const uint kh = tg - (p.NQ + p.NKV);
    const size_t src_off = size_t(p.NQ * 2u * p.D + p.NKV * p.D) + size_t(kh) * size_t(p.D);
    const size_t slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + tok);
    if (p.kv_is_tq4 == 0u) {
      device OxilActT* dst = reinterpret_cast<device OxilActT*>(v_cache_main) + slot * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = f_tok[src_off + size_t(j * 32u + lane)];
    } else {
      for (uint j = 0u; j < n_chunks; ++j) tmp_v[j * 32u + lane] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint nb = p.D / 64u;
      device uint8_t* c_dst = v_cache_main + slot * size_t(p.D / 2u);
      device half* s_dst = v_cache_scales + slot * size_t(nb);
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        float a = tmp_v[g0], bb = tmp_v[g0 + 1u];
        const float bss = simd_sum(a * a + bb * bb);
        const half sf = half(metal::sqrt(bss / 64.0f) + 1e-8f);
        const float inv_s = 1.0f / metal::max(float(sf), 1e-6f);
        a = a * inv_s * q4_tq4_sign(g0);
        bb = bb * inv_s * q4_tq4_sign(g0 + 1u);
        q4_fwht64(a, bb, lane);
        c_dst[b * 32u + lane] = uint8_t(q4_tq4_quantize(a) | (q4_tq4_quantize(bb) << 4u));
        if (lane == 0u) s_dst[b] = sf;
      }
    }
  } else if (tg < p.NQ + 2u * p.NKV + p.N_IDX) {
    const uint ih = tg - (p.NQ + 2u * p.NKV);
    const size_t src_off = size_t(p.NQ * 2u * p.D + 2u * p.NKV * p.D) + size_t(ih) * size_t(p.D_IDX);
    const uint ic = p.D_IDX / 32u;
    float v[4];
    float ss = 0.0f;
    for (uint j = 0u; j < ic; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D_IDX) + p.eps);
    for (uint j = 0u; j < ic; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(q_idx_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    device OxilActT* dst = q_idx_out + (size_t(ih) * size_t(p.L) + size_t(tok)) * size_t(p.D_IDX);
    for (uint j = 0u; j < ic; ++j) dst[j * 32u + lane] = act_st(v[j]);
  } else {
    const size_t src_off = size_t(p.NQ * 2u * p.D + 2u * p.NKV * p.D + p.N_IDX * p.D_IDX);
    const uint ic = p.D_IDX / 32u;
    device OxilActT* dst = k_idx_out + size_t(tok) * size_t(p.D_IDX);
    for (uint j = 0u; j < ic; ++j) dst[j * 32u + lane] = f_tok[src_off + size_t(j * 32u + lane)];
  }
}

// 1-launch fused QSA output gating (`attn * sigmoid(q_gate)`).
// Grid: {1, NQ, L}, TG: {D, 1, 1}.
kernel void oxil_q4_qsa_gate(
    const device OxilActT* attn [[buffer(0)]],
    const device OxilActT* fused [[buffer(1)]],
    device OxilActT* out [[buffer(2)]],
    constant Q4QsaPrepParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
  const uint h = tgp.y;
  const uint tok = tgp.z;
  const size_t fused_w = size_t(2u * p.NQ + 2u * p.NKV) * size_t(p.D)
                       + size_t(p.N_IDX + 1u) * size_t(p.D_IDX);
  const float a = act_ld(attn[(size_t(h) * size_t(p.L) + size_t(tok)) * size_t(p.D) + size_t(d)]);
  const float g = act_ld(fused[size_t(tok) * fused_w + size_t(h) * size_t(2u * p.D) + size_t(p.D) + size_t(d)]);
  const float sig = act_ld(act_st(oxil_sigmoid(g)));
  out[(size_t(tok) * size_t(p.NQ) + size_t(h)) * size_t(p.D) + size_t(d)] = act_st(a * sig);
}

struct Q4QsaPoolParams {
  uint tail_len;
  uint add_len;
  uint compress;
  uint prev_blocks;
  int rope_blk_off;
  uint commit_mode;   // 0: verify temp pool, 1: commit pool + update tail in-place
  float neg_log2_step;
  float eps;
  uint commit_idx[16];
};

// Pools newly completed `compress`-token blocks from `[tail | raw_k_idx]` (D_IDX=128) -> `pooled_out`
// at `[prev_blocks .. prev_blocks + n_new)` AND (when commit_mode==1) updates `tail_buf`!
// Grid: {1, 1, 1}, TG: {128, 1, 1} (4 SGs: handles up to 4 newly completed blocks in 1 launch!).
kernel void oxil_q4_qsa_pool_step(
    device OxilActT* tail_buf [[buffer(0)]],
    const device OxilActT* raw_k_idx [[buffer(1)]],
    const device OxilActT* k_ln [[buffer(2)]],
    device OxilActT* pooled_out [[buffer(3)]],
    constant Q4QsaPoolParams& p [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total = p.tail_len + p.add_len;
  const uint n_new = total / p.compress;
  const uint rem = total - n_new * p.compress;

  // Read `tail_buf[0..tail_len)` into TG SRAM before updating it in-place when commit_mode==1!
  threadgroup float tail_s[4 * 128];
  const uint tid = sg * 32u + lane;
  for (uint t = 0u; t < p.tail_len; ++t) {
    tail_s[t * 128u + tid] = act_ld(tail_buf[size_t(t) * 128u + size_t(tid)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint blk_i = sg; blk_i < n_new; blk_i += 4u) {
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (uint j = 0u; j < p.compress; ++j) {
      const uint pos = blk_i * p.compress + j;
      if (pos < p.tail_len) {
        m0 += tail_s[pos * 128u + lane];
        m1 += tail_s[pos * 128u + lane + 32u];
        m2 += tail_s[pos * 128u + lane + 64u];
        m3 += tail_s[pos * 128u + lane + 96u];
      } else {
        const uint k_i = pos - p.tail_len;
        const uint src = (p.commit_mode != 0u) ? p.commit_idx[k_i] : k_i;
        const device OxilActT* rk = raw_k_idx + size_t(src) * 128u;
        m0 += act_ld(rk[lane]);
        m1 += act_ld(rk[lane + 32u]);
        m2 += act_ld(rk[lane + 64u]);
        m3 += act_ld(rk[lane + 96u]);
      }
    }
    const float inv_c = 1.0f / float(p.compress);
    float y0 = act_ld(act_st(m0 * inv_c));
    float y1 = act_ld(act_st(m1 * inv_c));
    float y2 = act_ld(act_st(m2 * inv_c));
    float y3 = act_ld(act_st(m3 * inv_c));
    const float ss = simd_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
    const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    y0 = act_ld(act_st(y0 * inv_rms * (1.0f + act_ld(k_ln[lane]))));
    y1 = act_ld(act_st(y1 * inv_rms * (1.0f + act_ld(k_ln[lane + 32u]))));
    y2 = act_ld(act_st(y2 * inv_rms * (1.0f + act_ld(k_ln[lane + 64u]))));
    y3 = act_ld(act_st(y3 * inv_rms * (1.0f + act_ld(k_ln[lane + 96u]))));

    const float pos = float(p.rope_blk_off + int(blk_i)) * float(p.compress);
    const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float cs = metal::precise::cos(angle);
    const float sn = metal::precise::sin(angle);
    device OxilActT* dst = pooled_out + size_t(p.prev_blocks + blk_i) * 128u;
    dst[lane] = act_st(y0 * cs - y1 * sn);
    dst[lane + 32u] = act_st(y0 * sn + y1 * cs);
    dst[lane + 64u] = act_st(y2);
    dst[lane + 96u] = act_st(y3);
  }

  if (p.commit_mode != 0u) {
    const uint base = n_new * p.compress;
    for (uint r = 0u; r < rem; ++r) {
      const uint pos = base + r;
      OxilActT val;
      if (pos < p.tail_len) {
        val = act_st(tail_s[pos * 128u + tid]);
      } else {
        const uint src = p.commit_idx[pos - p.tail_len];
        val = raw_k_idx[size_t(src) * 128u + size_t(tid)];
      }
      tail_buf[size_t(r) * 128u + size_t(tid)] = val;
    }
  }
}

struct Q4QsaSelectParams {
  uint L;
  uint n_blk;
  uint past_len;
  uint compress;
  uint k_sel;
  uint h_idx;
  uint d_idx;
  uint n_pages_total;
  uint valid_pages;
  uint page_blk;
  uint k_pages;
  float inv_sqrt_d;
};

// Exact FP32 QSA block scoring (`L <= 8`, `D_IDX = 128`), sharing `k_pool` across all `L` queries!
// Grid: {ceil(n_blk / 4), 1, 1}, TG: {128, 1, 1} (4 SGs/TG).
kernel void oxil_q4_qsa_score_blocks(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.x * 4u + sg;
  if (blk >= p.n_blk) return;
  const uint complete_max = (p.past_len + p.L) / p.compress;
  if (blk >= complete_max) {
    if (lane == 0u) {
      for (uint qi = 0u; qi < p.L; ++qi) scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] = -1.0f;
    }
    return;
  }
  const device OxilActT* kp = k_pool + size_t(blk) * 128u + size_t(lane) * 4u;
  const float4 kv = float4(act_ld(kp[0]), act_ld(kp[1]), act_ld(kp[2]), act_ld(kp[3]));
  for (uint qi = 0u; qi < p.L; ++qi) {
    const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);
    if (blk >= complete) {
      if (lane == 0u) scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] = -1.0f;
      continue;
    }
    float total = 0.0f;
    for (uint h = 0u; h < p.h_idx; ++h) {
      const device OxilActT* qp =
          q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u + size_t(lane) * 4u;
      const float dot = simd_sum(metal::dot(
          float4(act_ld(qp[0]), act_ld(qp[1]), act_ld(qp[2]), act_ld(qp[3])), kv));
      if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] = total * p.inv_sqrt_d;
  }
}

// RoPE-aware 2-level Quest super-page scoring (`L <= 8`, `D_IDX = 128`).
// Grid: {ceil(n_pages_total / 4), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_score_pages(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* page_bounds [[buffer(1)]],
    device float* page_scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint page = tgp.x * 4u + sg;
  if (page >= p.n_pages_total) return;
  const uint complete_max = (p.past_len + p.L) / p.compress;
  const uint active_max = (complete_max + p.page_blk - 1u) / p.page_blk;
  if (page >= active_max) {
    if (lane == 0u) {
      for (uint qi = 0u; qi < p.L; ++qi) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = -1.0f;
    }
    return;
  }
  const bool has_b = page < p.valid_pages;
  float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
  float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f, mx3 = 0.0f, rmax = 0.0f;
  if (has_b) {
    const device OxilActT* bp = page_bounds + size_t(page) * 288u;
    mn0 = act_ld(bp[lane]); mn1 = act_ld(bp[lane + 32u]);
    mn2 = act_ld(bp[lane + 64u]); mn3 = act_ld(bp[lane + 96u]);
    mx0 = act_ld(bp[128u + lane]); mx1 = act_ld(bp[160u + lane]);
    mx2 = act_ld(bp[192u + lane]); mx3 = act_ld(bp[224u + lane]);
    rmax = act_ld(bp[256u + lane]);
  }
  for (uint qi = 0u; qi < p.L; ++qi) {
    const uint complete = (p.past_len + qi + 1u) / p.compress;
    const uint active_p = (complete + p.page_blk - 1u) / p.page_blk;
    const uint full_p = complete / p.page_blk;
    if (page >= active_p) {
      if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = -1.0f;
      continue;
    }
    if (page >= full_p || !has_b) {
      if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = as_type<float>(0x7F7FFFFFu);
      continue;
    }
    float total = 0.0f;
    for (uint h = 0u; h < p.h_idx; ++h) {
      const device OxilActT* qp = q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u;
      const float q0 = act_ld(qp[lane]), q1 = act_ld(qp[lane + 32u]);
      const float q2 = act_ld(qp[lane + 64u]), q3 = act_ld(qp[lane + 96u]);
      const float box_r = metal::max(q0 * mn0, q0 * mx0) + metal::max(q1 * mn1, q1 * mx1);
      const float cs_r = metal::sqrt(q0 * q0 + q1 * q1) * rmax;
      const float dot = simd_sum(metal::min(box_r, cs_r)
          + metal::max(q2 * mn2, q2 * mx2) + metal::max(q3 * mn3, q3 * mx3));
      if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = total * p.inv_sqrt_d;
  }
}

// Scores candidate blocks inside top Quest pages -> writes `cand_scores [L, n_cand]`.
// Grid: {ceil(n_cand / 4), L, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_score_cand(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    const device int* page_ids [[buffer(2)]],
    device float* cand_scores [[buffer(3)]],
    constant Q4QsaSelectParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n_cand = p.k_pages * p.page_blk;
  const uint cand = tgp.x * 4u + sg;
  const uint qi = tgp.y;
  if (cand >= n_cand || qi >= p.L) return;
  const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(cand / p.page_blk)];
  const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);
  if (pid < 0) {
    if (lane == 0u) cand_scores[size_t(qi) * size_t(n_cand) + size_t(cand)] = -1.0f;
    return;
  }
  const uint blk = uint(pid) * p.page_blk + (cand % p.page_blk);
  if (blk >= complete) {
    if (lane == 0u) cand_scores[size_t(qi) * size_t(n_cand) + size_t(cand)] = -1.0f;
    return;
  }
  const device OxilActT* kp = k_pool + size_t(blk) * 128u + size_t(lane) * 4u;
  const float4 kv = float4(act_ld(kp[0]), act_ld(kp[1]), act_ld(kp[2]), act_ld(kp[3]));
  float total = 0.0f;
  for (uint h = 0u; h < p.h_idx; ++h) {
    const device OxilActT* qp =
        q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u + size_t(lane) * 4u;
    const float dot = simd_sum(metal::dot(
        float4(act_ld(qp[0]), act_ld(qp[1]), act_ld(qp[2]), act_ld(qp[3])), kv));
    if (dot > 0.0f) total += dot;
  }
  if (lane == 0u) cand_scores[size_t(qi) * size_t(n_cand) + size_t(cand)] = total * p.inv_sqrt_d;
}

// 11-bit 2-pass SRAM radix Top-K (`k_sel <= 512`), emitting strictly ascending int32 indices.
// Also maps candidate index -> real block ID when `remap_pages != 0` (`page_ids` bound at buffer(2))!
// Grid: {1, L, 1}, TG: {1024, 1, 1}.
kernel void oxil_q4_qsa_select_topk(
    const device float* scores [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    const device int* page_ids [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TG = 1024u;
  const uint qi = tgp.y;
  const uint n_items = p.n_blk;
  const uint k_sel = p.k_sel;
  const bool do_remap = (p.k_pages > 0u);
  const uint active = do_remap ? n_items : metal::min((p.past_len + qi + 1u) / p.compress, n_items);
  device int* out_row = out_ids + size_t(qi) * size_t(k_sel);

  const device float* row_s = scores + size_t(qi) * size_t(n_items);
  if (active <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) {
      int id = (i < active && row_s[i] >= 0.0f) ? int(i) : -1;
      if (do_remap && id >= 0) {
        const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(i / p.page_blk)];
        id = (pid >= 0) ? (pid * int(p.page_blk) + int(i % p.page_blk)) : -1;
      }
      out_row[i] = id;
    }
    return;
  }

  threadgroup atomic_uint hist2k[2048];
  threadgroup uint st[4];
  threadgroup uint gt_idx[1024];
  threadgroup uint eq_idx[2048];
  threadgroup uint eq_key[2048];

  for (uint i = tid; i < 2048u; i += TG) atomic_store_explicit(&hist2k[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < active; e += TG) {
    const float sc = row_s[e];
    const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
    if (k != 0u) atomic_fetch_add_explicit(&hist2k[k >> 21u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint acc = 0u, hi_bin = 0u, eq_cnt = 0u;
    for (int b = 2047; b >= 0; --b) {
      const uint c = atomic_load_explicit(&hist2k[b], memory_order_relaxed);
      if (acc + c >= k_sel) { hi_bin = uint(b); eq_cnt = c; break; }
      acc += c;
    }
    st[0] = hi_bin; st[1] = acc; st[2] = eq_cnt;
    atomic_store_explicit(&hist2k[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist2k[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint hi_bin = st[0];
  const uint raw_eq_cnt = st[2];
  for (uint e = tid; e < active; e += TG) {
    const float sc = row_s[e];
    const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
    if (k == 0u) continue;
    const uint b = k >> 21u;
    if (b > hi_bin) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
      if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
    } else if (b == hi_bin && raw_eq_cnt <= 2048u) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[1], 1u, memory_order_relaxed);
      if (pos < 2048u) { eq_idx[pos] = e; eq_key[pos] = k & 0xFFFFFF00u; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint real_gt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
  const uint need = k_sel - real_gt;
  if (need > 0u && raw_eq_cnt <= 2048u) {
    const uint real_eq = metal::min(atomic_load_explicit(&hist2k[1], memory_order_relaxed), 2048u);
    if (tid == 0u) { st[0] = hi_bin << 21u; st[1] = need; st[2] = real_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
      const uint sh = (pass == 0) ? 14u : 8u;
      const uint nbins = (pass == 0) ? 128u : 64u;
      const uint bmask = nbins - 1u;
      const uint pmask = ~0u << (sh + ((pass == 0) ? 7u : 6u));
      const uint pref = st[0];
      if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < real_eq; i += TG) {
        const uint kv = eq_key[i];
        if ((kv & pmask) == pref) atomic_fetch_add_explicit(&hist2k[(kv >> sh) & bmask], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        uint rem = st[1], acc = 0u;
        for (int b = int(nbins) - 1; b >= 0; --b) {
          const uint c = atomic_load_explicit(&hist2k[b], memory_order_relaxed);
          if (acc + c >= rem) { st[0] = pref | (uint(b) << sh); st[1] = rem - acc; st[2] = c; break; }
          acc += c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh24 = st[0];
    const uint tie_keep = st[1];
    if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < real_eq; i += TG) {
      const uint kv = eq_key[i];
      bool pick = (kv > thresh24);
      if (kv == thresh24) {
        const uint my_e = eq_idx[i];
        uint larger = 0u;
        for (uint j = 0u; j < real_eq; ++j) if (eq_key[j] == thresh24 && eq_idx[j] > my_e) ++larger;
        pick = (larger < tie_keep);
      }
      if (pick) {
        const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
        if (pos < k_sel && pos < 1024u) gt_idx[pos] = eq_idx[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (need > 0u) {
    // Exact global 3-pass radix refinement when >2048 items share the boundary 11-bit bin (131K..1M ctx).
    if (tid == 0u) { st[0] = hi_bin << 21u; st[1] = need; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shifts[3] = {14u, 8u, 0u};
    const uint widths[3] = {7u, 6u, 8u};
    for (int pass = 0; pass < 3; ++pass) {
      const uint sh = shifts[pass], nbins = 1u << widths[pass], bmask = nbins - 1u;
      const uint pmask = ~0u << (sh + widths[pass]);
      const uint pref = st[0];
      if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = tid; e < active; e += TG) {
        const float sc = row_s[e];
        const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
        if (k != 0u && (k & pmask) == pref) {
          atomic_fetch_add_explicit(&hist2k[(k >> sh) & bmask], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        uint rem = st[1], acc = 0u;
        for (int b = int(nbins) - 1; b >= 0; --b) {
          const uint c = atomic_load_explicit(&hist2k[b], memory_order_relaxed);
          if (acc + c >= rem) { st[0] = pref | (uint(b) << sh); st[1] = rem - acc; break; }
          acc += c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh32 = st[0];
    if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < active; e += TG) {
      const float sc = row_s[e];
      const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
      if (k != 0u && (k >> 21u) == hi_bin && k > thresh32) {
        const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
        if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < active; e += TG) {
      const float sc = row_s[e];
      const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
      if (k != 0u && k == thresh32) {
        const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
        if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint picked = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
  // In-place 10-stage SRAM bitonic sort (55 compares vs 1024-step O(K^2) scan at 500K-1M ctx!).
  if (tid >= picked) gt_idx[tid] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint size = 2u; size <= 1024u; size <<= 1u) {
    const bool dir = ((tid & size) == 0u);
    for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
      const uint partner = tid ^ stride;
      if (partner > tid) {
        const uint a = gt_idx[tid], b = gt_idx[partner];
        if ((a > b) == dir) { gt_idx[tid] = b; gt_idx[partner] = a; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid < k_sel) {
    if (tid < picked) {
      int out_id = int(gt_idx[tid]);
      if (do_remap) {
        const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(uint(out_id) / p.page_blk)];
        out_id = (pid >= 0) ? (pid * int(p.page_blk) + int(uint(out_id) % p.page_blk)) : -1;
      }
      out_row[tid] = out_id;
    } else {
      out_row[tid] = -1;
    }
  }
}

struct Q4KvCompactParams {
  uint NKV;
  uint D;
  uint kv_cap;
  uint src0;
  uint dst0;
  uint alt_keep;
  uint kv_is_tq4;
  uint pad;
};

// Compacts accepted alt-branch KV slots `[src0..src0+alt_keep)` -> `[dst0..dst0+alt_keep)` in-place.
// Loops sequentially in ascending `i` (since `dst0 < src0`) inside 1 TG/head -> 100% overlap-race-free!
// Grid: {1, NKV, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_qsa_compact_alt(
    device uint8_t* k_main [[buffer(0)]],
    device half* k_sc [[buffer(1)]],
    device uint8_t* v_main [[buffer(2)]],
    device half* v_sc [[buffer(3)]],
    constant Q4KvCompactParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint kh = tgp.y;
  for (uint i = 0u; i < p.alt_keep; ++i) {
    const size_t s_slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.src0 + i);
    const size_t d_slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.dst0 + i);
    if (p.kv_is_tq4 == 0u) {
      if (tid < p.D) {
        reinterpret_cast<device OxilActT*>(k_main)[d_slot * size_t(p.D) + size_t(tid)] =
            reinterpret_cast<device OxilActT*>(k_main)[s_slot * size_t(p.D) + size_t(tid)];
        reinterpret_cast<device OxilActT*>(v_main)[d_slot * size_t(p.D) + size_t(tid)] =
            reinterpret_cast<device OxilActT*>(v_main)[s_slot * size_t(p.D) + size_t(tid)];
      }
    } else {
      const uint c_tok = p.D / 2u;
      const uint nb = p.D / 64u;
      if (tid < c_tok) {
        k_main[d_slot * size_t(c_tok) + size_t(tid)] = k_main[s_slot * size_t(c_tok) + size_t(tid)];
        v_main[d_slot * size_t(c_tok) + size_t(tid)] = v_main[s_slot * size_t(c_tok) + size_t(tid)];
      }
      if (tid < nb) {
        k_sc[d_slot * size_t(nb) + size_t(tid)] = k_sc[s_slot * size_t(nb) + size_t(tid)];
        v_sc[d_slot * size_t(nb) + size_t(tid)] = v_sc[s_slot * size_t(nb) + size_t(tid)];
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
