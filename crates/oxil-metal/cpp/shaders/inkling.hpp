#pragma once

namespace oxil::metal {

// Fused Inkling 2 decode attention slice (Apple7/8 Metal 3.1, software BF16 storage):
// 1. `inkling_prepare`: q L2-clip (+tau), r L2-clip (+tau), k L2-clip, v unit-RMS; writes
//    prepared q/r scratch and the new K/V row directly into the appended cache.
// 2. `inkling_cache_copy`: vectorized old-cache copy into the new cache (disjoint rows).
// 3. `inkling_attn_split`: split-K online-softmax decode attention with BF16-rounded relative bias.
// 4. `inkling_attn_reduce`: combines splits + learned sink, rounds attention to BF16, applies
//    the sigmoid output gate and writes BF16 gated output.
inline const char* kInklingDirectAttnSource = R"(
#include <metal_stdlib>
using namespace metal;

inline float ink_bf_ld(ushort v) { return as_type<float>(uint(v) << 16u); }
inline ushort ink_bf_st(float v) {
  if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
  uint u = as_type<uint>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
inline void ink_unpack4(uint2 v, float out[4]) {
  out[0] = ink_bf_ld(ushort(v.x & 0xFFFFu));
  out[1] = ink_bf_ld(ushort(v.x >> 16u));
  out[2] = ink_bf_ld(ushort(v.y & 0xFFFFu));
  out[3] = ink_bf_ld(ushort(v.y >> 16u));
}

struct InklingPrepParams {
  uint nh;
  uint nkv;
  uint head_dim;
  uint d_rel;
  uint new_cap;
  uint new_row;
  float qk_clip;
  float r_clip;
  float eps;
  float tau;
};

struct InklingCopyParams {
  uint nkv;
  uint old_cap;
  uint new_cap;
  uint old_drop;
  uint copy_old;
  uint d_vecs;
};

struct InklingBiasParams {
  uint nh;
  uint d_rel;
  uint rel_extent;
  uint n_dist;
  float r_clip;
  float tau;
};

struct InklingAttnParams {
  uint nh;
  uint nkv;
  uint head_dim;
  uint d_rel;
  uint s_len;
  uint kv_cap;
  uint rel_extent;
  uint splits;
  uint gqa;
  uint sliding;
  uint ring_start;
  uint ring;
  float scale;
};

// Grid: {1, 2*nh + 2*nkv, 1}, TG: {32, 1, 1}. One warp per head group.
kernel void inkling_prepare(
    const device ushort* q_raw [[buffer(0)]],
    const device ushort* k_raw [[buffer(1)]],
    const device float* v_raw [[buffer(2)]],
    const device ushort* r_raw [[buffer(3)]],
    const device ushort* q_scale [[buffer(4)]],
    const device ushort* r_scale [[buffer(5)]],
    device ushort* q_out [[buffer(6)]],
    device ushort* r_out [[buffer(7)]],
    device ushort* new_k [[buffer(8)]],
    device ushort* new_v [[buffer(9)]],
    constant InklingPrepParams& p [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint g = tgp.y;
  const uint D = p.head_dim;
  const uint DR = p.d_rel;
  const uint nh = p.nh;
  if (g < nh) {
    const uint h = g;
    const uint base = h * D;
    float vals[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float v = ink_bf_ld(q_raw[base + d]) * ink_bf_ld(q_scale[base + d]);
        vals[i] = v;
        ss = fma(v, v, ss);
      } else {
        vals[i] = 0.0f;
      }
    }
    const float total = simd_sum(ss);
    const float ratio = metal::min(p.qk_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float clipped = ink_bf_ld(ink_bf_st(vals[i] * ratio));
        q_out[base + d] = ink_bf_st(clipped * p.tau);
      }
    }
    return;
  }
  if (g < 2u * nh) {
    const uint h = g - nh;
    const uint base = h * DR;
    float v = 0.0f;
    if (lane < DR) {
      v = ink_bf_ld(r_raw[base + lane]) * ink_bf_ld(r_scale[base + lane]);
    }
    const float total = simd_sum(v * v);
    const float ratio = metal::min(p.r_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    if (lane < DR) {
      const float clipped = ink_bf_ld(ink_bf_st(v * ratio));
      r_out[base + lane] = ink_bf_st(clipped * p.tau);
    }
    return;
  }
  if (g < 2u * nh + p.nkv) {
    const uint h = g - 2u * nh;
    const uint base = h * D;
    float vals[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float v = ink_bf_ld(k_raw[base + d]);
        vals[i] = v;
        ss = fma(v, v, ss);
      } else {
        vals[i] = 0.0f;
      }
    }
    const float total = simd_sum(ss);
    const float ratio = metal::min(p.qk_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    const size_t dst = (size_t(h) * size_t(p.new_cap) + size_t(p.new_row)) * size_t(D);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) new_k[dst + d] = ink_bf_st(vals[i] * ratio);
    }
    return;
  }
  {
    const uint h = g - 2u * nh - p.nkv;
    if (h >= p.nkv) return;
    const uint base = h * D;
    float vals[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float v = v_raw[base + d];
        vals[i] = v;
        ss = fma(v, v, ss);
      } else {
        vals[i] = 0.0f;
      }
    }
    const float total = simd_sum(ss);
    const float inv = metal::rsqrt(total / float(D) + p.eps);
    const size_t dst = (size_t(h) * size_t(p.new_cap) + size_t(p.new_row)) * size_t(D);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) new_v[dst + d] = ink_bf_st(vals[i] * inv);
    }
  }
}

kernel void inkling_cache_copy(
    const device uint4* old_k [[buffer(0)]],
    const device uint4* old_v [[buffer(1)]],
    device uint4* new_k [[buffer(2)]],
    device uint4* new_v [[buffer(3)]],
    constant InklingCopyParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = p.nkv * p.copy_old * p.d_vecs;
  if (idx >= total) return;
  const uint v = idx % p.d_vecs;
  const uint t = idx / p.d_vecs;
  const uint s = t % p.copy_old;
  const uint h = t / p.copy_old;
  const uint src = ((h * p.old_cap + p.old_drop + s) * p.d_vecs) + v;
  const uint dst = ((h * p.new_cap + s) * p.d_vecs) + v;
  new_k[dst] = old_k[src];
  new_v[dst] = old_v[src];
}

// Grid: {nh, ceil(n_dist / 32), 1}, TG: {32, 1, 1}. One warp computes r-ready once for a
// 32-distance tile and projects BF16 relative bias.
kernel void inkling_bias(
    const device ushort* r_raw [[buffer(0)]],
    const device ushort* r_scale [[buffer(1)]],
    const device ushort* rel_proj [[buffer(2)]],
    device ushort* bias [[buffer(3)]],
    constant InklingBiasParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint h = tgp.x;
  const uint dist = tgp.y * 32u + lane;
  if (h >= p.nh) return;
  threadgroup float rready[16];
  const uint rbase = h * p.d_rel;
  float rv = 0.0f;
  if (lane < p.d_rel) rv = ink_bf_ld(r_raw[rbase + lane]) * ink_bf_ld(r_scale[rbase + lane]);
  const float norm = simd_sum(rv * rv);
  const float ratio = metal::min(p.r_clip / (metal::sqrt(norm) + 1e-6f), 1.0f);
  if (lane < p.d_rel) {
    const float clipped = ink_bf_ld(ink_bf_st(rv * ratio));
    rready[lane] = ink_bf_ld(ink_bf_st(clipped * p.tau));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dist >= p.n_dist) return;
  float acc = 0.0f;
  for (uint d = 0u; d < p.d_rel; ++d) {
    acc = fma(rready[d], ink_bf_ld(rel_proj[d * p.rel_extent + dist]), acc);
  }
  bias[h * p.rel_extent + dist] = ink_bf_st(acc);
}

// Grid: {nh, 1, 1}, TG: {1024, 1, 1}. One threadgroup per query head; 32 warps split the
// sequence and reduce in shared memory with sink + BF16 attention rounding + output gate.
kernel void inkling_attn_fused_head(
    const device ushort* q [[buffer(0)]],
    const device ushort* bias [[buffer(1)]],
    const device ushort* keys [[buffer(2)]],
    const device ushort* values [[buffer(3)]],
    const device ushort* sinks [[buffer(4)]],
    const device ushort* gate [[buffer(5)]],
    device ushort* out [[buffer(6)]],
    constant InklingAttnParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tgp.x;
  if (h >= p.nh) return;
  const uint D = p.head_dim;
  const uint kvh = h / p.gqa;
  const uint lane = tid & 31u;
  const uint wid = tid >> 5u;
  threadgroup float warp_m[32];
  threadgroup float warp_z[32];
  threadgroup float warp_w[32];
  threadgroup float warp_acc[32 * 128];
  threadgroup float denom_sh;
  const uint chunk = (p.s_len + 31u) / 32u;
  const uint begin = wid * chunk;
  const uint end = min(p.s_len, begin + chunk);
  const uint vecs = D >> 2;
  const device uint2* q2 = reinterpret_cast<const device uint2*>(q);
  const device uint2* keys2 = reinterpret_cast<const device uint2*>(keys);
  const device uint2* vals2 = reinterpret_cast<const device uint2*>(values);
  float qv[4];
  ink_unpack4(q2[h * vecs + lane], qv);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m = -FLT_MAX;
  float z = 0.0f;
  if (begin < end) {
    for (uint j = begin; j < end; ++j) {
      uint phys = j;
      if (p.ring != 0u) {
        uint start = p.ring_start + 1u;
        if (start >= p.s_len) start -= p.s_len;
        phys = start + j;
        if (phys >= p.s_len) phys -= p.s_len;
      }
      const size_t kidx = (size_t(kvh) * size_t(p.kv_cap) + size_t(phys)) * size_t(vecs) + lane;
      float kv[4];
      ink_unpack4(keys2[kidx], kv);
      float dacc = 0.0f;
      for (uint i = 0u; i < 4u; ++i) dacc = fma(qv[i], kv[i], dacc);
      const uint dist = p.s_len - 1u - j;
      float bv = 0.0f;
      if (dist < p.rel_extent) bv = ink_bf_ld(bias[h * p.rel_extent + dist]);
      const float score = simd_sum(dacc) * p.scale + bv;
      const float nm = max(m, score);
      const float os = metal::fast::exp(m - nm);
      const float w = metal::fast::exp(score - nm);
      float vv[4];
      ink_unpack4(vals2[kidx], vv);
      for (uint i = 0u; i < 4u; ++i) acc[i] = fma(w, vv[i], acc[i] * os);
      z = z * os + w;
      m = nm;
    }
  }
  if (lane == 0u) {
    warp_m[wid] = m;
    warp_z[wid] = z;
  }
  for (uint i = 0u; i < 4u; ++i) {
    warp_acc[wid * 128u + lane * 4u + i] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (wid == 0u) {
    const float wm = warp_m[lane];
    const float wz = warp_z[lane];
    const float max_m = simd_max(wm);
    const float sink = ink_bf_ld(sinks[h]);
    const float gmax = max(sink, max_m);
    const float wgt = (wm != -FLT_MAX) ? metal::fast::exp(wm - gmax) : 0.0f;
    const float sink_w = metal::fast::exp(sink - gmax);
    const float denom = sink_w + simd_sum(wgt * wz);
    warp_w[lane] = wgt;
    if (lane == 0u) denom_sh = denom;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u) {
    const uint dim = tid;
    float a = 0.0f;
    for (uint w = 0u; w < 32u; ++w) {
      a = fma(warp_w[w], warp_acc[w * 128u + dim], a);
    }
    const float inv = (denom_sh > 0.0f) ? (1.0f / denom_sh) : 0.0f;
    const float attention = ink_bf_ld(ink_bf_st(a * inv));
    const float g = ink_bf_ld(gate[h * 128u + dim]);
    out[h * 128u + dim] = ink_bf_st(attention / (1.0f + metal::fast::exp(-g)));
  }
}
)";

}  // namespace oxil::metal
