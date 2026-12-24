#pragma once

#include <cstdint>
#include <string>

namespace oxil::metal {

// Per-row tail pruning of dense `[rows, vocab]` logits (OXIL's max -> 64-bin histogram -> gather,
// as in `oxil-backend`'s `kernels_sampling.cpp`), so only the candidates a sampler can reach are read
// back. One row is split over `kRowPruneSplits` threadgroups of 256 threads. A row with a negative
// cutoff is skipped. Plain ALU kernels, so one source serves Metal 3 and Metal 4.
inline constexpr std::uint32_t kRowPruneSplits = 8u;
inline constexpr std::uint32_t kRowPruneBins = 64u;
// Candidate capacity of one row; a row with more is reported as overflowed.
inline constexpr std::uint32_t kRowPruneMaxCands = 4096u;

// `dtype`: 0 = BF16, 1 = F16, 2 = F32. BF16 is widened from its bits, so no `bfloat` support is
// needed; finiteness is tested on the bits because the library is compiled with fast math.
inline std::string build_row_prune_source(std::uint32_t dtype) {
  std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
  if (dtype == 0u) {
    src += "typedef ushort LogitT;\n"
           "inline float rp_ld(ushort v) { return as_type<float>(uint(v) << 16u); }\n";
  } else if (dtype == 1u) {
    src += "typedef half LogitT;\ninline float rp_ld(half v) { return float(v); }\n";
  } else {
    src += "typedef float LogitT;\ninline float rp_ld(float v) { return v; }\n";
  }
  src += "constant constexpr uint kSplits = " + std::to_string(kRowPruneSplits) + "u;\n";
  src += "constant constexpr uint kBins = " + std::to_string(kRowPruneBins) + "u;\n";
  src += "constant constexpr uint kCands = " + std::to_string(kRowPruneMaxCands) + "u;\n";
  src += R"(
constant constexpr float kNone = -3.0e38f;

inline bool rp_finite(float v) { return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u; }

kernel void oxil_row_prune_max(
    const device LogitT* x [[buffer(0)]],
    device float* part_max [[buffer(1)]],
    constant uint& V [[buffer(2)]],
    constant float* cutoffs [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint sp = tg.x;
  const uint row = tg.y;
  if (!(cutoffs[row] >= 0.0f)) return;
  const uint end = ((sp + 1u) * V) / kSplits;
  const device LogitT* xr = x + size_t(row) * size_t(V);
  float m = kNone;
  for (uint j = (sp * V) / kSplits + t; j < end; j += 256u) {
    const float v = rp_ld(xr[j]);
    if (rp_finite(v) && v > m) m = v;
  }
  threadgroup float lane[256];
  lane[t] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float best = kNone;
    for (uint i = 0u; i < 256u; ++i) best = max(best, lane[i]);
    part_max[row * kSplits + sp] = best;
  }
}

kernel void oxil_row_prune_hist(
    const device LogitT* x [[buffer(0)]],
    const device float* part_max [[buffer(1)]],
    constant uint& V [[buffer(2)]],
    constant float* cutoffs [[buffer(3)]],
    device uint* part_hist [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint sp = tg.x;
  const uint row = tg.y;
  const float cutoff = cutoffs[row];
  if (!(cutoff >= 0.0f)) return;
  threadgroup atomic_uint hist[kBins];
  if (t < kBins) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = kNone;
  for (uint s = 0u; s < kSplits; ++s) rmax = max(rmax, part_max[row * kSplits + s]);
  if (rmax > kNone) {
    const float inv_bw = 1.0f / max(cutoff * (1.0f / float(kBins)), 1e-6f);
    const float coarse = rmax - cutoff;
    const uint end = ((sp + 1u) * V) / kSplits;
    const device LogitT* xr = x + size_t(row) * size_t(V);
    for (uint j = (sp * V) / kSplits + t; j < end; j += 256u) {
      const float v = rp_ld(xr[j]);
      if (rp_finite(v) && v >= coarse) {
        const uint b = min(kBins - 1u, uint(max(0.0f, rmax - v) * inv_bw));
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < kBins) {
    part_hist[(row * kSplits + sp) * kBins + t] = atomic_load_explicit(&hist[t], memory_order_relaxed);
  }
}

// `counts[row]` starts at zero; a final count above `kCands` marks an overflowed row.
kernel void oxil_row_prune_gather(
    const device LogitT* x [[buffer(0)]],
    const device float* part_max [[buffer(1)]],
    constant uint& V [[buffer(2)]],
    constant float* cutoffs [[buffer(3)]],
    const device uint* part_hist [[buffer(4)]],
    constant uint* top_ks [[buffer(5)]],
    device atomic_uint* counts [[buffer(6)]],
    device uint* out_ids [[buffer(7)]],
    device float* out_vals [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint sp = tg.x;
  const uint row = tg.y;
  const float cutoff = cutoffs[row];
  if (!(cutoff >= 0.0f)) return;
  const uint top_k = top_ks[row];
  threadgroup uint hsum[kBins];
  threadgroup float shared_thresh;
  threadgroup uint overflow;
  if (t < kBins) {
    uint s = 0u;
    for (uint k = 0u; k < kSplits; ++k) s += part_hist[(row * kSplits + k) * kBins + t];
    hsum[t] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = kNone;
  for (uint k = 0u; k < kSplits; ++k) rmax = max(rmax, part_max[row * kSplits + k]);
  if (!(rmax > kNone)) return;
  if (t == 0u) {
    const float bw = max(cutoff * (1.0f / float(kBins)), 1e-6f);
    const float eps = max(1e-4f, 1e-4f * fabs(rmax));
    float chosen = rmax - cutoff;
    uint cum = 0u;
    uint ovf = 0u;
    if (top_k > 0u) {
      for (uint b = 0u; b < kBins; ++b) {
        cum += hsum[b];
        if (cum >= top_k) {
          if (b + 1u < kBins) chosen = rmax - float(b + 1u) * bw - eps;
          break;
        }
      }
    } else {
      for (uint b = 0u; b < kBins; ++b) cum += hsum[b];
      if (cum > kCands) {
        ovf = 1u;
        if (sp == 0u) atomic_store_explicit(&counts[row], kCands + 1u, memory_order_relaxed);
      }
    }
    shared_thresh = chosen;
    overflow = ovf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (overflow != 0u) return;
  const float thresh = shared_thresh;
  const uint end = ((sp + 1u) * V) / kSplits;
  const device LogitT* xr = x + size_t(row) * size_t(V);
  const size_t o_base = size_t(row) * size_t(kCands);
  for (uint j = (sp * V) / kSplits + t; j < end; j += 256u) {
    const float v = rp_ld(xr[j]);
    if (rp_finite(v) && v >= thresh) {
      const uint pos = atomic_fetch_add_explicit(&counts[row], 1u, memory_order_relaxed);
      if (pos < kCands) {
        out_ids[o_base + pos] = j;
        out_vals[o_base + pos] = v;
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
