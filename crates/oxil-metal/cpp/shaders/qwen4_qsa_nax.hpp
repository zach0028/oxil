#pragma once

#include <string>

namespace oxil::metal {

// Exact QSA indexer scoring on the Metal 4 tensor units plus an exact GPU Top-K. In every kernel
// buffer 4 is the `[L, k_sel]` output, whose first word of row `qi` carries that row's largest key
// from the scorer to Top-K (`oxil_q4_qsa_rowmax_clear` zeroes it first).
//
// `oxil_q4_qsa_score_nax_m{16,64}`: the 4 index heads of up to `TM / 4` queries are the matmul rows,
// so each tile of 64 pooled blocks reads its keys once. Queries `[4, L, 128]` (`L <= TM / 4`: rows
// already contiguous) and keys `[n_blk, 128]` come straight from device memory; only longer `L`
// gathers each tile's query rows into threadgroup memory. Each head contributes `max(0, q.k)`;
// blocks past the causal limit `(past_len + qi + 1) / compress` score `-1`.
// Grid: {ceil(n_blk / 64), ceil(4 L / TM), 1}, TG: {128, 1, 1}.
//
// `oxil_q4_qsa_topk_nax`: the `k_sel <= 512` largest keys of a row (ties: larger block index wins),
// in 10 KiB of threadgroup memory. A value-linear 2048-bin histogram locates the boundary bin, one
// more pass gathers, and the boundary bin is ranked in threadgroup memory; a bin of more than 1024
// keys (dense ties) is instead radix-refined on the key, then on the index. Final output is in
// ascending block order, `-1` padded. A row is either selected whole (`parts = 1`), or in `parts`
// chunks that emit unordered `(key, id)` pairs (`kQsaPairsOut`), which one more dispatch
// (`kQsaPairsIn`) merges, so no pass gathers scores by index.
// Grid: {parts, L, 1} (chunks) or {1, L, 1} (whole row, merge), TG: {512, 1, 1}.
inline std::string build_qwen4_qsa_nax_source(bool act_is_f16) {
  std::string src = "#include <metal_stdlib>\n";
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace metal;\nusing namespace mpp::tensor_ops;\n";
  src += act_is_f16 ? "using QsaNaxT = half;\n" : "using QsaNaxT = bfloat;\n";
  src += R"(
struct Q4QsaSelectNaxParams {
  uint L;
  uint n_blk;
  uint past_len;
  uint compress;
  uint k_sel;
  uint parts;
  uint flags;
  float inv_sqrt_d;
};

constant constexpr uint kQsaPairsIn = 1u;
constant constexpr uint kQsaPairsOut = 2u;
// Padded row stride of the threadgroup dot products (keeps a column's rows in different banks).
constant constexpr uint kQsaStride = 68u;

// Monotone key of a score: `0` = excluded (masked, NaN, inf), `1` = zero, else float bits + 1.
inline uint qsa_nax_key(float v) {
  const uint sb = as_type<uint>(v), mag = sb & 0x7FFFFFFFu;
  if (mag == 0u) return 1u;
  return ((sb >> 31u) != 0u || mag >= 0x7F800000u) ? 0u : sb + 1u;
}

// `tg` holds the `[M, 64]` per-head dot products. `L <= TM / 4` multiplies straight into it; longer
// `L` stages its query rows there first, so it goes through a cooperative tensor instead.
template <uint TM>
inline void qsa_nax_score_tile(
    device QsaNaxT* q_idx, device QsaNaxT* k_pool, device float* scores, device atomic_uint* row_max,
    constant Q4QsaSelectNaxParams& p, uint2 tgp, uint sg, uint lane, threadgroup float* tg) {
  constexpr uint D = 128u;
  constexpr uint MQ = TM / 4u;
  const uint id = sg * 32u + lane;
  const uint q0 = tgp.y * MQ;
  const uint mq = metal::min(MQ, p.L - q0);
  const uint m = 4u * mq;
  const uint b0 = tgp.x * 64u;
  const uint b1 = metal::min(b0 + 64u, p.n_blk);
  // Blocks the last query of this tile may see; everything past it is masked without being read.
  const uint seen = metal::min((p.past_len + q0 + mq) / p.compress, p.n_blk);
  const uint live = (seen > b0) ? (metal::min(b1, seen) - b0) : 0u;
  const uint fill_lo = b0 + live;
  const uint fill_w = b1 - fill_lo;
  for (uint j = id; j < fill_w * mq; j += 128u) {
    scores[size_t(q0 + j / fill_w) * size_t(p.n_blk) + size_t(fill_lo + j % fill_w)] = -1.0f;
  }
  if (live == 0u) return;

  const array<int, 2> strides{1, int(D)};
  auto tk = tensor(k_pool + size_t(b0) * D, dextents<int, 2>{int(D), int(live)}, strides);
  auto tq = tensor(q_idx, dextents<int, 2>{int(D), int(m)}, strides);
  constexpr auto desc = matmul2d_descriptor(
      TM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  if (p.L <= MQ) {
    auto out = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
        tg, dextents<int, 2>{int(live), int(m)}, array<int, 2>{1, int(kQsaStride)});
    op.run(tq, tk, out);
  } else {
    // Row `h * mq + i` is query `q0 + i` of head `h`: not contiguous across heads in `q_idx`.
    threadgroup QsaNaxT* qm = reinterpret_cast<threadgroup QsaNaxT*>(tg);
    for (uint j = id; j < m * 32u; j += 128u) {
      const uint row = j / 32u;
      const size_t src = (size_t(row / mq) * size_t(p.L) + size_t(q0 + row % mq)) * D;
      *reinterpret_cast<threadgroup vec<QsaNaxT, 4>*>(qm + j * 4u) =
          *reinterpret_cast<const device vec<QsaNaxT, 4>*>(q_idx + src + (j % 32u) * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tm = tensor<threadgroup QsaNaxT, dextents<int, 2>, tensor_inline>(
        qm, dextents<int, 2>{int(D), int(m)}, strides);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    op.run(tm, tk, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      const uint col = uint(idx[0]);
      const uint row = uint(idx[1]);
      if (row < m && col < live) tg[row * kQsaStride + col] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live == 64u && b0 + 64u <= (p.past_len + q0 + 1u) / p.compress) {
    // Every query sees the whole tile: 32 lanes of `float2` give each simdgroup one full row.
    for (uint j = id; j < mq * 32u; j += 128u) {
      const uint row = j >> 5u;
      const uint col = (j & 31u) << 1u;
      float2 tot = 0.0f;
#pragma unroll
      for (uint h = 0u; h < 4u; ++h) {
        tot += metal::max(*reinterpret_cast<const threadgroup float2*>(tg + (h * mq + row) * kQsaStride + col), 0.0f);
      }
      tot *= p.inv_sqrt_d;
      const uint q = q0 + row;
      *reinterpret_cast<device packed_float2*>(scores + size_t(q) * size_t(p.n_blk) + size_t(b0 + col)) = tot;
      const float top = simd_max(metal::max(tot.x, tot.y));
      if (lane == 0u) {
        atomic_fetch_max_explicit(&row_max[q * p.k_sel], qsa_nax_key(top), memory_order_relaxed);
      }
    }
    return;
  }
  for (uint j = id; j < live * mq; j += 128u) {
    const uint row = j / live;
    const uint col = j % live;
    float tot = 0.0f;
#pragma unroll
    for (uint h = 0u; h < 4u; ++h) tot += metal::max(tg[(h * mq + row) * kQsaStride + col], 0.0f);
    const uint blk = b0 + col;
    const uint q = q0 + row;
    const uint complete = metal::min((p.past_len + q + 1u) / p.compress, p.n_blk);
    const float score = (blk < complete) ? (tot * p.inv_sqrt_d) : -1.0f;
    scores[size_t(q) * size_t(p.n_blk) + size_t(blk)] = score;
    if (blk < complete) {
      atomic_fetch_max_explicit(&row_max[q * p.k_sel], qsa_nax_key(score), memory_order_relaxed);
    }
  }
}

#define OXIL_QSA_NAX_SCORE(NAME, TM)                                                          \
  kernel void NAME(                                                                           \
      device QsaNaxT* q_idx [[buffer(0)]], device QsaNaxT* k_pool [[buffer(1)]],             \
      device float* scores [[buffer(2)]], constant Q4QsaSelectNaxParams& p [[buffer(3)]],          \
      device atomic_uint* row_max [[buffer(4)]],                                              \
      uint2 tgp [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tg[TM * kQsaStride];                                                    \
    qsa_nax_score_tile<TM>(q_idx, k_pool, scores, row_max, p, tgp, sg, lane, tg);             \
  }

OXIL_QSA_NAX_SCORE(oxil_q4_qsa_score_nax_m16, 16u)
OXIL_QSA_NAX_SCORE(oxil_q4_qsa_score_nax_m64, 64u)

// Grid: {ceil(L / 32), 1, 1}, TG: {32, 1, 1}.
kernel void oxil_q4_qsa_rowmax_clear(
    constant Q4QsaSelectNaxParams& p [[buffer(3)]], device int* out_ids [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  if (gid.x < p.L) out_ids[size_t(gid.x) * size_t(p.k_sel)] = 0;
}

constant constexpr uint kQsaTg = 512u;
constant constexpr uint kQsaBins = 2048u;
constant constexpr uint kQsaWin = 512u;
constant constexpr uint kQsaPool = kQsaBins / 2u;
constant constexpr uint kQsaNone = 0xFFFFFFFFu;

inline uint qsa_nax_bin(uint key, float scale) {
  return metal::min(uint(as_type<float>(key - 1u) * scale), kQsaBins - 1u);
}

// The `(key, id)` items one threadgroup selects from: a span of a score row, or the row's lists.
struct QsaNaxItems {
  const device float* row;
  const device uint2* lists;
  uint lo;
  uint n;
  bool merge;

  uint2 at(uint i) const { return merge ? lists[i] : uint2(qsa_nax_key(row[i]), lo + i); }
  // Items `4 i .. 4 i + 3`.
  void quad(uint i, thread uint4& key, thread uint4& id) const {
    const uint b = i * 4u;
    if (!merge && b + 4u <= n) {
      const float4 v = float4(*reinterpret_cast<const device packed_float4*>(row + b));
      key = uint4(qsa_nax_key(v.x), qsa_nax_key(v.y), qsa_nax_key(v.z), qsa_nax_key(v.w));
      id = uint4(lo + b) + uint4(0u, 1u, 2u, 3u);
      return;
    }
    for (uint j = 0u; j < 4u; ++j) {
      const uint2 x = (b + j < n) ? at(b + j) : uint2(0u);  // zero key past the end
      key[j] = x.x;
      id[j] = x.y;
    }
  }
};

// Winners arrive in any order: chunk pairs go straight out, final ids wait in `win` for the sort.
inline void qsa_nax_emit(
    uint2 item, bool pairs_out, device uint2* pairs, threadgroup uint* win, threadgroup atomic_uint* n_win) {
  const uint at = atomic_fetch_add_explicit(n_win, 1u, memory_order_relaxed);
  if (pairs_out) {
    pairs[at] = item;
  } else {
    win[at] = item.y;
  }
}

// Finds the highest bin whose descending cumulative count reaches `rem`; `st = {bin, above, count}`.
// `st` is left untouched when fewer than `rem` items were counted.
inline void qsa_nax_boundary(
    threadgroup atomic_uint* hist, threadgroup uint* sg_tot, threadgroup uint* st, uint rem,
    uint tid, uint sg, uint lane) {
  const uint b0 = kQsaBins - 1u - tid * 4u;
  uint c[4];
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) c[j] = atomic_load_explicit(&hist[b0 - j], memory_order_relaxed);
  const uint s = c[0] + c[1] + c[2] + c[3];
  const uint pref = simd_prefix_exclusive_sum(s);
  const uint total = simd_sum(s);
  if (lane == 0u) sg_tot[sg] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = pref;
  for (uint g = 0u; g < sg; ++g) before += sg_tot[g];
  if (before < rem && before + s >= rem) {
    for (uint j = 0u; j < 4u; ++j) {
      if (before + c[j] >= rem) {
        st[0] = b0 - j;
        st[1] = before;
        st[2] = c[j];
        break;
      }
      before += c[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Dense ties: the `rem`-th largest of a 32-bit value, in three digit passes. The values are the keys
// of bin `match - 1`, or (`by_id`) `id + 1` of the items whose key is `match`. Returns the value and
// how many items holding it are still to be taken.
inline uint2 qsa_nax_kth(
    thread const QsaNaxItems& it, bool by_id, uint match, float scale, uint rem, threadgroup atomic_uint* hist,
    threadgroup uint* sg_tot, threadgroup uint* st, uint tid, uint sg, uint lane) {
  uint val = 0u;
  for (uint shift = 22u;; shift -= 11u) {
    for (uint i = tid; i < kQsaBins; i += kQsaTg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < it.n; i += kQsaTg) {
      const uint2 x = it.at(i);
      const uint v = by_id ? x.y + 1u : x.x;
      if (x.x == 0u || (by_id ? x.x != match : qsa_nax_bin(x.x, scale) + 1u != match)) continue;
      if (shift < 22u && (v >> (shift + 11u)) != (val >> (shift + 11u))) continue;
      atomic_fetch_add_explicit(&hist[(v >> shift) & (kQsaBins - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_nax_boundary(hist, sg_tot, st, rem, tid, sg, lane);
    rem -= st[1];
    val |= st[0] << shift;
    if (shift == 0u) break;
  }
  return uint2(val, rem);
}

kernel void oxil_q4_qsa_topk_nax(
    const device float* scores [[buffer(0)]],
    const device uint2* lists [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    constant Q4QsaSelectNaxParams& p [[buffer(3)]],
    const device uint* row_max [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // `words`: the histogram, then the final winners. The boundary pool reuses the histogram's words.
  threadgroup uint words[kQsaBins + kQsaWin];
  threadgroup atomic_uint n_win;
  threadgroup atomic_uint n_pool;
  threadgroup uint sg_tot[16];
  threadgroup uint st[4];
  threadgroup atomic_uint* hist = reinterpret_cast<threadgroup atomic_uint*>(words);
  threadgroup uint2* pool = reinterpret_cast<threadgroup uint2*>(words);
  threadgroup uint* win = words + kQsaBins;

  const uint qi = tgp.y;
  const uint k_sel = p.k_sel;
  const bool pairs_out = (p.flags & kQsaPairsOut) != 0u;
  const uint active = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);
  const uint chunk = (active + p.parts - 1u) / p.parts;
  QsaNaxItems it;
  it.merge = (p.flags & kQsaPairsIn) != 0u;
  it.lo = it.merge ? 0u : metal::min(tgp.x * chunk, active);
  it.n = it.merge ? p.parts * k_sel : metal::min(chunk, active - it.lo);
  it.row = scores + size_t(qi) * size_t(p.n_blk) + size_t(it.lo);
  it.lists = lists + size_t(qi) * size_t(p.parts) * size_t(k_sel);
  const uint n4 = (it.n + 3u) >> 2u;
  device int* out = out_ids + size_t(qi) * size_t(k_sel);
  device uint2* pairs = reinterpret_cast<device uint2*>(out_ids) +
      (size_t(qi) * size_t(p.parts) + size_t(tgp.x)) * size_t(k_sel);
  // The folded row maximum only sets the bin width, so it cannot change which ids are selected.
  const uint top = row_max[size_t(qi) * size_t(k_sel)];
  const float vmax = (top > 1u) ? as_type<float>(top - 1u) : 0.0f;
  const float scale = (vmax > 1e-30f) ? (float(kQsaBins - 1u) / vmax) : 0.0f;

  for (uint i = tid; i < kQsaBins; i += kQsaTg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  if (tid == 0u) {
    atomic_store_explicit(&n_win, 0u, memory_order_relaxed);
    atomic_store_explicit(&n_pool, 0u, memory_order_relaxed);
    st[0] = kQsaNone;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 key, id;
  for (uint i = tid; i < n4; i += kQsaTg) {
    it.quad(i, key, id);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      if (key[j] != 0u) atomic_fetch_add_explicit(&hist[qsa_nax_bin(key[j], scale)], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  qsa_nax_boundary(hist, sg_tot, st, k_sel, tid, sg, lane);

  // Bins are compared as `bin + 1`: `edge = 0` (at most `k_sel` items) takes every one of them.
  const bool found = st[0] != kQsaNone;
  const uint edge = found ? st[0] + 1u : 0u;
  const uint need = found ? k_sel - st[1] : 0u;
  const uint in_bin = found ? st[2] : 0u;
  if (in_bin <= kQsaPool) {
    for (uint i = tid; i < n4; i += kQsaTg) {
      it.quad(i, key, id);
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        if (key[j] == 0u) continue;
        const uint b = qsa_nax_bin(key[j], scale) + 1u;
        if (b > edge) {
          qsa_nax_emit(uint2(key[j], id[j]), pairs_out, pairs, win, &n_win);
        } else if (b == edge) {
          pool[atomic_fetch_add_explicit(&n_pool, 1u, memory_order_relaxed)] = uint2(key[j], id[j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The `need` largest of the boundary bin, ordered by `(key, id)`.
    for (uint t = tid; t < in_bin; t += kQsaTg) {
      const uint2 me = pool[t];
      uint rank = 0u;
      for (uint j = 0u; j < in_bin; ++j) {
        const uint2 o = pool[j];
        rank += (o.x > me.x || (o.x == me.x && o.y > me.y)) ? 1u : 0u;
      }
      if (rank < need) qsa_nax_emit(me, pairs_out, pairs, win, &n_win);
    }
  } else {
    const uint2 cut = qsa_nax_kth(it, false, edge, scale, need, hist, sg_tot, st, tid, sg, lane);
    const uint low = qsa_nax_kth(it, true, cut.x, scale, cut.y, hist, sg_tot, st, tid, sg, lane).x;
    for (uint i = tid; i < it.n; i += kQsaTg) {
      const uint2 x = it.at(i);
      if (x.x > cut.x || (x.x == cut.x && x.y + 1u >= low)) qsa_nax_emit(x, pairs_out, pairs, win, &n_win);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = atomic_load_explicit(&n_win, memory_order_relaxed);
  if (pairs_out) {
    for (uint j = count + tid; j < k_sel; j += kQsaTg) pairs[j] = uint2(0u, kQsaNone);
    return;
  }
  // Each winner's output slot is the number of smaller ids.
  const uint quads = (count + 3u) >> 2u;
  for (uint j = count + tid; j < quads * 4u; j += kQsaTg) win[j] = kQsaNone;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup uint4* win4 = reinterpret_cast<const threadgroup uint4*>(win);
  for (uint t = tid; t < count; t += kQsaTg) {
    const uint me = win[t];
    uint4 below = 0u;
    for (uint j = 0u; j < quads; ++j) below += uint4(win4[j] < uint4(me));
    out[below.x + below.y + below.z + below.w] = int(me);
  }
  for (uint j = count + tid; j < k_sel; j += kQsaTg) out[j] = -1;
}
)";
  return src;
}

}  // namespace oxil::metal
