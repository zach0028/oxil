// Exact QSA block selection on the Metal 4 tensor units: encoder side of `shaders/qwen4_qsa_nax.hpp`.

#import "oxil_qwen4.hpp"
#import "shaders/qwen4_qsa_nax.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

// Mirrors `Q4QsaSelectNaxParams` in `shaders/qwen4_qsa_nax.hpp`.
struct Q4QsaSelectNaxParams {
  std::uint32_t L, n_blk, past_len, compress, k_sel, parts, flags;
  float inv_sqrt_d;
};
constexpr std::uint32_t kQsaPairsIn = 1u;
constexpr std::uint32_t kQsaPairsOut = 2u;
constexpr std::uint32_t kQsaMaxParts = 16u;
constexpr std::uint32_t kQsaMaxTopK = 512u;
constexpr std::uint32_t kQsaMinChunk = 2048u;

// Short `L` splits each row into chunks so Top-K fills the GPU; from `L = 8` one threadgroup takes a
// whole row and nothing is merged. Chunks under `kQsaMinChunk` blocks cost more than they save.
std::uint32_t qsa_topk_parts(std::uint32_t L, std::uint32_t n_blk) noexcept {
  if (L >= 8u) return 1u;
  const std::uint32_t want = std::min((32u + L - 1u) / L, kQsaMaxParts);
  return std::clamp((n_blk + kQsaMinChunk - 1u) / kQsaMinChunk, 1u, want);
}

id<MTLComputePipelineState> get_q4_qsa_nax_pso(const char* fn, bool act_is_f16) {
  auto& ctx = OxilContext::instance();
  const std::string key = std::string("q4qsnax1_") + fn + (act_is_f16 ? "_f16" : "_bf16");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    const std::string src = build_qwen4_qsa_nax_source(act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, 40u);
  }
  return pso;
}

}  // namespace

bool q4_qsa_nax_ready(
    const OxilCommandStream& stream, std::uint32_t idx_heads, std::uint32_t idx_dim) noexcept {
  return stream.using_metal4() && OxilContext::instance().caps().has_metal4_nax &&
         idx_heads == 4u && idx_dim == 128u;
}

void warmup_q4_qsa_nax_psos(bool act_is_f16) {
  if (!OxilContext::instance().caps().has_metal4_nax) return;
  (void)get_q4_qsa_nax_pso("oxil_q4_qsa_rowmax_clear", act_is_f16);
  (void)get_q4_qsa_nax_pso("oxil_q4_qsa_score_nax_m16", act_is_f16);
  (void)get_q4_qsa_nax_pso("oxil_q4_qsa_score_nax_m64", act_is_f16);
  (void)get_q4_qsa_nax_pso("oxil_q4_qsa_topk_nax", act_is_f16);
}

// Scores and selects every job (independent streams / layers) phase by phase: row-max clears, all
// scorers, all whole-row or per-chunk selects, then the chunk merges. Ends with a barrier, so the
// caller may read `top_blks` in its next dispatch.
void encode_q4_qsa_nax_select(
    OxilCommandStream& stream,
    OxilArena& arena,
    bool act_is_f16,
    const Qwen4QsaShape& shape,
    const Qwen4QsaNaxJob* jobs,
    std::uint32_t n_jobs) {
  if (n_jobs == 0u) return;
  if (n_jobs > kMaxBatchStreams) throw std::invalid_argument("oxil-metal: too many QSA NAX jobs");
  const std::uint32_t k_sel = shape.block_topk;
  if (shape.idx_heads != 4u || shape.idx_dim != 128u || k_sel == 0u || k_sel > kQsaMaxTopK) {
    throw std::invalid_argument("oxil-metal: QSA NAX needs a 4 x 128 indexer and Top-K <= 512");
  }
  const float inv_sq = 1.0f / std::sqrt(static_cast<float>(shape.idx_dim));
  auto set_params = [&](const Qwen4QsaNaxJob& j, std::uint32_t parts, std::uint32_t flags) {
    const Q4QsaSelectNaxParams p{j.L, j.n_blk, j.past_len, shape.compress, k_sel, parts, flags, inv_sq};
    stream.set_bytes(&p, sizeof(p), 3);
    stream.set_buffer(j.top_blks, 4);
  };

  stream.set_pipeline(get_q4_qsa_nax_pso("oxil_q4_qsa_rowmax_clear", act_is_f16));
  for (std::uint32_t i = 0u; i < n_jobs; ++i) {
    set_params(jobs[i], 1u, 0u);
    stream.dispatch(MTLSizeMake((jobs[i].L + 31u) / 32u, 1, 1), MTLSizeMake(32, 1, 1));
  }
  stream.barrier();

  for (std::uint32_t i = 0u; i < n_jobs; ++i) {
    const auto& j = jobs[i];
    const std::uint32_t mq = (j.L <= 4u) ? 4u : 16u;  // queries per tile
    stream.set_pipeline(get_q4_qsa_nax_pso(
        j.L <= 4u ? "oxil_q4_qsa_score_nax_m16" : "oxil_q4_qsa_score_nax_m64", act_is_f16));
    set_params(j, 1u, 0u);
    stream.set_buffer(j.q_idx, 0);
    stream.set_buffer(j.pooled, 1);
    stream.set_buffer(j.scores, 2);
    stream.dispatch(
        MTLSizeMake((j.n_blk + 63u) / 64u, (j.L + mq - 1u) / mq, 1), MTLSizeMake(128, 1, 1));
  }
  stream.barrier();

  const std::uint64_t mark = arena.scratch_mark();
  BufRef lists[kMaxBatchStreams] = {};  // `(key, id)` chunk winners still to be merged.
  std::uint32_t parts[kMaxBatchStreams] = {};
  bool any_merge = false;
  auto select = [&](std::uint32_t i, const BufRef& out, std::uint32_t grid_x, std::uint32_t flags) {
    const auto& j = jobs[i];
    set_params(j, parts[i], flags);
    stream.set_buffer(j.scores, 0);
    stream.set_buffer(parts[i] > 1u ? lists[i] : j.top_blks, 1);
    stream.set_buffer(out, 2);
    stream.dispatch(MTLSizeMake(grid_x, j.L, 1), MTLSizeMake(512, 1, 1));
  };

  stream.set_pipeline(get_q4_qsa_nax_pso("oxil_q4_qsa_topk_nax", act_is_f16));
  for (std::uint32_t i = 0u; i < n_jobs; ++i) {
    const auto& j = jobs[i];
    parts[i] = qsa_topk_parts(j.L, j.n_blk);
    if (parts[i] == 1u) {
      select(i, j.top_blks, 1u, 0u);
      continue;
    }
    lists[i] = arena.alloc_scratch(std::uint64_t{j.L} * parts[i] * k_sel * 8ULL);
    select(i, lists[i], parts[i], kQsaPairsOut);
    any_merge = true;
  }
  stream.barrier();
  if (any_merge) {
    for (std::uint32_t i = 0u; i < n_jobs; ++i) {
      if (parts[i] > 1u) select(i, jobs[i].top_blks, 1u, kQsaPairsIn);
    }
    stream.barrier();
  }
  arena.rewind_scratch(mark);
}

}  // namespace oxil::metal
