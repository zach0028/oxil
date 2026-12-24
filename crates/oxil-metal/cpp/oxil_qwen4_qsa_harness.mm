// Test / microbenchmark hook (linked by `oxil-models` tests): runs the tensor-unit QSA selection,
// the legacy exact kernels or the legacy 2-level Quest chain on caller-provided 16-bit buffers.

#import "oxil_qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

struct OxilQsaHarnessArgs {
  const std::uint16_t* q_idx;   // `[4, L, 128]`
  const std::uint16_t* pooled;  // `[n_blk, 128]`
  const std::uint16_t* bounds;  // Quest page bounds `[valid_pages, 288]` (mode 2)
  float* scores;                // optional `[L, n_blk]` output (modes 0, 1)
  std::int32_t* ids;            // optional `[L, k_sel]` output
  std::int32_t* legacy_ids;     // optional: legacy Top-K over the mode-0 scores
  double* gpu_ms;               // optional `[reps]`
  std::uint32_t L, n_blk, past_len, k_sel, mode, layers, reps, valid_pages, page_topk, metal4, f16;
};

extern "C" int oxil_q4_qsa_nax_harness(const OxilQsaHarnessArgs* a) {
  using namespace oxil::metal;
  constexpr std::uint32_t kNax = 0u, kQuest = 2u;
  if (a == nullptr || a->L == 0u || a->n_blk == 0u || a->k_sel == 0u || a->k_sel > 512u) return 1;
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilContext::instance();
        id<MTLDevice> dev = ctx.device();
        const bool m4 = a->metal4 != 0u, f16 = a->f16 != 0u;
        if (a->mode == kNax && !ctx.caps().has_metal4_nax) return 2;
        auto shared = [&](const void* src, std::size_t n) -> id<MTLBuffer> {
          id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(n, 16u)
                                             options:MTLResourceStorageModeShared];
          if (src && b) std::memcpy(b.contents, src, n);
          return b;
        };
        const std::uint32_t L = a->L, k = a->k_sel, pb = 16u, n_pt = (a->n_blk + pb - 1u) / pb;
        const std::size_t n = a->n_blk;
        id<MTLBuffer> q = shared(a->q_idx, std::size_t{4u} * L * 128u * 2u);
        id<MTLBuffer> keys = shared(a->pooled, n * 128u * 2u);
        id<MTLBuffer> bounds = shared(a->bounds, std::size_t{a->valid_pages} * 288u * 2u);
        id<MTLBuffer> scores = shared(nullptr, L * std::max<std::size_t>(n, 16384u) * 4u);
        id<MTLBuffer> ids = shared(nullptr, std::size_t{L} * k * 4u);
        id<MTLBuffer> legacy = shared(nullptr, std::size_t{L} * k * 4u);
        id<MTLBuffer> pages = shared(nullptr, std::size_t{L} * 1024u * 4u);
        OxilArena arena(dev, std::uint64_t{L} * 16u * k * 8u + (1u << 20), 4096u);
        std::vector<id<MTLBuffer>> bufs{q, keys, bounds, scores, ids, legacy, pages,
                                        arena.private_buf(), arena.shared_buf()};
        auto ref = [](id<MTLBuffer> b) { return OxilArena::wrap(b, 0ULL, b.length); };
        const Qwen4QsaShape shape{4u, 128u, 4u, k};
        const float inv_sq = 1.0f / std::sqrt(128.0f);

        // Mirrors `Q4QsaSelectParams` of the legacy exact and Quest kernels.
        struct Legacy {
          std::uint32_t L, n_blk, past_len, compress, k_sel, h_idx, d_idx;
          std::uint32_t n_pages_total, valid_pages, page_blk, k_pages;
          float inv_sqrt_d;
        };
        OxilCommandStream stream(m4, false);
        OxilTransientResidency residency;
        auto legacy_topk = [&](id<MTLBuffer> out, id<MTLBuffer> map, const Legacy& lp) {
          stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
          stream.set_buffer(ref(scores), 0);
          stream.set_buffer(ref(out), 1);
          stream.set_buffer(ref(map), 2);
          stream.set_bytes(&lp, sizeof(lp), 3);
          stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(512, 1, 1));
          stream.barrier();
        };
        const Legacy exact{L, a->n_blk, a->past_len, 4u, k, 4u, 128u, 0u, 0u, pb, 0u, inv_sq};
#if OXIL_HAS_METAL32_SDK
        stream.collect_internal_buffers(bufs);  // Metal 4 `set_bytes` uniform rings
#endif
        const std::uint32_t layers = std::max(a->layers, 1u);
        for (std::uint32_t rep = 0u; rep < std::max(a->reps, 1u); ++rep) {
          stream.begin();
          if (stream.using_metal4()) residency.attach(stream, nullptr, bufs, {}, "oxil.qsa.harness");
          for (std::uint32_t layer = 0u; layer < layers; ++layer) {
            arena.reset_scratch();
            if (a->mode == kNax) {
              const Qwen4QsaNaxJob job{
                  ref(q), ref(keys), ref(scores), ref(ids), L, a->n_blk, a->past_len};
              encode_q4_qsa_nax_select(stream, arena, f16, shape, &job, 1u);
              if (arena.scratch_mark() != 0ULL) return 3;
              continue;
            }
            const bool quest = (a->mode == kQuest);
            const std::uint32_t kp = a->page_topk, n_cand = kp * pb;
            Legacy lp = exact;
            if (quest) {
              const Legacy sp{L, n_pt, a->past_len, 4u, kp, 4u, 128u, n_pt, a->valid_pages, pb, 0u, inv_sq};
              stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_pages", f16));
              stream.set_buffer(ref(q), 0);
              stream.set_buffer(ref(bounds), 1);
              stream.set_buffer(ref(scores), 2);
              stream.set_bytes(&sp, sizeof(sp), 3);
              stream.dispatch(MTLSizeMake((n_pt + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
              stream.barrier();
              legacy_topk(pages, pages,
                  Legacy{L, n_pt, n_pt, 1u, kp, 4u, 128u, n_pt, a->valid_pages, pb, 0u, inv_sq});
              lp = Legacy{L, a->n_blk, a->past_len, 4u, k, 4u, 128u, n_pt, a->valid_pages, pb, kp, inv_sq};
              stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_cand", f16));
              stream.set_buffer(ref(q), 0);
              stream.set_buffer(ref(keys), 1);
              stream.set_buffer(ref(pages), 2);
              stream.set_buffer(ref(scores), 3);
              stream.set_bytes(&lp, sizeof(lp), 4);
              stream.dispatch(MTLSizeMake((n_cand + 15u) / 16u, L, 1), MTLSizeMake(128, 1, 1));
              stream.barrier();
              lp.n_blk = n_cand;
            } else {
              const bool mma = L >= 3u;
              stream.set_pipeline(get_q4_qsa_select_pso(
                  mma ? "oxil_q4_qsa_score_blocks_mma" : "oxil_q4_qsa_score_blocks", f16));
              stream.set_buffer(ref(q), 0);
              stream.set_buffer(ref(keys), 1);
              stream.set_buffer(ref(scores), 2);
              stream.set_bytes(&lp, sizeof(lp), 3);
              stream.dispatch(
                  MTLSizeMake(mma ? (a->n_blk + 31u) / 32u : (a->n_blk + 15u) / 16u, 1, 1),
                  MTLSizeMake(128, 1, 1));
              stream.barrier();
            }
            legacy_topk(ids, quest ? pages : ids, lp);
          }
          stream.commit_and_wait();
          if (a->gpu_ms) a->gpu_ms[rep] = stream.last_gpu_ms();
        }
        if (a->mode == kNax && a->legacy_ids) {
          stream.begin();
          if (stream.using_metal4()) residency.attach(stream, nullptr, bufs, {}, "oxil.qsa.harness");
          legacy_topk(legacy, legacy, exact);
          stream.commit_and_wait();
          std::memcpy(a->legacy_ids, legacy.contents, std::size_t{L} * k * 4u);
        }
        if (a->scores && a->mode != kQuest) std::memcpy(a->scores, scores.contents, L * n * 4u);
        if (a->ids) std::memcpy(a->ids, ids.contents, std::size_t{L} * k * 4u);
        return 0;
      } @catch (NSException* e) {
        NSLog(@"oxil qsa harness: %@", e);
        return 4;
      }
    }
  } catch (const std::exception& e) {
    NSLog(@"oxil qsa harness: %s", e.what());
    return 5;
  }
}
