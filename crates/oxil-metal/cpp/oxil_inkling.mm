#import "oxil_inkling_api.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#include "shaders/inkling.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kInklingSlots = 64u;
constexpr std::uint64_t kSlotWorkspace = 512ULL * 1024ULL;
constexpr std::uint64_t kQScratchOff = 0ULL;
constexpr std::uint64_t kRScratchOff = 16384ULL;
constexpr std::uint64_t kBiasScratchOff = 20480ULL;

std::atomic<std::uint64_t> g_inkling_direct_steps{0};

struct InklingPrepParams {
  std::uint32_t nh;
  std::uint32_t nkv;
  std::uint32_t head_dim;
  std::uint32_t d_rel;
  std::uint32_t new_cap;
  std::uint32_t new_row;
  float qk_clip;
  float r_clip;
  float eps;
  float tau;
};

struct InklingCopyParams {
  std::uint32_t nkv;
  std::uint32_t old_cap;
  std::uint32_t new_cap;
  std::uint32_t old_drop;
  std::uint32_t copy_old;
  std::uint32_t d_vecs;
};

struct InklingBiasParams {
  std::uint32_t nh;
  std::uint32_t d_rel;
  std::uint32_t rel_extent;
  std::uint32_t n_dist;
  float r_clip;
  float tau;
};

struct InklingAttnParams {
  std::uint32_t nh;
  std::uint32_t nkv;
  std::uint32_t head_dim;
  std::uint32_t d_rel;
  std::uint32_t s_len;
  std::uint32_t kv_cap;
  std::uint32_t rel_extent;
  std::uint32_t splits;
  std::uint32_t gqa;
  std::uint32_t sliding;
  std::uint32_t ring_start;
  std::uint32_t ring;
  float scale;
};

struct InklingDirectEngine {
  explicit InklingDirectEngine(id<MTLDevice> dev)
      : arena(dev, static_cast<std::uint64_t>(kInklingSlots) * kSlotWorkspace, 4096ULL),
        device(dev) {}

  OxilCommandStream& stream(std::uint32_t slot) {
    auto& ptr = streams[slot];
    if (!ptr) ptr = std::make_unique<OxilCommandStream>(/*prefer_metal4=*/false, false);
    return *ptr;
  }

  BufRef workspace(std::uint32_t slot, std::uint64_t off, std::uint64_t nbytes) const {
    const std::uint64_t base = static_cast<std::uint64_t>(slot) * kSlotWorkspace + off;
    const BufRef whole = OxilArena::wrap(arena.private_buf(), base, nbytes);
    return whole;
  }

  OxilArena arena;
  id<MTLDevice> device = nil;
  std::array<std::unique_ptr<OxilCommandStream>, kInklingSlots> streams;
};

InklingDirectEngine& direct_engine() {
  thread_local std::unique_ptr<InklingDirectEngine> engine;
  if (!engine) {
    auto& ctx = OxilContext::instance();
    if (!ctx.device()) {
      throw std::runtime_error("oxil-metal inkling: Metal device unavailable");
    }
    engine = std::make_unique<InklingDirectEngine>(ctx.device());
  }
  return *engine;
}

std::uint32_t split_count(std::uint32_t s_len) noexcept {
  const std::uint32_t s = std::max(1u, (s_len + 15u) / 16u);
  return std::min(32u, s);
}

}  // namespace

bool oxil_metal_inkling_direct_enabled() {
  const char* no = std::getenv("OXIL_NO_INKLING_DIRECT_METAL");
  if (no && no[0] != '\0' && std::strcmp(no, "0") != 0) return false;
  const char* yes = std::getenv("OXIL_INKLING_DIRECT_METAL");
  if (yes && yes[0] != '\0') {
    if (std::strcmp(yes, "1") == 0 || std::strcmp(yes, "true") == 0) return true;
    if (std::strcmp(yes, "0") == 0 || std::strcmp(yes, "false") == 0) return false;
  }
  auto& ctx = OxilContext::instance();
  const auto& caps = ctx.caps();
  return ctx.device() != nil && caps.apple_family >= 7u && caps.apple_family <= 8u;
}


std::uint64_t oxil_metal_inkling_direct_steps() {
  return g_inkling_direct_steps.load(std::memory_order_relaxed);
}


void oxil_metal_inkling_lmhead_q4_external(
    const InklingLmHeadQ4Desc& d,
    const OxilExternalEncoder& ext,
    std::uint64_t pipeline_ptr) {
  if (d.n == 0u || d.k == 0u || d.bits != 4u || d.group_size != 64u || d.k % 256u != 0u) {
    throw std::invalid_argument("oxil-metal inkling: unsupported lm_head q4 geometry");
  }
  if (d.w_buf == 0ULL || d.s_buf == 0ULL || d.b_buf == 0ULL || d.x_buf == 0ULL ||
      d.y_buf == 0ULL || pipeline_ptr == 0ULL) {
    throw std::invalid_argument("oxil-metal inkling: null lm_head q4 binding");
  }
  auto& eng = direct_engine();
  auto& stream = eng.stream(kInklingSlots - 1u);
  id<MTLComputePipelineState> pso =
      (__bridge id<MTLComputePipelineState>)reinterpret_cast<void*>(pipeline_ptr);
  const BufRef w{d.w_buf, d.w_off, 0};
  const BufRef s{d.s_buf, d.s_off, 0};
  const BufRef b{d.b_buf, d.b_off, 0};
  const BufRef x{d.x_buf, d.x_off, 0};
  const BufRef y{d.y_buf, d.y_off, 0};
  const int32_t in_vec_size = static_cast<int32_t>(d.k);
  const int32_t out_vec_size = static_cast<int32_t>(d.n);
  const int32_t x_batch_ndims = 0;
  int32_t x_shape[3] = {1, 1, static_cast<int32_t>(d.k)};
  int64_t x_strides[3] = {static_cast<int64_t>(d.k), static_cast<int64_t>(d.k), 1};
  const int32_t w_batch_ndims = 0;
  int32_t w_shape[2] = {static_cast<int32_t>(d.n), static_cast<int32_t>(d.k)};
  int64_t w_strides[2] = {static_cast<int64_t>(d.k), 1};
  const int64_t gs = static_cast<int64_t>(d.k / d.group_size);
  int64_t s_strides[2] = {gs, 1};
  int64_t b_strides[2] = {gs, 1};
  stream.begin_external(ext);
  struct Guard {
    OxilCommandStream* s;
    bool armed = true;
    ~Guard() {
      if (armed && s) s->abort();
    }
  } guard{&stream};
  stream.set_pipeline(pso);
  stream.set_buffer(w, 0);
  stream.set_buffer(s, 1);
  stream.set_buffer(b, 2);
  stream.set_buffer(x, 3);
  stream.set_buffer(y, 4);
  stream.set_bytes(&in_vec_size, sizeof(in_vec_size), 5);
  stream.set_bytes(&out_vec_size, sizeof(out_vec_size), 6);
  stream.set_bytes(&x_batch_ndims, sizeof(x_batch_ndims), 7);
  stream.set_bytes(x_shape, sizeof(x_shape), 8);
  stream.set_bytes(x_strides, sizeof(x_strides), 9);
  stream.set_bytes(&w_batch_ndims, sizeof(w_batch_ndims), 10);
  stream.set_bytes(w_shape, sizeof(w_shape), 11);
  stream.set_bytes(w_strides, sizeof(w_strides), 12);
  stream.set_bytes(s_strides, sizeof(s_strides), 13);
  stream.set_bytes(b_strides, sizeof(b_strides), 14);
  stream.dispatch(
      MTLSizeMake(1, static_cast<NSUInteger>((d.n + 7u) / 8u), 1),
      MTLSizeMake(64, 1, 1));
  stream.end_external();
  guard.armed = false;
}

void oxil_metal_inkling_attn_step_external(
    const InklingAttnDesc& d,
    std::uint32_t slot,
    const OxilExternalEncoder& ext) {
  if (slot >= kInklingSlots) {
    throw std::invalid_argument("oxil-metal inkling: slot out of range");
  }
  if (d.head_dim != 128u || d.d_rel != 16u || d.n_kv == 0u || d.n_heads == 0u ||
      (d.n_heads % d.n_kv) != 0u || d.n_heads > 64u || d.new_s == 0u || d.old_s == 0u ||
      d.new_s > d.old_s + 1u || d.old_cap < d.old_s || d.new_cap < d.new_s ||
      kBiasScratchOff + static_cast<std::uint64_t>(d.n_heads) * d.rel_extent * 2ULL >
          kSlotWorkspace) {
    throw std::invalid_argument("oxil-metal inkling: unsupported attention geometry");
  }
  // Sliding-window caches intentionally shrink back to the fixed window after
  // prefill or a larger intermediate cache.  The copy kernel below drops the
  // oldest rows and packs the retained suffix into the new output buffer.
  const bool sliding_rollover =
      d.sliding != 0u && d.window != 0u && d.new_s == d.window && d.old_s >= d.window;
  if (d.new_s > 1u && !sliding_rollover &&
      d.old_s != d.new_s && d.old_s != d.new_s - 1u) {
    throw std::invalid_argument(
        "oxil-metal inkling: cache size transition unsupported old_s=" +
        std::to_string(d.old_s) + " new_s=" + std::to_string(d.new_s));
  }
  if (d.q_buf == 0ULL || d.k_buf == 0ULL || d.v_buf == 0ULL || d.r_buf == 0ULL ||
      d.gate_buf == 0ULL || d.sinks_buf == 0ULL || d.q_scale_buf == 0ULL ||
      d.r_scale_buf == 0ULL || d.rel_proj_buf == 0ULL || d.old_k_buf == 0ULL ||
      d.old_v_buf == 0ULL || d.new_k_buf == 0ULL || d.new_v_buf == 0ULL || d.out_buf == 0ULL) {
    throw std::invalid_argument("oxil-metal inkling: null buffer binding");
  }

  auto& ctx = OxilContext::instance();
  auto& eng = direct_engine();
  auto& stream = eng.stream(slot);
  struct Guard {
    OxilCommandStream* s;
    bool armed = true;
    ~Guard() {
      if (armed && s) s->abort();
    }
  } guard{&stream};

  id<MTLComputePipelineState> pso_prep = ctx.get_pipeline(
      "oxil_inkling_prepare_v3", kInklingDirectAttnSource, "inkling_prepare", 31u);
  id<MTLComputePipelineState> pso_copy = ctx.get_pipeline(
      "oxil_inkling_cache_copy_v3", kInklingDirectAttnSource, "inkling_cache_copy", 31u);
  id<MTLComputePipelineState> pso_bias = ctx.get_pipeline(
      "oxil_inkling_bias_v4", kInklingDirectAttnSource, "inkling_bias", 31u);
  id<MTLComputePipelineState> pso_fused = ctx.get_pipeline(
      "oxil_inkling_attn_fused_head_vec_v3", kInklingDirectAttnSource, "inkling_attn_fused_head", 31u);
  if (!pso_prep || !pso_copy || !pso_bias || !pso_fused) {
    throw std::runtime_error("oxil-metal inkling: pipeline creation failed");
  }

  const bool sliding = d.sliding != 0u;
  const std::uint32_t copy_old =
      (d.ring == 0u && sliding && d.new_s == d.window && d.old_s >= d.window)
          ? (d.new_s - 1u)
          : d.old_s;
  const std::uint32_t old_drop = d.old_s - copy_old;
  const std::uint32_t new_row = d.ring != 0u ? d.ring_start : d.new_s - 1u;
  const std::uint32_t splits = split_count(d.new_s);

  const BufRef q_scratch = eng.workspace(
      slot, kQScratchOff, static_cast<std::uint64_t>(d.n_heads) * d.head_dim * 2ULL);
  const BufRef r_scratch = eng.workspace(
      slot, kRScratchOff, static_cast<std::uint64_t>(d.n_heads) * d.d_rel * 2ULL);
  const std::uint64_t bias_bytes =
      static_cast<std::uint64_t>(d.n_heads) * d.rel_extent * 2ULL;
  const BufRef bias_tbl = eng.workspace(slot, kBiasScratchOff, bias_bytes);

  const BufRef q_raw{d.q_buf, d.q_off, 0};
  const BufRef k_raw{d.k_buf, d.k_off, 0};
  const BufRef v_raw{d.v_buf, d.v_off, 0};
  const BufRef r_raw{d.r_buf, d.r_off, 0};
  const BufRef gate{d.gate_buf, d.gate_off, 0};
  const BufRef sinks{d.sinks_buf, d.sinks_off, 0};
  const BufRef q_scale{d.q_scale_buf, d.q_scale_off, 0};
  const BufRef r_scale{d.r_scale_buf, d.r_scale_off, 0};
  const BufRef rel_proj{d.rel_proj_buf, d.rel_proj_off, 0};
  const BufRef old_k{d.old_k_buf, d.old_k_off, 0};
  const BufRef old_v{d.old_v_buf, d.old_v_off, 0};
  const BufRef new_k{d.new_k_buf, d.new_k_off, 0};
  const BufRef new_v{d.new_v_buf, d.new_v_off, 0};
  const BufRef out{d.out_buf, d.out_off, 0};

  stream.begin_external(ext);

  if (copy_old > 0u &&
      (d.old_k_buf != d.new_k_buf || d.old_v_buf != d.new_v_buf)) {
    InklingCopyParams cp{};
    cp.nkv = d.n_kv;
    cp.old_cap = d.old_cap;
    cp.new_cap = d.new_cap;
    cp.old_drop = old_drop;
    cp.copy_old = copy_old;
    cp.d_vecs = d.head_dim / 8u;
    const std::uint64_t total =
        static_cast<std::uint64_t>(d.n_kv) * copy_old * cp.d_vecs;
    const NSUInteger grid = static_cast<NSUInteger>((total + 255ULL) / 256ULL);
    stream.set_pipeline(pso_copy);
    stream.set_buffer(old_k, 0);
    stream.set_buffer(old_v, 1);
    stream.set_buffer(new_k, 2);
    stream.set_buffer(new_v, 3);
    stream.set_bytes(&cp, sizeof(cp), 4);
    stream.dispatch(MTLSizeMake(grid, 1, 1), MTLSizeMake(256, 1, 1));
    // A ring copy keeps every physical row in place, so it also writes the row that
    // `inkling_prepare` replaces. The copy has to finish first.
    if (d.ring != 0u) stream.barrier();
  }

  InklingPrepParams pp{};
  pp.nh = d.n_heads;
  pp.nkv = d.n_kv;
  pp.head_dim = d.head_dim;
  pp.d_rel = d.d_rel;
  pp.new_cap = d.new_cap;
  pp.new_row = new_row;
  pp.qk_clip = d.qk_clip;
  pp.r_clip = d.r_clip;
  pp.eps = d.eps;
  pp.tau = d.tau;
  stream.set_pipeline(pso_prep);
  stream.set_buffer(q_raw, 0);
  stream.set_buffer(k_raw, 1);
  stream.set_buffer(v_raw, 2);
  stream.set_buffer(r_raw, 3);
  stream.set_buffer(q_scale, 4);
  stream.set_buffer(r_scale, 5);
  stream.set_buffer(q_scratch, 6);
  stream.set_buffer(r_scratch, 7);
  stream.set_buffer(new_k, 8);
  stream.set_buffer(new_v, 9);
  stream.set_bytes(&pp, sizeof(pp), 10);
  stream.dispatch(
      MTLSizeMake(1, static_cast<NSUInteger>(2u * d.n_heads + 2u * d.n_kv), 1),
      MTLSizeMake(32, 1, 1));

  const std::uint32_t n_dist = std::min(d.new_s, d.rel_extent);
  InklingBiasParams bp{};
  bp.nh = d.n_heads;
  bp.d_rel = d.d_rel;
  bp.rel_extent = d.rel_extent;
  bp.n_dist = n_dist;
  bp.r_clip = d.r_clip;
  bp.tau = d.tau;
  stream.set_pipeline(pso_bias);
  stream.set_buffer(r_raw, 0);
  stream.set_buffer(r_scale, 1);
  stream.set_buffer(rel_proj, 2);
  stream.set_buffer(bias_tbl, 3);
  stream.set_bytes(&bp, sizeof(bp), 4);
  const std::uint32_t bias_chunks = (n_dist + 31u) / 32u;
  stream.dispatch(
      MTLSizeMake(static_cast<NSUInteger>(d.n_heads), static_cast<NSUInteger>(bias_chunks), 1),
      MTLSizeMake(32, 1, 1));
  stream.barrier();

  InklingAttnParams ap{};
  ap.nh = d.n_heads;
  ap.nkv = d.n_kv;
  ap.head_dim = d.head_dim;
  ap.d_rel = d.d_rel;
  ap.s_len = d.new_s;
  ap.kv_cap = d.new_cap;
  ap.rel_extent = d.rel_extent;
  ap.splits = splits;
  ap.gqa = d.n_heads / d.n_kv;
  ap.sliding = d.sliding;
  ap.ring_start = d.ring_start;
  ap.ring = d.ring;
  ap.scale = d.scale;
  stream.set_pipeline(pso_fused);
  stream.set_buffer(q_scratch, 0);
  stream.set_buffer(bias_tbl, 1);
  stream.set_buffer(new_k, 2);
  stream.set_buffer(new_v, 3);
  stream.set_buffer(sinks, 4);
  stream.set_buffer(gate, 5);
  stream.set_buffer(out, 6);
  stream.set_bytes(&ap, sizeof(ap), 7);
  stream.dispatch(
      MTLSizeMake(static_cast<NSUInteger>(d.n_heads), 1, 1),
      MTLSizeMake(1024, 1, 1));
  stream.end_external();
  guard.armed = false;
  g_inkling_direct_steps.fetch_add(1ULL, std::memory_order_relaxed);
}

}  // namespace oxil::metal
