#include "bridge.hpp"
#include "oxil_inkling_api.hpp"

#include <mlx/stream.h>
#include <mlx/transforms.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

constexpr int kCacheRowStep = 256;  // K/V caches grow by this many rows at a time.

mx::array take_single(std::unique_ptr<MlxArray> arr) {
  if (!arr) {
    throw std::runtime_error("missing op output");
  }
  return std::move(arr->inner);
}

constexpr std::size_t kInklingRunnerSlots = 64u;

void require_bf16(const mx::array& a, const char* what) {
  if (a.dtype() != mx::bfloat16) {
    throw std::runtime_error(std::string("inkling direct attention requires BF16 ") + what);
  }
}

// Rows allocated per K/V head in `[1, n_kv, S, D]`, or 0 if the direct kernels cannot address the
// layout. Spare rows show up only as a head stride larger than `S * D`.
int kv_capacity(const mx::array& a) {
  if (a.ndim() != 4) return 0;
  const auto& st = a.strides();
  const std::int64_t dim = a.shape(3);
  if (a.shape(1) == 1) return a.flags().row_contiguous ? a.shape(2) : 0;
  if (st[3] != 1 || st[2] != dim || st[1] % dim != 0 || st[1] < a.shape(2) * dim) return 0;
  return static_cast<int>(st[1] / dim);
}

// Whether every head's full capacity lies inside the buffer, so spare rows are safe to write.
bool owns_capacity(const mx::array& a, int cap) {
  const std::size_t rows = static_cast<std::size_t>(a.shape(1)) * static_cast<std::size_t>(cap);
  return a.offset() == 0 && a.buffer_size() >= rows * a.shape(3) * a.itemsize();
}

mx::array call_attn_res(
    const std::vector<mx::array>& blocks,
    const mx::array& partial,
    const mx::array& query,
    const mx::array* norm_weight,
    float eps,
    int q_count,
    const mx::array* out_dtype_ref) {
  const int h = partial.ndim() == 3 ? partial.shape(2) : 0;
  if (blocks.empty() || blocks.size() > 7 || h <= 0 || h > 3072) {
    // Generic MLX fallback supporting Inkling 2 Small (H=4608, 8+ attn_res blocks).
    mx::array p_f = mx::astype(partial, mx::float32);
    mx::array p_n = mx::fast::rms_norm(p_f, std::nullopt, eps);
    std::vector<mx::array> expanded;
    expanded.reserve(blocks.size() + 1);
    for (const auto& blk : blocks) {
      expanded.push_back(mx::expand_dims(mx::astype(blk, mx::float32), 2));
    }
    expanded.push_back(mx::expand_dims(p_n, 2));
    mx::array sources = mx::concatenate(expanded, 2);  // [B, L, NS, H]
    mx::array query_f = mx::astype(query, mx::float32);  // [Q, H]
    mx::array logits = mx::matmul(sources, mx::transpose(query_f));  // [B, L, NS, Q]
    const float scale = 1.0f / std::sqrt(static_cast<float>(h));
    logits = mx::multiply(logits, mx::array(scale, mx::float32));
    mx::array weights = mx::softmax(logits, -2, true);
    mx::array out = mx::matmul(mx::transpose(weights, {0, 1, 3, 2}), sources);  // [B, L, Q, H]
    if (norm_weight != nullptr) {
      mx::array squeezed = mx::squeeze(out, 2);  // [B, L, H]
      mx::array normed = mx::fast::rms_norm(squeezed, *norm_weight, eps);
      mx::Dtype odt = out_dtype_ref ? out_dtype_ref->dtype() : partial.dtype();
      return mx::astype(normed, odt);
    }
    return out;
  }
  const mx::array& dummy = partial;
  const mx::array* bptrs[7];
  for (int i = 0; i < 7; ++i) {
    bptrs[i] = i < static_cast<int>(blocks.size()) ? &blocks[i] : &dummy;
  }
  MlxArray b0(*bptrs[0]);
  MlxArray b1(*bptrs[1]);
  MlxArray b2(*bptrs[2]);
  MlxArray b3(*bptrs[3]);
  MlxArray b4(*bptrs[4]);
  MlxArray b5(*bptrs[5]);
  MlxArray b6(*bptrs[6]);
  MlxArray p(partial);
  MlxArray q(query);
  const mx::array& nw = norm_weight ? *norm_weight : partial;
  MlxArray nw_wrap(nw);
  const mx::array& od = out_dtype_ref ? *out_dtype_ref : partial;
  MlxArray od_wrap(od);
  auto out = op_inkling_attn_res(
      b0,
      b1,
      b2,
      b3,
      b4,
      b5,
      b6,
      p,
      q,
      nw_wrap,
      norm_weight != nullptr,
      eps,
      static_cast<std::int32_t>(blocks.size()),
      q_count,
      od_wrap);
  return take_single(std::move(out));
}

}  // namespace

std::unique_ptr<InklingDecodeRunner> inkling_runner_new(
    std::int32_t hidden,
    std::int32_t core_start,
    std::int32_t core_end,
    float eps) {
  auto runner = std::make_unique<InklingDecodeRunner>();
  runner->hidden = static_cast<int>(hidden);
  runner->core_start = static_cast<int>(core_start);
  runner->core_end = static_cast<int>(core_end);
  runner->eps = eps;
  return runner;
}

void inkling_runner_set_config(
    InklingDecodeRunner& runner,
    float qk_clip,
    float r_clip,
    std::int32_t log_floor,
    float log_alpha,
    bool direct_attn) {
  runner.qk_clip = qk_clip;
  runner.r_clip = r_clip;
  runner.log_floor = static_cast<int>(log_floor);
  runner.log_alpha = log_alpha;
  runner.direct_attn = direct_attn;
}

void inkling_runner_set_layer(
    InklingDecodeRunner& runner,
    std::int32_t layer_idx,
    bool is_sliding,
    bool is_boundary,
    std::int32_t n_heads,
    std::int32_t n_kv,
    std::int32_t head_dim,
    std::int32_t d_rel,
    std::int32_t window,
    std::int32_t rel_extent,
    const MlxArray& q_scale,
    const MlxArray& r_scale,
    const MlxArray& rel_proj,
    bool has_loop_query,
    const MlxArray& loop_query) {
  if (layer_idx < 0) {
    throw std::invalid_argument("negative layer index");
  }
  if (runner.layers.size() <= static_cast<std::size_t>(layer_idx)) {
    runner.layers.resize(static_cast<std::size_t>(layer_idx) + 1);
  }
  auto& layer = runner.layers[static_cast<std::size_t>(layer_idx)];
  layer.is_sliding = is_sliding;
  layer.is_boundary = is_boundary;
  layer.n_heads = static_cast<int>(n_heads);
  layer.n_kv = static_cast<int>(n_kv);
  layer.head_dim = static_cast<int>(head_dim);
  layer.d_rel = static_cast<int>(d_rel);
  layer.window = static_cast<int>(window);
  layer.rel_extent = static_cast<int>(rel_extent);
  layer.q_scale = q_scale.inner;
  layer.r_scale = r_scale.inner;
  layer.rel_proj = rel_proj.inner;
  layer.has_loop_query = has_loop_query;
  layer.loop_query = loop_query.inner;
}

void inkling_runner_add_visit(
    InklingDecodeRunner& runner,
    std::int32_t layer_idx,
    bool has_messages,
    const MlxCompiled& pre,
    const MlxCompiled& post) {
  InklingDecodeVisit visit;
  visit.layer_idx = static_cast<int>(layer_idx);
  visit.has_messages = has_messages;
  visit.pre = pre;
  visit.post = post;
  runner.visits.push_back(std::move(visit));
}

void inkling_runner_set_final(
    InklingDecodeRunner& runner,
    const MlxArray& query,
    const MlxArray& norm) {
  runner.final_query = query.inner;
  runner.final_norm = norm.inner;
}

std::unique_ptr<MlxArrayList> inkling_runner_call(
    InklingDecodeRunner& runner,
    const MlxArrayList& inputs,
    std::int32_t pos,
    rust::Slice<const std::uint8_t> reusable_cache,
    rust::Slice<const std::uint32_t> ring_starts) {
  const int nvisits = static_cast<int>(runner.visits.size());
  if (inputs.items.size() != static_cast<std::size_t>(1 + 6 * nvisits)) {
    throw std::invalid_argument("runner input count mismatch");
  }
  if (!runner.final_query || !runner.final_norm) {
    throw std::invalid_argument("runner final tensors missing");
  }
  mx::array x_cur = inputs.items[0];
  // Materialize lazy cache inputs once (e.g. immediately after an unevaluated prefill) so the
  // opaque direct-attention primitive never shares unevaluated prefill graph nodes with the
  // compiled pre/post traces.
  {
    std::vector<mx::array> lazy_cache;
    for (std::size_t i = 1; i < inputs.items.size(); ++i) {
      if (!inputs.items[i].is_available()) lazy_cache.push_back(inputs.items[i]);
    }
    if (!lazy_cache.empty()) mx::eval(lazy_cache);
  }
  std::vector<mx::array> conv0;
  std::vector<mx::array> conv1;
  std::vector<mx::array> conv2;
  std::vector<mx::array> conv3;
  std::vector<mx::array> keys;
  std::vector<mx::array> values;
  conv0.reserve(nvisits);
  conv1.reserve(nvisits);
  conv2.reserve(nvisits);
  conv3.reserve(nvisits);
  keys.reserve(nvisits);
  values.reserve(nvisits);
  for (int i = 0; i < nvisits; ++i) {
    const std::size_t base = 1 + static_cast<std::size_t>(i) * 6;
    conv0.push_back(inputs.items[base + 0]);
    conv1.push_back(inputs.items[base + 1]);
    conv2.push_back(inputs.items[base + 2]);
    conv3.push_back(inputs.items[base + 3]);
    keys.push_back(inputs.items[base + 4]);
    values.push_back(inputs.items[base + 5]);
  }
  std::vector<mx::array> blocks;
  bool have_prelude = false;
  mx::array prelude_x = inputs.items[0];
  std::vector<mx::array> prelude_blocks;
  bool have_bank = false;
  std::vector<mx::array> bank_sources;
  mx::array bank_partial = inputs.items[0];
  std::vector<mx::array> messages_out;
  float tau = 1.0f;
  const char* async_env = std::getenv("OXIL_INKLING_ASYNC_EVAL_EVERY");
  int async_every = 6;
  if (async_env != nullptr) {
    async_every = std::max(1, std::atoi(async_env));
  }
  const bool phase_schedule = std::getenv("OXIL_INKLING_ASYNC_SCHEDULE") != nullptr;
  if (runner.log_floor > 0 && pos + 1 > runner.log_floor) {
    float ratio = static_cast<float>(pos + 1) / static_cast<float>(runner.log_floor);
    if (ratio < 1.0f) ratio = 1.0f;
    tau = 1.0f + runner.log_alpha * std::log(ratio);
  }

  for (int vi = 0; vi < nvisits; ++vi) {
    const auto& visit = runner.visits[static_cast<std::size_t>(vi)];
    if (visit.layer_idx < 0 ||
        static_cast<std::size_t>(visit.layer_idx) >= runner.layers.size()) {
      throw std::invalid_argument("runner layer metadata missing");
    }
    const auto& layer = runner.layers[static_cast<std::size_t>(visit.layer_idx)];
    if (!layer.rel_proj) {
      throw std::invalid_argument("runner layer rel_proj missing");
    }
    if (visit.layer_idx == runner.core_start) {
      if (!have_prelude) {
        prelude_x = x_cur;
        prelude_blocks = blocks;
        have_prelude = true;
      } else {
        const std::size_t prelude_len = prelude_blocks.size();
        bank_sources.clear();
        if (blocks.size() > prelude_len + 1) {
          for (std::size_t i = prelude_len + 1; i < blocks.size(); ++i) {
            bank_sources.push_back(blocks[i]);
          }
        }
        bank_partial = x_cur;
        have_bank = true;
        x_cur = prelude_x;
        blocks = prelude_blocks;
      }
    }
    mx::array messages = x_cur;
    if (visit.has_messages) {
      if (!have_bank || !layer.has_loop_query || !layer.loop_query) {
        throw std::invalid_argument("runner missing loop bank/query");
      }
      messages = call_attn_res(
          bank_sources,
          bank_partial,
          *layer.loop_query,
          nullptr,
          1e-6f,
          4,
          nullptr);
      messages_out.push_back(messages);
    }
    std::vector<mx::array> pre_in;
    pre_in.push_back(x_cur);
    for (const auto& b : blocks) {
      pre_in.push_back(b);
    }
    if (visit.has_messages) {
      pre_in.push_back(messages);
    }
    pre_in.push_back(conv0[vi]);
    pre_in.push_back(conv1[vi]);
    std::vector<mx::array> pre_out = visit.pre.fn(pre_in);
    if (pre_out.size() < 8 || (layer.is_boundary && pre_out.size() < 9)) {
      throw std::runtime_error("runner pre output count mismatch");
    }
    const mx::array& q = pre_out[0];
    const mx::array& k_new = pre_out[1];
    const mx::array& v_new = pre_out[2];
    const mx::array& r_ready = pre_out[3];
    const mx::array& gate = pre_out[4];
    const mx::array& sinks = pre_out[5];
    conv0[vi] = pre_out[6];
    conv1[vi] = pre_out[7];
    if (layer.is_boundary) {
      blocks.push_back(pre_out[8]);
    }
    mx::array out_sdpa = pre_out[0];
    if (runner.direct_attn) {
      const int slot = vi % static_cast<int>(kInklingRunnerSlots);
      if (!layer.q_scale || !layer.r_scale || !layer.rel_proj) {
        throw std::runtime_error("inkling direct attention: missing layer weights");
      }
      const mx::array& q_scale = *layer.q_scale;
      const mx::array& r_scale = *layer.r_scale;
      const mx::array& rel_proj = *layer.rel_proj;
      require_bf16(q, "q");
      require_bf16(k_new, "k");
      require_bf16(r_ready, "r");
      require_bf16(gate, "gate");
      require_bf16(sinks, "sinks");
      require_bf16(q_scale, "q_scale");
      require_bf16(r_scale, "r_scale");
      require_bf16(rel_proj, "rel_proj");
      if (q.ndim() != 4 || k_new.ndim() != 4 || v_new.ndim() != 4 || r_ready.ndim() != 4 ||
          q.shape(2) != layer.n_heads || q.shape(3) != layer.head_dim ||
          k_new.shape(2) != layer.n_kv || k_new.shape(3) != layer.head_dim ||
          v_new.shape(2) != layer.n_kv || v_new.shape(3) != layer.head_dim ||
          r_ready.shape(2) != layer.n_heads || r_ready.shape(3) != layer.d_rel ||
          gate.ndim() != 3 || gate.shape(2) != layer.n_heads * layer.head_dim ||
          sinks.ndim() != 1 || sinks.shape(0) != layer.n_heads ||
          q_scale.shape(0) != layer.n_heads || q_scale.shape(1) != layer.head_dim ||
          r_scale.shape(0) != layer.n_heads || r_scale.shape(1) != layer.d_rel ||
          rel_proj.ndim() != 2 || rel_proj.shape(0) != layer.d_rel ||
          rel_proj.shape(1) != layer.rel_extent) {
        throw std::runtime_error("inkling direct attention: shape mismatch");
      }
      // A cache can be reused in place only while the runner owns its backing
      // buffer exclusively.  Snapshots share the buffer and clear donatable,
      // which forces the primitive down the copy-on-write allocation path.
      mx::array old_k = keys[vi];
      mx::array old_v = values[vi];
      require_bf16(old_k, "old_k");
      require_bf16(old_v, "old_v");
      if (old_k.ndim() != 4 || old_v.ndim() != 4 || old_k.shape(1) != layer.n_kv ||
          old_k.shape(3) != layer.head_dim || old_v.shape() != old_k.shape()) {
        throw std::runtime_error("inkling direct attention: cache shape mismatch");
      }
      int old_cap = kv_capacity(old_k);
      if (old_cap == 0 || kv_capacity(old_v) != old_cap) {
        old_k = mx::contiguous(old_k);
        old_v = mx::contiguous(old_v);
        old_cap = 0;
      }
      const int old_s = old_k.shape(2);
      const int new_s = layer.is_sliding ? std::min(old_s + 1, layer.window) : old_s + 1;
      // While a cache grows, the new row goes into spare capacity. A full window overwrites its
      // oldest row. Everything else (shared, full or oversized caches) copies into a new buffer.
      const std::size_t reuse_index = static_cast<std::size_t>(vi);
      const bool owns_cache =
          reuse_index < reusable_cache.size() && reusable_cache[reuse_index] != 0u;
      const bool ring_candidate =
          layer.is_sliding && old_s == layer.window && new_s == layer.window &&
          reuse_index < ring_starts.size();
      const bool fits = new_s > old_s && new_s <= old_cap;
      const bool reuse_cache = owns_cache && old_cap > 0 && (ring_candidate || fits) &&
          owns_capacity(old_k, old_cap) && owns_capacity(old_v, old_cap);
      const int grown_cap = (new_s + kCacheRowStep - 1) / kCacheRowStep * kCacheRowStep;
      const int fresh_cap = layer.is_sliding ? std::min(grown_cap, layer.window) : grown_cap;
      oxil::metal::InklingAttnDesc desc{};
      desc.n_heads = static_cast<std::uint32_t>(layer.n_heads);
      desc.n_kv = static_cast<std::uint32_t>(layer.n_kv);
      desc.head_dim = static_cast<std::uint32_t>(layer.head_dim);
      desc.d_rel = static_cast<std::uint32_t>(layer.d_rel);
      desc.old_s = static_cast<std::uint32_t>(old_s);
      desc.new_s = static_cast<std::uint32_t>(new_s);
      desc.old_cap = static_cast<std::uint32_t>(old_cap > 0 ? old_cap : old_s);
      desc.new_cap = reuse_cache ? desc.old_cap : static_cast<std::uint32_t>(fresh_cap);
      desc.rel_extent = static_cast<std::uint32_t>(layer.rel_extent);
      desc.window = static_cast<std::uint32_t>(layer.window);
      desc.sliding = layer.is_sliding ? 1u : 0u;
      desc.ring = ring_candidate ? 1u : 0u;
      desc.ring_start = ring_candidate ? ring_starts[reuse_index] : 0u;
      desc.reuse_cache = reuse_cache ? 1u : 0u;
      desc.qk_clip = runner.qk_clip;
      desc.r_clip = runner.r_clip;
      desc.eps = runner.eps;
      desc.scale = 1.0f / std::sqrt(static_cast<float>(layer.head_dim));
      desc.tau = tau;
      std::vector<mx::array> attn_inputs = {
          q, k_new, v_new, r_ready, gate, sinks, q_scale, r_scale, rel_proj, old_k, old_v};
      std::vector<mx::array> outs = inkling_direct_attn_primitive(
          desc, static_cast<std::uint32_t>(slot), attn_inputs);
      if (outs.size() != 3) {
        throw std::runtime_error("inkling direct attention: primitive output count mismatch");
      }
      keys[vi] = std::move(outs[0]);
      values[vi] = std::move(outs[1]);
      out_sdpa = std::move(outs[2]);
    } else {
      const int max_keep = layer.is_sliding ? layer.window : 0;
      MlxArray ok_wrap(keys[vi]);
      MlxArray nk_wrap(k_new);
      MlxArray ov_wrap(values[vi]);
      MlxArray nv_wrap(v_new);
      auto appended = op_inkling_cache_append(ok_wrap, nk_wrap, ov_wrap, nv_wrap, max_keep);
      keys[vi] = std::move(appended->first->inner);
      values[vi] = std::move(appended->second->inner);
      const int s_len = keys[vi].shape(2);
      MlxArray r_wrap(r_ready);
      mx::array rel_proj_used = *layer.rel_proj;
      if (rel_proj_used.dtype() != r_ready.dtype()) {
        rel_proj_used = mx::astype(rel_proj_used, r_ready.dtype());
      }
      MlxArray rp_wrap(rel_proj_used);
      MlxArray q_wrap(q);
      auto mask_ptr = op_inkling_decode_mask(
          r_wrap, rp_wrap, s_len, layer.rel_extent, q_wrap);
      mx::array mask = std::move(mask_ptr->inner);
      const float scale = 1.0f / std::sqrt(static_cast<float>(layer.head_dim));
      MlxArray q2(q);
      MlxArray ka(keys[vi]);
      MlxArray va(values[vi]);
      MlxArray mask_wrap(mask);
      MlxArray sinks_wrap(sinks);
      auto sdpa_ptr = op_sdpa_additive_sinks(q2, ka, va, scale, mask_wrap, sinks_wrap);
      out_sdpa = std::move(sdpa_ptr->inner);
    }

    std::vector<mx::array> post_in;
    post_in.push_back(out_sdpa);
    post_in.push_back(gate);
    post_in.push_back(x_cur);
    for (const auto& b : blocks) {
      post_in.push_back(b);
    }
    if (visit.has_messages) {
      post_in.push_back(messages);
    }
    post_in.push_back(conv2[vi]);
    post_in.push_back(conv3[vi]);
    std::vector<mx::array> post_out = visit.post.fn(post_in);
    if (post_out.size() != 3) {
      throw std::runtime_error("runner post output count mismatch");
    }
    x_cur = post_out[0];
    conv2[vi] = post_out[1];
    conv3[vi] = post_out[2];
    const bool phase_commit = (vi + 1 == 6 || vi + 1 == 18 || vi + 1 == 30 ||
                               vi + 1 == 42 || vi + 1 == nvisits);
    if ((phase_schedule && phase_commit) ||
        (!phase_schedule && ((vi + 1) % async_every == 0 || vi + 1 == nvisits))) {
      mx::async_eval(x_cur);
    }
  }

  mx::array normalized = call_attn_res(
      blocks,
      x_cur,
      *runner.final_query,
      &*runner.final_norm,
      runner.eps,
      1,
      &x_cur);
  auto out = std::make_unique<MlxArrayList>();
  out->items.reserve(1 + static_cast<std::size_t>(nvisits) * 6 + messages_out.size());
  out->items.push_back(normalized);
  for (int i = 0; i < nvisits; ++i) {
    out->items.push_back(conv0[i]);
    out->items.push_back(conv1[i]);
    out->items.push_back(conv2[i]);
    out->items.push_back(conv3[i]);
    out->items.push_back(keys[i]);
    out->items.push_back(values[i]);
  }
  for (const auto& m : messages_out) {
    out->items.push_back(m);
  }
  return out;
}

}  // namespace oxil::bridge
