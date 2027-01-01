#import "oxil_qwen4_hyprex_internal.hpp"
#import "oxil_qwen4.hpp"
#import "oxil_qwen4_prefill.hpp"
#import "oxil_qgemm.hpp"
#import "shaders/qwen4_moe_hyprex.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_q4_hyprex.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace oxil::metal {

namespace {

struct Q4HyprexPrefillParams {
  std::uint32_t M, H, NI, NE, TOPK, has_packed_sg, rt_f16, norm_topk_prob, tile_m, sh_ni, _p0, _p1;
};

std::uint64_t parse_env_slab_override_q4() noexcept {
  if (const char* kb = std::getenv("OXIL_HYPREX_SLAB_KB"); kb && kb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(kb, &end);
    if (end != kb && std::isfinite(v) && v > 0.0 && v < 1e8) {
      return static_cast<std::uint64_t>(v * 1024.0);
    }
  }
  if (const char* mb = std::getenv("OXIL_HYPREX_SLAB_MB"); mb && mb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(mb, &end);
    if (end != mb && std::isfinite(v) && v > 0.0 && v < 1e6) {
      return static_cast<std::uint64_t>(v * double(1ULL << 20));
    }
  }
  return 0ULL;
}

id<MTLComputePipelineState> get_q4_hyprex_pre_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r) {
  static std::mutex mu;
  static std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> cache;
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
  const std::uint64_t fn_tag =
      (std::strcmp(fn, "oxil_q4_moe_hyprex_prefill_gu_mma") == 0) ? 1ULL : 2ULL;
  const std::uint64_t key =
      fn_tag | (act_is_f16 ? 4ULL : 0ULL) | (bf16_hw ? 8ULL : 0ULL) |
      (static_cast<std::uint64_t>(bits_r) << 8u) | (static_cast<std::uint64_t>(gs_r) << 16u);
  {
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  const std::string src =
      build_qwen4_moe_hyprex_prefill_source(bf16_hw, act_is_f16, int(bits_r), int(gs_r));
  const std::string lib_key = std::string("q4hxpre_v2_") + fn + "_" + (bf16_hw ? "bf_" : "f16m_") +
      (act_is_f16 ? "f16_" : "bf16_") + std::to_string(bits_r) + "_" + std::to_string(gs_r);
  id<MTLComputePipelineState> pso =
      OxilContext::instance().get_pipeline(lib_key, src.c_str(), fn, bf16_hw ? 32u : 31u);
  std::lock_guard<std::mutex> g(mu);
  cache[key] = pso;
  return pso;
}

}  // namespace

id<MTLComputePipelineState> q4_hyprex_dec_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r) {
  static std::mutex mu;
  static std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> cache;
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
  const std::uint64_t fn_tag = (std::strcmp(fn, "oxil_q4_moe_hyprex_gu") == 0) ? 1ULL : 2ULL;
  const std::uint64_t key =
      fn_tag | (act_is_f16 ? 4ULL : 0ULL) | (bf16_hw ? 8ULL : 0ULL) |
      (static_cast<std::uint64_t>(bits_r) << 8u) | (static_cast<std::uint64_t>(gs_r) << 16u);
  {
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  const std::string src =
      build_qwen4_moe_hyprex_decode_source(bf16_hw, act_is_f16, int(bits_r), int(gs_r));
  const std::string lib_key = std::string("q4hxdec_v2_") + fn + "_" + (bf16_hw ? "bf_" : "f16m_") +
      (act_is_f16 ? "f16_" : "bf16_") + std::to_string(bits_r) + "_" + std::to_string(gs_r);
  id<MTLComputePipelineState> pso =
      OxilContext::instance().get_pipeline(lib_key, src.c_str(), fn, bf16_hw ? 32u : 31u);
  std::lock_guard<std::mutex> g(mu);
  cache[key] = pso;
  return pso;
}

void q4_hyprex_mark_m3_slabs(OxilCommandStream& stream, const Qwen4HyprexState& hx) {
  if (stream.using_metal4()) return;
  std::vector<id<MTLBuffer>> bufs;
  hx.arena->append_arena_buffers(bufs);
  hx.arena->append_bypass_buffers(bufs);
  stream.use_resources(bufs, MTLResourceUsageRead);
}

Q4HyprexPlanOut oxil_metal_q4_hyprex_plan(
    std::uint32_t total_moe_layers,
    std::uint32_t experts_per_layer,
    std::uint64_t expert_slot_bytes,
    std::uint64_t est_dense_bytes,
    bool has_dflash) noexcept {
  Q4HyprexPlanOut out{};
  if (oxil_metal_hyprex_is_disabled() || total_moe_layers == 0u || experts_per_layer == 0u ||
      expert_slot_bytes == 0ULL) {
    return out;
  }
  const std::uint64_t ws_hw = OxilContext::instance().caps().recommended_working_set_bytes;
  const std::uint64_t single_budget = static_cast<std::uint64_t>(double(ws_hw) * 0.92);
  const std::uint64_t est_experts =
      std::uint64_t(total_moe_layers) * std::uint64_t(experts_per_layer) * expert_slot_bytes;
  const std::uint64_t dflash_overhead = has_dflash ? (640ULL << 20) : 0ULL;
  const std::uint64_t est_total = est_dense_bytes + est_experts + dflash_overhead + (256ULL << 20);

  const std::uint64_t explicit_budget = hyprex_policy_budget_bytes();
  std::uint32_t explicit_pinned = 0u;
  std::uint32_t explicit_slots = 0u;
  const bool has_explicit_pinned = hyprex_policy_pinned_layers(explicit_pinned);
  const bool has_explicit_slots = hyprex_policy_arena_slots(explicit_slots);

  if (has_explicit_pinned || has_explicit_slots) {
    const std::uint32_t pinned = has_explicit_pinned
        ? std::min<std::uint32_t>(explicit_pinned, total_moe_layers - 1u)
        : 0u;
    const std::uint32_t tiered = total_moe_layers - pinned;
    std::uint32_t slots = (tiered * experts_per_layer) / 2u;
    if (has_explicit_slots) {
      slots = std::min<std::uint32_t>(explicit_slots, tiered * experts_per_layer);
    } else if (explicit_budget > 0ULL) {
      const std::uint64_t reserve_b =
          (explicit_budget < (1ULL << 30)) ? 0ULL : (dflash_overhead + (512ULL << 20));
      const std::uint64_t fixed_b = est_dense_bytes + reserve_b;
      const std::uint64_t exp_b = (explicit_budget > fixed_b) ? (explicit_budget - fixed_b) : 0ULL;
      const std::uint64_t total_sl = exp_b / expert_slot_bytes;
      const std::uint64_t pin_sl = std::uint64_t(pinned) * std::uint64_t(experts_per_layer);
      const std::uint64_t rem_sl = (total_sl > pin_sl) ? (total_sl - pin_sl) : 0ULL;
      slots = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(rem_sl, std::uint64_t(tiered) * std::uint64_t(experts_per_layer)));
    }
    out.enabled = true;
    out.pinned_layers = pinned;
    out.tiered_layers = tiered;
    out.arena_slots = slots;
    out.arena_budget_bytes = static_cast<std::uint64_t>(slots) * expert_slot_bytes;
    out.max_slab_bytes_override = parse_env_slab_override_q4();
    return out;
  }

  if (explicit_budget == 0ULL && est_total <= single_budget) {
    return out;
  }

  std::uint64_t total_budget = explicit_budget;
  if (total_budget == 0ULL) {
    const std::uint64_t avail = OxilContext::avail_ram_bytes();
    const std::uint64_t os_reserve =
        (avail >= (48ULL << 30)) ? (6ULL << 30) : ((avail >= (24ULL << 30)) ? (3584ULL << 20) : (3072ULL << 20));
    const std::uint64_t ws_cap = static_cast<std::uint64_t>(double(ws_hw) * 0.90);
    const std::uint64_t avail_cap =
        (avail > os_reserve) ? (avail - os_reserve) : (avail / 2ULL);
    total_budget = (avail > 0ULL) ? std::min(ws_cap, avail_cap) : ws_cap;
  }

  const std::uint64_t reserve_inside_ws =
      (explicit_budget > 0ULL && explicit_budget < (1ULL << 30))
          ? 0ULL
          : (dflash_overhead + (512ULL << 20));
  const std::uint64_t fixed_need = est_dense_bytes + reserve_inside_ws;
  const std::uint64_t expert_budget =
      (total_budget > fixed_need) ? (total_budget - fixed_need) : 0ULL;

  const char* legacy_plan_env = std::getenv("OXIL_HYPREX_LEGACY_PLAN");
  const bool use_legacy_plan =
      (legacy_plan_env != nullptr && legacy_plan_env[0] != '\0' && legacy_plan_env[0] != '0');
  const HyprexSplitPlan split = use_legacy_plan
      ? hyprex_plan_asymmetric_split(
            total_moe_layers, experts_per_layer, expert_slot_bytes, expert_budget)
      : hyprex_plan_arena_first_split(
            total_moe_layers, experts_per_layer, expert_slot_bytes, expert_budget);
  if (split.tiered_layers == 0u) {
    return out;
  }

  out.enabled = true;
  out.pinned_layers = split.pinned_layers;
  out.tiered_layers = split.tiered_layers;
  out.arena_slots = split.arena_slots;
  out.arena_budget_bytes = split.arena_bytes;
  out.max_slab_bytes_override = parse_env_slab_override_q4();
  return out;
}

std::uint64_t oxil_metal_q4_hyprex_create(const Q4HyprexInitDesc& desc) {
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    if (!dev || desc.layers.empty() || desc.experts_per_layer == 0u || desc.shard_paths.empty()) {
      throw std::invalid_argument("oxil-q4-hyprex: invalid init descriptor");
    }
    std::vector<std::string> paths;
    paths.reserve(desc.shard_paths.size());
    for (const auto& s : desc.shard_paths) paths.emplace_back(s.data(), s.size());

    const std::uint32_t n_tiered = static_cast<std::uint32_t>(desc.layers.size());
    const std::uint32_t ne = desc.experts_per_layer;
    std::vector<HyprexExpertSpec> specs;
    specs.reserve(static_cast<std::size_t>(n_tiered) * static_cast<std::size_t>(ne));

    auto st = std::make_unique<Qwen4HyprexState>();
    st->experts_per_layer = ne;
    st->pinned_layers = desc.pinned_layers;
    st->dense_resident_bytes = desc.dense_resident_bytes;
    st->layers.reserve(n_tiered);

    for (const auto& ls : desc.layers) {
      if (ls.experts.size() != ne) {
        throw std::invalid_argument("oxil-q4-hyprex: layer expert spec count mismatch");
      }
      st->layers.push_back(Q4HyprexLayerMeta{
          ls.gu_bits, ls.gu_group_size, ls.gu_is_f16,
          ls.dn_bits, ls.dn_group_size, ls.dn_is_f16,
          ls.o_gu_s, ls.o_gu_b, ls.o_dn_w, ls.o_dn_s, ls.o_dn_b});
      for (const auto& ex : ls.experts) {
        if (ex.subs.empty() || ex.subs.size() > HyprexExpertSpec::kMaxSub) {
          throw std::invalid_argument("oxil-q4-hyprex: expert sub-tensor count out of bounds");
        }
        HyprexExpertSpec sp{};
        sp.n_sub = static_cast<std::uint32_t>(ex.subs.size());
        sp.slot_bytes = ex.slot_bytes;
        for (std::size_t k = 0u; k < ex.subs.size(); ++k) {
          sp.subs[k] = HyprexSubTensor{
              ex.subs[k].shard_idx, ex.subs[k].file_off, ex.subs[k].bytes, ex.subs[k].dst_off};
        }
        specs.push_back(sp);
      }
    }

    st->arena = std::make_unique<HyprexArena>(
        dev, paths, n_tiered, ne, std::move(specs), desc.arena_budget_bytes,
        desc.pinned_layers, desc.max_slab_bytes_override);

    const std::size_t eptrs_bytes =
        static_cast<std::size_t>(n_tiered) * static_cast<std::size_t>(ne) *
        sizeof(Q4HyprexExpertPtrsGpu);
    st->eptrs_buf = [dev newBufferWithLength:std::max<std::size_t>(eptrs_bytes, 256u)
                                     options:MTLResourceStorageModeShared];
    st->split_buf = [dev newBufferWithLength:kQ4SplitBufBytes
                                     options:MTLResourceStorageModeShared];
    st->prefill_split_buf = [dev newBufferWithLength:kQ4PreSplitBufBytes
                                             options:MTLResourceStorageModeShared];
    if (!st->eptrs_buf || !st->split_buf || !st->prefill_split_buf) {
      throw std::runtime_error("oxil-q4-hyprex: failed to allocate GPU eptrs/split table");
    }
    st->eptrs_buf.label = @"oxil.q4.hyprex.eptrs";
    st->eptrs_host = static_cast<Q4HyprexExpertPtrsGpu*>(st->eptrs_buf.contents);
    std::memset(st->eptrs_host, 0, eptrs_bytes);
    st->split_buf.label = @"oxil.q4.hyprex.split";
    st->split_host = static_cast<std::uint8_t*>(st->split_buf.contents);
    std::memset(st->split_host, 0, kQ4SplitBufBytes);
    st->prefill_split_buf.label = @"oxil.q4.hyprex.prefill_split";
    st->prefill_split_host = static_cast<std::uint8_t*>(st->prefill_split_buf.contents);
    std::memset(st->prefill_split_host, 0, kQ4PreSplitBufBytes);

    std::fprintf(
        stderr,
        "[oxil-q4-hyprex] active: pinned=%u/%u layers, tiered=%u layers, arena=%u/%u slots (%.2f GiB), dense=%.2f GiB\n",
        desc.pinned_layers, desc.pinned_layers + n_tiered, n_tiered,
        st->arena->arena_slots(), n_tiered * ne,
        double(st->arena->stats().arena_bytes) / double(1ULL << 30),
        double(desc.dense_resident_bytes) / double(1ULL << 30));

    return reinterpret_cast<std::uint64_t>(st.release());
  }
}

void oxil_metal_q4_hyprex_destroy(std::uint64_t handle) noexcept {
  if (handle == 0ULL) return;
  @autoreleasepool {
    auto* st = reinterpret_cast<Qwen4HyprexState*>(handle);
    delete st;
  }
}

Q4HyprexStats oxil_metal_q4_hyprex_stats(std::uint64_t handle) noexcept {
  Q4HyprexStats out{};
  if (handle == 0ULL) return out;
  const auto* st = reinterpret_cast<const Qwen4HyprexState*>(handle);
  if (!st->arena) return out;
  const HyprexStatsSnapshot s = st->arena->stats();
  out.active = s.active;
  out.pinned_layers = s.pinned_layers;
  out.tiered_layers = s.tiered_layers;
  out.arena_slots = s.arena_slots;
  out.total_tiered_experts = s.total_tiered_experts;
  out.arena_bytes = s.arena_bytes;
  out.bypass_bytes = s.bypass_bytes;
  out.resident_weight_bytes = st->dense_resident_bytes + s.arena_bytes + s.bypass_bytes;
  out.hits = s.hits;
  out.misses = s.misses;
  out.prefill_bypass_loads = s.prefill_bypass_loads;
  out.ssd_read_bytes = s.ssd_read_bytes;
  out.ssd_read_ms = s.ssd_read_ms;
  return out;
}

void q4_hyprex_append_pinned_buffers(std::uint64_t handle, std::vector<id<MTLBuffer>>& dst) {
  if (handle == 0ULL) return;
  const auto* st = reinterpret_cast<const Qwen4HyprexState*>(handle);
  if (st->arena) st->arena->append_arena_buffers(dst);
  if (st->eptrs_buf) dst.push_back(st->eptrs_buf);
  if (st->split_buf) dst.push_back(st->split_buf);
  if (st->prefill_split_buf) dst.push_back(st->prefill_split_buf);
}

void q4_hyprex_append_bypass_buffers(std::uint64_t handle, std::vector<id<MTLBuffer>>& dst) {
  if (handle == 0ULL) return;
  const auto* st = reinterpret_cast<const Qwen4HyprexState*>(handle);
  if (st->arena) st->arena->append_bypass_buffers(dst);
}

bool q4_hyprex_maybe_shrink_bypass(std::uint64_t handle) noexcept {
  if (handle == 0ULL) return false;
  auto* st = reinterpret_cast<Qwen4HyprexState*>(handle);
  return st->arena ? st->arena->maybe_shrink_bypass_on_decode() : false;
}

void run_q4_moe_hyprex_prefill(
    Qwen4Runtime& rt,
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const Qwen4PrefillCapDesc> caps,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M,
    std::uint64_t step_ple_buf,
    std::uint64_t logits_out_buf,
    std::uint64_t hidden_out_buf,
    std::uint64_t taps_out_buf,
    std::uint64_t topk_ids_shared_off) {
  auto* hx = reinterpret_cast<Qwen4HyprexState*>(plan.hyprex_handle);
  if (!hx || !hx->arena || ly.moe.hyprex_tiered_idx < 0) {
    throw std::runtime_error("oxil-q4-hyprex: missing HYPREX state on tiered prefill layer");
  }
  const std::uint32_t t_idx = static_cast<std::uint32_t>(ly.moe.hyprex_tiered_idx);
  const auto& m = ly.moe;
  const auto& lm = hx->layers[t_idx];
  const std::uint32_t H = plan.hidden_size, NI = m.intermediate_size;
  const std::uint32_t sh_ni = m.sh_gate_up.out_features / 2u;
  const bool f16 = plan.act_is_f16;
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;

  const bool pre_x = !bf16_hw;
  // Phase 1 (GPU, tiny): prescale (if !bf16_hw) + router + sh_gate + route ONLY.
  // Moving Shared FFN (`sh_gate_up + sh_swiglu [+ sh_down]`) into Pass 1 lets the GPU compute
  // `Shared FFN + HIT experts` concurrently while CPU fetches `MISS experts` from NVMe!
  if (pre_x) {
    encode_prescale_x(stream, psc.mixed_in, psc.tmp_aux.x_mma, psc.tmp_aux.x_unscale, M, H, f16);
    stream.barrier();
  }
  encode_q4_linear_prefill(stream, arena, m.router, psc.mixed_in, psc.moe_rlogits, M, psc.tmp_aux, f16, f16, pre_x);
  if (!m.has_packed_sg) {
    encode_q4_linear_prefill(stream, arena, m.sh_gate, psc.mixed_in, psc.moe_sh_in, M, psc.tmp_aux, f16, f16, pre_x);
  }
  stream.barrier();

  Q4HyprexPrefillParams mp{
      M, H, NI, m.num_experts, m.top_k, m.has_packed_sg ? 1u : 0u,
      lm.gu_is_f16 ? 1u : 0u, m.norm_topk_prob ? 1u : 0u, 32u, sh_ni, 0u, 0u};

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_route", f16, lm.gu_bits, lm.gu_gs));
  stream.set_buffer(psc.moe_rlogits, 0);
  stream.set_buffer(psc.moe_sh_in, 1);
  stream.set_buffer(psc.moe_topk_ids, 2);
  stream.set_buffer(psc.moe_topk_w, 3);
  stream.set_buffer(psc.moe_sh_gate, 4);
  stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake(1, (M + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
  stream.commit_and_wait();

  // Phase 2 (CPU, ~5 us): scan `topk_ids`, plan HIT/MISS split (`is_prefill=true` protects Tier-1
  // decode experts via `PrefillBypass`), and build disjoint tile descriptors directly in shared mem.
  const auto* topk_p = static_cast<const std::uint32_t*>(arena.shared_ptr(topk_ids_shared_off));
  std::uint32_t cnt[512] = {};
  hx->tmp_eids.clear();
  const std::uint32_t total = M * m.top_k;
  for (std::uint32_t i = 0u; i < total; ++i) {
    const std::uint32_t e = topk_p[i];
    if (e < m.num_experts) {
      if (cnt[e] == 0u) hx->tmp_eids.push_back(e);
      ++cnt[e];
    }
  }

  const std::size_t n_uniq = hx->tmp_eids.size();
  if (hx->tmp_addrs.size() < n_uniq) hx->tmp_addrs.resize(n_uniq);
  std::uint8_t is_hit[512] = {};
  HyprexSplitExecPlan split_plan{};
  hx->arena->plan_split_layer(
      t_idx, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(), is_hit, split_plan,
      /*is_prefill=*/true);

  const bool do_async = hyprex_async_overlap_enabled() && (split_plan.n_misses > 0u);
  const bool split_hits = do_async && hyprex_split_pass_enabled() && (split_plan.n_hits > 0u);
  std::uint8_t hit_lut[512] = {};
  if (!do_async) {
    for (std::size_t i = 0u; i < n_uniq; ++i) hit_lut[hx->tmp_eids[i]] = 1u;
  } else if (split_hits) {
    for (std::size_t i = 0u; i < n_uniq; ++i) {
      if (is_hit[i]) hit_lut[hx->tmp_eids[i]] = 1u;
    }
  }

  auto* p1_tiles = reinterpret_cast<std::uint32_t*>(hx->prefill_split_host + kQ4PreSplitP1TilesOff);
  auto* p2_tiles = reinterpret_cast<std::uint32_t*>(hx->prefill_split_host + kQ4PreSplitP2TilesOff);
  auto* s_slots = reinterpret_cast<std::uint32_t*>(hx->prefill_split_host + kQ4PreSplitSlotsOff);
  std::uint32_t cur_off[512] = {};
  std::uint32_t n_p1_tiles = 0u, n_p2_tiles = 0u, run = 0u;
  bool cpu_split_ok = (total <= kQ4PreMaxSlots);
  if (cpu_split_ok) {
    constexpr std::uint32_t kBm = 32u;
    for (std::uint32_t pass = 0u; pass < 2u && cpu_split_ok; ++pass) {
      const std::uint8_t want_hit = (pass == 0u) ? 1u : 0u;
      for (std::uint32_t e = 0u; e < m.num_experts; ++e) {
        const std::uint32_t c = cnt[e];
        if (c == 0u || hit_lut[e] != want_hit) continue;
        cur_off[e] = run;
        for (std::uint32_t off = 0u; off < c; off += kBm) {
          const std::uint32_t nb = std::min<std::uint32_t>(kBm, c - off);
          const std::uint32_t packed = ((run + off) << 8u) | nb;
          if (pass == 0u) {
            if (n_p1_tiles >= kQ4PreMaxTiles) { cpu_split_ok = false; break; }
            p1_tiles[n_p1_tiles * 2u + 0u] = e;
            p1_tiles[n_p1_tiles * 2u + 1u] = packed;
            ++n_p1_tiles;
          } else {
            if (n_p2_tiles >= kQ4PreMaxTiles) { cpu_split_ok = false; break; }
            p2_tiles[n_p2_tiles * 2u + 0u] = e;
            p2_tiles[n_p2_tiles * 2u + 1u] = packed;
            ++n_p2_tiles;
          }
        }
        run += c;
      }
    }
    if (cpu_split_ok) {
      for (std::uint32_t i = 0u; i < total; ++i) {
        const std::uint32_t e = topk_p[i];
        if (e < m.num_experts) s_slots[cur_off[e]++] = i;
      }
    }
  }

  id<MTLComputePipelineState> gu_pso =
      get_q4_hyprex_pre_pso("oxil_q4_moe_hyprex_prefill_gu_mma", f16, lm.gu_bits, lm.gu_gs);
  id<MTLComputePipelineState> dn_pso =
      get_q4_hyprex_pre_pso("oxil_q4_moe_hyprex_prefill_down_mma", f16, lm.dn_bits, lm.dn_gs);
  id<MTLComputePipelineState> sh_act_pso =
      get_q4_moe_prefill_pso("oxil_q4_moe_prefill_sh_swiglu", f16, lm.gu_bits, lm.gu_gs);
  id<MTLComputePipelineState> comb_pso =
      get_q4_moe_prefill_pso("oxil_q4_moe_prefill_combine", f16, lm.dn_bits, lm.dn_gs);

  auto encode_sh_swiglu = [&](OxilCommandStream& st) {
    st.set_pipeline(sh_act_pso);
    st.set_buffer(psc.moe_sh_gu, 0);
    st.set_buffer(psc.moe_sh_act, 1);
    st.set_bytes(&mp, sizeof(mp), 2);
    st.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  };
  auto encode_gu_direct = [&](OxilCommandStream& st, const BufRef& eptrs_r,
                              const BufRef& tiles_r, const BufRef& slots_r, std::uint32_t nt) {
    if (nt == 0u) return;
    Q4HyprexPrefillParams gp = mp;
    gp.rt_f16 = lm.gu_is_f16 ? 1u : 0u;
    st.set_pipeline(gu_pso);
    st.set_buffer(bf16_hw ? psc.mixed_in : psc.tmp_aux.x_mma, 0);
    st.set_buffer(bf16_hw ? psc.mixed_in : psc.tmp_aux.x_unscale, 1);
    st.set_buffer(eptrs_r, 2);
    st.set_buffer(tiles_r, 3);
    st.set_buffer(slots_r, 4);
    st.set_buffer(psc.moe_act, 5);
    st.set_bytes(&gp, sizeof(gp), 6);
    st.dispatch(MTLSizeMake((NI + 15u) / 16u, nt, 1), MTLSizeMake(128, 1, 1));
  };
  auto encode_dn_direct = [&](OxilCommandStream& st, const BufRef& eptrs_r,
                              const BufRef& tiles_r, const BufRef& slots_r, std::uint32_t nt) {
    if (nt == 0u) return;
    Q4HyprexPrefillParams dp = mp;
    dp.rt_f16 = lm.dn_is_f16 ? 1u : 0u;
    st.set_pipeline(dn_pso);
    st.set_buffer(psc.moe_act, 0);
    st.set_buffer(eptrs_r, 1);
    st.set_buffer(tiles_r, 2);
    st.set_buffer(slots_r, 3);
    st.set_buffer(psc.moe_slots, 4);
    st.set_bytes(&dp, sizeof(dp), 5);
    st.dispatch(MTLSizeMake((H + 63u) / 64u, nt, 1), MTLSizeMake(128, 1, 1));
  };
  auto encode_combine = [&](OxilCommandStream& st) {
    Q4HyprexPrefillParams cp = mp;
    cp.rt_f16 = lm.dn_is_f16 ? 1u : 0u;
    st.set_pipeline(comb_pso);
    st.set_buffer(psc.moe_slots, 0);
    st.set_buffer(psc.moe_topk_w, 1);
    st.set_buffer(psc.moe_sh_out, 2);
    st.set_buffer(psc.moe_sh_gate, 3);
    st.set_buffer(psc.mlp_out, 4);
    st.set_bytes(&cp, sizeof(cp), 5);
    st.dispatch(MTLSizeMake((H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
    st.barrier();
  };

  // Overflow fallback (ultra-huge chunk > 32768 slots or > 2048 tiles): GPU bucket + sync load.
  if (!cpu_split_ok) {
    if (split_plan.n_misses > 0u) {
      (void)hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
    }
    Q4HyprexExpertPtrsGpu* dst =
        hx->eptrs_host + static_cast<std::size_t>(t_idx) * static_cast<std::size_t>(hx->experts_per_layer);
    hx->write_eptrs_to(t_idx, dst, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data());
    stream.begin();
    attach_q4_prefill_residency(
        rt, stream, nullptr, caches, caps, plan.hyprex_handle,
        step_ple_buf, logits_out_buf, hidden_out_buf, taps_out_buf);
    q4_hyprex_mark_m3_slabs(stream, *hx);
    encode_q4_linear_prefill(stream, arena, m.sh_gate_up, psc.mixed_in, psc.moe_sh_gu, M, psc.tmp_aux, f16, f16, pre_x);
    stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_bucket", f16, lm.gu_bits, lm.gu_gs));
    stream.set_buffer(psc.moe_topk_ids, 0);
    stream.set_buffer(psc.moe_tile_descs, 1);
    stream.set_buffer(psc.moe_sorted_slots, 2);
    stream.set_buffer(psc.moe_indirect, 3);
    stream.set_bytes(&mp, sizeof(mp), 4);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    encode_sh_swiglu(stream);
    const BufRef eptrs_ref = hx->layer_eptrs_ref(t_idx);
    stream.set_pipeline(gu_pso);
    stream.set_buffer(bf16_hw ? psc.mixed_in : psc.tmp_aux.x_mma, 0);
    stream.set_buffer(bf16_hw ? psc.mixed_in : psc.tmp_aux.x_unscale, 1);
    stream.set_buffer(eptrs_ref, 2);
    stream.set_buffer(psc.moe_tile_descs, 3);
    stream.set_buffer(psc.moe_sorted_slots, 4);
    stream.set_buffer(psc.moe_act, 5);
    stream.set_bytes(&mp, sizeof(mp), 6);
    stream.dispatch_indirect(
        BufRef{psc.moe_indirect.mtl_buf, psc.moe_indirect.offset + 0ULL, 12}, MTLSizeMake(128, 1, 1));
    stream.barrier();
    Q4HyprexPrefillParams dp = mp;
    dp.rt_f16 = lm.dn_is_f16 ? 1u : 0u;
    stream.set_pipeline(dn_pso);
    stream.set_buffer(psc.moe_act, 0);
    stream.set_buffer(eptrs_ref, 1);
    stream.set_buffer(psc.moe_tile_descs, 2);
    stream.set_buffer(psc.moe_sorted_slots, 3);
    stream.set_buffer(psc.moe_slots, 4);
    stream.set_bytes(&dp, sizeof(dp), 5);
    stream.dispatch_indirect(
        BufRef{psc.moe_indirect.mtl_buf, psc.moe_indirect.offset + 16ULL, 12}, MTLSizeMake(128, 1, 1));
    encode_q4_linear_prefill(stream, arena, m.sh_down, psc.moe_sh_act, psc.moe_sh_out, M, psc.tmp_aux, f16, f16);
    stream.barrier();
    encode_combine(stream);
    return;
  }

  auto* p1_eptrs = reinterpret_cast<Q4HyprexExpertPtrsGpu*>(hx->prefill_split_host + kQ4PreSplitP1EptrsOff);
  auto* p2_eptrs = reinterpret_cast<Q4HyprexExpertPtrsGpu*>(hx->prefill_split_host + kQ4PreSplitP2EptrsOff);
  const BufRef p1_eptrs_ref = hx->prefill_split_ref(kQ4PreSplitP1EptrsOff, 24576u);
  const BufRef p2_eptrs_ref = hx->prefill_split_ref(kQ4PreSplitP2EptrsOff, 24576u);
  const BufRef p1_tiles_ref = hx->prefill_split_ref(kQ4PreSplitP1TilesOff, 16384u);
  const BufRef p2_tiles_ref = hx->prefill_split_ref(kQ4PreSplitP2TilesOff, 16384u);
  const BufRef slots_ref = hx->prefill_split_ref(kQ4PreSplitSlotsOff, 131072u);

  // Fast path A (100% HIT or `OXIL_HYPREX_SYNC=1`): single fused CB for Shared + ALL routed + combine!
  if (!do_async) {
    if (split_plan.n_misses > 0u) {
      (void)hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
    }
    hx->write_eptrs_to(t_idx, p1_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data());
    stream.begin();
    attach_q4_prefill_residency(
        rt, stream, nullptr, caches, caps, plan.hyprex_handle,
        step_ple_buf, logits_out_buf, hidden_out_buf, taps_out_buf);
    q4_hyprex_mark_m3_slabs(stream, *hx);
    encode_q4_linear_prefill(stream, arena, m.sh_gate_up, psc.mixed_in, psc.moe_sh_gu, M, psc.tmp_aux, f16, f16, pre_x);
    encode_gu_direct(stream, p1_eptrs_ref, p1_tiles_ref, slots_ref, n_p1_tiles);
    stream.barrier();
    encode_sh_swiglu(stream);
    encode_dn_direct(stream, p1_eptrs_ref, p1_tiles_ref, slots_ref, n_p1_tiles);
    stream.barrier();
    encode_q4_linear_prefill(stream, arena, m.sh_down, psc.moe_sh_act, psc.moe_sh_out, M, psc.tmp_aux, f16, f16);
    stream.barrier();
    encode_combine(stream);
    return;
  }

  // Phase 3B — Async Split-Pass HIT-First + Shared FFN `SSD || GPU` Overlap!
  if (n_p1_tiles > 0u) {
    hx->write_eptrs_to(t_idx, p1_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(), is_hit, 1u);
  }
  auto encode_pass1 = [&](OxilCommandStream& st) {
    // On `!bf16_hw` (M1/M2), `sh_gate_up(pre_x=true)` & `gu_mma(P1)` are read-only on `tmp_aux.x_mma`;
    // `sh_down` runs in Pass 2 AFTER `gu_mma(P2)` so `tmp_aux.x_mma` stays untouched across passes!
    encode_q4_linear_prefill(st, arena, m.sh_gate_up, psc.mixed_in, psc.moe_sh_gu, M, psc.tmp_aux, f16, f16, pre_x);
    encode_gu_direct(st, p1_eptrs_ref, p1_tiles_ref, slots_ref, n_p1_tiles);
    st.barrier();
    encode_sh_swiglu(st);
    encode_dn_direct(st, p1_eptrs_ref, p1_tiles_ref, slots_ref, n_p1_tiles);
    if (bf16_hw) {
      st.barrier();
      encode_q4_linear_prefill(st, arena, m.sh_down, psc.moe_sh_act, psc.moe_sh_out, M, psc.tmp_aux, f16, f16);
    }
  };
  auto encode_pass2_and_combine = [&](OxilCommandStream& st) {
    if (n_p2_tiles > 0u) {
      encode_gu_direct(st, p2_eptrs_ref, p2_tiles_ref, slots_ref, n_p2_tiles);
      st.barrier();
      encode_dn_direct(st, p2_eptrs_ref, p2_tiles_ref, slots_ref, n_p2_tiles);
    }
    if (!bf16_hw) {
      encode_q4_linear_prefill(st, arena, m.sh_down, psc.moe_sh_act, psc.moe_sh_out, M, psc.tmp_aux, f16, f16);
    }
    st.barrier();
    encode_combine(st);
  };

  if (stream.using_metal4() && !OxilContext::instance().m4_poisoned()) {
    OxilCommandStream& aux = rt.ensure_hyprex_aux_m4();
    aux.wait_and_check_committed();
    aux.begin();
    attach_q4_prefill_residency(
        rt, aux, nullptr, caches, caps, plan.hyprex_handle,
        step_ple_buf, logits_out_buf, hidden_out_buf, taps_out_buf);
    encode_pass1(aux);
    aux.commit();

    bool bypass_changed = false;
    try {
      bypass_changed = hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
    } catch (...) {
      aux.wait_and_check_committed();
      throw;
    }
    // If `PrefillBypass` grew, drain `aux` BEFORE `attach_q4_prefill_residency` mutates `step_res_`.
    if (bypass_changed) aux.wait_and_check_committed();
    hx->write_eptrs_to(
        t_idx, p2_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(),
        (n_p1_tiles > 0u) ? is_hit : nullptr, 0u);

    stream.wait_for(aux);
    stream.begin();
    attach_q4_prefill_residency(
        rt, stream, nullptr, caches, caps, plan.hyprex_handle,
        step_ple_buf, logits_out_buf, hidden_out_buf, taps_out_buf);
    stream.barrier_queue_dispatch();
    encode_pass2_and_combine(stream);
    return;
  }

  // Metal 3 fallback with Split-Pass HIT-first + Shared FFN async `SSD || GPU` overlap.
  stream.begin();
  q4_hyprex_mark_m3_slabs(stream, *hx);
  encode_pass1(stream);
  stream.commit();
  try {
    (void)hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
  } catch (...) {
    stream.wait_and_check_committed();
    throw;
  }
  stream.wait_and_check_committed();
  hx->write_eptrs_to(
      t_idx, p2_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(),
      (n_p1_tiles > 0u) ? is_hit : nullptr, 0u);
  stream.begin();
  q4_hyprex_mark_m3_slabs(stream, *hx);
  encode_pass2_and_combine(stream);
}

}  // namespace oxil::metal
