#import "oxil_mistral5_hyprex.hpp"
#import "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_m5.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline std::size_t align64_h(std::size_t n) noexcept {
  return (n + 63u) & ~std::size_t(63u);
}

std::uint64_t parse_env_slab_override_bytes() noexcept {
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

std::uint64_t estimate_linear_bytes(const M5LinearDesc& d, bool quant_fp8) noexcept {
  if (d.out_dim == 0u || d.in_dim == 0u) return 0ULL;
  const std::uint64_t N = d.out_dim;
  const std::uint64_t K = d.in_dim;
  if ((d.format & kM5LinearGgmlFlag) != 0u) {
    const std::size_t rb = oxil_ggml_row_bytes_cpu(d.format & 0xFFu, d.in_dim);
    return N * std::uint64_t(rb);
  }
  if ((d.format & kM5LinearAffineFlag) != 0u) {
    const std::uint32_t bits = d.format & 0x0Fu;
    const std::uint32_t gs = 1u << ((d.format >> 4u) & 0x0Fu);
    return N * ((K * bits) / 8ULL) + 2ULL * N * (K / std::max<std::uint32_t>(gs, 1u)) * 2ULL;
  }
  if (d.format == 1u || (d.format == 2u && quant_fp8)) {
    return N * K + N * (K / 32ULL);
  }
  if (d.format == 3u) return N * K + 2ULL * N * (K / 64ULL) * 2ULL;
  if (d.format == 4u) return N * (K / 2ULL) + 2ULL * N * (K / 64ULL) * 2ULL;
  return N * K * 2ULL;
}

bool hyprex_expert_format_supported(std::uint8_t fmt) noexcept {
  return fmt == 0u || fmt == 1u || fmt == 2u || fmt == kM5ExpertAffine || fmt == kM5ExpertGgml;
}

inline std::size_t fitq_tile_words_hx(std::uint32_t code) noexcept {
  static constexpr std::size_t kWords[8] = {16u, 20u, 24u, 28u, 32u, 40u, 48u, 12u};
  return (code < 8u) ? kWords[code] : 0u;
}

std::uint64_t expert_slot_bytes_for_block(
    const Mistral5EngineImpl& eng, const M5BlockDesc& bd) noexcept {
  const std::size_t inter = eng.moe_inter_dim;
  const std::size_t lat = eng.moe_latent_dim;
  if (bd.expert_format == 0u) {
    const std::size_t w1 = inter * (lat / 2u);
    const std::size_t s1 = inter * (lat / 32u);
    const std::size_t w2 = lat * (inter / 2u);
    const std::size_t s2 = lat * (inter / 32u);
    return align64_h(w1) + align64_h(s1) + align64_h(w2) + align64_h(s2);
  }
  if (bd.expert_format == 1u) {
    const std::size_t w1q = inter * (lat / 64u) * 24u;
    const std::size_t w1sb = inter * (lat / 64u) * 2u;
    const std::size_t w2q = lat * (inter / 64u) * 24u;
    const std::size_t w2sb = lat * (inter / 64u) * 2u;
    return align64_h(w1q) + 2u * align64_h(w1sb) + align64_h(w2q) + 2u * align64_h(w2sb);
  }
  if (bd.expert_format == 2u) {
    if (bd.fitq_experts.empty() || (lat % 128u) != 0u || (inter % 128u) != 0u) return 0ULL;
    const std::size_t w1_tiles = (inter / 16u) * (lat / 16u);
    const std::size_t w2_tiles = (lat / 16u) * (inter / 16u);
    const std::size_t r1 = align64_h(inter * 4u);
    const std::size_t i1 = align64_h((lat / 32u) * 4u);
    const std::size_t o1 = align64_h((inter / 32u) * 4u);
    const std::size_t r2 = align64_h(lat * 4u);
    const std::size_t i2 = align64_h((inter / 32u) * 4u);
    const std::size_t o2 = align64_h((lat / 32u) * 4u);
    std::uint64_t max_b = 0ULL;
    for (const auto& ex : bd.fitq_experts) {
      const std::size_t tw1 = fitq_tile_words_hx(ex.w1_code);
      const std::size_t tw2 = fitq_tile_words_hx(ex.w2_code);
      if (tw1 == 0u || tw2 == 0u) return 0ULL;
      const std::uint64_t sb =
          align64_h(w1_tiles * tw1 * 4u) + r1 + i1 + o1 +
          align64_h(w2_tiles * tw2 * 4u) + r2 + i2 + o2;
      max_b = std::max(max_b, sb);
    }
    return max_b;
  }
  if (bd.expert_format == kM5ExpertAffine) {
    const std::uint32_t m1 = bd.expert_meta & 0xFFFFu;
    const std::uint32_t m2 = bd.expert_meta >> 16u;
    const std::uint32_t b1 = m1 & 15u, g1 = (m1 >> 4u) & 15u;
    const std::uint32_t b2 = m2 & 15u, g2 = (m2 >> 4u) & 15u;
    if (b1 == 0u || b2 == 0u || g1 > 8u || g2 > 8u) return 0ULL;
    const std::size_t w1 = inter * (lat * b1 / 8u);
    const std::size_t sb1 = inter * (lat >> g1) * 2u;
    const std::size_t w2 = lat * (inter * b2 / 8u);
    const std::size_t sb2 = lat * (inter >> g2) * 2u;
    return align64_h(w1) + 2u * align64_h(sb1) + align64_h(w2) + 2u * align64_h(sb2);
  }
  if (bd.expert_format == kM5ExpertGgml) {
    const std::uint32_t t1 = bd.expert_meta & 0xFFFFu;
    const std::uint32_t t2 = bd.expert_meta >> 16u;
    const std::size_t rb1 = oxil_ggml_row_bytes_cpu(t1, eng.moe_latent_dim);
    const std::size_t rb2 = oxil_ggml_row_bytes_cpu(t2, eng.moe_inter_dim);
    return align64_h(inter * rb1) + align64_h(lat * rb2);
  }
  return 0ULL;
}

}  // namespace

M5HyprexPlan m5_hyprex_plan_init(
    const Mistral5EngineImpl& eng, const M5EngineInitDesc& init) {
  M5HyprexPlan plan{};
  if (oxil_metal_hyprex_is_disabled()) return plan;

  const bool q_fp8 = init.quantize_trunk_fp8;
  std::uint64_t est_dense = estimate_linear_bytes(init.lm_head, false);
  std::uint64_t est_experts = 0ULL;
  std::uint64_t max_slot_bytes = 0ULL;
  std::uint32_t n_moe = 0u;

  for (const auto& bd : init.blocks) {
    if (!bd.is_dsa) {
      est_dense += estimate_linear_bytes(bd.gdp_wq, false);
      est_dense += estimate_linear_bytes(bd.gdp_wk, false);
      est_dense += estimate_linear_bytes(bd.gdp_wv, false);
      est_dense += estimate_linear_bytes(bd.gdp_wo_gate, false);
      est_dense += estimate_linear_bytes(bd.gdp_w_decay, false);
      est_dense += estimate_linear_bytes(bd.gdp_w_beta, false);
      est_dense += estimate_linear_bytes(bd.gdp_wo, false);
    } else {
      est_dense += estimate_linear_bytes(bd.dsa_wq, q_fp8);
      est_dense += estimate_linear_bytes(bd.dsa_wk, q_fp8);
      est_dense += estimate_linear_bytes(bd.dsa_wv, q_fp8);
      est_dense += estimate_linear_bytes(bd.dsa_wo, q_fp8);
      if (bd.has_indexer) {
        est_dense += estimate_linear_bytes(bd.idx_wq_b, q_fp8);
        est_dense += estimate_linear_bytes(bd.idx_wk, false);
        est_dense += estimate_linear_bytes(bd.idx_w_proj, false);
      }
    }
    if (bd.ffn_kind == 1u) {
      est_dense += estimate_linear_bytes(bd.dense_w1, q_fp8);
      est_dense += estimate_linear_bytes(bd.dense_w2, q_fp8);
    } else if (bd.ffn_kind == 2u) {
      est_dense += estimate_linear_bytes(bd.moe_gate, false);
      est_dense += estimate_linear_bytes(bd.moe_down, false);
      est_dense += estimate_linear_bytes(bd.moe_up, false);
      est_dense += estimate_linear_bytes(bd.shared_w1, q_fp8);
      est_dense += estimate_linear_bytes(bd.shared_w2, q_fp8);
      if (!hyprex_expert_format_supported(bd.expert_format)) {
        return plan;
      }
      const std::uint64_t sb = expert_slot_bytes_for_block(eng, bd);
      if (sb == 0ULL) return plan;
      max_slot_bytes = std::max(max_slot_bytes, sb);
      est_experts += std::uint64_t(eng.moe_num_experts) * sb;
      ++n_moe;
    }
  }
  if (n_moe == 0u || max_slot_bytes == 0ULL) return plan;

  const std::uint64_t ws_hw = OxilContext::instance().caps().recommended_working_set_bytes;
  const std::uint64_t single_budget = static_cast<std::uint64_t>(double(ws_hw) * 0.92);
  const std::uint64_t explicit_budget = hyprex_policy_budget_bytes();
  std::uint32_t explicit_pinned = 0u;
  std::uint32_t explicit_slots = 0u;
  const bool has_explicit_pinned = hyprex_policy_pinned_layers(explicit_pinned);
  const bool has_explicit_slots = hyprex_policy_arena_slots(explicit_slots);
  const std::uint64_t est_total = est_dense + est_experts + (256ULL << 20);

  // Deterministic override for tests / tuning (`OXIL_HYPREX_PINNED_LAYERS` + `OXIL_HYPREX_ARENA_SLOTS`).
  if (has_explicit_pinned || has_explicit_slots) {
    const std::uint32_t pinned = has_explicit_pinned
        ? std::min<std::uint32_t>(explicit_pinned, n_moe - 1u)
        : 0u;
    const std::uint32_t tiered = n_moe - pinned;
    plan.enabled = true;
    plan.total_moe_layers = n_moe;
    plan.pinned_moe_layers = pinned;
    plan.tiered_moe_layers = tiered;
    plan.total_budget_bytes = explicit_budget;
    plan.max_slab_bytes_override = parse_env_slab_override_bytes();
    plan.arena_slots_override = has_explicit_slots
        ? explicit_slots
        : (tiered * eng.moe_num_experts) / 2u;
    plan.has_arena_slots_override = true;
    return plan;
  }

  // Zero-overhead invariant: when the entire model fits in 92% working set and no explicit
  // `OXIL_HYPREX_BUDGET_{GB,MB}` override is requested, stay on the untouched full-RAM path.
  if (explicit_budget == 0ULL && est_total <= single_budget) {
    return plan;
  }

  std::uint64_t total_budget = explicit_budget;
  if (total_budget == 0ULL) {
    const std::uint64_t avail = OxilContext::avail_ram_bytes();
    const std::uint64_t os_reserve = (avail >= (48ULL << 30)) ? (6ULL << 30) : (4ULL << 30);
    // Reserve MTP + KV + 512 MiB PrefillBypass headroom so tiered runs stay swap-free.
    const std::uint64_t mtp_kv_reserve =
        (init.mtp.enabled ? (2560ULL << 20) : (1024ULL << 20)) + (2560ULL << 20) + (512ULL << 20);
    const std::uint64_t ws_cap = static_cast<std::uint64_t>(double(ws_hw) * 0.84);
    const std::uint64_t avail_cap = (avail > os_reserve + mtp_kv_reserve)
        ? (avail - os_reserve - mtp_kv_reserve)
        : (avail / 2ULL);
    total_budget = (avail > 0ULL) ? std::min(ws_cap, avail_cap) : ws_cap;
  }

  // Reserve a small alignment margin for large production models; skip for tiny synthetic budgets.
  const std::uint64_t margin =
      (explicit_budget > 0ULL && explicit_budget < (1ULL << 30)) ? 0ULL : (256ULL << 20);
  const std::uint64_t expert_budget =
      (total_budget > est_dense + margin) ? (total_budget - est_dense - margin) : 0ULL;

  const HyprexSplitPlan split = hyprex_plan_asymmetric_split(
      n_moe, eng.moe_num_experts, max_slot_bytes, expert_budget);
  if (split.tiered_layers == 0u) {
    return plan;
  }

  plan.enabled = true;
  plan.total_moe_layers = n_moe;
  plan.pinned_moe_layers = split.pinned_layers;
  plan.tiered_moe_layers = split.tiered_layers;
  plan.total_budget_bytes = total_budget;
  plan.max_slab_bytes_override = parse_env_slab_override_bytes();
  return plan;
}

id<MTLBuffer> m5_hyprex_register_tiered_block(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5BlockDesc& bd,
    M5GpuBlock& gb,
    std::uint32_t tiered_layer_idx,
    std::vector<HyprexExpertSpec>& specs_out) {
  const std::size_t expected_n = (bd.expert_format == 2u) ? bd.fitq_experts.size() : bd.experts.size();
  if (expected_n != eng.moe_num_experts) {
    throw std::runtime_error("oxil-hyprex: block expert descriptor count mismatch");
  }
  const std::size_t inter = eng.moe_inter_dim;
  const std::size_t lat = eng.moe_latent_dim;
  std::size_t ptr_entry_bytes = 32u;

  if (bd.expert_format == 0u) {
    ptr_entry_bytes = 32u;  // GpuMxfp4 { u64 w1, s1, w2, s2 }
    const std::uint32_t w1_b = static_cast<std::uint32_t>(inter * (lat / 2u));
    const std::uint32_t s1_b = static_cast<std::uint32_t>(inter * (lat / 32u));
    const std::uint32_t w2_b = static_cast<std::uint32_t>(lat * (inter / 2u));
    const std::uint32_t s2_b = static_cast<std::uint32_t>(lat * (inter / 32u));
    const std::uint32_t o_s1 = static_cast<std::uint32_t>(align64_h(w1_b));
    const std::uint32_t o_w2 = static_cast<std::uint32_t>(o_s1 + align64_h(s1_b));
    const std::uint32_t o_s2 = static_cast<std::uint32_t>(o_w2 + align64_h(w2_b));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o_s2 + align64_h(s2_b));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 4u;
      sp.slot_bytes = slot_b;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1_b, 0u};
      sp.subs[1] = HyprexSubTensor{ex.s1_shard, ex.s1_off, s1_b, o_s1};
      sp.subs[2] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2_b, o_w2};
      sp.subs[3] = HyprexSubTensor{ex.s2_shard, ex.s2_off, s2_b, o_s2};
      specs_out.push_back(sp);
    }
  } else if (bd.expert_format == 1u) {
    ptr_entry_bytes = 48u;  // GpuQ3 { u64 w1q, w1s, w1b, w2q, w2s, w2b }
    const std::uint32_t w1q = static_cast<std::uint32_t>(inter * (lat / 64u) * 24u);
    const std::uint32_t w1sb = static_cast<std::uint32_t>(inter * (lat / 64u) * 2u);
    const std::uint32_t w2q = static_cast<std::uint32_t>(lat * (inter / 64u) * 24u);
    const std::uint32_t w2sb = static_cast<std::uint32_t>(lat * (inter / 64u) * 2u);
    const std::uint32_t o1 = static_cast<std::uint32_t>(align64_h(w1q));
    const std::uint32_t o2 = static_cast<std::uint32_t>(o1 + align64_h(w1sb));
    const std::uint32_t o3 = static_cast<std::uint32_t>(o2 + align64_h(w1sb));
    const std::uint32_t o4 = static_cast<std::uint32_t>(o3 + align64_h(w2q));
    const std::uint32_t o5 = static_cast<std::uint32_t>(o4 + align64_h(w2sb));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o5 + align64_h(w2sb));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 6u;
      sp.slot_bytes = slot_b;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1q, 0u};
      sp.subs[1] = HyprexSubTensor{ex.s1_shard, ex.s1_off, w1sb, o1};
      sp.subs[2] = HyprexSubTensor{ex.b1_shard, ex.b1_off, w1sb, o2};
      sp.subs[3] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2q, o3};
      sp.subs[4] = HyprexSubTensor{ex.s2_shard, ex.s2_off, w2sb, o4};
      sp.subs[5] = HyprexSubTensor{ex.b2_shard, ex.b2_off, w2sb, o5};
      specs_out.push_back(sp);
    }
  } else if (bd.expert_format == kM5ExpertGgml) {
    ptr_entry_bytes = 24u;  // GpuGgmlExpert { u64 w1, w2; u32 t1, t2 }
    const std::uint32_t t1 = bd.expert_meta & 0xFFFFu;
    const std::uint32_t t2 = bd.expert_meta >> 16u;
    const std::size_t rb1 = oxil_ggml_row_bytes_cpu(t1, eng.moe_latent_dim);
    const std::size_t rb2 = oxil_ggml_row_bytes_cpu(t2, eng.moe_inter_dim);
    if (rb1 == 0u || rb2 == 0u) {
      throw std::runtime_error("oxil-hyprex: unsupported GGML expert type");
    }
    (void)m5_ggml_type_psos(t1);
    (void)m5_ggml_type_psos(t2);
    gb.fitq_w1_code = static_cast<int>(t1);
    gb.fitq_w2_code = static_cast<int>(t2);
    const std::uint32_t w1_b = static_cast<std::uint32_t>(inter * rb1);
    const std::uint32_t w2_b = static_cast<std::uint32_t>(lat * rb2);
    const std::uint32_t o_w2 = static_cast<std::uint32_t>(align64_h(w1_b));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o_w2 + align64_h(w2_b));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 2u;
      sp.slot_bytes = slot_b;
      sp.meta0 = t1;
      sp.meta1 = t2;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1_b, 0u};
      sp.subs[1] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2_b, o_w2};
      specs_out.push_back(sp);
    }
  } else if (bd.expert_format == 2u) {
    ptr_entry_bytes = 80u;  // M5FitqExpertPtrsHost { 8*u64 + 4*u32 }
    const std::size_t w1_tiles = (inter / 16u) * (lat / 16u);
    const std::size_t w2_tiles = (lat / 16u) * (inter / 16u);
    const std::uint32_t r1_b = static_cast<std::uint32_t>(inter * 4u);
    const std::uint32_t i1_b = static_cast<std::uint32_t>((lat / 32u) * 4u);
    const std::uint32_t o1_b = static_cast<std::uint32_t>((inter / 32u) * 4u);
    const std::uint32_t r2_b = static_cast<std::uint32_t>(lat * 4u);
    const std::uint32_t i2_b = static_cast<std::uint32_t>((inter / 32u) * 4u);
    const std::uint32_t o2_b = static_cast<std::uint32_t>((lat / 32u) * 4u);
    int c1_h = static_cast<int>(bd.fitq_experts[0].w1_code);
    int c2_h = static_cast<int>(bd.fitq_experts[0].w2_code);
    const std::uint32_t rot0 = bd.fitq_experts[0].w1_rot_in;
    bool shared_i1 = (rot0 == 1u);
    const std::uint8_t* i1_ptr0 = nullptr;
    if (!shared_i1 && bd.fitq_experts[0].w1_isign_shard < eng.shards.size()) {
      const auto& sh0 = eng.shards[bd.fitq_experts[0].w1_isign_shard];
      if (bd.fitq_experts[0].w1_isign_off <= sh0.mmap_len &&
          i1_b <= sh0.mmap_len - bd.fitq_experts[0].w1_isign_off) {
        i1_ptr0 = static_cast<const std::uint8_t*>(sh0.mmap_ptr) + bd.fitq_experts[0].w1_isign_off;
        shared_i1 = true;
      }
    }
    for (std::size_t ei = 0u; ei < bd.fitq_experts.size(); ++ei) {
      const auto& ex = bd.fitq_experts[ei];
      const std::size_t tw1 = fitq_tile_words_hx(ex.w1_code);
      const std::size_t tw2 = fitq_tile_words_hx(ex.w2_code);
      if (tw1 == 0u || tw2 == 0u) throw std::runtime_error("oxil-hyprex: invalid FITQ trellis code");
      if (static_cast<int>(ex.w1_code) != c1_h) c1_h = -1;
      if (static_cast<int>(ex.w2_code) != c2_h) c2_h = -1;
      if (shared_i1 && ei > 0u) {
        if (ex.w1_rot_in != rot0) shared_i1 = false;
        else if (rot0 > 1u) {
          if (ex.w1_isign_shard >= eng.shards.size()) shared_i1 = false;
          else {
            const auto& shi = eng.shards[ex.w1_isign_shard];
            if (ex.w1_isign_off > shi.mmap_len || i1_b > shi.mmap_len - ex.w1_isign_off ||
                std::memcmp(i1_ptr0, static_cast<const std::uint8_t*>(shi.mmap_ptr) + ex.w1_isign_off, i1_b) != 0) {
              shared_i1 = false;
            }
          }
        }
      }
      const std::uint32_t w1_wb = static_cast<std::uint32_t>(w1_tiles * tw1 * 4u);
      const std::uint32_t w2_wb = static_cast<std::uint32_t>(w2_tiles * tw2 * 4u);
      const std::uint32_t o_r1 = static_cast<std::uint32_t>(align64_h(w1_wb));
      const std::uint32_t o_i1 = static_cast<std::uint32_t>(o_r1 + align64_h(r1_b));
      const std::uint32_t o_o1 = static_cast<std::uint32_t>(o_i1 + align64_h(i1_b));
      const std::uint32_t o_w2 = static_cast<std::uint32_t>(o_o1 + align64_h(o1_b));
      const std::uint32_t o_r2 = static_cast<std::uint32_t>(o_w2 + align64_h(w2_wb));
      const std::uint32_t o_i2 = static_cast<std::uint32_t>(o_r2 + align64_h(r2_b));
      const std::uint32_t o_o2 = static_cast<std::uint32_t>(o_i2 + align64_h(i2_b));
      const std::uint32_t slot_b = static_cast<std::uint32_t>(o_o2 + align64_h(o2_b));
      HyprexExpertSpec sp{};
      sp.n_sub = 8u;
      sp.slot_bytes = slot_b;
      sp.meta0 = static_cast<std::uint32_t>(ex.w1_code) | (static_cast<std::uint32_t>(ex.w1_rot_in) << 16u);
      sp.meta1 = static_cast<std::uint32_t>(ex.w2_code) | (static_cast<std::uint32_t>(ex.w2_rot_in) << 16u);
      sp.subs[0] = HyprexSubTensor{ex.w1_words_shard, ex.w1_words_off, w1_wb, 0u};
      sp.subs[1] = HyprexSubTensor{ex.w1_rscale_shard, ex.w1_rscale_off, r1_b, o_r1};
      sp.subs[2] = HyprexSubTensor{ex.w1_isign_shard, ex.w1_isign_off, i1_b, o_i1};
      sp.subs[3] = HyprexSubTensor{ex.w1_osign_shard, ex.w1_osign_off, o1_b, o_o1};
      sp.subs[4] = HyprexSubTensor{ex.w2_words_shard, ex.w2_words_off, w2_wb, o_w2};
      sp.subs[5] = HyprexSubTensor{ex.w2_rscale_shard, ex.w2_rscale_off, r2_b, o_r2};
      sp.subs[6] = HyprexSubTensor{ex.w2_isign_shard, ex.w2_isign_off, i2_b, o_i2};
      sp.subs[7] = HyprexSubTensor{ex.w2_osign_shard, ex.w2_osign_off, o2_b, o_o2};
      specs_out.push_back(sp);
    }
    gb.fitq_w1_code = c1_h;
    gb.fitq_w2_code = c2_h;
    gb.fitq_shared_w1_isign = shared_i1;
    (void)m5_fitq_base_psos();
    const int pre_m = OxilContext::instance().caps().has_metal4_nax ? 4 : 1;
    for (int m : {0, pre_m, 2}) {
      (void)m5_fitq_exec_psos(c1_h, m);
      if (c2_h != c1_h) (void)m5_fitq_exec_psos(c2_h, m);
    }
    OxilContext::instance().flush_binary_archive();
  } else if (bd.expert_format == kM5ExpertAffine) {
    ptr_entry_bytes = 56u;  // GpuAffine { 6*u64 + 2*u32 }
    const std::uint32_t m1 = bd.expert_meta & 0xFFFFu;
    const std::uint32_t m2 = bd.expert_meta >> 16u;
    const std::uint32_t w1_b = static_cast<std::uint32_t>(inter * (lat * (m1 & 15u) / 8u));
    const std::uint32_t sb1 = static_cast<std::uint32_t>(inter * (lat >> ((m1 >> 4u) & 15u)) * 2u);
    const std::uint32_t w2_b = static_cast<std::uint32_t>(lat * (inter * (m2 & 15u) / 8u));
    const std::uint32_t sb2 = static_cast<std::uint32_t>(lat * (inter >> ((m2 >> 4u) & 15u)) * 2u);
    const std::uint32_t o1 = static_cast<std::uint32_t>(align64_h(w1_b));
    const std::uint32_t o2 = static_cast<std::uint32_t>(o1 + align64_h(sb1));
    const std::uint32_t o3 = static_cast<std::uint32_t>(o2 + align64_h(sb1));
    const std::uint32_t o4 = static_cast<std::uint32_t>(o3 + align64_h(w2_b));
    const std::uint32_t o5 = static_cast<std::uint32_t>(o4 + align64_h(sb2));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o5 + align64_h(sb2));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 6u;
      sp.slot_bytes = slot_b;
      sp.meta0 = m1;
      sp.meta1 = m2;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1_b, 0u};
      sp.subs[1] = HyprexSubTensor{ex.s1_shard, ex.s1_off, sb1, o1};
      sp.subs[2] = HyprexSubTensor{ex.b1_shard, ex.b1_off, sb1, o2};
      sp.subs[3] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2_b, o3};
      sp.subs[4] = HyprexSubTensor{ex.s2_shard, ex.s2_off, sb2, o4};
      sp.subs[5] = HyprexSubTensor{ex.b2_shard, ex.b2_off, sb2, o5};
      specs_out.push_back(sp);
    }
  } else {
    throw std::runtime_error("oxil-hyprex: unsupported expert_format");
  }

  const std::size_t tbl_bytes = std::size_t(eng.moe_num_experts) * ptr_entry_bytes;
  id<MTLBuffer> ptrs_buf = [dev newBufferWithLength:tbl_bytes options:MTLResourceStorageModeShared];
  if (!ptrs_buf) {
    throw std::runtime_error("oxil-hyprex: tiered expert_ptrs_buf alloc failed");
  }
  std::memset(ptrs_buf.contents, 0, tbl_bytes);
  eng.owned_weight_bytes += tbl_bytes;
  gb.hyprex_layer_idx = static_cast<std::int32_t>(tiered_layer_idx);
  gb.stream_experts_ondemand = true;
  return ptrs_buf;
}

void m5_hyprex_finalize_arena(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5EngineInitDesc& init,
    const M5HyprexPlan& plan,
    std::vector<HyprexExpertSpec> specs,
    const std::vector<id<MTLBuffer>>& fixed_and_pinned_bufs) {
  std::vector<id<MTLBuffer>> dedup = fixed_and_pinned_bufs;
  m5_dedup_bufs(dedup);
  std::uint64_t fixed_plus_pinned = 0ULL;
  for (id<MTLBuffer> b : dedup) fixed_plus_pinned += static_cast<std::uint64_t>(b.length);

  std::uint64_t arena_budget = (plan.total_budget_bytes > fixed_plus_pinned)
      ? (plan.total_budget_bytes - fixed_plus_pinned)
      : 0ULL;
  if (plan.has_arena_slots_override && !specs.empty()) {
    std::uint64_t max_slot = 0ULL;
    for (const auto& sp : specs) max_slot = std::max<std::uint64_t>(max_slot, sp.slot_bytes);
    arena_budget = std::uint64_t(plan.arena_slots_override) * align64_h(max_slot);
  }

  std::vector<std::string> paths;
  paths.reserve(init.shard_paths.size());
  for (const auto& sp : init.shard_paths) {
    paths.emplace_back(sp.data(), sp.size());
  }

  eng.hyprex = std::make_unique<HyprexArena>(
      dev, paths, plan.tiered_moe_layers, eng.moe_num_experts,
      std::move(specs), arena_budget, plan.pinned_moe_layers,
      plan.max_slab_bytes_override);

  const auto st = eng.hyprex->stats();
  eng.owned_weight_bytes += st.arena_bytes;
  if (st.arena_slots == 0u) {
    std::fprintf(
        stderr,
        "[oxil-hyprex] WARNING: arena_slots=0 (fixed+pinned=%.2f GiB >= budget=%.2f GiB); "
        "all tiered expert loads will stream through PrefillBypass!\n",
        double(fixed_plus_pinned) / double(1ULL << 30),
        double(plan.total_budget_bytes) / double(1ULL << 30));
  }
  std::fprintf(
      stderr,
      "[oxil-hyprex] active: pinned=%u/%u MoE layers (fixed+pinned=%.2f GiB), "
      "tiered=%u layers, arena=%u/%u experts (%.2f GiB in %zu slabs, F_NOCACHE QD=8)\n",
      st.pinned_layers,
      plan.total_moe_layers,
      double(fixed_plus_pinned) / double(1ULL << 30),
      st.tiered_layers,
      st.arena_slots,
      st.total_tiered_experts,
      double(st.arena_bytes) / double(1ULL << 30),
      eng.hyprex->slab_count());
}

M5HyprexStats oxil_metal_m5_hyprex_stats(std::uint64_t handle) {
  HyprexStatsSnapshot st{};
  std::uint64_t resident_b = 0u;
  if (!m5_read_hyprex_stats_lockfree(handle, st, resident_b)) {
    return M5HyprexStats{};
  }
  return M5HyprexStats{
      .active = st.active,
      .pinned_layers = st.pinned_layers,
      .tiered_layers = st.tiered_layers,
      .arena_slots = st.arena_slots,
      .total_tiered_experts = st.total_tiered_experts,
      .arena_bytes = st.arena_bytes,
      .bypass_bytes = st.bypass_bytes,
      .resident_weight_bytes = resident_b,
      .hits = st.hits,
      .misses = st.misses,
      .prefill_bypass_loads = st.prefill_bypass_loads,
      .ssd_read_bytes = st.ssd_read_bytes,
      .ssd_read_ms = st.ssd_read_ms,
  };
}

}  // namespace oxil::metal
