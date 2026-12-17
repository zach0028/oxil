#import "oxil_qwen4.hpp"
#import "shaders/qwen4_gdn.hpp"
#import "shaders/qwen4_hc_fused.hpp"
#import "shaders/qwen4_hc_ple.hpp"
#import "shaders/qwen4_moe.hpp"
#import "shaders/qwen4_qsa_attn.hpp"
#import "shaders/qwen4_qsa_prep.hpp"
#import "shaders/qwen4_qsa_select.hpp"

#include <string>
#include <unordered_map>

namespace oxil::metal {

namespace {

inline std::uint64_t hash_pso_tag(const char* fn, std::uint64_t salt) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ salt;
  for (const char* p = fn; *p; ++p) {
    h ^= static_cast<std::uint8_t>(*p);
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

id<MTLComputePipelineState> get_q4_hc_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x11ULL : 0x10ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4hc17_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_hc_ple_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_hc_fused_pso(
    const char* fn, bool act_is_f16, std::uint32_t bd, std::uint32_t gd,
    std::uint32_t bu, std::uint32_t gu, bool is_l16) {
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL)
      | (is_l16 ? 2ULL : 0ULL)
      | (static_cast<std::uint64_t>(bd) << 4u)
      | (static_cast<std::uint64_t>(gd) << 12u)
      | (static_cast<std::uint64_t>(bu) << 24u)
      | (static_cast<std::uint64_t>(gu) << 32u)
      | 0x6000000000000000ULL;
  const std::uint64_t h = hash_pso_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4hcf19_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
      + (is_l16 ? "_l16" : "")
      + "_d" + std::to_string(bd) + "_" + std::to_string(gd)
      + "_u" + std::to_string(bu) + "_" + std::to_string(gu);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_hc_fused_source(
        bf16, act_is_f16, static_cast<int>(bd), static_cast<int>(gd),
        static_cast<int>(bu), static_cast<int>(gu), is_l16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_gdn_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x21ULL : 0x20ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4gdn19_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_gdn_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_qsa_prep_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x31ULL : 0x30ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4qp17_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_qsa_prep_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_qsa_select_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x33ULL : 0x32ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4qs19_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_qsa_select_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_qsa_attn_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x41ULL : 0x40ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4qa20_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_qsa_attn_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_moe_pso(
    const char* fn, bool act_is_f16, std::uint32_t br, std::uint32_t gr,
    std::uint32_t bs, std::uint32_t gs) {
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL)
      | (static_cast<std::uint64_t>(br) << 4u)
      | (static_cast<std::uint64_t>(gr) << 12u)
      | (static_cast<std::uint64_t>(bs) << 24u)
      | (static_cast<std::uint64_t>(gs) << 32u)
      | 0x5000000000000000ULL;
  const std::uint64_t h = hash_pso_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4moe20_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
      + "_r" + std::to_string(br) + "_" + std::to_string(gr)
      + "_s" + std::to_string(bs) + "_" + std::to_string(gs);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_moe_source(
        bf16, act_is_f16, static_cast<int>(br), static_cast<int>(gr),
        static_cast<int>(bs), static_cast<int>(gs));
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

}  // namespace oxil::metal
