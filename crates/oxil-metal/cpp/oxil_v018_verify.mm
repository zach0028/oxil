#import "oxil_qwen4.hpp"
#import "oxil_context.hpp"
#import "oxil_qgemm.hpp"
#import "shaders/qgemm_m3.hpp"
#import "shaders/qgemm_m3_skinny.hpp"
#import "shaders/qgemm_m4_nax.hpp"
#import "shaders/qwen4_gdn.hpp"
#import "shaders/qwen4_hc_fused.hpp"
#import "shaders/qwen4_hc_ple.hpp"
#import "shaders/qwen4_moe.hpp"
#import "shaders/qwen4_qsa_attn.hpp"
#import "shaders/qwen4_qsa_prep.hpp"
#import "shaders/qwen4_qsa_select.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline std::uint16_t f32_to_bf16_v(float v) noexcept {
  if (std::isnan(v)) return 0x7FC0u;
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}

inline float bf16_to_f32_v(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}

inline float bf16_round(float v) noexcept { return bf16_to_f32_v(f32_to_bf16_v(v)); }

inline float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

struct VerifyRng {
  std::uint64_t s = 0x018A55E7C0FFEE11ULL;
  float next_f() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((s >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
  std::uint8_t next_u8() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>(s >> 56);
  }
};

void compile_msl_library(id<MTLDevice> dev, const std::string& src, const char* tag, std::uint32_t lv) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (lv >= 40u) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
    } else {
      return;
    }
#else
    return;
#endif
  } else if (lv >= 32u) {
    opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + 2);
  } else {
    opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + 1);
  }
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeFast;
  }
#endif
  NSError* err = nil;
  NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
  id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
  if (!lib) {
    std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
    throw std::runtime_error(std::string("MSL compile failed (") + tag + "): " + msg);
  }
}

void verify_apple9_apple10_shader_compilation(id<MTLDevice> dev) {
  // Compile EVERY v0.1.8 shader for Apple9 (`use_bf16_hw = true`, MSL 3.2) and Apple10 (Metal 4 NAX)!
  for (int bits : {3, 4, 5, 6, 8}) {
    compile_msl_library(dev, build_qgemm_m3_source(true, bits, 64, false), "qgemm_m3_a9_l8", 32u);
    compile_msl_library(dev, build_qgemm_m3_source(true, bits, 64, true), "qgemm_m3_a9_l16", 32u);
    if (bits != 6) {
      compile_msl_library(dev, build_qgemm_skinny_source(true, bits, 64, 4, 64, 2), "skinny_a9_m4", 32u);
      compile_msl_library(dev, build_qgemm_skinny_source(true, bits, 64, 8, 128, 2), "skinny_a9_m8", 32u);
    }
  }
  for (int mc : {1, 4, 8}) {
    compile_msl_library(dev, build_dense_skinny_router_source(true, mc), "router_a9", 32u);
  }
  for (bool f16 : {false, true}) {
    compile_msl_library(dev, build_qwen4_hc_ple_source(true, f16), "hc_ple_a9", 32u);
    compile_msl_library(dev, build_qwen4_hc_fused_source(true, f16, 4, 64, 4, 64), "hc_fused_q4_a9", 32u);
    compile_msl_library(dev, build_qwen4_hc_fused_source(true, f16, 8, 64, 8, 64), "hc_fused_q8_a9", 32u);
    compile_msl_library(dev, build_qwen4_gdn_source(true, f16), "gdn_a9", 32u);
    compile_msl_library(dev, build_qwen4_qsa_prep_source(true, f16), "qsa_prep_a9", 32u);
    compile_msl_library(dev, build_qwen4_qsa_select_source(true, f16), "qsa_select_a9", 32u);
    compile_msl_library(dev, build_qwen4_qsa_attn_source(true, f16), "qsa_attn_a9", 32u);
    compile_msl_library(dev, build_qwen4_moe_source(true, f16, 4, 64, 4, 64), "moe_q4_a9", 32u);
    compile_msl_library(dev, build_qwen4_moe_source(true, f16, 3, 64, 8, 128), "moe_q38_a9", 32u);
  }
  // Metal 4 NAX shader compilation (Apple10 / M5) on macOS 26+.
  compile_msl_library(dev, std::string(kQgemmM4NaxSource), "qgemm_m4_nax_a10", 40u);
}

void verify_dense_skinny_router(id<MTLDevice> dev) {
  VerifyRng rng;
  constexpr std::uint32_t K = 2048u;
  for (std::uint32_t N : {256u, 257u}) {
    for (std::uint32_t M : {1u, 4u, 8u}) {
      const std::uint64_t x_b = static_cast<std::uint64_t>(M) * K * 2ULL;
      const std::uint64_t w_b = static_cast<std::uint64_t>(N) * K * 2ULL;
      const std::uint64_t y_b = static_cast<std::uint64_t>(M) * N * 2ULL;
      const std::uint64_t ox = 0ULL;
      const std::uint64_t ow = (ox + x_b + 255ULL) & ~255ULL;
      const std::uint64_t oy = (ow + w_b + 255ULL) & ~255ULL;
      OxilArena arena(dev, 65536ULL, oy + y_b + 256ULL);
      auto* xp = static_cast<std::uint16_t*>(arena.shared_ptr(ox));
      auto* wp = static_cast<std::uint16_t*>(arena.shared_ptr(ow));
      auto* yp = static_cast<std::uint16_t*>(arena.shared_ptr(oy));
      for (std::uint32_t i = 0; i < M * K; ++i) {
        xp[i] = f32_to_bf16_v((i % K == 13u) ? (rng.next_f() * 200.0f) : (rng.next_f() * 1.5f));
      }
      for (std::uint32_t i = 0; i < N * K; ++i) wp[i] = f32_to_bf16_v(rng.next_f() * 0.05f);
      std::memset(yp, 0, y_b);

      OxilCommandStream stream(false);
      stream.begin();
      QgemmParams params{M, N, K, 64u, 16u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      encode_dense_skinny_router(
          stream, arena.shared_ref(ox, x_b), arena.shared_ref(ow, w_b), arena.shared_ref(oy, y_b), params);
      stream.commit_and_wait();

      double dsq = 0.0, rsq = 0.0;
      for (std::uint32_t r = 0; r < M; ++r) {
        for (std::uint32_t c = 0; c < N; ++c) {
          double acc = 0.0;
          for (std::uint32_t j = 0; j < K; ++j) {
            acc += static_cast<double>(bf16_to_f32_v(xp[r * K + j]))
                 * static_cast<double>(bf16_to_f32_v(wp[c * K + j]));
          }
          const double d = static_cast<double>(bf16_to_f32_v(yp[r * N + c])) - acc;
          dsq += d * d;
          rsq += acc * acc;
        }
      }
      const double rel = std::sqrt(dsq) / (std::sqrt(rsq) + 1e-12);
      if (rel >= 3e-3) {
        throw std::runtime_error(
            "oxil_dense_skinny_router parity failed (M=" + std::to_string(M) + " N=" + std::to_string(N)
            + "): rel=" + std::to_string(rel));
      }
    }
  }
}

void verify_fused_hc_h2048_mma(id<MTLDevice> dev) {
  VerifyRng rng;
  constexpr std::uint32_t H = 2048u, HC = 4u, K = HC * H, R = 256u, PR = 260u, GS = 64u;
  constexpr float EPS = 1e-6f;
  for (std::uint32_t L : {4u, 8u}) {
    const std::uint64_t b_hy = static_cast<std::uint64_t>(L) * K * 2ULL;
    const std::uint64_t b_br = static_cast<std::uint64_t>(L) * H * 2ULL;
    const std::uint64_t b_ij = static_cast<std::uint64_t>(L) * HC * 2ULL;
    const std::uint64_t b_nw = static_cast<std::uint64_t>(K) * 2ULL;
    const std::uint64_t b_dw = static_cast<std::uint64_t>(PR) * (K / 2u);
    const std::uint64_t b_ds = static_cast<std::uint64_t>(PR) * (K / GS) * 2ULL;
    const std::uint64_t b_uw = static_cast<std::uint64_t>(K) * (R / 2u);
    const std::uint64_t b_us = static_cast<std::uint64_t>(K) * (R / GS) * 2ULL;
    const std::uint64_t b_pt = 16ULL * L * PR * 4ULL;
    const std::uint64_t b_am = 8ULL * R * 2ULL;
    const std::uint64_t b_au = 8ULL * 4ULL;
    auto align256 = [](std::uint64_t x) { return (x + 255ULL) & ~255ULL; };
    std::uint64_t off = 0ULL;
    const auto o_hin = off; off = align256(off + b_hy);
    const auto o_pbr = off; off = align256(off + b_br);
    const auto o_pij = off; off = align256(off + b_ij);
    const auto o_nw  = off; off = align256(off + b_nw);
    const auto o_dw  = off; off = align256(off + b_dw);
    const auto o_ds  = off; off = align256(off + b_ds);
    const auto o_db  = off; off = align256(off + b_ds);
    const auto o_uw  = off; off = align256(off + b_uw);
    const auto o_us  = off; off = align256(off + b_us);
    const auto o_ub  = off; off = align256(off + b_us);
    const auto o_hou = off; off = align256(off + b_hy);
    const auto o_hnm = off; off = align256(off + b_hy);
    const auto o_pts = off; off = align256(off + b_pt);
    const auto o_amm = off; off = align256(off + b_am);
    const auto o_aus = off; off = align256(off + b_au);
    const auto o_ijo = off; off = align256(off + b_ij);
    const auto o_mix = off; off = align256(off + b_br);
    const auto o_tap = off; off = align256(off + b_br);
    OxilArena arena(dev, 65536ULL, off + 1024ULL);

    auto* hin = static_cast<std::uint16_t*>(arena.shared_ptr(o_hin));
    auto* pbr = static_cast<std::uint16_t*>(arena.shared_ptr(o_pbr));
    auto* pij = static_cast<std::uint16_t*>(arena.shared_ptr(o_pij));
    auto* nw  = static_cast<std::uint16_t*>(arena.shared_ptr(o_nw));
    auto* dw  = static_cast<std::uint8_t*>(arena.shared_ptr(o_dw));
    auto* ds  = static_cast<std::uint16_t*>(arena.shared_ptr(o_ds));
    auto* db  = static_cast<std::uint16_t*>(arena.shared_ptr(o_db));
    auto* uw  = static_cast<std::uint8_t*>(arena.shared_ptr(o_uw));
    auto* us  = static_cast<std::uint16_t*>(arena.shared_ptr(o_us));
    auto* ub  = static_cast<std::uint16_t*>(arena.shared_ptr(o_ub));
    for (std::uint64_t i = 0; i < L * K; ++i) hin[i] = f32_to_bf16_v(rng.next_f() * 1.2f);
    for (std::uint64_t i = 0; i < L * H; ++i) pbr[i] = f32_to_bf16_v(rng.next_f() * 0.5f);
    for (std::uint64_t i = 0; i < L * HC; ++i) pij[i] = f32_to_bf16_v(0.5f + 0.5f * rng.next_f());
    for (std::uint64_t i = 0; i < K; ++i) nw[i] = f32_to_bf16_v(rng.next_f() * 0.2f);
    for (std::uint64_t i = 0; i < b_dw; ++i) dw[i] = rng.next_u8();
    for (std::uint64_t i = 0; i < PR * (K / GS); ++i) {
      ds[i] = f32_to_bf16_v(0.001f + 0.008f * std::abs(rng.next_f()));
      db[i] = f32_to_bf16_v(rng.next_f() * 0.02f);
    }
    for (std::uint64_t i = 0; i < b_uw; ++i) uw[i] = rng.next_u8();
    for (std::uint64_t i = 0; i < K * (R / GS); ++i) {
      us[i] = f32_to_bf16_v(0.001f + 0.01f * std::abs(rng.next_f()));
      ub[i] = f32_to_bf16_v(rng.next_f() * 0.02f);
    }

    struct Q4HcNormP {
      std::uint32_t L, H, HC, norm_groups, has_pending, emit_updated;
      float eps;
      std::uint32_t capture_slot;
    };
    struct Q4HcFusedP {
      std::uint32_t L, H, norm_groups, has_pending, emit_updated, has_inj, d_f16, u_f16;
      std::int32_t tap_slot;
      std::uint32_t total_taps, tap_mode;
      float eps;
    };
    Q4HcNormP np{L, H, HC, HC, 1u, 1u, EPS, 0xFFFFFFFFu};
    Q4HcFusedP fp{L, H, HC, 1u, 1u, 1u, 0u, 0u, 0, 1u, 0u, EPS};

    OxilCommandStream stream(false);
    stream.begin();
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_norm", false));
    stream.set_buffer(arena.shared_ref(o_hin, b_hy), 0);
    stream.set_buffer(arena.shared_ref(o_pbr, b_br), 1);
    stream.set_buffer(arena.shared_ref(o_pij, b_ij), 2);
    stream.set_buffer(arena.shared_ref(o_nw, b_nw), 3);
    stream.set_buffer(arena.shared_ref(o_hou, b_hy), 4);
    stream.set_buffer(arena.shared_ref(o_hnm, b_hy), 5);
    stream.set_buffer(arena.shared_ref(o_tap, b_br), 6);
    stream.set_bytes(&np, sizeof(np), 7);
    stream.dispatch(MTLSizeMake(1, L * HC, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_down_splitk_mma", false, 4u, GS, 4u, GS));
    stream.set_buffer(arena.shared_ref(o_hnm, b_hy), 0);
    stream.set_buffer(arena.shared_ref(o_dw, b_dw), 1);
    stream.set_buffer(arena.shared_ref(o_ds, b_ds), 2);
    stream.set_buffer(arena.shared_ref(o_db, b_ds), 3);
    stream.set_buffer(arena.shared_ref(o_pts, b_pt), 4);
    stream.set_bytes(&fp, sizeof(fp), 5);
    stream.dispatch(MTLSizeMake(1, (PR + 31u) / 32u, 16), MTLSizeMake(128, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_reduce_silu_mma", false, 4u, GS, 4u, GS));
    stream.set_buffer(arena.shared_ref(o_pts, b_pt), 0);
    stream.set_buffer(arena.shared_ref(o_amm, b_am), 1);
    stream.set_buffer(arena.shared_ref(o_aus, b_au), 2);
    stream.set_buffer(arena.shared_ref(o_ijo, b_ij), 3);
    stream.set_bytes(&fp, sizeof(fp), 4);
    stream.dispatch(MTLSizeMake(1, 8, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_up_mix_mma", false, 4u, GS, 4u, GS));
    stream.set_buffer(arena.shared_ref(o_amm, b_am), 0);
    stream.set_buffer(arena.shared_ref(o_aus, b_au), 1);
    stream.set_buffer(arena.shared_ref(o_uw, b_uw), 2);
    stream.set_buffer(arena.shared_ref(o_us, b_us), 3);
    stream.set_buffer(arena.shared_ref(o_ub, b_us), 4);
    stream.set_buffer(arena.shared_ref(o_hnm, b_hy), 5);
    stream.set_buffer(arena.shared_ref(o_hou, b_hy), 6);
    stream.set_buffer(arena.shared_ref(o_mix, b_br), 7);
    stream.set_buffer(arena.shared_ref(o_tap, b_br), 8);
    stream.set_bytes(&fp, sizeof(fp), 9);
    stream.dispatch(MTLSizeMake(1, H / 16u, 1), MTLSizeMake(64, 1, 1));
    stream.commit_and_wait();

    // CPU reference for H=2048 inject_norm + down_proj + silu/inj + up_proj + mix.
    std::vector<float> hnm_ref(L * K, 0.0f);
    for (std::uint32_t tk = 0; tk < L; ++tk) {
      for (std::uint32_t s = 0; s < HC; ++s) {
        const float gs = bf16_to_f32_v(pij[tk * HC + s]);
        double ss = 0.0;
        std::vector<float> u(H);
        for (std::uint32_t c = 0; c < H; ++c) {
          const float pr = bf16_round(bf16_to_f32_v(pbr[tk * H + c]) * gs);
          u[c] = bf16_round(bf16_to_f32_v(hin[tk * K + s * H + c]) + pr);
          ss += static_cast<double>(u[c]) * static_cast<double>(u[c]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(H)) + EPS);
        for (std::uint32_t c = 0; c < H; ++c) {
          hnm_ref[tk * K + s * H + c] = bf16_round(u[c] * inv * (1.0f + bf16_to_f32_v(nw[s * H + c])));
        }
      }
    }
    std::vector<float> act_ref(L * R, 0.0f);
    std::vector<float> inj_ref(L * HC, 0.0f);
    for (std::uint32_t tk = 0; tk < L; ++tk) {
      for (std::uint32_t r = 0; r < PR; ++r) {
        double acc = 0.0;
        const std::uint8_t* wr = dw + size_t(r) * (K / 2u);
        for (std::uint32_t j = 0; j < K; ++j) {
          const std::uint32_t q = (wr[j >> 1u] >> ((j & 1u) * 4u)) & 0xFu;
          const std::uint32_t g = j / GS;
          const float wv = float(q) * bf16_to_f32_v(ds[r * (K / GS) + g]) + bf16_to_f32_v(db[r * (K / GS) + g]);
          acc += static_cast<double>(hnm_ref[tk * K + j]) * static_cast<double>(wv);
        }
        const float v = bf16_round(bf16_round(static_cast<float>(acc)) * 0.25f);
        const float sig = bf16_round(sigmoid_f32(v));
        if (r < R) act_ref[tk * R + r] = bf16_round(v * sig);
        else inj_ref[tk * HC + (r - R)] = bf16_round(2.0f * sig);
      }
    }
    const auto* ijo = static_cast<const std::uint16_t*>(arena.shared_ptr(o_ijo));
    const auto* mix = static_cast<const std::uint16_t*>(arena.shared_ptr(o_mix));
    double d_ij = 0.0, r_ij = 0.0, d_mx = 0.0, r_mx = 0.0;
    for (std::uint32_t i = 0; i < L * HC; ++i) {
      const double d = static_cast<double>(bf16_to_f32_v(ijo[i]) - inj_ref[i]);
      d_ij += d * d;
      r_ij += static_cast<double>(inj_ref[i]) * static_cast<double>(inj_ref[i]);
    }
    for (std::uint32_t tk = 0; tk < L; ++tk) {
      for (std::uint32_t c = 0; c < H; ++c) {
        float mv = 0.0f;
        for (std::uint32_t s = 0; s < HC; ++s) {
          const std::uint32_t row = s * H + c;
          const std::uint8_t* wr = uw + size_t(row) * (R / 2u);
          double acc = 0.0;
          for (std::uint32_t j = 0; j < R; ++j) {
            const std::uint32_t q = (wr[j >> 1u] >> ((j & 1u) * 4u)) & 0xFu;
            const std::uint32_t g = j / GS;
            const float wv = float(q) * bf16_to_f32_v(us[row * (R / GS) + g]) + bf16_to_f32_v(ub[row * (R / GS) + g]);
            acc += static_cast<double>(act_ref[tk * R + j]) * static_cast<double>(wv);
          }
          const float gate = bf16_round(sigmoid_f32(bf16_round(static_cast<float>(acc))));
          mv += bf16_round(gate * hnm_ref[tk * K + s * H + c]);
        }
        const float ref_m = bf16_round(mv * 0.25f);
        const double d = static_cast<double>(bf16_to_f32_v(mix[tk * H + c]) - ref_m);
        d_mx += d * d;
        r_mx += static_cast<double>(ref_m) * static_cast<double>(ref_m);
      }
    }
    const double rel_ij = std::sqrt(d_ij) / (std::sqrt(r_ij) + 1e-12);
    const double rel_mx = std::sqrt(d_mx) / (std::sqrt(r_mx) + 1e-12);
    if (rel_ij >= 8e-3 || rel_mx >= 8e-3) {
      throw std::runtime_error(
          "fused HC H=2048 MMA parity failed (L=" + std::to_string(L) + "): rel_ij="
          + std::to_string(rel_ij) + " rel_mx=" + std::to_string(rel_mx));
    }
  }
}

void verify_moe_route_pack_256(id<MTLDevice> dev) {
  VerifyRng rng;
  constexpr std::uint32_t NE = 256u, TOPK = 8u, H = 2048u, NI = 512u;
  struct Q4MoeP {
    std::uint32_t L, H, NI, NE, TOPK, has_packed_sg, rt_f16, sh_f16, norm_topk_prob, gu_q4, dn_q4, pad;
  };
  for (std::uint32_t L : {1u, 8u, 16u}) {
    OxilArena arena(dev, 65536ULL, 131072ULL);
    const std::uint64_t o_rl = 0ULL, o_si = 16384ULL, o_sw = 24576ULL;
    const std::uint64_t o_ms = 32768ULL, o_mb = 40960ULL, o_so = 49152ULL, o_ia = 57344ULL;
    auto* rl = static_cast<std::uint16_t*>(arena.shared_ptr(o_rl));
    for (std::uint32_t t = 0; t < L; ++t) {
      for (std::uint32_t e = 0; e <= NE; ++e) rl[t * (NE + 1u) + e] = f32_to_bf16_v(rng.next_f() * 2.0f);
      // Plant an exact top-1 tie between indices 17 and 241 to verify highest-index tie-breaking!
      rl[t * (NE + 1u) + 17u] = f32_to_bf16_v(4.0f);
      rl[t * (NE + 1u) + 241u] = f32_to_bf16_v(4.0f);
    }
    Q4MoeP mp{L, H, NI, NE, TOPK, 1u, 0u, 0u, 1u, 1u, 1u, 0u};
    OxilCommandStream stream(false);
    stream.begin();
    stream.set_pipeline(get_q4_moe_pso("oxil_q4_moe_route_pack_256", false, 4u, 64u, 4u, 64u));
    stream.set_buffer(arena.shared_ref(o_rl, 16384ULL), 0);
    stream.set_buffer(arena.shared_ref(o_rl, 16384ULL), 1);
    stream.set_buffer(arena.shared_ref(o_si, 4096ULL), 2);
    stream.set_buffer(arena.shared_ref(o_sw, 4096ULL), 3);
    stream.set_buffer(arena.shared_ref(o_ms, 4096ULL), 4);
    stream.set_buffer(arena.shared_ref(o_mb, 4096ULL), 5);
    stream.set_buffer(arena.shared_ref(o_so, 4096ULL), 6);
    stream.set_buffer(arena.shared_ref(o_ia, 4096ULL), 7);
    stream.set_bytes(&mp, sizeof(mp), 8);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    stream.commit_and_wait();

    const auto* si = static_cast<const std::uint32_t*>(arena.shared_ptr(o_si));
    const auto* sw = static_cast<const float*>(arena.shared_ptr(o_sw));
    const auto* ms = static_cast<const std::uint32_t*>(arena.shared_ptr(o_ms));
    const auto* mb = static_cast<const std::uint32_t*>(arena.shared_ptr(o_mb));
    const auto* ia = static_cast<const std::uint32_t*>(arena.shared_ptr(o_ia));
    for (std::uint32_t t = 0; t < L; ++t) {
      // Highest-index tie-breaker must rank 241 at k_slot=0 and 17 at k_slot=1!
      const std::uint32_t e0 = si[384u + t * TOPK + 0u];
      const std::uint32_t e1 = si[384u + t * TOPK + 1u];
      if (e0 != 241u || e1 != 17u) {
        throw std::runtime_error(
            "oxil_q4_moe_route_pack_256 tie-break failed (L=" + std::to_string(L) + " t="
            + std::to_string(t) + "): e0=" + std::to_string(e0) + " e1=" + std::to_string(e1));
      }
      float wsum = 0.0f;
      for (std::uint32_t k = 0; k < TOPK; ++k) wsum += sw[si[256u + t * TOPK + k]];
      if (std::abs(wsum - 1.0f) > 2e-2f) {
        throw std::runtime_error("oxil_q4_moe_route_pack_256 norm_topk_prob sum != 1");
      }
    }
    const std::uint32_t u_s = ms[128u * 3u], u_b = mb[47u * 3u];
    if (ia[2] != u_s || ia[5] != u_b || ia[8] != u_s || ia[11] != u_b) {
      throw std::runtime_error("oxil_q4_moe_route_pack_256 indirect_args mismatch");
    }
    std::uint32_t routed_covered = 0u, shared_covered = 0u;
    for (std::uint32_t i = 0; i < u_s; ++i) {
      if (ms[i * 3u] == 0xFFFFFFFFu) shared_covered += ms[i * 3u + 2u];
      else routed_covered += ms[i * 3u + 2u];
    }
    for (std::uint32_t i = 0; i < u_b; ++i) {
      if (mb[i * 3u] == 0xFFFFFFFFu) shared_covered += mb[i * 3u + 2u];
      else routed_covered += mb[i * 3u + 2u];
    }
    if (shared_covered != L || routed_covered != L * TOPK) {
      throw std::runtime_error("oxil_q4_moe_route_pack_256 bucket partition count mismatch");
    }
  }
}

void verify_qsa_select_topk_all_paths(id<MTLDevice> dev) {
  VerifyRng rng;
  struct Q4QsaSelP {
    std::uint32_t L, n_blk, past_len, compress, k_sel, h_idx, d_idx;
    std::uint32_t n_pages_total, valid_pages, page_blk, k_pages;
    float inv_sqrt_d;
  };
  struct Case {
    const char* name;
    std::uint32_t n_blk;
    std::uint32_t k_sel;
    std::uint32_t mode; // 0=normal, 1=distinct_same_bin, 2=tied_zeros_gt2048, 3=low7_mantissa_2pass
    bool do_remap;
  };
  const Case cases[] = {
      {"normal_le512", 200u, 64u, 0u, false},
      {"fallback_gt512", 900u, 600u, 0u, false},
      {"radix_3pass_gt2048", 4096u, 128u, 1u, false},
      {"radix_3pass_tied_zeros", 4096u, 128u, 2u, false},
      {"eq_2pass_low7_mantissa", 512u, 64u, 3u, false},
      {"quest_2lvl_remap", 256u, 64u, 0u, true},
  };
  for (const auto& tc : cases) {
    OxilArena arena(dev, 65536ULL, 131072ULL);
    const std::uint64_t o_sc = 0ULL, o_out = 32768ULL, o_pid = 49152ULL;
    auto* sc = static_cast<float*>(arena.shared_ptr(o_sc));
    auto* pid = static_cast<std::int32_t*>(arena.shared_ptr(o_pid));
    std::vector<float> host_sc(tc.n_blk);
    for (std::uint32_t i = 0; i < tc.n_blk; ++i) {
      float v = 0.0f;
      if (tc.mode == 1u) {
        // 3000 items share the exact same top-11-bit bin (`[1.0, 1.0 + 1/128)`), triggering 3-pass radix!
        v = (i < 3000u) ? (1.0f + static_cast<float>(i) * 1e-6f) : (0.1f + 0.2f * std::abs(rng.next_f()));
      } else if (tc.mode == 2u) {
        // 3000 items tied identically at 0.0f (ReLU zero) + 32 higher items -> verifies deterministic highest-index tie-break!
        v = (i < 32u) ? (2.0f + static_cast<float>(i) * 0.01f) : ((i < 3032u) ? 0.0f : -1.0f);
      } else if (tc.mode == 3u) {
        // Scores differ ONLY in the bottom 7 mantissa bits (2^-23 .. 2^-17) in 2-pass path!
        std::uint32_t bits = 0x3F800000u | ((tc.n_blk - 1u - i) & 0x7Fu);
        std::memcpy(&v, &bits, 4);
      } else {
        v = 0.05f + 5.0f * std::abs(rng.next_f());
      }
      sc[i] = v;
      host_sc[i] = v;
    }
    const std::uint32_t k_pages = tc.do_remap ? 16u : 0u;
    const std::uint32_t page_blk = 16u;
    for (std::uint32_t p = 0; p < k_pages; ++p) pid[p] = static_cast<std::int32_t>(p * 3u + 2u);

    Q4QsaSelP sp{
        1u, tc.n_blk, tc.n_blk * 4u, 4u, tc.k_sel, 4u, 128u,
        64u, 64u, page_blk, k_pages, 1.0f / std::sqrt(128.0f)};
    OxilCommandStream stream(false);
    stream.begin();
    stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", false));
    stream.set_buffer(arena.shared_ref(o_sc, 32768ULL), 0);
    stream.set_buffer(arena.shared_ref(o_out, 16384ULL), 1);
    stream.set_buffer(arena.shared_ref(o_pid, 16384ULL), 2);
    stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
    stream.commit_and_wait();

    const auto* got = static_cast<const std::int32_t*>(arena.shared_ptr(o_out));
    std::vector<std::uint32_t> ord(tc.n_blk);
    std::iota(ord.begin(), ord.end(), 0u);
    std::stable_sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) {
      if (host_sc[a] != host_sc[b]) return host_sc[a] > host_sc[b];
      return a > b;
    });
    std::vector<std::int32_t> exp(tc.k_sel);
    for (std::uint32_t i = 0; i < tc.k_sel; ++i) exp[i] = static_cast<std::int32_t>(ord[i]);
    std::sort(exp.begin(), exp.end());
    if (tc.do_remap) {
      for (auto& id : exp) {
        id = pid[static_cast<std::uint32_t>(id) / page_blk] * static_cast<std::int32_t>(page_blk)
             + static_cast<std::int32_t>(static_cast<std::uint32_t>(id) % page_blk);
      }
    }
    for (std::uint32_t i = 0; i < tc.k_sel; ++i) {
      if (i > 0u && got[i] <= got[i - 1u]) {
        throw std::runtime_error(std::string("oxil_q4_qsa_select_topk not strictly ascending (") + tc.name + ")");
      }
      if (got[i] != exp[i]) {
        throw std::runtime_error(
            std::string("oxil_q4_qsa_select_topk mismatch (") + tc.name + ") at i=" + std::to_string(i)
            + ": got=" + std::to_string(got[i]) + " exp=" + std::to_string(exp[i]));
      }
    }
  }
}

}  // namespace

void oxil_metal_verify_v018_kernels() {
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    if (!dev) throw std::runtime_error("oxil-metal: no Metal device");
    verify_apple9_apple10_shader_compilation(dev);
    verify_dense_skinny_router(dev);
    verify_fused_hc_h2048_mma(dev);
    verify_moe_route_pack_256(dev);
    verify_qsa_select_topk_all_paths(dev);
  }
}

}  // namespace oxil::metal
