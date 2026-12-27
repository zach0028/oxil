#include "oxil_univ_prefill.hpp"
#include "oxil_univ_runtime.hpp"
#include "shaders/mistral5_common.hpp"
#include "shaders/mistral5_nax.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

std::size_t UnivGgmlPrefill::prepare(UnivEngineImpl& eng) {
  const char* flag = std::getenv("OXIL_UNIV_GGML_PREFILL");
  if (!eng.embed_tokens.ggml_type || !flag || std::strcmp(flag, "1") != 0 ||
      ggml_fused_gemm_env_disabled()) return 0;

  auto& ctx = OxilContext::instance();
  if (!ctx.caps().has_metal4_nax || !ctx.caps().has_metal4_queue) return 0;
  id<MTLDevice> dev = ctx.device();
  auto p = std::make_unique<UnivGgmlPrefill>();
  const auto src = build_mistral5_preamble() + R"(
struct UnivNaxParams { uint T, N, K, stride; };
inline void m5_nax_store_out(device uint8_t* y, uint r, uint c, float v, constant UnivNaxParams& p) {
  reinterpret_cast<device ushort*>(y)[ulong(r) * p.stride + c] = m5_bf16_st(v);
}
kernel void univ_prefill_half_x(const device ushort4* x [[buffer(0)]],
                                device half4* dst [[buffer(1)]],
                                constant uint& count [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
  if (i < count) dst[i] = half4(metal::clamp(m5_bf16x4_ld(x[i]), -65504.0f, 65504.0f));
}
)" + kMistral5NaxSource + R"(
kernel void univ_prefill_half_nax(device half* x [[buffer(0)]], device half* w [[buffer(1)]],
                                  device uint8_t* y [[buffer(2)]], constant UnivNaxParams& p [[buffer(3)]],
                                  uint2 tgp [[threadgroup_position_in_grid]]) {
  m5_bf16_gemm_nax_impl<64>(x, w, y, p, tgp);
}
)";
  try {
    p->convert_x = ctx.get_pipeline("univ_prefill_half_x_v1", src.c_str(), "univ_prefill_half_x", 40u);
    p->psos.ggml.f16_tile_nax = ctx.get_pipeline(
        "univ_prefill_half_nax_v1", src.c_str(), "univ_prefill_half_nax", 40u);
  } catch (const std::runtime_error& e) {
    std::fprintf(stderr, "[oxil-metal] FP16 NAX prefill unavailable, using baseline: %s\n", e.what());
    return 0;
  }
  if (p->convert_x.maxTotalThreadsPerThreadgroup < 256u ||
      p->psos.ggml.f16_tile_nax.maxTotalThreadsPerThreadgroup < 128u) return 0;
  constexpr std::size_t x_bytes = 512u * 33280u * sizeof(std::uint16_t);
  p->weights = [dev newBufferWithLength:kGgmlTileWBytes options:MTLResourceStorageModePrivate];
  p->output = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModePrivate];
  if (!p->weights || !p->output) return 0;

  eng.ggml_prefill = std::move(p);
  return kGgmlTileWBytes + x_bytes;
}

void UnivGgmlPrefill::bind(UnivEngineImpl& eng) {
  if (!eng.stream->using_metal4()) return;
  owner = eng.stream.get();
  for (auto& l : eng.layers) {
    l.q_proj.prefill = l.k_proj.prefill = l.v_proj.prefill = this;
    l.attn_gate_proj.prefill = l.o_proj.prefill = this;
    l.gate_proj.prefill = l.up_proj.prefill = l.down_proj.prefill = this;
  }
  eng.dflash.fc.prefill = this;
  for (auto& l : eng.dflash.layers) l.k_proj.prefill = l.v_proj.prefill = this;
}

}  // namespace oxil::metal
