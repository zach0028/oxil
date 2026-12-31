#include "bridge.hpp"
#include "oxil_inkling_api.hpp"

#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>
#include <mlx/version.h>

#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

std::uint64_t arr_buf(const mx::array& a) {
  void* p = a.buffer().ptr();
  if (!p) throw std::runtime_error("inkling primitive: null input/output buffer");
  return reinterpret_cast<std::uint64_t>(p);
}

std::uint64_t arr_off(const mx::array& a) {
  return static_cast<std::uint64_t>(a.offset());
}

// MLX buffers are hazard-untracked, and MLX only fences work across command encoders for arrays
// it was told about. Raw `set_buffer` bindings are invisible to it, so register everything here.
void track_arrays(
    mx::metal::CommandEncoder& enc,
    const std::vector<mx::array>& inputs,
    const std::vector<mx::array>& outputs) {
  for (const auto& in : inputs) enc.set_input_array(in, 0);
  for (const auto& out : outputs) enc.register_output_array(out);
}

// Backs a K/V output with `cap` rows per head, of which the first `new_s` are visible. With
// `reuse`, the output shares the old buffer and only the new row gets written.
void prepare_cache_output(mx::array& out, const mx::array& old, bool reuse, std::size_t cap) {
  const std::size_t nkv = static_cast<std::size_t>(out.shape(1));
  const std::size_t rows = static_cast<std::size_t>(out.shape(2));
  const std::size_t dim = static_cast<std::size_t>(out.shape(3));
  const std::size_t head = cap * dim;
  const mx::Strides strides{
      static_cast<std::int64_t>(nkv * head),
      static_cast<std::int64_t>(head),
      static_cast<std::int64_t>(dim),
      1};
  const bool dense = nkv == 1u || cap == rows;
  const mx::array::Flags flags{dense, dense, false};
  const std::size_t span = (nkv - 1u) * head + rows * dim;
  if (reuse) {
    out.copy_shared_buffer(old, strides, flags, span, 0);
    return;
  }
  out.set_data(
      mx::allocator::malloc(nkv * head * mx::size_of(out.dtype())), span, strides, flags, 0);
}

class InklingDirectAttnPrimitive final : public mx::Primitive {
 public:
  InklingDirectAttnPrimitive(
      mx::Stream stream,
      oxil::metal::InklingAttnDesc desc,
      std::uint32_t slot)
      : mx::Primitive(stream), desc_(desc), slot_(slot) {}

  void eval_cpu(
      const std::vector<mx::array>& /*inputs*/,
      std::vector<mx::array>& /*outputs*/) override {
    throw std::runtime_error("inkling direct attention primitive has no CPU implementation");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    if (inputs.size() != 11u || outputs.size() != 3u) {
      throw std::runtime_error("inkling direct attention primitive arity mismatch");
    }
    const bool reuse = desc_.reuse_cache != 0u;
    prepare_cache_output(outputs[0], inputs[9], reuse, desc_.new_cap);
    prepare_cache_output(outputs[1], inputs[10], reuse, desc_.new_cap);
    outputs[2].set_data(mx::allocator::malloc(outputs[2].nbytes()));
    auto& enc = mx::metal::get_command_encoder(stream());
    track_arrays(enc, inputs, outputs);
    oxil::metal::OxilExternalEncoder ext{};
    ext.ctx = &enc;
    ext.set_pipeline = [](void* ctx, void* pso) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.set_compute_pipeline_state(
          reinterpret_cast<MTL::ComputePipelineState*>(pso));
    };
    ext.set_buffer = [](void* ctx, std::uint64_t buf, std::uint64_t offset, std::uint32_t idx) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.set_buffer(reinterpret_cast<const MTL::Buffer*>(buf), static_cast<int>(idx),
                   static_cast<int64_t>(offset));
    };
    ext.set_bytes = [](void* ctx, const void* data, std::size_t len, std::uint32_t idx) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.set_bytes(static_cast<const std::uint8_t*>(data), static_cast<int>(len),
                  static_cast<int>(idx));
    };
    ext.dispatch = [](void* ctx, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                      std::uint32_t tx, std::uint32_t ty, std::uint32_t tz) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.dispatch_threadgroups(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
    };
    ext.barrier = [](void* ctx) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.barrier();
    };
    enc.barrier();
    oxil::metal::InklingAttnDesc d = desc_;
    d.q_buf = arr_buf(inputs[0]);
    d.q_off = arr_off(inputs[0]);
    d.k_buf = arr_buf(inputs[1]);
    d.k_off = arr_off(inputs[1]);
    d.v_buf = arr_buf(inputs[2]);
    d.v_off = arr_off(inputs[2]);
    d.r_buf = arr_buf(inputs[3]);
    d.r_off = arr_off(inputs[3]);
    d.gate_buf = arr_buf(inputs[4]);
    d.gate_off = arr_off(inputs[4]);
    d.sinks_buf = arr_buf(inputs[5]);
    d.sinks_off = arr_off(inputs[5]);
    d.q_scale_buf = arr_buf(inputs[6]);
    d.q_scale_off = arr_off(inputs[6]);
    d.r_scale_buf = arr_buf(inputs[7]);
    d.r_scale_off = arr_off(inputs[7]);
    d.rel_proj_buf = arr_buf(inputs[8]);
    d.rel_proj_off = arr_off(inputs[8]);
    d.old_k_buf = arr_buf(inputs[9]);
    d.old_k_off = arr_off(inputs[9]);
    d.old_v_buf = arr_buf(inputs[10]);
    d.old_v_off = arr_off(inputs[10]);
    d.new_k_buf = arr_buf(outputs[0]);
    d.new_k_off = arr_off(outputs[0]);
    d.new_v_buf = arr_buf(outputs[1]);
    d.new_v_off = arr_off(outputs[1]);
    d.out_buf = arr_buf(outputs[2]);
    d.out_off = arr_off(outputs[2]);
    oxil::metal::oxil_metal_inkling_attn_step_external(d, slot_, ext);
    enc.barrier();
  }

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& /*inputs*/) override {
    return {
        mx::Shape{1, static_cast<int>(desc_.n_kv),
                  static_cast<int>(desc_.new_s),
                  static_cast<int>(desc_.head_dim)},
        mx::Shape{1, static_cast<int>(desc_.n_kv),
                  static_cast<int>(desc_.new_s),
                  static_cast<int>(desc_.head_dim)},
        mx::Shape{1, 1, static_cast<int>(desc_.n_heads * desc_.head_dim)}};
  }

  const char* name() const override { return "InklingDirectAttn"; }

 private:
  oxil::metal::InklingAttnDesc desc_;
  std::uint32_t slot_;
};


constexpr const char* kInklingLmHeadQ4Kernel =
    "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4";

std::uint64_t lmhead_q4_pipeline() {
  static std::mutex mtx;
  static bool checked = false;
  static std::uint64_t pso = 0;
  std::lock_guard<std::mutex> lock(mtx);
  if (!checked) {
    checked = true;
    const char* ver = mx::version();
    const bool version_ok = ver != nullptr && std::string(ver).rfind("0.33.0", 0) == 0;
    if (version_ok) {
      try {
        auto* kernel = mx::metal::device(mx::Device::gpu).get_kernel(kInklingLmHeadQ4Kernel);
        pso = reinterpret_cast<std::uint64_t>(kernel);
      } catch (...) {
        pso = 0;
      }
    }
  }
  return pso;
}

class InklingLmHeadQ4Primitive final : public mx::Primitive {
 public:
  InklingLmHeadQ4Primitive(
      mx::Stream stream,
      oxil::metal::InklingLmHeadQ4Desc desc,
      std::uint64_t pipeline)
      : mx::Primitive(stream), desc_(desc), pipeline_(pipeline) {}

  void eval_cpu(
      const std::vector<mx::array>& /*inputs*/,
      std::vector<mx::array>& /*outputs*/) override {
    throw std::runtime_error("inkling lm_head primitive has no CPU implementation");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    if (inputs.size() != 4u || outputs.size() != 1u) {
      throw std::runtime_error("inkling lm_head primitive arity mismatch");
    }
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc = mx::metal::get_command_encoder(stream());
    track_arrays(enc, inputs, outputs);
    oxil::metal::OxilExternalEncoder ext{};
    ext.ctx = &enc;
    ext.set_pipeline = [](void* ctx, void* pso) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.set_compute_pipeline_state(reinterpret_cast<MTL::ComputePipelineState*>(pso));
    };
    ext.set_buffer = [](void* ctx, std::uint64_t buf, std::uint64_t offset, std::uint32_t idx) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.set_buffer(reinterpret_cast<const MTL::Buffer*>(buf), static_cast<int>(idx),
                   static_cast<int64_t>(offset));
    };
    ext.set_bytes = [](void* ctx, const void* data, std::size_t len, std::uint32_t idx) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.set_bytes(static_cast<const std::uint8_t*>(data), static_cast<int>(len),
                  static_cast<int>(idx));
    };
    ext.dispatch = [](void* ctx, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                      std::uint32_t tx, std::uint32_t ty, std::uint32_t tz) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.dispatch_threadgroups(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
    };
    ext.barrier = [](void* ctx) {
      auto& e = *static_cast<mx::metal::CommandEncoder*>(ctx);
      e.barrier();
    };
    oxil::metal::InklingLmHeadQ4Desc d = desc_;
    d.w_buf = arr_buf(inputs[0]);
    d.w_off = arr_off(inputs[0]);
    d.s_buf = arr_buf(inputs[1]);
    d.s_off = arr_off(inputs[1]);
    d.b_buf = arr_buf(inputs[2]);
    d.b_off = arr_off(inputs[2]);
    d.x_buf = arr_buf(inputs[3]);
    d.x_off = arr_off(inputs[3]);
    d.y_buf = arr_buf(out);
    d.y_off = arr_off(out);
    enc.barrier();
    oxil::metal::oxil_metal_inkling_lmhead_q4_external(d, ext, pipeline_);
    enc.barrier();
  }

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& /*inputs*/) override {
    return {mx::Shape{1, 1, static_cast<int>(desc_.n)}};
  }

  const char* name() const override { return "InklingLmHeadQ4"; }

 private:
  oxil::metal::InklingLmHeadQ4Desc desc_;
  std::uint64_t pipeline_;
};

}  // namespace

std::vector<mx::array> inkling_direct_attn_primitive(
    const oxil::metal::InklingAttnDesc& desc,
    std::uint32_t slot,
    const std::vector<mx::array>& inputs) {
  auto stream = mx::default_stream(mx::Device::gpu);
  auto prim = std::make_shared<InklingDirectAttnPrimitive>(stream, desc, slot);
  auto shapes = prim->output_shapes(inputs);
  return mx::array::make_arrays(
      shapes, {mx::bfloat16, mx::bfloat16, mx::bfloat16}, prim, inputs);
}


bool inkling_lmhead_q4_supported() {
  return lmhead_q4_pipeline() != 0ULL;
}

std::unique_ptr<MlxArray> op_inkling_lmhead_q4_direct(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t n_valid) {
  const std::uint64_t pipeline = lmhead_q4_pipeline();
  if (pipeline == 0ULL) {
    throw std::runtime_error("inkling lm_head q4 direct kernel unavailable for this MLX version");
  }
  const auto& xa = x.inner;
  const auto& wa = w.inner;
  const auto& sa = scales.inner;
  const auto& ba = biases.inner;
  if (xa.dtype() != mx::bfloat16 || sa.dtype() != mx::bfloat16 || ba.dtype() != mx::bfloat16 ||
      wa.dtype() != mx::uint32) {
    throw std::invalid_argument("inkling lm_head q4 direct dtype mismatch");
  }
  if (xa.ndim() != 3 || xa.shape(0) != 1 || xa.shape(1) != 1 || wa.ndim() != 2 ||
      sa.ndim() != 2 || ba.ndim() != 2) {
    throw std::invalid_argument("inkling lm_head q4 direct shape mismatch");
  }
  const int n = wa.shape(0);
  const int k = xa.shape(2);
  if (n <= 0 || n_valid <= 0 || n_valid > n || k <= 0 || k % 256 != 0 ||
      wa.shape(1) != k / 8 ||
      sa.shape(0) != n || sa.shape(1) != k / 64 || ba.shape() != sa.shape()) {
    throw std::invalid_argument("inkling lm_head q4 direct geometry mismatch");
  }
  oxil::metal::InklingLmHeadQ4Desc desc{};
  desc.n = static_cast<std::uint32_t>(n_valid);
  desc.k = static_cast<std::uint32_t>(k);
  desc.bits = 4;
  desc.group_size = 64;
  auto stream = mx::default_stream(mx::Device::gpu);
  auto prim = std::make_shared<InklingLmHeadQ4Primitive>(stream, desc, pipeline);
  std::vector<mx::array> inputs = {wa, sa, ba, xa};
  auto outs = mx::array::make_arrays(
      prim->output_shapes(inputs), {mx::bfloat16}, prim, inputs);
  return std::make_unique<MlxArray>(std::move(outs[0]));
}

}  // namespace oxil::bridge
