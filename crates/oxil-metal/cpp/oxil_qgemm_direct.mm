// Direct packed-weight NAX QGEMM. Gate 0 ships the contract only; P20 adds the kernels.
// Also hosts the zero-copy raw dispatch entry points and their residency/validation helpers.

#import "oxil_qgemm.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <stdexcept>

namespace oxil::metal {

void validate_qgemm_args(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) {
  if (m == 0 || m > 1024 || n == 0 || k == 0 || (k % 64u) != 0) {
    throw std::invalid_argument("oxil-metal qgemm requires 1<=M<=1024, N>0, K%64==0");
  }
  if (!(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) {
    throw std::invalid_argument("oxil-metal qgemm requires bits in {2,3,4,5,6,8}");
  }
  if (!(gs == 32 || gs == 64 || gs == 128) || (k % gs) != 0u) {
    throw std::invalid_argument("oxil-metal qgemm requires group_size in {32,64,128} dividing K");
  }
}

id attach_ephemeral_residency_m4(
    OxilCommandStream& stream,
    const OxilArena& a0,
    const OxilArena* a1,
    std::initializer_list<std::uint64_t> extra_bufs) {
#if OXIL_HAS_METAL32_SDK
  if (!stream.using_metal4()) return nil;
  if (@available(macOS 15.0, *)) {
    MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
    desc.label = @"oxil.metal.qgemm.transient";
    desc.initialCapacity = 16;
    NSError* err = nil;
    id<MTLResidencySet> set = [OxilContext::instance().device()
        newResidencySetWithDescriptor:desc error:&err];
    if (!set) {
      throw std::runtime_error("oxil-metal: failed to create Metal 4 ephemeral residency set");
    }
    auto add_buf = [&](id<MTLBuffer> b) {
      if (!b) return;
      [set addAllocation:(b.heap != nil) ? static_cast<id<MTLAllocation>>(b.heap) : static_cast<id<MTLAllocation>>(b)];
    };
    add_buf(a0.private_buf()); add_buf(a0.shared_buf());
    if (a1) { add_buf(a1->private_buf()); add_buf(a1->shared_buf()); }
    stream.add_internal_residency(set);
    for (std::uint64_t raw : extra_bufs) {
      if (raw != 0ULL) add_buf((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
    }
    [set commit];
    stream.use_residency_set(set);
    return set;
  }
  return nil;
#else
  (void)stream; (void)a0; (void)a1; (void)extra_bufs;
  return nil;
#endif
}

void oxil_metal_qgemm_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint64_t y_buf, std::uint64_t y_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start,
    bool prefer_metal4) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (x_buf == 0 || w_buf == 0 || s_buf == 0 || b_buf == 0 || y_buf == 0) {
    throw std::invalid_argument("oxil_metal_qgemm_raw requires non-null buffers");
  }
  if ((w_off % 16ULL) != 0ULL || (x_off % 8ULL) != 0ULL) {
    throw std::invalid_argument("oxil_metal_qgemm_raw requires 16B weight and 8B input alignment");
  }
  @autoreleasepool {
    const std::uint64_t m_pad = static_cast<std::uint64_t>((m + 7u) & ~7u);
    OxilArena arena(OxilContext::instance().device(), m_pad * k * 2ULL + m_pad * 4ULL + 4096ULL, 256ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {x_buf, w_buf, s_buf, b_buf, y_buf});
    (void)res_guard;
    encode_qgemm_auto(
        stream, arena,
        BufRef{x_buf, x_off, 0}, BufRef{w_buf, w_off, 0},
        BufRef{s_buf, s_off, 0}, BufRef{b_buf, b_off, 0},
        BufRef{y_buf, y_off, 0},
        m, n, k, bits, gs, prefix_rows, tail_start);
    stream.commit_and_wait();
  }
}

rust::Vec<std::uint32_t> oxil_metal_lm_head_argmax_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    bool prefer_metal4) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (x_buf == 0 || w_buf == 0 || s_buf == 0 || b_buf == 0) {
    throw std::invalid_argument("oxil_metal_lm_head_argmax_raw requires non-null buffers");
  }
  if ((w_off % 16ULL) != 0ULL || (x_off % 8ULL) != 0ULL) {
    throw std::invalid_argument("oxil_metal_lm_head_argmax_raw requires 16B weight and 8B input alignment");
  }
  @autoreleasepool {
    const std::uint32_t n_tiles = (n + 15u) / 16u;
    const std::uint64_t scratch_need =
        32ULL * k * 2ULL + static_cast<std::uint64_t>(m) * n_tiles * 8ULL + 4096ULL;
    OxilArena arena(OxilContext::instance().device(), scratch_need, 4096ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {x_buf, w_buf, s_buf, b_buf});
    (void)res_guard;
    encode_lm_head_argmax(
        stream, arena,
        BufRef{x_buf, x_off, 0}, BufRef{w_buf, w_off, 0},
        BufRef{s_buf, s_off, 0}, BufRef{b_buf, b_off, 0},
        m, n, k, bits, gs,
        arena.shared_ref(0, static_cast<std::uint64_t>(m) * 4ULL));
    stream.commit_and_wait();

    rust::Vec<std::uint32_t> out;
    out.reserve(m);
    const auto* ptr = static_cast<const std::uint32_t*>(arena.shared_ptr(0));
    for (std::uint32_t i = 0; i < m; ++i) out.push_back(ptr[i]);
    return out;
  }
}

QgemmRowSums encode_qgemm_row_sums(
    OxilCommandStream&, OxilArena&, const BufRef&,
    std::uint32_t, std::uint32_t, std::uint32_t, bool) {
  return QgemmRowSums{};
}

bool oxil_metal_qgemm_direct_supported() {
  return false;
}

}  // namespace oxil::metal
