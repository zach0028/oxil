#import "oxil_encoder.hpp"
#import "oxil_arena.hpp"

#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {
constexpr std::uint64_t kUniformRingBytes = 256ULL * 1024ULL;
}

OxilCommandStream::OxilCommandStream(bool prefer_metal4) {
  auto& ctx = OxilContext::instance();
  if (prefer_metal4 && ctx.caps().has_metal4_queue) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      use_m4_ = true;
      ensure_m4_resources();
    }
#endif
  }
}

OxilCommandStream::~OxilCommandStream() {
  if (enc_m3_) {
    [enc_m3_ endEncoding];
    enc_m3_ = nil;
  }
  cb_m3_ = nil;
#if OXIL_HAS_METAL4_SDK
  if (@available(macOS 26.0, *)) {
    if (enc_m4_) {
      [enc_m4_ endEncoding];
      enc_m4_ = nil;
    }
    if (cb_m4_) {
      cb_m4_ = nil;
    }
  }
#endif
}

void OxilCommandStream::ensure_m4_resources() {
#if OXIL_HAS_METAL4_SDK
  if (@available(macOS 26.0, *)) {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    for (int i = 0; i < 2; ++i) {
      alloc_m4_[i] = [dev newCommandAllocator];
      uniform_ring_[i] = [dev newBufferWithLength:kUniformRingBytes
                                          options:MTLResourceStorageModeShared];
      if (!alloc_m4_[i] || !uniform_ring_[i]) {
        use_m4_ = false;
        return;
      }
      ctx.pin_weight_buffer(uniform_ring_[i]);
    }
    ctx.commit_weight_residency();
    cb_m4_ = [dev newCommandBuffer];
    MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 16;
    NSError* err = nil;
    arg_table_ = [dev newArgumentTableWithDescriptor:atd error:&err];
    event_m4_ = [dev newSharedEvent];
    if (!cb_m4_ || !arg_table_ || !event_m4_) {
      use_m4_ = false;
    }
  }
#endif
}

void OxilCommandStream::begin() {
  auto& ctx = OxilContext::instance();
  bound_pso_ = nil;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      ring_slot_ ^= 1u;
      uniform_cursor_ = 0;
      [alloc_m4_[ring_slot_] reset];
      [cb_m4_ beginCommandBufferWithAllocator:alloc_m4_[ring_slot_]];
      enc_m4_ = [cb_m4_ computeCommandEncoder];
      [enc_m4_ setArgumentTable:arg_table_];
      return;
    }
#endif
  }
  cb_m3_ = [ctx.queue_m3() commandBufferWithUnretainedReferences];
  ctx.attach_residency_m3(cb_m3_);
  enc_m3_ = [cb_m3_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

#if OXIL_HAS_METAL32_SDK
void OxilCommandStream::use_residency_set(id<MTLResidencySet> set) {
  if (!set) return;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (cb_m4_) [cb_m4_ useResidencySet:set];
      return;
    }
#endif
  }
  if (@available(macOS 15.0, *)) {
    if (cb_m3_) [cb_m3_ useResidencySet:set];
  }
}
#endif

void OxilCommandStream::set_pipeline(id<MTLComputePipelineState> pso) {
  if (pso == bound_pso_) return;
  bound_pso_ = pso;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ setComputePipelineState:pso];
      return;
    }
#endif
  }
  [enc_m3_ setComputePipelineState:pso];
}

void OxilCommandStream::set_buffer(const BufRef& ref, std::uint32_t index) {
  id<MTLBuffer> buf = OxilArena::unwrap(ref);
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t addr = buf ? (buf.gpuAddress + ref.offset) : 0ULL;
      [arg_table_ setAddress:addr atIndex:index];
      return;
    }
#endif
  }
  [enc_m3_ setBuffer:buf offset:ref.offset atIndex:index];
}

void OxilCommandStream::set_bytes(const void* data, std::size_t length, std::uint32_t index) {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t aligned = (static_cast<std::uint64_t>(length) + 15ULL) & ~15ULL;
      if (uniform_cursor_ + aligned > kUniformRingBytes) {
        throw std::runtime_error("oxil-metal: Metal 4 UniformRingBuffer overflow");
      }
      id<MTLBuffer> ub = uniform_ring_[ring_slot_];
      std::memcpy(static_cast<std::uint8_t*>(ub.contents) + uniform_cursor_, data, length);
      [arg_table_ setAddress:(ub.gpuAddress + uniform_cursor_) atIndex:index];
      uniform_cursor_ += aligned;
      return;
    }
#endif
  }
  [enc_m3_ setBytes:data length:length atIndex:index];
}

void OxilCommandStream::dispatch(MTLSize grid_tgs, MTLSize tg_threads) {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_threads];
      return;
    }
#endif
  }
  [enc_m3_ dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_threads];
}

void OxilCommandStream::dispatch_indirect(const BufRef& indirect_buf, MTLSize tg_threads) {
  id<MTLBuffer> buf = OxilArena::unwrap(indirect_buf);
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t addr = buf ? (buf.gpuAddress + indirect_buf.offset) : 0ULL;
      [enc_m4_ dispatchThreadgroupsWithIndirectBuffer:addr threadsPerThreadgroup:tg_threads];
      return;
    }
#endif
  }
  [enc_m3_ dispatchThreadgroupsWithIndirectBuffer:buf
                             indirectBufferOffset:indirect_buf.offset
                            threadsPerThreadgroup:tg_threads];
}

void OxilCommandStream::barrier() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ barrierAfterEncoderStages:MTLStageDispatch
                     beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
      return;
    }
#endif
  }
  [enc_m3_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void OxilCommandStream::commit() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (enc_m4_) {
        [enc_m4_ endEncoding];
        enc_m4_ = nil;
      }
      [cb_m4_ endCommandBuffer];
      id<MTL4CommandBuffer> cbs[1] = {cb_m4_};
      id<MTL4CommandQueue> q = OxilContext::instance().queue_m4();
      [q commit:cbs count:1];
      const std::uint64_t target = ++event_val_;
      [q signalEvent:event_m4_ value:target];
      return;
    }
#endif
  }
  if (enc_m3_) {
    [enc_m3_ endEncoding];
    enc_m3_ = nil;
  }
  if (cb_m3_) {
    [cb_m3_ commit];
  }
}

void OxilCommandStream::wait_for(const OxilCommandStream& prev) {
  if (use_m4_ && prev.use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (prev.event_m4_ && prev.event_val_ > 0ULL) {
        [OxilContext::instance().queue_m4() waitForEvent:prev.event_m4_ value:prev.event_val_];
      }
    }
#endif
  }
}

void OxilCommandStream::commit_and_wait() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      commit();
      const std::uint64_t target = event_val_;
      while (event_m4_.signaledValue < target) {
        [event_m4_ waitUntilSignaledValue:target timeoutMS:5000];
      }
      return;
    }
#endif
  }
  commit();
  if (cb_m3_) {
    [cb_m3_ waitUntilCompleted];
    if (cb_m3_.status == MTLCommandBufferStatusError) {
      std::string msg = cb_m3_.error.localizedDescription.UTF8String
          ? cb_m3_.error.localizedDescription.UTF8String
          : "unknown Metal GPU error";
      cb_m3_ = nil;
      throw std::runtime_error("oxil-metal command buffer failed: " + msg);
    }
    cb_m3_ = nil;
  }
}

}  // namespace oxil::metal
