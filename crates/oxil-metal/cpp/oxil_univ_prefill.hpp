#pragma once

#include "oxil_mistral5_runtime.hpp"

namespace oxil::metal {

struct UnivEngineImpl;

struct UnivGgmlPrefill {
  Mistral5PsoTable psos{};
  id<MTLBuffer> weights = nil;
  // Output of the BF16-to-half conversion, shared across all N tiles of a projection.
  id<MTLBuffer> output = nil;
  id<MTLComputePipelineState> convert_x = nil;
  const OxilCommandStream* owner = nullptr;

  static std::size_t prepare(UnivEngineImpl& eng);
  void bind(UnivEngineImpl& eng);
};

}  // namespace oxil::metal
