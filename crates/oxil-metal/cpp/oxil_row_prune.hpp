#pragma once

#include "rust/cxx.h"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "oxil_encoder.hpp"
#include "shaders/row_prune.hpp"
#endif

namespace oxil::metal {

// Types defined in `oxil-metal/src/ffi.rs.h`:
struct Qwen4PlanDesc;
struct Qwen4LayerCacheDesc;
struct Qwen4StepOut;

// Both entry points return, per row, one header word followed by that many `id << 32 | f32 bits`
// candidates in ascending id order. Header `0`: skipped row (negative cutoff) or no finite logit;
// header `~0`: more than `kRowPruneMaxCands` candidates, none returned.

// `oxil_metal_qwen4_forward_batch_step` that also prunes row `b` of the dense logits it writes to
// `logits_out_buf` per `(cutoffs[b], top_ks[b])`, inside the step's own command buffer
// (defined in `oxil_qwen4_batch.mm`).
Qwen4StepOut oxil_metal_qwen4_forward_batch_pruned(
    const Qwen4PlanDesc& plan, rust::Slice<const std::uint64_t> stream_ids,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat, rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline, std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off, bool compute_argmax, bool prefer_metal4,
    rust::Slice<const float> cutoffs, rust::Slice<const std::uint32_t> top_ks,
    rust::Vec<std::uint64_t>& pruned);

// The same kernels over caller-provided dense logits (`dtype` 0 = BF16, 1 = F16, 2 = F32), in a
// command buffer of their own. For exactness tests and diagnostics.
rust::Vec<std::uint64_t> oxil_metal_row_prune_dense(
    rust::Slice<const std::uint8_t> logits, std::uint32_t vocab, std::uint32_t dtype,
    rust::Slice<const float> cutoffs, rust::Slice<const std::uint32_t> top_ks, bool prefer_metal4);

#ifdef __OBJC__

inline constexpr std::uint32_t kRowPruneMaxRows = 128u;

// Shared-storage scratch and results of one pruning owner, guarded by the owner's lock.
class OxilRowPruner {
 public:
  // Grows the buffer to hold `rows` rows.
  void reserve(std::uint32_t rows);
  // Encodes the three kernels over `logits`; the caller has placed the barrier after its writes.
  void encode(
      OxilCommandStream& stream, const BufRef& logits, std::uint32_t dtype, std::uint32_t rows,
      std::uint32_t vocab, const float* cutoffs, const std::uint32_t* top_ks);
  // Appends the rows of a completed pass to `out`.
  void collect(std::uint32_t rows, const float* cutoffs, rust::Vec<std::uint64_t>& out) const;
  // The buffer a Metal 4 residency set must hold (`nil` before the first `reserve`).
  id<MTLBuffer> buffer() const { return work_; }

 private:
  id<MTLBuffer> work_ = nil;
  std::uint32_t rows_cap_ = 0u;
};

#endif

}  // namespace oxil::metal
