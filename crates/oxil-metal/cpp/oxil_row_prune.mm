#import "oxil_row_prune.hpp"

#import "oxil_context.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

// Byte layout of the work buffer for `rows` rows.
struct WorkLayout {
  std::uint64_t counts, part_max, hist, ids, vals, total;
  explicit WorkLayout(std::uint64_t rows) {
    const auto align = [](std::uint64_t n) { return (n + 255ULL) & ~255ULL; };
    counts = 0ULL;
    part_max = align(rows * 4ULL);
    hist = part_max + align(rows * kRowPruneSplits * 4ULL);
    ids = hist + align(rows * kRowPruneSplits * kRowPruneBins * 4ULL);
    vals = ids + rows * kRowPruneMaxCands * 4ULL;
    total = vals + rows * kRowPruneMaxCands * 4ULL;
  }
};

id<MTLComputePipelineState> prune_pso(const char* fn, std::uint32_t dtype) {
  static const std::string sources[3] = {
      build_row_prune_source(0u), build_row_prune_source(1u), build_row_prune_source(2u)};
  const std::string key = std::string(fn) + "_t" + std::to_string(dtype);
  return OxilContext::instance().get_pipeline(key, sources[dtype].c_str(), fn, 31u);
}

std::uint64_t pack(std::uint32_t id, float v) {
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return (static_cast<std::uint64_t>(id) << 32u) | bits;
}

}  // namespace

void OxilRowPruner::reserve(std::uint32_t rows) {
  // Grow in steps of 32 rows so a changing row count does not reallocate every step.
  const std::uint32_t cap = std::max(rows_cap_, (rows + 31u) & ~31u);
  if (work_ && cap == rows_cap_) return;
  id<MTLBuffer> buf = [OxilContext::instance().device() newBufferWithLength:WorkLayout(cap).total
                                                                    options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("oxil-metal: row pruner buffer allocation failed");
  buf.label = @"oxil.metal.row_prune";
  work_ = buf;
  rows_cap_ = cap;
}

void OxilRowPruner::encode(
    OxilCommandStream& stream, const BufRef& logits, std::uint32_t dtype, std::uint32_t rows,
    std::uint32_t vocab, const float* cutoffs, const std::uint32_t* top_ks) {
  if (rows == 0u || rows > rows_cap_ || dtype > 2u) {
    throw std::invalid_argument("oxil-metal: row pruner encode outside its reservation");
  }
  const WorkLayout at(rows_cap_);
  const std::uint64_t work = reinterpret_cast<std::uint64_t>((__bridge void*)work_);
  const auto ref = [work](std::uint64_t off) { return BufRef{work, off, 0}; };
  // Skipped rows keep a zero count; the GPU is idle on this buffer until the commit.
  std::memset(static_cast<char*>(work_.contents) + at.counts, 0, rows * 4ULL);
  const MTLSize grid = MTLSizeMake(kRowPruneSplits, rows, 1);
  const MTLSize tg = MTLSizeMake(256, 1, 1);

  const char* fns[3] = {"oxil_row_prune_max", "oxil_row_prune_hist", "oxil_row_prune_gather"};
  for (std::uint32_t stage = 0u; stage < 3u; ++stage) {
    if (stage > 0u) stream.barrier();
    stream.set_pipeline(prune_pso(fns[stage], dtype));
    stream.set_buffer(logits, 0);
    stream.set_buffer(ref(at.part_max), 1);
    stream.set_bytes(&vocab, sizeof(vocab), 2);
    stream.set_bytes(cutoffs, rows * sizeof(float), 3);
    if (stage >= 1u) stream.set_buffer(ref(at.hist), 4);
    if (stage == 2u) {
      stream.set_bytes(top_ks, rows * sizeof(std::uint32_t), 5);
      stream.set_buffer(ref(at.counts), 6);
      stream.set_buffer(ref(at.ids), 7);
      stream.set_buffer(ref(at.vals), 8);
    }
    stream.dispatch(grid, tg);
  }
}

void OxilRowPruner::collect(
    std::uint32_t rows, const float* cutoffs, rust::Vec<std::uint64_t>& out) const {
  const WorkLayout at(rows_cap_);
  const char* base = static_cast<const char*>(work_.contents);
  const auto* counts = reinterpret_cast<const std::uint32_t*>(base + at.counts);
  std::vector<std::uint64_t> row;
  for (std::uint32_t r = 0u; r < rows; ++r) {
    const std::uint32_t n = (cutoffs[r] >= 0.0f) ? counts[r] : 0u;
    if (n > kRowPruneMaxCands) {
      out.push_back(~std::uint64_t{0});
      continue;
    }
    const std::uint64_t slot = static_cast<std::uint64_t>(r) * kRowPruneMaxCands;
    const auto* ids = reinterpret_cast<const std::uint32_t*>(base + at.ids) + slot;
    const auto* vals = reinterpret_cast<const float*>(base + at.vals) + slot;
    row.clear();
    for (std::uint32_t i = 0u; i < n; ++i) row.push_back(pack(ids[i], vals[i]));
    // The GPU gathers in race order; samplers break ties by token id like a full-row scan.
    std::sort(row.begin(), row.end());
    out.push_back(n);
    for (std::uint64_t w : row) out.push_back(w);
  }
}

rust::Vec<std::uint64_t> oxil_metal_row_prune_dense(
    rust::Slice<const std::uint8_t> logits, std::uint32_t vocab, std::uint32_t dtype,
    rust::Slice<const float> cutoffs, rust::Slice<const std::uint32_t> top_ks, bool prefer_metal4) {
  @autoreleasepool {
    const std::uint32_t rows = static_cast<std::uint32_t>(cutoffs.size());
    const std::uint32_t bytes = dtype == 2u ? 4u : 2u;
    if (rows == 0u || cutoffs.size() > kRowPruneMaxRows || cutoffs.size() != top_ks.size() ||
        vocab == 0u || dtype > 2u ||
        logits.size() != static_cast<std::size_t>(rows) * vocab * bytes) {
      throw std::invalid_argument("oxil-metal: row pruner dense logits shape mismatch");
    }
    id<MTLBuffer> lg = [OxilContext::instance().device() newBufferWithBytes:logits.data()
                                                                     length:logits.size()
                                                                    options:MTLResourceStorageModeShared];
    if (!lg) throw std::runtime_error("oxil-metal: row pruner logits allocation failed");
    OxilRowPruner pruner;
    pruner.reserve(rows);
    OxilCommandStream stream(prefer_metal4, false);
    OxilTransientResidency residency;
    stream.begin();
    if (stream.using_metal4()) {
      std::vector<id<MTLBuffer>> stable{lg, pruner.buffer()};
      stream.collect_internal_buffers(stable);
      residency.attach(stream, nullptr, stable, {}, "oxil.metal.row_prune.dense");
    }
    const BufRef lg_ref{
        reinterpret_cast<std::uint64_t>((__bridge void*)lg), 0ULL, logits.size()};
    pruner.encode(stream, lg_ref, dtype, rows, vocab, cutoffs.data(), top_ks.data());
    stream.commit_and_wait();
    rust::Vec<std::uint64_t> out;
    pruner.collect(rows, cutoffs.data(), out);
    return out;
  }
}

}  // namespace oxil::metal
