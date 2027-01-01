#import "oxil_hyprex.hpp"
#import "oxil_context.hpp"

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

std::atomic<bool> g_hyprex_cli_disabled{false};
std::atomic<std::uint64_t> g_hyprex_cli_budget_bytes{0ULL};
std::atomic<std::int32_t> g_hyprex_cli_pinned_layers{-1};
std::atomic<std::int32_t> g_hyprex_cli_arena_slots{-1};

constexpr std::size_t kIoPage = 16384u;
constexpr std::size_t kMaxIoWorkers = 8u;         // Step 0A sweet spot: 6.46 GB/s, +0 MB page cache
constexpr std::size_t kThermalIoWorkers = 4u;     // Fanless / Low-Power guardrail: halves peak SSD heat

std::size_t effective_io_workers() noexcept {
  static std::atomic<std::uint64_t> check_cnt{0u};
  static std::atomic<std::size_t> cached_qd{kMaxIoWorkers};
  static std::atomic<bool> logged_throttle{false};
  const std::uint64_t n = check_cnt.fetch_add(1u, std::memory_order_relaxed);
  if ((n & 63u) == 0u) {
    NSProcessInfo* pi = [NSProcessInfo processInfo];
    const bool throttled =
        pi.lowPowerModeEnabled || (pi.thermalState >= NSProcessInfoThermalStateSerious);
    const std::size_t qd = throttled ? kThermalIoWorkers : kMaxIoWorkers;
    cached_qd.store(qd, std::memory_order_relaxed);
    if (throttled && !logged_throttle.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(
          stderr,
          "[oxil-hyprex] thermal/low-power guardrail active: capping SSD I/O workers %zu -> %zu\n",
          kMaxIoWorkers, kThermalIoWorkers);
    }
  }
  return cached_qd.load(std::memory_order_relaxed);
}

constexpr std::uint64_t kDefaultMaxSlab = 1ULL << 30;  // 1 GiB slabs (well below maxBufferLength)
constexpr std::uint64_t kDefaultBypassSlab = 256ULL << 20;
constexpr std::uint64_t kBypassShrinkThreshold = 256ULL << 20;

inline std::size_t align64(std::size_t n) noexcept {
  return (n + 63u) & ~std::size_t(63u);
}

inline std::size_t align_page(std::size_t n) noexcept {
  return (n + kIoPage - 1u) & ~(kIoPage - 1u);
}

struct AlignedBounce {
  void* ptr = nullptr;
  std::size_t cap = 0u;

  ~AlignedBounce() { std::free(ptr); }

  std::uint8_t* ensure(std::size_t need) {
    if (cap >= need && ptr != nullptr) {
      return static_cast<std::uint8_t*>(ptr);
    }
    const std::size_t alloc_len = std::max<std::size_t>(align_page(need), 2ULL << 20);
    void* fresh = nullptr;
    if (::posix_memalign(&fresh, kIoPage, alloc_len) != 0 || !fresh) {
      return nullptr;
    }
    std::free(ptr);
    ptr = fresh;
    cap = alloc_len;
    return static_cast<std::uint8_t*>(ptr);
  }
};

bool pread_exact_span(int fd, void* dst, std::size_t want_at_least, std::size_t req_len,
                      std::uint64_t off) noexcept {
  std::size_t done = 0u;
  auto* out = static_cast<std::uint8_t*>(dst);
  while (done < want_at_least) {
    const std::size_t rem = req_len - done;
    const ssize_t n = ::pread(fd, out + done, rem, static_cast<off_t>(off + done));
    if (n > 0) {
      done += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

}  // namespace

HyprexSplitPlan hyprex_plan_asymmetric_split(
    std::uint32_t total_moe_layers,
    std::uint32_t experts_per_layer,
    std::uint64_t expert_slot_bytes,
    std::uint64_t total_expert_budget_bytes) noexcept {
  HyprexSplitPlan plan{};
  if (total_moe_layers == 0u || experts_per_layer == 0u || expert_slot_bytes == 0u) {
    return plan;
  }
  const std::uint64_t total_all =
      std::uint64_t(total_moe_layers) * std::uint64_t(experts_per_layer);
  const std::uint64_t total_slots = total_expert_budget_bytes / expert_slot_bytes;
  if (total_slots >= total_all) {
    plan.pinned_layers = total_moe_layers;
    plan.tiered_layers = 0u;
    return plan;
  }

  // Empirical Step 0B law: keep at least ~33% of experts per tiered layer in the global pool
  // (`168/512` for Mistral 5) so Zipfian tail layers sustain 90-97% hit rates without thrashing,
  // and pin the maximum number of high-entropy early MoE layers `0..P-1` 100% resident in RAM.
  const std::uint64_t E = experts_per_layer;
  const std::uint64_t min_per_tiered =
      (E > 1u) ? std::max<std::uint64_t>(1u, std::min<std::uint64_t>(E - 1u, (E * 33u) / 100u))
               : 0u;
  const std::uint64_t floor_all = std::uint64_t(total_moe_layers) * min_per_tiered;
  std::uint32_t pinned = 0u;
  if (total_slots > floor_all && E > min_per_tiered) {
    const std::uint64_t p_raw = (total_slots - floor_all) / (E - min_per_tiered);
    pinned = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(p_raw, std::uint64_t(total_moe_layers - 1u)));
  }

  const std::uint64_t pinned_slots = std::uint64_t(pinned) * E;
  const std::uint64_t arena_slots =
      (total_slots > pinned_slots) ? (total_slots - pinned_slots) : 0u;
  const std::uint32_t tiered = total_moe_layers - pinned;
  const std::uint64_t max_tiered_slots = std::uint64_t(tiered) * E;
  const std::uint32_t clamped_arena = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(arena_slots, max_tiered_slots));

  plan.pinned_layers = pinned;
  plan.tiered_layers = tiered;
  plan.arena_slots = clamped_arena;
  plan.arena_bytes = std::uint64_t(clamped_arena) * expert_slot_bytes;
  return plan;
}

HyprexSplitPlan hyprex_plan_arena_first_split(
    std::uint32_t total_moe_layers,
    std::uint32_t experts_per_layer,
    std::uint64_t expert_slot_bytes,
    std::uint64_t total_expert_budget_bytes) noexcept {
  HyprexSplitPlan plan{};
  if (total_moe_layers == 0u || experts_per_layer == 0u || expert_slot_bytes == 0u) {
    return plan;
  }
  const std::uint64_t E = experts_per_layer;
  const std::uint64_t total_all = std::uint64_t(total_moe_layers) * E;
  const std::uint64_t total_slots = total_expert_budget_bytes / expert_slot_bytes;
  if (total_slots >= total_all) {
    plan.pinned_layers = total_moe_layers;
    plan.tiered_layers = 0u;
    return plan;
  }
  const std::uint64_t base_per_tiered =
      (E > 1u) ? std::max<std::uint64_t>(1u, std::min<std::uint64_t>(E - 1u, (E * 62u) / 100u))
               : 0u;
  const std::uint64_t high_per_tiered =
      (E > 1u) ? std::max<std::uint64_t>(1u, std::min<std::uint64_t>(E - 1u, (E * 78u) / 100u))
               : 0u;
  std::uint32_t pinned = 0u;
  const std::uint32_t early_cap = std::min<std::uint32_t>(2u, total_moe_layers - 1u);
  for (std::uint32_t cand = early_cap; cand >= 1u; --cand) {
    const std::uint64_t need =
        std::uint64_t(cand) * E + std::uint64_t(total_moe_layers - cand) * base_per_tiered;
    if (total_slots >= need) {
      pinned = cand;
      break;
    }
  }
  const std::uint64_t high_floor = std::uint64_t(total_moe_layers) * high_per_tiered;
  if (total_slots > high_floor && E > high_per_tiered) {
    const std::uint64_t p_high = (total_slots - high_floor) / (E - high_per_tiered);
    pinned = std::max<std::uint32_t>(
        pinned,
        static_cast<std::uint32_t>(
            std::min<std::uint64_t>(p_high, std::uint64_t(total_moe_layers - 1u))));
  }
  const std::uint64_t pinned_slots = std::uint64_t(pinned) * E;
  const std::uint64_t arena_slots =
      (total_slots > pinned_slots) ? (total_slots - pinned_slots) : 0u;
  const std::uint32_t tiered = total_moe_layers - pinned;
  const std::uint64_t max_tiered_slots = std::uint64_t(tiered) * E;
  const std::uint32_t clamped_arena = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(arena_slots, max_tiered_slots));
  plan.pinned_layers = pinned;
  plan.tiered_layers = tiered;
  plan.arena_slots = clamped_arena;
  plan.arena_bytes = std::uint64_t(clamped_arena) * expert_slot_bytes;
  return plan;
}

HyprexArena::HyprexArena(
    id<MTLDevice> dev,
    const std::vector<std::string>& shard_paths,
    std::uint32_t n_tiered_layers,
    std::uint32_t experts_per_layer,
    std::vector<HyprexExpertSpec> specs,
    std::uint64_t arena_budget_bytes,
    std::uint32_t pinned_layers_count,
    std::uint64_t max_slab_bytes_override)
    : dev_(dev),
      n_tiered_layers_(n_tiered_layers),
      experts_per_layer_(experts_per_layer),
      pinned_layers_(pinned_layers_count),
      specs_(std::move(specs)) {
  const std::size_t total_experts =
      std::size_t(n_tiered_layers_) * std::size_t(experts_per_layer_);
  if (!dev_ || n_tiered_layers_ == 0u || experts_per_layer_ == 0u ||
      specs_.size() != total_experts) {
    throw std::runtime_error("oxil-hyprex: invalid arena dimensions or specs count");
  }

  // Open dedicated O_RDONLY FDs with F_NOCACHE so tiered expert reads never pollute macOS page cache.
  shard_fds_.reserve(shard_paths.size());
  for (const auto& path : shard_paths) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("oxil-hyprex: failed to open shard: " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("oxil-hyprex: failed to fstat shard: " + path);
    }
    (void)::fcntl(fd, F_NOCACHE, 1);
    shard_fds_.push_back(ShardFd{fd, static_cast<std::uint64_t>(st.st_size)});
  }

  // Validate every sub-tensor against shard bounds and determine uniform aligned slot stride.
  std::size_t max_slot = 0u;
  for (const auto& sp : specs_) {
    if (sp.n_sub == 0u || sp.n_sub > HyprexExpertSpec::kMaxSub || sp.slot_bytes == 0u) {
      throw std::runtime_error("oxil-hyprex: invalid expert spec sub-tensor count");
    }
    for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
      const auto& sub = sp.subs[k];
      if (sub.shard_idx >= shard_fds_.size()) {
        throw std::runtime_error("oxil-hyprex: expert sub-tensor shard_idx out of range");
      }
      const std::uint64_t fsz = shard_fds_[sub.shard_idx].file_size;
      if (sub.file_off > fsz || std::uint64_t(sub.bytes) > fsz - sub.file_off) {
        throw std::runtime_error("oxil-hyprex: expert sub-tensor exceeds shard file size");
      }
      if (std::uint64_t(sub.dst_off) + std::uint64_t(sub.bytes) > std::uint64_t(sp.slot_bytes)) {
        throw std::runtime_error("oxil-hyprex: expert sub-tensor exceeds slot_bytes");
      }
    }
    max_slot = std::max<std::size_t>(max_slot, sp.slot_bytes);
  }
  slot_stride_ = align64(max_slot);

  const std::uint64_t hw_half = static_cast<std::uint64_t>(dev_.maxBufferLength) / 2ULL;
  const std::uint64_t default_cap = std::min<std::uint64_t>(
      kDefaultMaxSlab, std::max<std::uint64_t>(hw_half, slot_stride_));
  max_slab_bytes_ = (max_slab_bytes_override > 0ULL)
      ? std::max<std::uint64_t>(max_slab_bytes_override, slot_stride_)
      : default_cap;

  const std::uint32_t target_slots = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(arena_budget_bytes / slot_stride_, std::uint64_t(total_experts)));
  if (target_slots > 0u) {
    alloc_slabs_for_slots(
        dev_, target_slots, max_slab_bytes_, slabs_, slots_per_slab_, num_slots_, arena_bytes_,
        @"oxil.hyprex.slab");
  }

  const char* leg_env = std::getenv("OXIL_HYPREX_LEGACY_EVICT");
  legacy_evict_ = (leg_env != nullptr && leg_env[0] != '\0' && leg_env[0] != '0');
  hot_quota_ = (!legacy_evict_ && num_slots_ >= 4u)
      ? std::min<std::uint32_t>((num_slots_ * 80u) / 100u, num_slots_ - 1u)
      : 0u;
  hot_count_ = 0u;

  expert_to_slot_.assign(total_experts, -1);
  slot_to_expert_.assign(num_slots_, -1);
  scores_.assign(total_experts, 0.0f);
  last_tick_.assign(total_experts, 0u);
  pinned_step_.assign(num_slots_, 0u);
  slot_zone_.assign(num_slots_, 0u);
  slot_hits_.assign(num_slots_, 0u);
  hint_until_step_.assign(total_experts, 0u);
}

HyprexArena::~HyprexArena() {
  for (auto& s : shard_fds_) {
    if (s.fd >= 0) {
      ::close(s.fd);
      s.fd = -1;
    }
  }
  shard_fds_.clear();

  // PR #90 safety: if Metal 4 was poisoned by a timeout, quarantine MTLBuffers instead of releasing.
  if (OxilContext::instance().m4_poisoned()) {
    auto retired = std::make_shared<std::vector<id<MTLBuffer>>>();
    retired->reserve(slabs_.size() + bypass_slabs_.size());
    for (auto& sl : slabs_) {
      if (sl.buf) {
        retired->push_back(sl.buf);
        sl.buf = nil;
      }
    }
    for (auto& sl : bypass_slabs_) {
      if (sl.buf) {
        retired->push_back(sl.buf);
        sl.buf = nil;
      }
    }
    if (!retired->empty()) {
      OxilContext::instance().retire_owned(std::move(retired));
    }
  }
  slabs_.clear();
  bypass_slabs_.clear();
}

void HyprexArena::alloc_slabs_for_slots(
    id<MTLDevice> dev,
    std::uint32_t target_slots,
    std::uint64_t max_slab_bytes,
    std::vector<Slab>& out_slabs,
    std::uint32_t& out_slots_per_slab,
    std::uint32_t& out_total_slots,
    std::uint64_t& out_total_bytes,
    NSString* label_prefix) {
  const std::uint32_t sps = static_cast<std::uint32_t>(
      std::max<std::uint64_t>(1u, max_slab_bytes / slot_stride_));
  out_slots_per_slab = sps;
  std::uint32_t rem = target_slots;
  while (rem > 0u) {
    const std::uint32_t cnt = std::min<std::uint32_t>(rem, sps);
    const std::size_t bytes = std::size_t(cnt) * slot_stride_;
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) {
      throw std::runtime_error("oxil-hyprex: MTLBuffer slab allocation failed");
    }
    buf.label = [NSString stringWithFormat:@"%@.%zu", label_prefix, out_slabs.size()];
    out_slabs.push_back(Slab{
        buf,
        static_cast<std::uint8_t*>(buf.contents),
        buf.gpuAddress,
        cnt,
    });
    out_total_slots += cnt;
    out_total_bytes += bytes;
    rem -= cnt;
  }
}

bool HyprexArena::ensure_bypass_capacity(std::uint32_t needed_slots) {
  if (bypass_total_slots_ >= needed_slots) return false;
  const std::uint64_t cap_b = std::min<std::uint64_t>(max_slab_bytes_, kDefaultBypassSlab);
  const std::uint32_t sps = static_cast<std::uint32_t>(
      std::max<std::uint64_t>(1u, cap_b / slot_stride_));
  if (bypass_slots_per_slab_ == 0u) bypass_slots_per_slab_ = sps;
  while (bypass_total_slots_ < needed_slots) {
    const std::uint32_t rem = needed_slots - bypass_total_slots_;
    const std::uint32_t cnt = std::min<std::uint32_t>(
        bypass_slots_per_slab_,
        std::max<std::uint32_t>(rem, std::min<std::uint32_t>(16u, bypass_slots_per_slab_)));
    const std::size_t bytes = std::size_t(cnt) * slot_stride_;
    id<MTLBuffer> buf = [dev_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) {
      throw std::runtime_error("oxil-hyprex: PrefillBypass MTLBuffer allocation failed");
    }
    buf.label = [NSString stringWithFormat:@"oxil.hyprex.bypass.%zu", bypass_slabs_.size()];
    bypass_slabs_.push_back(Slab{
        buf,
        static_cast<std::uint8_t*>(buf.contents),
        buf.gpuAddress,
        cnt,
    });
    bypass_total_slots_ += cnt;
    bypass_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }
  return true;
}

void HyprexArena::append_arena_buffers(std::vector<id<MTLBuffer>>& dst) const {
  for (const auto& sl : slabs_) {
    if (sl.buf) dst.push_back(sl.buf);
  }
}

void HyprexArena::append_bypass_buffers(std::vector<id<MTLBuffer>>& dst) const {
  for (const auto& sl : bypass_slabs_) {
    if (sl.buf) dst.push_back(sl.buf);
  }
}

const HyprexExpertSpec& HyprexArena::spec(
    std::uint32_t tiered_layer_idx, std::uint32_t eid) const {
  if (tiered_layer_idx >= n_tiered_layers_ || eid >= experts_per_layer_) {
    throw std::runtime_error("oxil-hyprex: spec index out of range");
  }
  return specs_[std::size_t(tiered_layer_idx) * experts_per_layer_ + eid];
}

void HyprexArena::execute_io_batch(const std::vector<IoTask>& tasks) {
  if (tasks.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  std::uint64_t total_b = 0u;
  for (const auto& t : tasks) total_b += t.bytes;

  struct WorkerCtx {
    const IoTask* tasks = nullptr;
    std::size_t count = 0u;
    std::atomic<std::size_t> cursor{0u};
    std::atomic<std::size_t> failures{0u};
  };

  WorkerCtx wctx;
  wctx.tasks = tasks.data();
  wctx.count = tasks.size();

  auto worker_fn = [](void* raw_ctx, std::size_t /*worker_idx*/) {
    auto* c = static_cast<WorkerCtx*>(raw_ctx);
    thread_local AlignedBounce bounce;
    while (true) {
      const std::size_t idx = c->cursor.fetch_add(1u, std::memory_order_relaxed);
      if (idx >= c->count) break;
      const auto& t = c->tasks[idx];
      const bool direct_aligned =
          ((t.file_off & (kIoPage - 1u)) == 0u) &&
          ((t.bytes & (kIoPage - 1u)) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(t.dst) & (kIoPage - 1u)) == 0u);
      if (direct_aligned) {
        if (!pread_exact_span(t.fd, t.dst, t.bytes, t.bytes, t.file_off)) {
          c->failures.fetch_add(1u, std::memory_order_relaxed);
        }
      } else {
        const std::uint64_t a0 = t.file_off & ~std::uint64_t(kIoPage - 1u);
        const std::size_t lead = static_cast<std::size_t>(t.file_off - a0);
        const std::size_t need = lead + t.bytes;
        const std::size_t alen = align_page(need);
        std::uint8_t* tmp = bounce.ensure(alen);
        if (!tmp) {
          c->failures.fetch_add(1u, std::memory_order_relaxed);
          continue;
        }
        const std::size_t req_len =
            static_cast<std::size_t>(std::min<std::uint64_t>(alen, t.file_size - a0));
        if (!pread_exact_span(t.fd, tmp, need, req_len, a0)) {
          c->failures.fetch_add(1u, std::memory_order_relaxed);
          continue;
        }
        std::memcpy(t.dst, tmp + lead, t.bytes);
      }
    }
  };

  const std::size_t n_workers = std::min<std::size_t>(tasks.size(), effective_io_workers());
  if (n_workers <= 1u) {
    worker_fn(&wctx, 0u);
  } else {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n_workers, q, &wctx, worker_fn);
  }

  const auto elapsed_us = static_cast<std::uint64_t>(
      std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - t0).count()));
  ssd_read_bytes_.fetch_add(total_b, std::memory_order_relaxed);
  ssd_read_us_.fetch_add(elapsed_us, std::memory_order_relaxed);

  if (wctx.failures.load(std::memory_order_relaxed) > 0u) {
    throw std::runtime_error("oxil-hyprex: F_NOCACHE pread failed during expert load");
  }
}

bool HyprexArena::maybe_shrink_bypass_on_decode() noexcept {
  if (bypass_bytes_.load(std::memory_order_relaxed) > kBypassShrinkThreshold &&
      !OxilContext::instance().m4_poisoned()) {
    bypass_slabs_.clear();
    bypass_total_slots_ = 0u;
    bypass_bytes_.store(0u, std::memory_order_relaxed);
    return true;
  }
  return false;
}

HyprexStatsSnapshot HyprexArena::stats() const noexcept {
  return HyprexStatsSnapshot{
      .active = true,
      .pinned_layers = pinned_layers_,
      .tiered_layers = n_tiered_layers_,
      .arena_slots = num_slots_,
      .total_tiered_experts = n_tiered_layers_ * experts_per_layer_,
      .arena_bytes = arena_bytes_,
      .bypass_bytes = bypass_bytes_.load(std::memory_order_relaxed),
      .hits = hits_.load(std::memory_order_relaxed),
      .misses = misses_.load(std::memory_order_relaxed),
      .prefill_bypass_loads = prefill_bypass_loads_.load(std::memory_order_relaxed),
      .ssd_read_bytes = ssd_read_bytes_.load(std::memory_order_relaxed),
      .ssd_read_ms = double(ssd_read_us_.load(std::memory_order_relaxed)) / 1000.0,
  };
}

void oxil_metal_hyprex_set_policy(bool disabled, std::uint64_t budget_bytes) noexcept {
  g_hyprex_cli_disabled.store(disabled, std::memory_order_relaxed);
  g_hyprex_cli_budget_bytes.store(disabled ? 0ULL : budget_bytes, std::memory_order_relaxed);
}

void oxil_metal_hyprex_set_split_overrides(
    std::int32_t pinned_layers, std::int32_t arena_slots) noexcept {
  g_hyprex_cli_pinned_layers.store(pinned_layers, std::memory_order_relaxed);
  g_hyprex_cli_arena_slots.store(arena_slots, std::memory_order_relaxed);
}

bool hyprex_policy_pinned_layers(std::uint32_t& out) noexcept {
  const std::int32_t cli = g_hyprex_cli_pinned_layers.load(std::memory_order_relaxed);
  if (cli >= 0) {
    out = static_cast<std::uint32_t>(cli);
    return true;
  }
  const char* v = std::getenv("OXIL_HYPREX_PINNED_LAYERS");
  if (!v || v[0] == '\0') return false;
  char* end = nullptr;
  const unsigned long val = std::strtoul(v, &end, 10);
  if (end == v || *end != '\0') return false;
  out = static_cast<std::uint32_t>(val);
  return true;
}

bool hyprex_policy_arena_slots(std::uint32_t& out) noexcept {
  const std::int32_t cli = g_hyprex_cli_arena_slots.load(std::memory_order_relaxed);
  if (cli >= 0) {
    out = static_cast<std::uint32_t>(cli);
    return true;
  }
  const char* v = std::getenv("OXIL_HYPREX_ARENA_SLOTS");
  if (!v || v[0] == '\0') return false;
  char* end = nullptr;
  const unsigned long val = std::strtoul(v, &end, 10);
  if (end == v || *end != '\0') return false;
  out = static_cast<std::uint32_t>(val);
  return true;
}

bool oxil_metal_hyprex_is_disabled() noexcept {
  if (g_hyprex_cli_disabled.load(std::memory_order_relaxed)) return true;
  const char* v = std::getenv("OXIL_NO_HYPREX");
  return v && v[0] != '\0' && v[0] != '0';
}

bool hyprex_split_pass_enabled() noexcept {
  const char* v = std::getenv("OXIL_HYPREX_SPLIT_PASS");
  if (!v || v[0] == '\0') return true;
  return v[0] != '0';
}

bool hyprex_async_overlap_enabled() noexcept {
  const char* v = std::getenv("OXIL_HYPREX_SYNC");
  return !(v && v[0] != '\0' && v[0] != '0');
}

std::uint64_t hyprex_policy_budget_bytes() noexcept {
  if (g_hyprex_cli_disabled.load(std::memory_order_relaxed)) return 0ULL;
  const std::uint64_t cli_b = g_hyprex_cli_budget_bytes.load(std::memory_order_relaxed);
  if (cli_b > 0ULL) return cli_b;
  if (const char* mb = std::getenv("OXIL_HYPREX_BUDGET_MB"); mb && mb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(mb, &end);
    if (end != mb && std::isfinite(v) && v > 0.0 && v < 1e7) {
      return static_cast<std::uint64_t>(v * double(1ULL << 20));
    }
  }
  if (const char* gb = std::getenv("OXIL_HYPREX_BUDGET_GB"); gb && gb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(gb, &end);
    if (end != gb && std::isfinite(v) && v > 0.0 && v < 1e4) {
      return static_cast<std::uint64_t>(v * double(1ULL << 30));
    }
  }
  return 0ULL;
}

}  // namespace oxil::metal
