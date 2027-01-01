#import "oxil_mistral5_hyprex.hpp"
#import "oxil_context.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace oxil::metal {

void oxil_metal_hyprex_selftest() {
  @autoreleasepool {
    // 1. Verify asymmetric split planner matches Step 0B empirical optima across budgets.
    {
      const auto p73 = hyprex_plan_asymmetric_split(28u, 512u, 3342336ULL, 10465ULL * 3342336ULL);
      if (p73.pinned_layers != 16u || p73.tiered_layers != 12u || p73.arena_slots != 2273u) {
        throw std::runtime_error("oxil-hyprex selftest: 73% split mismatch");
      }
      const auto p50 = hyprex_plan_asymmetric_split(28u, 512u, 3342336ULL, 7168ULL * 3342336ULL);
      if (p50.pinned_layers != 7u || p50.tiered_layers != 21u || p50.arena_slots != 3584u) {
        throw std::runtime_error("oxil-hyprex selftest: 50% split mismatch");
      }
      const auto p100 = hyprex_plan_asymmetric_split(28u, 512u, 3342336ULL, 14336ULL * 3342336ULL);
      if (p100.pinned_layers != 28u || p100.tiered_layers != 0u) {
        throw std::runtime_error("oxil-hyprex selftest: 100% split mismatch");
      }
      // Verify Issue #112 ArenaFirst planner matches Qwen4 35B-A3B 24 GB sweet spot (2 pinned + 6300 slots).
      const auto q4_24g = hyprex_plan_arena_first_split(40u, 256u, 1855000ULL, 6812ULL * 1855000ULL);
      if (q4_24g.pinned_layers != 2u || q4_24g.tiered_layers != 38u || q4_24g.arena_slots != 6300u) {
        throw std::runtime_error("oxil-hyprex selftest: arena-first 24G split mismatch");
      }
      const auto q4_tight = hyprex_plan_arena_first_split(40u, 256u, 1855000ULL, 5200ULL * 1855000ULL);
      if (q4_tight.pinned_layers != 0u || q4_tight.tiered_layers != 40u || q4_tight.arena_slots != 5200u) {
        throw std::runtime_error("oxil-hyprex selftest: arena-first tight split mismatch");
      }
    }

    // 2. Write a synthetic unaligned multi-sub-tensor shard file and verify multi-slab
    //    HyprexArena bit-exact reads, hit-only fast path, DLFU eviction, PrefillBypass, and
    //    transactional rollback on truncated read failure.
    const std::string tmp = "/tmp/oxil_hyprex_selftest_" + std::to_string(getpid()) + ".bin";
    constexpr std::uint32_t kLayers = 2u;
    constexpr std::uint32_t kExperts = 16u;
    constexpr std::uint32_t kSub0 = 4096u;
    constexpr std::uint32_t kSub1 = 384u;
    constexpr std::uint32_t kSub2 = 4096u;
    constexpr std::uint32_t kSub3 = 384u;
    constexpr std::uint32_t kSlotBytes = 4096u + 384u + 4096u + 384u;
    const std::size_t file_bytes = 4169u + std::size_t(kLayers * kExperts) * (kSlotBytes + 137u);
    std::vector<std::uint8_t> raw(file_bytes);
    for (std::size_t i = 0u; i < raw.size(); ++i) {
      raw[i] = static_cast<std::uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }
    auto write_raw = [&]() {
      int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd < 0) throw std::runtime_error("oxil-hyprex selftest: open temp file failed");
      std::size_t written = 0u;
      while (written < raw.size()) {
        ssize_t n = ::write(fd, raw.data() + written, raw.size() - written);
        if (n <= 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("write failed"); }
        written += static_cast<std::size_t>(n);
      }
      ::close(fd);
    };
    write_raw();

    struct Cleanup {
      std::string p;
      ~Cleanup() { ::unlink(p.c_str()); }
    } cleanup{tmp};

    std::vector<HyprexExpertSpec> specs;
    specs.reserve(kLayers * kExperts);
    std::uint64_t off = 4169u;
    for (std::uint32_t i = 0u; i < kLayers * kExperts; ++i) {
      HyprexExpertSpec sp{};
      sp.n_sub = 4u;
      sp.slot_bytes = kSlotBytes;
      sp.subs[0] = HyprexSubTensor{0u, off, kSub0, 0u};
      sp.subs[1] = HyprexSubTensor{0u, off + kSub0, kSub1, kSub0};
      sp.subs[2] = HyprexSubTensor{0u, off + kSub0 + kSub1, kSub2, kSub0 + kSub1};
      sp.subs[3] = HyprexSubTensor{0u, off + kSub0 + kSub1 + kSub2, kSub3, kSub0 + kSub1 + kSub2};
      specs.push_back(sp);
      off += kSlotBytes + 137u;
    }

    id<MTLDevice> dev = OxilContext::instance().device();
    HyprexArena arena(
        dev, {tmp}, kLayers, kExperts, specs,
        10ULL * kSlotBytes, /*pinned=*/1u, /*max_slab_override=*/3ULL * kSlotBytes);
    if (arena.slab_count() != 4u || arena.arena_slots() != 10u) {
      throw std::runtime_error("oxil-hyprex selftest: multi-slab count mismatch");
    }

    auto verify_gpu_addr_bytes = [&](std::uint32_t li, std::uint32_t eid, std::uint64_t gaddr) {
      const auto& sp = arena.spec(li, eid);
      std::vector<id<MTLBuffer>> all;
      arena.append_arena_buffers(all);
      arena.append_bypass_buffers(all);
      const std::uint8_t* found = nullptr;
      for (id<MTLBuffer> b : all) {
        const std::uint64_t base = b.gpuAddress;
        const std::uint64_t end = base + b.length;
        if (gaddr >= base && gaddr + sp.slot_bytes <= end) {
          found = static_cast<const std::uint8_t*>(b.contents) + (gaddr - base);
          break;
        }
      }
      if (!found) throw std::runtime_error("oxil-hyprex selftest: gpuAddress not in any slab");
      for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
        const auto& sub = sp.subs[k];
        if (std::memcmp(found + sub.dst_off, raw.data() + sub.file_off, sub.bytes) != 0) {
          throw std::runtime_error("oxil-hyprex selftest: bit-exact byte mismatch");
        }
      }
    };

    const std::uint32_t hot[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::uint64_t addrs[16] = {};
    if (arena.try_resolve_hits_only(0u, hot, 8u, addrs)) {
      throw std::runtime_error("oxil-hyprex selftest: cold try_resolve_hits_only must fail");
    }
    for (int rep = 0; rep < 4; ++rep) {
      (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
      for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);
    }
    const auto st_warm = arena.stats();
    if (st_warm.hits != 24u || st_warm.misses != 8u) {
      throw std::runtime_error("oxil-hyprex selftest: warm hit/miss count mismatch");
    }
    if (!arena.try_resolve_hits_only(0u, hot, 8u, addrs)) {
      throw std::runtime_error("oxil-hyprex selftest: hot try_resolve_hits_only must succeed");
    }
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);

    const std::uint32_t all16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const bool grew = arena.resolve_layer(1u, all16, 16u, /*is_prefill=*/true, addrs);
    if (!grew || arena.bypass_slab_count() == 0u) {
      throw std::runtime_error("oxil-hyprex selftest: PrefillBypass did not activate");
    }
    for (int i = 0; i < 16; ++i) verify_gpu_addr_bytes(1u, all16[i], addrs[i]);

    const auto before_recheck = arena.stats();
    (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
    const auto after_recheck = arena.stats();
    if (after_recheck.hits != before_recheck.hits + 8u || after_recheck.misses != before_recheck.misses) {
      throw std::runtime_error("oxil-hyprex selftest: PrefillBypass evicted hot decode experts!");
    }

    (void)arena.resolve_layer(1u, hot, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(1u, hot[i], addrs[i]);

    // Transactional rollback test on truncated backing shard.
    const std::uint32_t cold8[8] = {8, 9, 10, 11, 12, 13, 14, 15};
    if (::truncate(tmp.c_str(), 0) != 0) {
      throw std::runtime_error("oxil-hyprex selftest: truncate failed");
    }
    bool threw = false;
    try {
      (void)arena.resolve_layer(1u, cold8, 8u, /*is_prefill=*/false, addrs);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("oxil-hyprex selftest: expected throw on truncated shard read");
    }
    write_raw();
    (void)arena.resolve_layer(1u, cold8, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(1u, cold8[i], addrs[i]);
    (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);

    // 3. HYPREX v2 policy & Split-Pass invariants (Mira HOT+STAGE, PACER hint immunity,
    //    and memory-disjoint plan_split_layer + load_split_misses).
    {
      HyprexArena v2_arena(
          dev, {tmp}, kLayers, kExperts, specs,
          10ULL * kSlotBytes, /*pinned=*/1u, /*max_slab_override=*/5ULL * kSlotBytes);
      auto verify_v2_addr = [&](std::uint32_t li, std::uint32_t eid, std::uint64_t gaddr) {
        const auto& sp = v2_arena.spec(li, eid);
        std::vector<id<MTLBuffer>> all;
        v2_arena.append_arena_buffers(all);
        v2_arena.append_bypass_buffers(all);
        const std::uint8_t* found = nullptr;
        for (id<MTLBuffer> b : all) {
          const std::uint64_t base = b.gpuAddress;
          if (gaddr >= base && gaddr + sp.slot_bytes <= base + b.length) {
            found = static_cast<const std::uint8_t*>(b.contents) + (gaddr - base);
            break;
          }
        }
        if (!found) throw std::runtime_error("oxil-hyprex selftest: v2 gpuAddress not in slab");
        for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
          const auto& sub = sp.subs[k];
          if (std::memcmp(found + sub.dst_off, raw.data() + sub.file_off, sub.bytes) != 0) {
            throw std::runtime_error("oxil-hyprex selftest: v2 bit-exact byte mismatch");
          }
        }
      };

      // Warm up 8 hot experts (2 touches -> promoted to HOT zone, quota = 8/10).
      (void)v2_arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
      (void)v2_arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
      if (!v2_arena.legacy_evict_enabled()) {
        if (v2_arena.hot_quota() != 8u || v2_arena.hot_slots_used() != 8u) {
          throw std::runtime_error("oxil-hyprex selftest: HOT zone failed to promote 8/10 slots");
        }
        // Stream 10 single-use cold misses one by one: must churn in STAGE (2 slots), keeping HOT intact!
        for (std::uint32_t cold_e = 8u; cold_e < 16u; ++cold_e) {
          (void)v2_arena.resolve_layer(0u, &cold_e, 1u, /*is_prefill=*/false, addrs);
          verify_v2_addr(0u, cold_e, addrs[0]);
        }
        for (std::uint32_t cold_e = 0u; cold_e < 2u; ++cold_e) {
          (void)v2_arena.resolve_layer(1u, &cold_e, 1u, /*is_prefill=*/false, addrs);
          verify_v2_addr(1u, cold_e, addrs[0]);
        }
        if (!v2_arena.try_resolve_hits_only(0u, hot, 8u, addrs)) {
          throw std::runtime_error("oxil-hyprex selftest: cold STAGE burst evicted HOT working set!");
        }

        // PACER / H-OPT hint protection: protect STAGE expert (layer=1, eid=1) across 4 cold misses.
        const std::uint32_t hinted = 1u;
        v2_arena.hint_future_experts(1u, &hinted, 1u, /*horizon_steps=*/16u);
        for (std::uint32_t c = 2u; c < 6u; ++c) {
          (void)v2_arena.resolve_layer(1u, &c, 1u, /*is_prefill=*/false, addrs);
          verify_v2_addr(1u, c, addrs[0]);
        }
        if (!v2_arena.try_resolve_hits_only(1u, &hinted, 1u, addrs)) {
          throw std::runtime_error("oxil-hyprex selftest: PACER hint failed to protect STAGE expert!");
        }
      }

      // Split-Pass Phase 1 + Phase 2: 4 HITs + 2 MISSes must stay 100% memory-disjoint & bit-exact.
      const std::uint32_t mixed[6] = {0u, 1u, 2u, 3u, 14u, 15u};
      std::uint64_t split_addrs[6] = {};
      std::uint8_t is_hit[6] = {};
      HyprexSplitExecPlan split_plan{};
      v2_arena.plan_split_layer(0u, mixed, 6u, split_addrs, is_hit, split_plan);
      if (split_plan.n_hits != 4u || split_plan.n_misses != 2u ||
          is_hit[0] != 1u || is_hit[1] != 1u || is_hit[2] != 1u || is_hit[3] != 1u ||
          is_hit[4] != 0u || is_hit[5] != 0u || split_addrs[4] != 0ULL || split_addrs[5] != 0ULL) {
        throw std::runtime_error("oxil-hyprex selftest: plan_split_layer partition mismatch");
      }
      const std::uint64_t pinned_hits[4] = {
          split_addrs[0], split_addrs[1], split_addrs[2], split_addrs[3]};
      (void)v2_arena.load_split_misses(split_plan, mixed, split_addrs);
      for (int m = 4; m < 6; ++m) {
        if (split_addrs[m] == 0ULL) {
          throw std::runtime_error("oxil-hyprex selftest: load_split_misses left zero gpuAddress");
        }
        for (int h = 0; h < 4; ++h) {
          if (split_addrs[m] == pinned_hits[h]) {
            throw std::runtime_error("oxil-hyprex selftest: MISS load overwrote a pinned HIT slot!");
          }
        }
      }
      for (int i = 0; i < 6; ++i) verify_v2_addr(0u, mixed[i], split_addrs[i]);

      // Prefill Split-Pass (`is_prefill = true`): HITs stay pinned in Tier-1, MISSes route to
      // `PrefillBypass` without evicting the hot decode working set, 100% disjoint & bit-exact.
      const std::uint32_t pre_mix[10] = {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u, 12u, 13u};
      std::uint64_t pre_addrs[10] = {};
      std::uint8_t pre_hit[10] = {};
      HyprexSplitExecPlan pre_plan{};
      const auto before_pre = v2_arena.stats();
      v2_arena.plan_split_layer(0u, pre_mix, 10u, pre_addrs, pre_hit, pre_plan, /*is_prefill=*/true);
      if (!pre_plan.is_prefill || pre_plan.n_hits != 4u || pre_plan.n_misses != 6u) {
        throw std::runtime_error("oxil-hyprex selftest: prefill plan_split_layer mismatch");
      }
      const bool pre_grew = v2_arena.load_split_misses(pre_plan, pre_mix, pre_addrs);
      const auto after_pre = v2_arena.stats();
      if (!pre_grew || v2_arena.bypass_slab_count() == 0u ||
          after_pre.prefill_bypass_loads != before_pre.prefill_bypass_loads + 6u) {
        throw std::runtime_error("oxil-hyprex selftest: prefill split MISSes did not use PrefillBypass");
      }
      for (int m = 4; m < 10; ++m) {
        for (int h = 0; h < 4; ++h) {
          if (pre_addrs[m] == pre_addrs[h]) {
            throw std::runtime_error("oxil-hyprex selftest: prefill split MISS overlapped HIT!");
          }
        }
      }
      for (int i = 0; i < 10; ++i) verify_v2_addr(0u, pre_mix[i], pre_addrs[i]);
      if (!v2_arena.try_resolve_hits_only(0u, mixed, 6u, addrs)) {
        throw std::runtime_error("oxil-hyprex selftest: prefill split evicted resident decode experts!");
      }
    }
  }
}

}  // namespace oxil::metal
