#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include "oxil-backend/src/ffi_direct.rs.h"
#include "metal_direct.hpp"
#include "metal_direct_shaders.hpp"
#include "mlx/backend/metal/metal.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
#define OXIL_HAS_RESIDENCY_SDK 1
#else
#define OXIL_HAS_RESIDENCY_SDK 0
#endif

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

struct DirectLinearParams {
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t K;
  std::uint32_t group_size;
  std::uint32_t bits;
};

std::string ns_to_std(NSString* s) {
  if (!s) return {};
  const char* p = s.UTF8String;
  return p ? std::string(p) : std::string();
}

NSURL* path_to_file_url(const std::string& path) {
  if (path.empty()) return nil;
  NSString* ns_path =
      [NSFileManager.defaultManager stringWithFileSystemRepresentation:path.c_str()
                                                                length:path.size()];
  return ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
}

std::string sanitize_tag(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
      out.push_back(static_cast<char>(c));
    } else if (!out.empty() && out.back() != '_') {
      out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out.empty() ? std::string("apple") : out;
}

std::string hash_direct_shaders() {
  std::uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const char* p) {
    if (!p) return;
    for (const unsigned char* s = reinterpret_cast<const unsigned char*>(p); *s; ++s) {
      h ^= static_cast<std::uint64_t>(*s);
      h *= 1099511628211ULL;
    }
    h ^= 0xFFULL;
    h *= 1099511628211ULL;
  };
  mix(kDirectApple78Shader);
  mix(kDirectApple9Shader);
  mix(kDirectApple10MppShader);
  mix(kDirectResidencyKickShader);
  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0') << h;
  return oss.str();
}

std::int64_t steady_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::uint32_t read_gpu_core_count(std::uint64_t registry_id) noexcept {
  std::uint32_t cores = 0;
  auto try_entry = [&](io_registry_entry_t entry) -> bool {
    if (!entry) return false;
    CFTypeRef prop = IORegistryEntryCreateCFProperty(
        entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (prop) {
      std::int64_t val = 0;
      if (CFGetTypeID(prop) == CFNumberGetTypeID() &&
          CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt64Type, &val) &&
          val > 0 && val <= 4096) {
        cores = static_cast<std::uint32_t>(val);
      }
      CFRelease(prop);
    }
    return cores != 0;
  };

  io_registry_entry_t entry = IOServiceGetMatchingService(
      kIOMainPortDefault, IORegistryEntryIDMatching(registry_id));
  for (int depth = 0; entry && depth < 4 && !try_entry(entry); ++depth) {
    io_registry_entry_t parent = MACH_PORT_NULL;
    if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) != KERN_SUCCESS) {
      parent = MACH_PORT_NULL;
    }
    IOObjectRelease(entry);
    entry = parent;
  }
  if (entry) IOObjectRelease(entry);

  if (cores == 0) {
    io_registry_entry_t accel =
        IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
    if (accel) {
      try_entry(accel);
      IOObjectRelease(accel);
    }
  }
  return cores;
}

std::uint32_t detect_apple_family(id<MTLDevice> dev) noexcept {
  if (!dev) return 0;
  std::uint32_t family = 0;
  for (std::uint32_t next = 7; next <= 9; ++next) {
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(1000 + next)]) {
      family = next;
    } else {
      return family;
    }
  }
  if (@available(macOS 26.0, *)) {
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(1010)]) {
      family = 10;
    } else {
      return family;
    }
  }
  if (@available(macOS 27.0, *)) {
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(1011)]) {
      family = 11;
    }
  }
  return family;
}

// Detached macOS 15+ MTLResidencySet heartbeat: keeps registered weight buffers wired without ever
// attaching the set to a command queue or command buffer. All set/timer mutations serialize strictly
// on `serial_q_` to eliminate ordering races, and total wired bytes are capped at 85% of working set.
class OxilDetachedResidency {
 public:
  OxilDetachedResidency(id<MTLDevice> dev, id<MTLComputePipelineState> kick_pso)
      : kick_pso_(kick_pso),
        max_bytes_(dev ? (static_cast<std::uint64_t>(dev.recommendedMaxWorkingSetSize) * 85ULL) /
                             100ULL
                       : 0ULL) {
#if OXIL_HAS_RESIDENCY_SDK
    if (@available(macOS 15.0, *)) {
      if (!dev || ![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
        return;
      }
      MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
      desc.label = @"oxil.detached.weights";
      desc.initialCapacity = 512;
      NSError* err = nil;
      set_ = [dev newResidencySetWithDescriptor:desc error:&err];
      if (!set_) return;
      kick_queue_ = [dev newCommandQueue];
      kick_buf_ = [dev newBufferWithLength:sizeof(std::uint32_t)
                                   options:MTLResourceStorageModePrivate];
      if (!kick_queue_ || !kick_buf_) {
        set_ = nil;
        return;
      }
      serial_q_ = dispatch_queue_create(
          "oxil.metal.residency",
          dispatch_queue_attr_make_with_autorelease_frequency(
              DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM));
      if (!serial_q_) {
        set_ = nil;
        return;
      }
      timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, serial_q_);
      if (!timer_) {
        set_ = nil;
        return;
      }
      dispatch_source_set_timer(timer_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      dispatch_source_set_event_handler(timer_, ^{
        on_heartbeat();
      });
      dispatch_activate(timer_);
      enabled_ = true;
    }
#else
    (void)dev;
#endif
  }

  bool enabled() const noexcept { return enabled_; }

  void register_buffer(id<MTLBuffer> buf) {
    if (!enabled_ || !buf) return;
    // Buffers sub-allocated from an MTLHeap cannot be added individually to an MTLResidencySet.
    if (buf.heap != nil) return;
    last_use_ns_.store(steady_now_ns(), std::memory_order_relaxed);
#if OXIL_HAS_RESIDENCY_SDK
    const void* key = (__bridge const void*)buf;
    const std::uint64_t alloc_bytes = static_cast<std::uint64_t>(buf.allocatedSize);
    dirty_fast_.store(true, std::memory_order_release);
    dispatch_async(serial_q_, ^{
      if (registered_.find(key) != registered_.end()) return;
      if (max_bytes_ > 0 && total_bytes_ + alloc_bytes > max_bytes_) return;
      registered_.insert(key);
      total_bytes_ += alloc_bytes;
      count_.store(static_cast<std::uint64_t>(registered_.size()), std::memory_order_relaxed);
      dirty_ = true;
      dirty_fast_.store(true, std::memory_order_release);
      if (@available(macOS 15.0, *)) {
        [set_ addAllocation:buf];
      }
    });
#endif
  }

  void touch() {
    if (!enabled_) return;
    last_use_ns_.store(steady_now_ns(), std::memory_order_relaxed);
#if OXIL_HAS_RESIDENCY_SDK
    if (held_fast_.load(std::memory_order_acquire) &&
        !dirty_fast_.load(std::memory_order_acquire)) {
      return;
    }
    dispatch_async(serial_q_, ^{
      if (registered_.empty()) return;
      bool need_commit = dirty_;
      bool need_start = !held_;
      dirty_ = false;
      held_ = true;
      dirty_fast_.store(false, std::memory_order_relaxed);
      held_fast_.store(true, std::memory_order_relaxed);
      if (!need_commit && !need_start) return;
      if (@available(macOS 15.0, *)) {
        if (need_commit) {
          [set_ commit];
        }
        [set_ requestResidency];
      }
      if (need_start) {
        constexpr std::uint64_t kBeatNs = 500ULL * NSEC_PER_MSEC;
        dispatch_source_set_timer(
            timer_, dispatch_time(DISPATCH_TIME_NOW, static_cast<std::int64_t>(kBeatNs)),
            kBeatNs, kBeatNs / 10);
      }
    });
#endif
  }

  void clear() {
    if (!enabled_) return;
#if OXIL_HAS_RESIDENCY_SDK
    dispatch_sync(serial_q_, ^{
      registered_.clear();
      total_bytes_ = 0;
      dirty_ = false;
      held_ = false;
      count_.store(0, std::memory_order_relaxed);
      dirty_fast_.store(false, std::memory_order_relaxed);
      held_fast_.store(false, std::memory_order_relaxed);
      dispatch_source_set_timer(timer_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      if (@available(macOS 15.0, *)) {
        [set_ removeAllAllocations];
        [set_ commit];
        [set_ endResidency];
      }
    });
#endif
  }

  std::uint64_t buffer_count() const noexcept {
    if (!enabled_) return 0;
#if OXIL_HAS_RESIDENCY_SDK
    // Barrier on serial_q_ ensures prior register_buffer() async calls are visible to callers/tests.
    __block std::uint64_t snap = 0;
    dispatch_sync(serial_q_, ^{
      snap = static_cast<std::uint64_t>(registered_.size());
    });
    return snap;
#else
    return 0;
#endif
  }

 private:
  void on_heartbeat() {
#if OXIL_HAS_RESIDENCY_SDK
    const std::int64_t idle_ns = steady_now_ns() - last_use_ns_.load(std::memory_order_relaxed);
    constexpr std::int64_t kIdleTimeoutNs = 30LL * 1000LL * 1000LL * 1000LL;
    const bool expired = idle_ns >= kIdleTimeoutNs;
    if (@available(macOS 15.0, *)) {
      if (!expired) {
        [set_ requestResidency];
        return;
      }
      held_ = false;
      held_fast_.store(false, std::memory_order_relaxed);
      dispatch_source_set_timer(timer_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      [set_ endResidency];
      if (kick_pso_ && kick_queue_ && kick_buf_) {
        id<MTLCommandBuffer> cb = [kick_queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (cb && enc) {
          [enc setComputePipelineState:kick_pso_];
          [enc setBuffer:kick_buf_ offset:0 atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [enc endEncoding];
          [cb commit];
        }
      }
    }
#endif
  }

  bool enabled_ = false;
  id<MTLComputePipelineState> kick_pso_ = nil;
  std::uint64_t max_bytes_ = 0;
#if OXIL_HAS_RESIDENCY_SDK
  id<MTLResidencySet> set_ API_AVAILABLE(macos(15.0)) = nil;
#endif
  id<MTLCommandQueue> kick_queue_ = nil;
  id<MTLBuffer> kick_buf_ = nil;
  dispatch_queue_t serial_q_ = nil;
  dispatch_source_t timer_ = nil;
  std::unordered_set<const void*> registered_;
  std::uint64_t total_bytes_ = 0;
  bool held_ = false;
  bool dirty_ = false;
  std::atomic<std::uint64_t> count_{0};
  std::atomic<std::int64_t> last_use_ns_{steady_now_ns()};
  std::atomic<bool> held_fast_{false};
  std::atomic<bool> dirty_fast_{false};
};

class OxilDirectContext {
 public:
  // Intentionally immortal singleton so GCD blocks on `serial_q_` never UAF during `__cxa_atexit`.
  static OxilDirectContext& instance() {
    static auto* ctx = new OxilDirectContext();
    return *ctx;
  }

  id<MTLDevice> device() const noexcept { return device_; }
  id<MTLCommandQueue> queue() const noexcept { return queue_; }
  std::uint32_t apple_family() const noexcept { return apple_family_; }
  std::uint32_t gpu_cores() const noexcept { return gpu_cores_; }
  std::uint32_t os_major() const noexcept { return os_major_; }
  std::uint32_t os_minor() const noexcept { return os_minor_; }
  std::uint32_t os_patch() const noexcept { return os_patch_; }
  bool has_metal4_mpp() const noexcept { return mpp_pso_ != nil; }
  bool has_apple9_bf16() const noexcept { return q4_a9_pso_ != nil; }
  bool binary_archive_active() const noexcept { return archive_active_; }
  OxilDetachedResidency* residency() noexcept { return residency_.get(); }

  id<MTLComputePipelineState> pso_q4() const noexcept {
    return q4_a9_pso_ ? q4_a9_pso_ : q4_m3_pso_;
  }
  id<MTLComputePipelineState> pso_q8() const noexcept { return q8_m3_pso_; }

 private:
  OxilDirectContext() {
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (!device_) return;
      queue_ = [device_ newCommandQueue];
      apple_family_ = detect_apple_family(device_);
      gpu_cores_ = read_gpu_core_count(device_.registryID);

      const NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
      os_major_ = os.majorVersion > 0 ? static_cast<std::uint32_t>(os.majorVersion) : 0;
      os_minor_ = os.minorVersion > 0 ? static_cast<std::uint32_t>(os.minorVersion) : 0;
      os_patch_ = os.patchVersion > 0 ? static_cast<std::uint32_t>(os.patchVersion) : 0;

      init_binary_archive();
      compile_pipelines();

      id<MTLComputePipelineState> kick_pso =
          build_pso_from_source(kDirectResidencyKickShader, @"oxil_residency_kick",
                                static_cast<MTLLanguageVersion>((3 << 16) + 1));
      residency_ = std::make_unique<OxilDetachedResidency>(device_, kick_pso);
      persist_binary_archive();
    }
  }

  void init_binary_archive() {
    const char* home = std::getenv("HOME");
    if (!home || !home[0]) return;
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::path(home) / ".cache" / "oxil" / "metal-cache";
    std::filesystem::create_directories(dir, ec);
    if (ec) return;
    const std::string dev_tag = sanitize_tag(ns_to_std(device_.name));
    const std::string sh_hash = hash_direct_shaders();
    std::string fname = "oxil_direct_" + dev_tag + "_f" + std::to_string(apple_family_) + "_os" +
                        std::to_string(os_major_) + "_" + std::to_string(os_minor_) + "_" +
                        std::to_string(os_patch_) + "_" + sh_hash + ".metallib";
    archive_path_ = (dir / fname).string();
    NSURL* url = path_to_file_url(archive_path_);
    if (!url) {
      archive_path_.clear();
      return;
    }
    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    if (std::filesystem::is_regular_file(archive_path_, ec)) {
      desc.url = url;
    }
    NSError* err = nil;
    archive_ = [device_ newBinaryArchiveWithDescriptor:desc error:&err];
    if (archive_ && desc.url != nil) {
      archive_loaded_from_disk_ = true;
    } else if (!archive_ && desc.url != nil) {
      desc.url = nil;
      archive_ = [device_ newBinaryArchiveWithDescriptor:desc error:&err];
    }
    archive_active_ = (archive_ != nil);
  }

  void persist_binary_archive() {
    if (!archive_ || archive_path_.empty() || !archive_dirty_) return;
    const std::size_t tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    const std::string tmp_path = archive_path_ + ".tmp." + std::to_string(getpid()) + "." +
                                 std::to_string(tid_hash);
    NSURL* tmp_url = path_to_file_url(tmp_path);
    if (!tmp_url) {
      if (!archive_loaded_from_disk_) archive_active_ = false;
      return;
    }
    NSError* err = nil;
    BOOL ok = [archive_ serializeToURL:tmp_url error:&err];
    if (!ok) {
      std::remove(tmp_path.c_str());
      if (!archive_loaded_from_disk_) archive_active_ = false;
      return;
    }
    if (std::rename(tmp_path.c_str(), archive_path_.c_str()) != 0) {
      std::remove(tmp_path.c_str());
      if (!archive_loaded_from_disk_) archive_active_ = false;
      return;
    }
    archive_dirty_ = false;
  }

  id<MTLLibrary> compile_library(const char* src, MTLLanguageVersion lang_ver) {
    NSString* ns_src = [NSString stringWithUTF8String:src];
    if (!ns_src) return nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = lang_ver;
    NSError* err = nil;
    return [device_ newLibraryWithSource:ns_src options:opts error:&err];
  }

  id<MTLComputePipelineState> build_pso_from_lib(id<MTLLibrary> lib, NSString* fn_name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) return nil;
    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
    pdesc.computeFunction = fn;
    pdesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError* err = nil;
    if (archive_) {
      pdesc.binaryArchives = @[ archive_ ];
      id<MTLComputePipelineState> cached = [device_
          newComputePipelineStateWithDescriptor:pdesc
                                        options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                     reflection:nil
                                          error:&err];
      if (cached) return cached;
    }
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithDescriptor:pdesc
                                                                             options:0
                                                                          reflection:nil
                                                                               error:&err];
    if (pso && archive_) {
      NSError* add_err = nil;
      if ([archive_ addComputePipelineFunctionsWithDescriptor:pdesc error:&add_err]) {
        archive_dirty_ = true;
      }
    }
    return pso;
  }

  id<MTLComputePipelineState> build_pso_from_source(
      const char* src, NSString* fn_name, MTLLanguageVersion lang_ver) {
    return build_pso_from_lib(compile_library(src, lang_ver), fn_name);
  }

  void compile_pipelines() {
    constexpr auto kMetal31 = static_cast<MTLLanguageVersion>((3 << 16) + 1);
    constexpr auto kMetal32 = static_cast<MTLLanguageVersion>((3 << 16) + 2);
    constexpr auto kMetal40 = static_cast<MTLLanguageVersion>((4 << 16) + 0);

    id<MTLLibrary> m3_lib = compile_library(kDirectApple78Shader, kMetal31);
    q4_m3_pso_ = build_pso_from_lib(m3_lib, @"oxil_direct_q4_bf16_m3");
    q8_m3_pso_ = build_pso_from_lib(m3_lib, @"oxil_direct_q8_bf16_m3");

    if (apple_family_ >= 9) {
      const MTLLanguageVersion a9_ver = (os_major_ >= 15) ? kMetal32 : kMetal31;
      q4_a9_pso_ = build_pso_from_source(kDirectApple9Shader, @"oxil_direct_q4_bf16_a9", a9_ver);
    }
    if (apple_family_ >= 10 &&
        (os_major_ > 26 || (os_major_ == 26 && os_minor_ >= 2)) &&
        [device_ supportsFamily:static_cast<MTLGPUFamily>(5002)]) {
      mpp_pso_ =
          build_pso_from_source(kDirectApple10MppShader, @"oxil_direct_dense_bf16_mpp", kMetal40);
    }
  }

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLBinaryArchive> archive_ = nil;
  std::string archive_path_;
  bool archive_active_ = false;
  bool archive_loaded_from_disk_ = false;
  bool archive_dirty_ = false;
  std::uint32_t apple_family_ = 0;
  std::uint32_t gpu_cores_ = 0;
  std::uint32_t os_major_ = 0;
  std::uint32_t os_minor_ = 0;
  std::uint32_t os_patch_ = 0;
  id<MTLComputePipelineState> q4_m3_pso_ = nil;
  id<MTLComputePipelineState> q8_m3_pso_ = nil;
  id<MTLComputePipelineState> q4_a9_pso_ = nil;
  id<MTLComputePipelineState> mpp_pso_ = nil;
  std::unique_ptr<OxilDetachedResidency> residency_;
};

}  // namespace

std::uint32_t direct_apple_gpu_family() {
  static std::once_flag once;
  static std::uint32_t cached = 0;
  std::call_once(once, []() {
    try {
      @autoreleasepool {
        @try {
          cached = detect_apple_family(MTLCreateSystemDefaultDevice());
        } @catch (...) {
          cached = 0;
        }
      }
    } catch (...) {
      cached = 0;
    }
  });
  return cached;
}

bool mlx_is_nax_available() {
  try {
    return mx::metal::is_nax_available();
  } catch (...) {
    return false;
  }
}

GpuCapabilitiesRaw probe_gpu_capabilities() {
  GpuCapabilitiesRaw out{};
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilDirectContext::instance();
        id<MTLDevice> dev = ctx.device();
        if (!dev) return out;
        out.device_name = rust::String::lossy(ns_to_std(dev.name));
        out.apple_gpu_family = ctx.apple_family();
        out.gpu_core_count = ctx.gpu_cores();
        out.macos_major = ctx.os_major();
        out.macos_minor = ctx.os_minor();
        out.macos_patch = ctx.os_patch();
        out.physical_memory_bytes = NSProcessInfo.processInfo.physicalMemory;
        out.recommended_working_set_bytes = dev.recommendedMaxWorkingSetSize;
        out.max_buffer_length_bytes = dev.maxBufferLength;
        out.has_native_bf16 = ctx.has_apple9_bf16();
        out.has_metal4_mpp = ctx.has_metal4_mpp();
        out.has_mlx_nax = mlx_is_nax_available();
        out.has_detached_residency = (ctx.residency() != nullptr && ctx.residency()->enabled());
        out.binary_archive_active = ctx.binary_archive_active();
        if (out.has_metal4_mpp || out.has_mlx_nax) {
          out.exec_tier = 2;
        } else if (out.has_native_bf16) {
          out.exec_tier = 1;
        } else {
          out.exec_tier = 0;
        }
      } @catch (...) {
        return GpuCapabilitiesRaw{};
      }
    }
  } catch (...) {
    return GpuCapabilitiesRaw{};
  }
  return out;
}

void direct_residency_register(const MlxArray& arr) {
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilDirectContext::instance();
        if (!ctx.residency() || !ctx.residency()->enabled()) return;
        if (!arr.inner.data_shared_ptr()) return;
        if (!arr.inner.is_available()) return;
        void* raw_ptr = arr.inner.buffer().ptr();
        if (!raw_ptr) return;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)raw_ptr;
        ctx.residency()->register_buffer(buf);
      } @catch (...) {
      }
    }
  } catch (...) {
  }
}

void direct_residency_touch() {
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilDirectContext::instance();
        if (ctx.residency()) ctx.residency()->touch();
      } @catch (...) {
      }
    }
  } catch (...) {
  }
}

void direct_residency_clear() {
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilDirectContext::instance();
        if (ctx.residency()) ctx.residency()->clear();
      } @catch (...) {
      }
    }
  } catch (...) {
  }
}

std::uint64_t direct_residency_buffer_count() {
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilDirectContext::instance();
        return ctx.residency() ? ctx.residency()->buffer_count() : 0;
      } @catch (...) {
        return 0;
      }
    }
  } catch (...) {
    return 0;
  }
}

bool direct_metal_selftest() {
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilDirectContext::instance();
        return ctx.device() != nil && ctx.queue() != nil && ctx.pso_q4() != nil &&
               ctx.pso_q8() != nil;
      } @catch (...) {
        return false;
      }
    }
  } catch (...) {
    return false;
  }
}

std::unique_ptr<MlxArray> op_direct_affine_linear(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits) {
  @autoreleasepool {
    auto& ctx = OxilDirectContext::instance();
    if (!ctx.device() || !ctx.queue()) {
      throw std::runtime_error("Direct Metal device/queue unavailable");
    }
    if ((bits != 4 && bits != 8) || (group_size != 32 && group_size != 64 && group_size != 128)) {
      throw std::invalid_argument(
          "op_direct_affine_linear supports bits in {4, 8} and gs in {32, 64, 128}");
    }
    id<MTLComputePipelineState> pso = (bits == 4) ? ctx.pso_q4() : ctx.pso_q8();
    if (!pso) {
      throw std::runtime_error("Direct Metal pipeline unavailable for requested bit-width");
    }

    mx::array xc = mx::contiguous(x.inner);
    mx::array wc = mx::contiguous(w.inner);
    mx::array sc = mx::contiguous(scales.inner);
    mx::array bc = mx::contiguous(biases.inner);
    if (xc.dtype() != mx::bfloat16 || sc.dtype() != mx::bfloat16 || bc.dtype() != mx::bfloat16 ||
        wc.dtype() != mx::uint32) {
      throw std::invalid_argument(
          "op_direct_affine_linear requires BF16 activations/scales/biases and uint32 weights");
    }
    if (xc.ndim() < 2 || wc.ndim() != 2 || sc.ndim() != 2 || bc.ndim() != 2) {
      throw std::invalid_argument(
          "op_direct_affine_linear expects rank>=2 x and rank-2 weights/scales/biases");
    }
    int k = xc.shape(-1);
    int n = wc.shape(0);
    if (k <= 0 || (k % 64) != 0 || (k % group_size) != 0 || n <= 0 || n > INT32_MAX - 7) {
      throw std::invalid_argument("op_direct_affine_linear requires K multiple of 64 & gs");
    }
    const std::size_t m_sz = xc.size() / static_cast<std::size_t>(k);
    if (m_sz == 0 || m_sz > static_cast<std::size_t>(INT32_MAX - 7)) {
      throw std::invalid_argument("op_direct_affine_linear invalid M dimension");
    }
    const int m = static_cast<int>(m_sz);
    const int n_groups = k / group_size;
    if (wc.shape(1) != (k * bits) / 32 || sc.shape(0) != n || sc.shape(1) != n_groups ||
        bc.shape(0) != n || bc.shape(1) != n_groups) {
      throw std::invalid_argument("op_direct_affine_linear mismatched w/scales/biases shapes");
    }
    if ((xc.offset() % 8) != 0) xc = mx::copy(xc);
    if ((wc.offset() % 8) != 0) wc = mx::copy(wc);
    if ((sc.offset() % 8) != 0) sc = mx::copy(sc);
    if ((bc.offset() % 8) != 0) bc = mx::copy(bc);

    mx::Shape out_shape = xc.shape();
    out_shape.back() = n;
    mx::array y = mx::zeros(out_shape, mx::bfloat16);
    mx::eval(std::vector<mx::array>{xc, wc, sc, bc, y});
    mx::synchronize();

    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)xc.buffer().ptr();
    id<MTLBuffer> bw = (__bridge id<MTLBuffer>)wc.buffer().ptr();
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)sc.buffer().ptr();
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bc.buffer().ptr();
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y.buffer().ptr();
    if (!bx || !bw || !bs || !bb || !by) {
      throw std::runtime_error("Direct Metal zero-copy buffer extraction failed");
    }

    DirectLinearParams params{
        static_cast<std::uint32_t>(m),
        static_cast<std::uint32_t>(n),
        static_cast<std::uint32_t>(k),
        static_cast<std::uint32_t>(group_size),
        static_cast<std::uint32_t>(bits),
    };
    id<MTLCommandBuffer> cb = [ctx.queue() commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
    if (!cb || !enc) {
      throw std::runtime_error("Direct Metal command buffer/encoder creation failed");
    }
    [enc setComputePipelineState:pso];
    id<MTLBuffer> bufs[5] = {bx, bw, bs, bb, by};
    NSUInteger offs[5] = {
        static_cast<NSUInteger>(xc.offset()),
        static_cast<NSUInteger>(wc.offset()),
        static_cast<NSUInteger>(sc.offset()),
        static_cast<NSUInteger>(bc.offset()),
        static_cast<NSUInteger>(y.offset()),
    };
    [enc setBuffers:bufs offsets:offs withRange:NSMakeRange(0, 5)];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    const NSUInteger gx = static_cast<NSUInteger>((m + 7) / 8);
    const NSUInteger gy = static_cast<NSUInteger>((n + 7) / 8);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error("Direct Metal command buffer execution failed");
    }
    if (ctx.residency()) ctx.residency()->touch();
    return std::make_unique<MlxArray>(std::move(y));
  }
}

}  // namespace oxil::bridge
