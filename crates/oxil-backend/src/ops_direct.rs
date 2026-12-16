//! Safe Rust API for multi-generation Apple Silicon Metal 3 / Metal 4 capabilities,
//! detached `MTLResidencySet` residency heartbeat, and zero-copy Direct Metal execution.

use std::fmt;

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi_direct::raw_direct;
use crate::tensor::Tensor;

/// Hardware execution tier selected automatically across Apple Silicon generations (`M1`–`M6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuExecTier {
    /// Apple7 / Apple8 (`M1` / `M2`): Metal 3.1 contiguous affine QMV + `simdgroup_half8x8` MMA.
    Apple7_8Metal3,
    /// Apple9 (`M3` / `M4`): Metal 3.2 Dynamic Caching + native HW `bfloat` + INT-pipe `0x43004300u`.
    Apple9NativeBf16,
    /// Apple10 / Apple11 (`M5` / `M6`, macOS 26.2+): Metal 4 MPP / `NAX` Neural Accelerators.
    Apple10Metal4Mpp,
}

impl fmt::Display for GpuExecTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Apple7_8Metal3 => write!(f, "apple7-8-metal3"),
            Self::Apple9NativeBf16 => write!(f, "apple9-bf16-intpipe"),
            Self::Apple10Metal4Mpp => write!(f, "apple10-metal4-mpp-nax"),
        }
    }
}

/// Probed Apple Silicon GPU, macOS, and Metal 3 / Metal 4 runtime capabilities.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GpuCapabilities {
    /// Metal device name (e.g. `"Apple M1 Max"`, `"Apple M4 Pro"`, `"Apple M5 Ultra"`).
    pub device_name: String,
    /// Apple GPU family number (`7` = M1, `8` = M2, `9` = M3/M4, `10` = M5, `11` = M6).
    pub apple_gpu_family: u32,
    /// GPU core count probed via IORegistry (`0` if unavailable).
    pub gpu_core_count: u32,
    /// macOS version tuple `(major, minor, patch)`.
    pub macos_version: (u32, u32, u32),
    /// Physical unified RAM in bytes.
    pub physical_memory_bytes: u64,
    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes.
    pub recommended_working_set_bytes: u64,
    /// `MTLDevice.maxBufferLength` in bytes.
    pub max_buffer_length_bytes: u64,
    /// Native hardware `bfloat` & `simdgroup_bfloat8x8` support (`Apple9+`).
    pub has_native_bf16: bool,
    /// Direct Metal 4.0 `<MetalPerformancePrimitives>` `matmul2d` Neural Accelerator support.
    pub has_metal4_mpp: bool,
    /// `libmlx` Neural Accelerator (`NAX`) kernel support (`M5/M6`).
    pub has_mlx_nax: bool,
    /// macOS 15+ detached `MTLResidencySet` 500ms heartbeat active.
    pub has_detached_residency: bool,
    /// Persistent on-disk `MTLBinaryArchive` pipeline cache active.
    pub binary_archive_active: bool,
    /// Selected multi-generation execution tier.
    pub exec_tier: GpuExecTier,
}

impl GpuCapabilities {
    /// Formats a compact one-line hardware summary suitable for startup logs.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let (maj, min, pat) = self.macos_version;
        format!(
            "{} (Apple{}, {} GPU cores, macOS {maj}.{min}.{pat}, tier={}, nax={}, mpp={}, residency={}, archive={})",
            self.device_name,
            self.apple_gpu_family,
            self.gpu_core_count,
            self.exec_tier,
            self.has_mlx_nax,
            self.has_metal4_mpp,
            self.has_detached_residency,
            self.binary_archive_active
        )
    }
}

impl MlxBackend {
    /// Probes Apple Silicon Metal 3 / Metal 4 hardware capabilities (`M1` through `M6`).
    #[must_use]
    pub fn gpu_capabilities(&self) -> GpuCapabilities {
        let raw = raw_direct::probe_gpu_capabilities();
        let exec_tier = match raw.exec_tier {
            2 => GpuExecTier::Apple10Metal4Mpp,
            1 => GpuExecTier::Apple9NativeBf16,
            _ => GpuExecTier::Apple7_8Metal3,
        };
        GpuCapabilities {
            device_name: raw.device_name,
            apple_gpu_family: raw.apple_gpu_family,
            gpu_core_count: raw.gpu_core_count,
            macos_version: (raw.macos_major, raw.macos_minor, raw.macos_patch),
            physical_memory_bytes: raw.physical_memory_bytes,
            recommended_working_set_bytes: raw.recommended_working_set_bytes,
            max_buffer_length_bytes: raw.max_buffer_length_bytes,
            has_native_bf16: raw.has_native_bf16,
            has_metal4_mpp: raw.has_metal4_mpp,
            has_mlx_nax: raw.has_mlx_nax,
            has_detached_residency: raw.has_detached_residency,
            binary_archive_active: raw.binary_archive_active,
            exec_tier,
        }
    }

    /// Returns whether `libmlx` GPU Neural Accelerators (`NAX`, Apple M5/M6) are active.
    #[must_use]
    pub fn is_nax_available(&self) -> bool {
        raw_direct::mlx_is_nax_available()
    }

    /// Registers an evaluated weight tensor's backing `MTLBuffer` into OXIL's detached
    /// `MTLResidencySet` heartbeat (macOS 15+, never attached to any queue/CB).
    pub fn register_resident_weight(&self, tensor: &Tensor) {
        raw_direct::direct_residency_register(&tensor.inner);
    }

    /// Refreshes OXIL's detached `MTLResidencySet` keep-alive window on active inference.
    pub fn touch_residency(&self) {
        raw_direct::direct_residency_touch();
    }

    /// Releases all buffers tracked by OXIL's detached `MTLResidencySet`.
    pub fn clear_residency(&self) {
        raw_direct::direct_residency_clear();
    }

    /// Returns the number of unique backing `MTLBuffer`s currently tracked by the detached
    /// `MTLResidencySet` heartbeat.
    #[must_use]
    pub fn resident_weight_buffer_count(&self) -> u64 {
        raw_direct::direct_residency_buffer_count()
    }

    /// Verifies that Direct Metal device, command queue, persistent `MTLBinaryArchive`, and
    /// active hardware-tier pipelines compiled and initialized cleanly.
    #[must_use]
    pub fn direct_metal_selftest(&self) -> bool {
        raw_direct::direct_metal_selftest()
    }

    /// Executes a zero-copy Direct Metal single-encoder affine `Q4`/`Q8` linear projection
    /// directly over MLX backing `MTLBuffer`s using the active Apple Silicon tier shader
    /// (`Apple7/8` Metal 3 contiguous QMV or `Apple9+` INT-pipe `0x43004300u` native `bfloat`).
    pub fn direct_affine_linear(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_direct::op_direct_affine_linear(
            &x.inner,
            &w.inner,
            &scales.inner,
            &biases.inner,
            group_size,
            bits,
        )?))
    }
}
