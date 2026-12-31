//! Machine unified-memory ceiling arithmetic.

use std::process::Command;

use crate::error::{FleetError, config_error};

/// Default GiB reserved for macOS, the GPU driver, and other processes.
pub const DEFAULT_RESERVE_GB: u64 = 16;

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Converts bytes to whole GiB, flooring partial GiB.
#[must_use]
pub fn bytes_to_gib(bytes: u64) -> u64 {
    bytes / BYTES_PER_GIB
}

/// Resolves the scheduler ceiling in GiB.
///
/// An explicit `ceiling_gb` wins. Otherwise the machine's unified memory
/// (`sysctl hw.memsize` on macOS) minus `reserve_gb` is used. Returns an
/// error when neither source yields a positive ceiling.
pub fn resolve_ceiling_gb(
    configured: Option<u64>,
    reserve_gb: u64,
    machine_bytes: Option<u64>,
) -> Result<u64, FleetError> {
    if let Some(ceiling) = configured {
        if ceiling == 0 {
            return Err(config_error("ceiling_gb must be greater than zero"));
        }
        return Ok(ceiling);
    }
    let Some(bytes) = machine_bytes else {
        return Err(config_error(
            "cannot detect machine memory; set ceiling_gb in the seats file",
        ));
    };
    let total_gb = bytes_to_gib(bytes);
    let available = total_gb.saturating_sub(reserve_gb);
    if available == 0 {
        return Err(config_error(format!(
            "machine memory {total_gb} GiB minus reserve {reserve_gb} GiB leaves no ceiling"
        )));
    }
    Ok(available)
}

/// Reads the machine's unified memory in bytes.
///
/// macOS uses `sysctl -n hw.memsize`; other platforms return `None` and rely
/// on an explicit `ceiling_gb` in the seats file.
#[must_use]
pub fn machine_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let output = Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        text.trim().parse::<u64>().ok()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}
