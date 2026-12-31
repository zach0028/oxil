//! Machine memory ceiling arithmetic tests for the fleet supervisor.

use oxil_fleet::{DEFAULT_RESERVE_GB, bytes_to_gib, resolve_ceiling_gb};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn configured_ceiling_wins_without_machine_probe() -> Result<(), Box<dyn std::error::Error>> {
    let ceiling = resolve_ceiling_gb(Some(48), DEFAULT_RESERVE_GB, None)?;
    assert_eq!(ceiling, 48);
    Ok(())
}

#[test]
fn machine_memory_minus_reserve_sets_ceiling() -> Result<(), Box<dyn std::error::Error>> {
    let ceiling = resolve_ceiling_gb(None, 16, Some(64 * GIB))?;
    assert_eq!(ceiling, 48);
    Ok(())
}

#[test]
fn bytes_to_gib_floors_partial_gibibytes() {
    assert_eq!(bytes_to_gib(0), 0);
    assert_eq!(bytes_to_gib(GIB - 1), 0);
    assert_eq!(bytes_to_gib(GIB), 1);
    assert_eq!(bytes_to_gib(64 * GIB + 123), 64);
}

#[test]
fn missing_machine_memory_and_no_ceiling_is_an_error() {
    assert!(resolve_ceiling_gb(None, 16, None).is_err());
}

#[test]
fn zero_configured_ceiling_is_an_error() {
    assert!(resolve_ceiling_gb(Some(0), 16, Some(64 * GIB)).is_err());
}

#[test]
fn reserve_swallowing_machine_memory_is_an_error() {
    assert!(resolve_ceiling_gb(None, 80, Some(64 * GIB)).is_err());
    assert!(resolve_ceiling_gb(None, 64, Some(64 * GIB)).is_err());
}
