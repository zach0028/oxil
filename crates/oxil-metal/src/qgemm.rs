//! Direct packed-weight NAX QGEMM.

/// Whether the direct packed-weight route is available on this host.
///
/// Always `false` until the direct kernels land; callers keep the shipping route.
#[must_use]
pub fn direct_supported() -> bool {
    crate::ffi_qgemm::raw_qgemm::oxil_metal_qgemm_direct_supported()
}

#[cfg(test)]
mod tests {
    #[test]
    fn direct_route_is_off_until_kernels_land() {
        assert!(!super::direct_supported());
    }
}
