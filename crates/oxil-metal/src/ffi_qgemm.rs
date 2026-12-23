//! `cxx` bridge for the direct packed-weight QGEMM route.

#[allow(unsafe_code, missing_docs)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_qgemm {
    unsafe extern "C++" {
        include!("oxil_qgemm.hpp");

        fn oxil_metal_qgemm_direct_supported() -> bool;
    }
}
