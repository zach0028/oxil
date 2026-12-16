//! `cxx` bridge exposing the pure Apple Metal 3.1/3.2/4.0 execution runtime.

#[allow(unsafe_code)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw {
    struct MetalCapsRaw {
        device_name: String,
        apple_family: u32,
        gpu_cores: u32,
        os_major: u32,
        os_minor: u32,
        os_patch: u32,
        recommended_working_set_bytes: u64,
        has_metal32_bfloat: bool,
        has_metal4_queue: bool,
        has_metal4_nax: bool,
        has_residency_set: bool,
        binary_archive_active: bool,
        tier: u32,
    }

    struct QgemmBenchOut {
        median_us: f64,
        achieved_gb_s: f64,
        used_metal4: bool,
    }

    unsafe extern "C++" {
        include!("oxil_qgemm.hpp");

        fn oxil_metal_probe_caps() -> MetalCapsRaw;
        fn oxil_metal_selftest() -> bool;

        fn oxil_metal_pin_weight(mtl_buf: u64);
        fn oxil_metal_commit_weights();
        fn oxil_metal_clear_weights();
        fn oxil_metal_resident_count() -> u64;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qgemm_raw(
            x_buf: u64,
            x_off: u64,
            w_buf: u64,
            w_off: u64,
            s_buf: u64,
            s_off: u64,
            b_buf: u64,
            b_off: u64,
            y_buf: u64,
            y_off: u64,
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefix_rows: u32,
            tail_start: u32,
            prefer_metal4: bool,
        ) -> Result<()>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_lm_head_argmax_raw(
            x_buf: u64,
            x_off: u64,
            w_buf: u64,
            w_off: u64,
            s_buf: u64,
            s_off: u64,
            b_buf: u64,
            b_off: u64,
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefer_metal4: bool,
        ) -> Result<Vec<u32>>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_bench_qgemm(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            iters: u32,
            prefer_metal4: bool,
            variant: u32,
        ) -> Result<QgemmBenchOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_verify_parity(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefer_metal4: bool,
            variant: u32,
        ) -> Result<f64>;
    }
}
