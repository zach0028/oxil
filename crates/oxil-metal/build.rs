//! Build script compiling the pure Apple Metal 3/4 Objective-C++ runtime (`zero MLX headers`).

fn main() {
    let watched = [
        "src/ffi.rs",
        "cpp/oxil_types.hpp",
        "cpp/oxil_context.hpp",
        "cpp/oxil_context.mm",
        "cpp/oxil_encoder.hpp",
        "cpp/oxil_encoder.mm",
        "cpp/oxil_arena.hpp",
        "cpp/oxil_arena.mm",
        "cpp/oxil_qgemm.hpp",
        "cpp/oxil_qgemm.mm",
        "cpp/oxil_dflash.hpp",
        "cpp/oxil_dflash.mm",
        "cpp/shaders/qgemm_m3.hpp",
        "cpp/shaders/qgemm_m4_nax.hpp",
        "cpp/shaders/dflash_1cb.hpp",
    ];
    for file in watched {
        println!("cargo:rerun-if-changed={file}");
    }

    cxx_build::bridge("src/ffi.rs")
        .file("cpp/oxil_context.mm")
        .file("cpp/oxil_encoder.mm")
        .file("cpp/oxil_arena.mm")
        .file("cpp/oxil_qgemm.mm")
        .file("cpp/oxil_dflash.mm")
        .include("cpp")
        .flag("-fobjc-arc")
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("oxil_metal_engine");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreFoundation");
    println!("cargo:rustc-link-lib=framework=IOKit");
}
