//! Build native macOS Apple Media Engine video decoder shim (AVFoundation + VideoToolbox +
//! Accelerate) and Apple Metal compute runtime (`field.rs` voxel fusion + `stereo.rs` sweep).
//! Zero external crate dependencies; no-op on non-macOS targets.

use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(bd_has_metal_kernels)");
    println!("cargo:rerun-if-changed=src/video/decode/macos_decode.h");
    println!("cargo:rerun-if-changed=src/video/decode/macos_decode.m");
    println!("cargo:rerun-if-changed=src/video/metal/metal_runtime.h");
    println!("cargo:rerun-if-changed=src/video/metal/metal_runtime.m");
    println!("cargo:rerun-if-changed=src/video/metal/spatial_kernels.metal");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj = out_dir.join("macos_decode.o");
    let lib = out_dir.join("libbd_macos_decode.a");

    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => Some("arm64"),
        Ok("x86_64") => Some("x86_64"),
        _ => None,
    };

    let compile_objc = |src: &str, dst: &PathBuf| {
        let mut cc = Command::new("clang");
        cc.args(["-O3", "-fobjc-arc", "-fPIC", "-Wall", "-Wextra"]);
        if let Some(a) = arch {
            cc.args(["-arch", a]);
        }
        if let Ok(target) = env::var("MACOSX_DEPLOYMENT_TARGET") {
            if !target.is_empty() {
                cc.arg(format!("-mmacosx-version-min={target}"));
            }
        }
        let status = cc
            .args(["-c", src, "-o"])
            .arg(dst)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke clang for {src}: {e}"));
        assert!(status.success(), "clang failed compiling {src}");
    };

    let archive_lib = |dst_lib: &PathBuf, obj_path: &PathBuf| {
        let status = Command::new("ar")
            .args(["crus"])
            .arg(dst_lib)
            .arg(obj_path)
            .status()
            .expect("failed to invoke ar");
        assert!(status.success(), "ar failed archiving {}", dst_lib.display());
    };

    compile_objc("src/video/decode/macos_decode.m", &obj);
    archive_lib(&lib, &obj);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bd_macos_decode");
    for fw in [
        "Foundation",
        "AVFoundation",
        "CoreMedia",
        "CoreVideo",
        "VideoToolbox",
        "Accelerate",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }

    // Build precompiled Apple Metal compute library + runtime if xcrun metal is available.
    let air = out_dir.join("spatial_kernels.air");
    let metallib = out_dir.join("spatial_kernels.metallib");
    let metal_ok = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O2",
            "-fno-fast-math",
            "-Wall",
            "-Wextra",
            "-c",
            "src/video/metal/spatial_kernels.metal",
            "-o",
        ])
        .arg(&air)
        .status()
        .is_ok_and(|s| s.success());
    let metallib_ok = metal_ok
        && Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air)
            .arg("-o")
            .arg(&metallib)
            .status()
            .is_ok_and(|s| s.success());

    if metallib_ok {
        let metal_obj = out_dir.join("metal_runtime.o");
        let metal_lib = out_dir.join("libbd_macos_metal.a");
        compile_objc("src/video/metal/metal_runtime.m", &metal_obj);
        archive_lib(&metal_lib, &metal_obj);
        println!("cargo:rustc-link-lib=static=bd_macos_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-cfg=bd_has_metal_kernels");
    } else {
        println!("cargo:warning=xcrun metal toolchain unavailable; building bluedraft-spatial without Metal GPU compute");
    }
}
