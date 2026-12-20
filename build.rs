use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> PathBuf {
    if let Ok(path) = env::var("NVCC") {
        let p = PathBuf::from(path);
        if p.exists() {
            return p;
        }
    }
    if let Ok(output) = Command::new("which").arg("nvcc").output() {
        if output.status.success() {
            let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !s.is_empty() {
                return PathBuf::from(s);
            }
        }
    }
    let fallback = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if fallback.exists() {
        return fallback;
    }
    PathBuf::from("nvcc")
}

fn main() {
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_87".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = find_nvcc();

    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-changed=kernels/common.cuh");

    let kernels = ["q8_gemv", "transformer_ops", "codec_ops", "gemm_f16"];
    for stem in kernels {
        let src = Path::new("kernels").join(format!("{stem}.cu"));
        let dst = out_dir.join(format!("{stem}.ptx"));
        println!("cargo:rerun-if-changed={}", src.display());

        let status = Command::new(&nvcc)
            .args([
                "-ptx",
                "-O3",
                "--use_fast_math",
                &format!("-arch={cuda_arch}"),
                "-I",
                "kernels",
                src.to_str().unwrap(),
                "-o",
                dst.to_str().unwrap(),
            ])
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", nvcc.display()));

        if !status.success() {
            panic!(
                "nvcc failed compiling {} for {cuda_arch} (exit status: {status})",
                src.display()
            );
        }
    }
}
