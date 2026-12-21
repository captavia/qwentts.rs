use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn nvcc_exe_name() -> &'static str {
    if cfg!(windows) {
        "nvcc.exe"
    } else {
        "nvcc"
    }
}

fn find_nvcc() -> PathBuf {
    if let Ok(path) = env::var("NVCC") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return p;
        }
    }
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(dir) = env::var(var) {
            let candidate = Path::new(&dir).join("bin").join(nvcc_exe_name());
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    let locator = if cfg!(windows) { "where" } else { "which" };
    if let Ok(output) = Command::new(locator).arg("nvcc").output() {
        if output.status.success() {
            if let Some(first) = String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
            {
                return PathBuf::from(first);
            }
        }
    }
    if !cfg!(windows) {
        let fallback = PathBuf::from("/usr/local/cuda/bin/nvcc");
        if fallback.is_file() {
            return fallback;
        }
    }
    PathBuf::from(nvcc_exe_name())
}

fn compile_ptx(nvcc: &Path, src: &Path, dst: &Path, arch: &str) {
    let status = Command::new(nvcc)
        .args([
            "-ptx",
            "-O3",
            "--use_fast_math",
            &format!("-arch={arch}"),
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
            "nvcc failed compiling {} for {arch} (exit status: {status})",
            src.display()
        );
    }
}

fn main() {
    let cuda_arch_env = env::var("CUDA_ARCH").ok().filter(|s| !s.trim().is_empty());
    let base_arch = cuda_arch_env
        .clone()
        .unwrap_or_else(|| "compute_75".to_string());
    let sm80_arch = env::var("CUDA_ARCH_SM80")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            cuda_arch_env
                .as_ref()
                .filter(|a| !a.contains("75"))
                .cloned()
        })
        .unwrap_or_else(|| "compute_80".to_string());

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = find_nvcc();

    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH_SM80");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=kernels/common.cuh");

    let common_kernels = ["q8_gemv", "transformer_ops", "codec_ops"];
    for stem in common_kernels {
        let src = Path::new("kernels").join(format!("{stem}.cu"));
        let dst = out_dir.join(format!("{stem}.ptx"));
        println!("cargo:rerun-if-changed={}", src.display());
        compile_ptx(&nvcc, &src, &dst, &base_arch);
    }

    // Dual-PTX GEMM: Turing (sm_75 synchronous) + Ampere/Ada/Hopper/Blackwell (sm_80+ cp.async).
    let gemm_src = Path::new("kernels").join("gemm_f16.cu");
    println!("cargo:rerun-if-changed={}", gemm_src.display());
    compile_ptx(&nvcc, &gemm_src, &out_dir.join("gemm_f16_sm75.ptx"), "compute_75");
    compile_ptx(&nvcc, &gemm_src, &out_dir.join("gemm_f16_sm80.ptx"), &sm80_arch);
}
