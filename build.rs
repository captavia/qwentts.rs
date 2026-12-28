use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const PTX_MAGIC: &[u8; 4] = b"QPTX";
const PTX_PART_COUNT: usize = 5;
const PTX_HEADER_LEN: usize = 4 + 4 + PTX_PART_COUNT * 4;
const HASH_BITS: usize = 18;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MIN_MATCH: usize = 5;
const MAX_CHAIN: usize = 64;

fn minify_ptx(src: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    for line in src.lines() {
        let bytes = line.as_bytes();
        let mut clean = Vec::with_capacity(bytes.len());
        let mut in_quote = false;
        let mut escaped = false;
        let mut pending_space = false;
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_quote {
                clean.push(b);
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_quote = false;
                }
                i += 1;
                continue;
            }
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                break;
            }
            if b == b' ' || b == b'\t' || b == b'\r' {
                if !clean.is_empty() {
                    pending_space = true;
                }
                i += 1;
                continue;
            }
            if pending_space {
                clean.push(b' ');
                pending_space = false;
            }
            if b == b'"' {
                in_quote = true;
            }
            clean.push(b);
            i += 1;
        }
        if !clean.is_empty() {
            out.extend_from_slice(&clean);
            out.push(b'\n');
        }
    }
    out
}

#[inline]
fn hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - HASH_BITS)) as usize
}

#[inline]
fn varint_size(mut v: usize) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

#[inline]
fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(data: &[u8], pos: &mut usize) -> usize {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return val;
        }
        shift += 7;
        assert!(shift < 64, "varint overflow in ptx_bundle");
    }
}

fn find_best_match(
    blob: &[u8],
    head: &[i32],
    prev: &[i32],
    pos: usize,
    max_end: usize,
) -> (usize, usize) {
    let h = hash4(blob, pos);
    let mut cand = head[h];
    let mut steps = 0usize;
    let mut best_len = 0usize;
    let mut best_off = 0usize;
    let mut best_gain = 0isize;
    let limit = max_end - pos;

    while cand >= 0 && steps < MAX_CHAIN {
        let c = cand as usize;
        if blob[c..c + 4] == blob[pos..pos + 4] {
            let mut ml = 4usize;
            while ml < limit && blob[c + ml] == blob[pos + ml] {
                ml += 1;
            }
            if ml >= MIN_MATCH {
                let off = pos - c;
                let cost = 1 + varint_size(off) + if ml - MIN_MATCH >= 15 { varint_size(ml - MIN_MATCH - 15) } else { 0 };
                let gain = ml as isize - cost as isize;
                if gain > best_gain {
                    best_gain = gain;
                    best_len = ml;
                    best_off = off;
                    if ml >= 256 {
                        break;
                    }
                }
            }
        }
        cand = prev[c];
        steps += 1;
    }
    (best_len, best_off)
}

fn compress_ptx_bundle(parts: [&[u8]; PTX_PART_COUNT]) -> Vec<u8> {
    let total_len: usize = parts.iter().map(|p| p.len()).sum();
    let mut blob = Vec::with_capacity(total_len);
    for p in parts {
        blob.extend_from_slice(p);
    }

    let mut out = Vec::with_capacity(PTX_HEADER_LEN + total_len / 3);
    out.extend_from_slice(PTX_MAGIC);
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    for p in parts {
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
    }

    if total_len == 0 {
        return out;
    }

    let mut head = vec![-1i32; HASH_SIZE];
    let mut prev = vec![-1i32; total_len];
    let max_end = total_len.saturating_sub(1);
    let mut anchor = 0usize;
    let mut i = 0usize;

    while i + MIN_MATCH <= max_end {
        let (best_len, best_off) = find_best_match(&blob, &head, &prev, i, max_end);
        let h = hash4(&blob, i);
        prev[i] = head[h];
        head[h] = i as i32;

        if best_len < MIN_MATCH {
            i += 1;
            continue;
        }

        // 1-step lazy match check for better compression on near-identical PTX blocks.
        if best_len < 64 && i + 1 + MIN_MATCH <= max_end {
            let (next_len, _) = find_best_match(&blob, &head, &prev, i + 1, max_end);
            if next_len > best_len + 1 {
                i += 1;
                continue;
            }
        }

        let lit_len = i - anchor;
        let ml_code = best_len - MIN_MATCH;
        let token = ((lit_len.min(15) as u8) << 4) | (ml_code.min(15) as u8);
        out.push(token);
        if lit_len >= 15 {
            put_varint(&mut out, lit_len - 15);
        }
        out.extend_from_slice(&blob[anchor..i]);
        put_varint(&mut out, best_off);
        if ml_code >= 15 {
            put_varint(&mut out, ml_code - 15);
        }

        let next_i = i + best_len;
        let ins_end = next_i.min(max_end.saturating_sub(3));
        for k in (i + 1)..ins_end {
            let hk = hash4(&blob, k);
            prev[k] = head[hk];
            head[hk] = k as i32;
        }
        i = next_i;
        anchor = i;
    }

    let lit_len = total_len - anchor;
    out.push((lit_len.min(15) as u8) << 4);
    if lit_len >= 15 {
        put_varint(&mut out, lit_len - 15);
    }
    out.extend_from_slice(&blob[anchor..total_len]);
    out
}

fn decompress_ptx_bundle(data: &[u8]) -> [Vec<u8>; PTX_PART_COUNT] {
    assert!(data.len() >= PTX_HEADER_LEN && &data[..4] == PTX_MAGIC);
    let total_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut lens = [0usize; PTX_PART_COUNT];
    let mut sum_lens = 0usize;
    for (idx, len) in lens.iter_mut().enumerate() {
        let off = 8 + idx * 4;
        *len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        sum_lens += *len;
    }
    assert_eq!(sum_lens, total_len);

    let mut out = Vec::with_capacity(total_len);
    let mut pos = PTX_HEADER_LEN;
    while out.len() < total_len {
        let token = data[pos];
        pos += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            lit_len += read_varint(data, &mut pos);
        }
        out.extend_from_slice(&data[pos..pos + lit_len]);
        pos += lit_len;
        if out.len() == total_len {
            break;
        }
        let offset = read_varint(data, &mut pos);
        assert!(offset >= 1 && offset <= out.len());
        let mut match_len = (token & 0x0F) as usize + MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len += read_varint(data, &mut pos);
        }
        assert!(out.len() + match_len <= total_len);
        let start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            for _ in 0..match_len {
                let b = out[out.len() - offset];
                out.push(b);
            }
        }
    }
    assert_eq!(pos, data.len());
    assert_eq!(out.len(), total_len);

    let mut cursor = 0usize;
    std::array::from_fn(|i| {
        let end = cursor + lens[i];
        let part = out[cursor..end].to_vec();
        cursor = end;
        part
    })
}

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

    let ptx_names = [
        "q8_gemv.ptx",
        "transformer_ops.ptx",
        "codec_ops.ptx",
        "gemm_f16_sm75.ptx",
        "gemm_f16_sm80.ptx",
    ];
    let minified: [Vec<u8>; PTX_PART_COUNT] = std::array::from_fn(|i| {
        let p = out_dir.join(ptx_names[i]);
        let txt = fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
        minify_ptx(&txt)
    });

    let bundle = compress_ptx_bundle([
        &minified[0],
        &minified[1],
        &minified[2],
        &minified[3],
        &minified[4],
    ]);
    let check = decompress_ptx_bundle(&bundle);
    for i in 0..PTX_PART_COUNT {
        assert_eq!(
            check[i], minified[i],
            "PTX bundle round-trip mismatch for {}",
            ptx_names[i]
        );
    }

    let bundle_path = out_dir.join("ptx_bundle.bin");
    fs::write(&bundle_path, &bundle)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", bundle_path.display()));
}
