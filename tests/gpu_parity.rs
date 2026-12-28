use cudarc::driver::{LaunchConfig, PushKernelArg};
use half::f16;
use qwentts_rs::cuda::{ops, CudaRuntime, Q8SoaMatrix};
use qwentts_rs::philox::philox_uniform_one;
use qwentts_rs::sampling::{apply_suppress, sample_top_k_p};
use std::sync::Mutex;
use std::time::Instant;

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn try_cuda_runtime() -> Option<CudaRuntime> {
    let require_gpu = std::env::var("QWENTTS_REQUIRE_GPU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    match CudaRuntime::new(0) {
        Ok(rt) => Some(rt),
        Err(e) if require_gpu => {
            panic!("CUDA device 0 required (QWENTTS_REQUIRE_GPU=1): {e:#}");
        }
        Err(e) => {
            eprintln!("[skip] CUDA runtime unavailable ({e}); skipping GPU test");
            None
        }
    }
}

fn quantize_q8_32_cpu(src: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for (chunk, dst) in src.chunks_exact(32).zip(out.chunks_exact_mut(32)) {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = f16::from_f32(amax / 127.0).to_f32();
        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for i in 0..32 {
            let q = (chunk[i] * inv_d).round_ties_even().clamp(-127.0, 127.0);
            dst[i] = d * q;
        }
    }
    out
}

fn det_q8_soa(rt: &CudaRuntime, nrows: usize, ncols: usize, seed: u32) -> (Q8SoaMatrix, Vec<f32>) {
    let nb = ncols / 32;
    let mut qs = vec![0i8; nrows * ncols];
    let mut ds = vec![f16::ZERO; nrows * nb];
    let mut f32_ref = vec![0.0f32; nrows * ncols];
    let mut s = seed.wrapping_add(1);
    let mut next = || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        s
    };
    for r in 0..nrows {
        for b in 0..nb {
            let d = 0.003 + ((next() & 0xff) as f32) * 0.00003;
            let dh = f16::from_f32(d);
            ds[r * nb + b] = dh;
            let df = dh.to_f32();
            for i in 0..32 {
                let q = ((next() % 127) as i32 - 63) as i8;
                qs[r * ncols + b * 32 + i] = q;
                f32_ref[r * ncols + b * 32 + i] = df * (q as f32);
            }
        }
    }
    (
        Q8SoaMatrix {
            qs: rt.stream.clone_htod(&qs).unwrap(),
            ds: rt.stream.clone_htod(&ds).unwrap(),
            nrows,
            ncols,
        },
        f32_ref,
    )
}

fn det_vec_f32(n: usize, scale: f32, bias: f32, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 16) & 0x3ff) as f32 / 1024.0 - 0.5) * scale + bias
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > m || d.is_nan() {
            m = d;
        }
    }
    m
}

#[test]
fn gpu_w8a16_gemm_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut rt) = try_cuda_runtime() else {
        return;
    };
    for (m, n, k, with_bias) in [
        (256, 16, 1024, false),   // 128x32 exact
        (250, 23, 512, true),     // 128x32 tail M, N + bias
        (384, 64, 1024, true),    // 128x64 exact + bias
        (300, 75, 768, false),    // 128x64 tail
        (512, 128, 1024, true),   // 128x128 exact + bias
        (333, 137, 256, true),    // 128x128 tail M, N + bias
    ] {
        let (w, _) = det_q8_soa(&rt, m, k, (m + n + k) as u32);
        let x_h = det_vec_f32(n * k, 1.0, 0.0, (m * 3 + n) as u32);
        let x_dev = rt.upload_f32(&x_h).unwrap();
        let bias_h = det_vec_f32(m, 0.5, 0.0, 99);
        let bias_dev = rt.upload_f32(&bias_h).unwrap();

        // Reference: dequant_q8_0_soa_to_f16 + gemm_f16_to_f32 + add_bias_f32
        let mut w_f16 = unsafe { rt.stream.alloc::<f16>(m * k).unwrap() };
        ops::dequant_q8_soa_to_f16(&rt, &w, &mut w_f16).unwrap();
        ops::cast_x_to_f16_scratch(&mut rt, &x_dev, n * k).unwrap();
        let mut y_ref = unsafe { rt.stream.alloc::<f32>(n * m).unwrap() };
        ops::gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            ops::GemmOp::T,
            ops::GemmOp::N,
            m as i32,
            n as i32,
            k as i32,
            &w_f16,
            k as i32,
            &rt.x_f16_scratch,
            k as i32,
            &mut y_ref,
            m as i32,
        )
        .unwrap();
        if with_bias {
            ops::add_bias_f32(&rt, &mut y_ref, &bias_dev, n, m).unwrap();
        }
        let ref_h = rt.stream.clone_dtoh(&y_ref).unwrap();

        // New fused W8A16 kernel
        let mut y_new = unsafe { rt.stream.alloc::<f32>(n * m).unwrap() };
        ops::gemm_q8_f16_to_f32_tn(
            &rt,
            &w,
            &rt.x_f16_scratch,
            if with_bias { Some(&bias_dev) } else { None },
            &mut y_new,
            n,
        )
        .unwrap();
        let new_h = rt.stream.clone_dtoh(&y_new).unwrap();

        let diff = max_abs_diff(&ref_h, &new_h);
        assert!(
            diff <= 1e-4,
            "W8A16 GEMM (m={m}, n={n}, k={k}, bias={with_bias}) max_diff={diff}"
        );
    }
}

#[test]
fn gpu_implicit_conv1d_and_oc1_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rt) = try_cuda_runtime() else {
        return;
    };

    // 1. Implicit-im2col causal Conv1d across k=3,7, dilations=1,3,9, with/without hist.
    for (ic, oc, t, k, dil, hist_len) in [
        (64, 128, 160, 3, 1, 2),
        (96, 96, 200, 7, 1, 6),
        (48, 32, 130, 7, 3, 18),
        (32, 160, 97, 7, 9, 54),
        (64, 64, 65, 7, 1, 0),
    ] {
        let x_h = det_vec_f32(ic * t, 0.8, 0.0, (ic + oc + k) as u32);
        let hist_h = if hist_len > 0 {
            det_vec_f32(ic * hist_len, 0.8, 0.0, (ic + dil) as u32)
        } else {
            Vec::new()
        };
        let w_h: Vec<f16> = det_vec_f32(oc * ic * k, 0.2, 0.0, (oc + k + dil) as u32)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let b_h = det_vec_f32(oc, 0.3, 0.0, 42);

        let x_dev = rt.upload_f32(&x_h).unwrap();
        let hist_dev = if hist_len > 0 {
            Some(rt.upload_f32(&hist_h).unwrap())
        } else {
            None
        };
        let w_dev = rt.upload_f16(&w_h).unwrap();
        let b_dev = rt.upload_f32(&b_h).unwrap();

        // Explicit im2col_1d_causal_hist_f16 + gemm_f16 + add_bias_ch_first_f32 reference
        let ick = ic * k;
        let mut col = unsafe { rt.stream.alloc::<f16>(t * ick).unwrap() };
        let null_ptr: u64 = 0;
        let (ici, oci, ti, ki, di, hli, zero_i) = (
            ic as i32,
            oc as i32,
            t as i32,
            k as i32,
            dil as i32,
            hist_len as i32,
            0i32,
        );
        unsafe {
            let mut b = rt.stream.launch_builder(&rt.kernels.im2col_1d_causal_hist_f16);
            if let Some(ref hd) = hist_dev {
                b.arg(hd);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(&x_dev)
                .arg(&mut col)
                .arg(&ici)
                .arg(&hli)
                .arg(&ti)
                .arg(&ki)
                .arg(&di)
                .arg(&zero_i)
                .arg(&ti)
                .launch(LaunchConfig {
                    grid_dim: (((t * ick) as u32).div_ceil(256).min(65535), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        let mut y_ref = unsafe { rt.stream.alloc::<f32>(oc * t).unwrap() };
        ops::gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            ops::GemmOp::T,
            ops::GemmOp::N,
            ti,
            oci,
            ick as i32,
            &col,
            ick as i32,
            &w_dev,
            ick as i32,
            &mut y_ref,
            ti,
        )
        .unwrap();
        ops::add_bias_ch_first_f32(&rt, &mut y_ref, &b_dev, oc, t).unwrap();
        let ref_h = rt.stream.clone_dtoh(&y_ref).unwrap();

        let mut y_new = unsafe { rt.stream.alloc::<f32>(oc * t).unwrap() };
        ops::launch_conv1d_causal_implicit_f16_f32(
            &rt,
            hist_dev.as_ref(),
            &x_dev,
            &w_dev,
            Some(&b_dev),
            &mut y_new,
            ic,
            oc,
            t,
            k,
            dil,
            hist_len,
        )
        .unwrap();
        let new_h = rt.stream.clone_dtoh(&y_new).unwrap();
        let diff = max_abs_diff(&ref_h, &new_h);
        assert!(
            diff <= 1e-4,
            "implicit conv1d (ic={ic}, oc={oc}, t={t}, k={k}, dil={dil}, hist={hist_len}) max_diff={diff}"
        );
    }

    // 2. Dedicated dac_post OC=1 kernel (IC=96, K=7, hist=6) + fused clamp(-1, 1).
    let (ic, t, hist_len) = (96usize, 1920usize, 6usize);
    let x_h = det_vec_f32(ic * t, 1.0, 0.0, 77);
    let hist_h = det_vec_f32(ic * hist_len, 1.0, 0.0, 78);
    let w_h: Vec<f16> = det_vec_f32(ic * 7, 0.25, 0.0, 79)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let b_h = vec![0.12f32];
    let x_dev = rt.upload_f32(&x_h).unwrap();
    let hist_dev = rt.upload_f32(&hist_h).unwrap();
    let w_dev = rt.upload_f16(&w_h).unwrap();
    let b_dev = rt.upload_f32(&b_h).unwrap();
    let mut y_gpu = unsafe { rt.stream.alloc::<f32>(t).unwrap() };
    ops::conv1d_oc1_k7_hist_clamp_f32(
        &rt,
        Some(&hist_dev),
        &x_dev,
        &w_dev,
        Some(&b_dev),
        &mut y_gpu,
        ic,
        hist_len,
        t,
        -1.0,
        1.0,
    )
    .unwrap();
    let y_h = rt.stream.clone_dtoh(&y_gpu).unwrap();
    let mut y_ref = vec![0.0f32; t];
    for ti in 0..t {
        let mut acc = b_h[0];
        for c in 0..ic {
            for k in 0..7 {
                let st = ti as isize - (6 - k) as isize;
                let v = if st >= 0 {
                    x_h[c * t + st as usize]
                } else {
                    hist_h[c * hist_len + (hist_len as isize + st) as usize]
                };
                acc += v * w_h[c * 7 + k].to_f32();
            }
        }
        y_ref[ti] = acc.clamp(-1.0, 1.0);
    }
    let diff = max_abs_diff(&y_ref, &y_h);
    assert!(diff <= 1e-4, "conv1d_oc1_k7_hist_clamp_f32 max_diff={diff}");
}

#[test]
fn gpu_padded_transconv1d_stateful_multitile_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut rt) = try_cuda_runtime() else {
        return;
    };
    // Force multi-tile (> 3,000,000 elements) AND single-tile odd t_in.
    for (ic, oc, t_in, stride) in [
        (64, 32, 129, 8),      // single-tile, t_ext = 130 (non-multiple of 8)
        (192, 96, 1280, 6),    // t_ext = 1281, ock=1152 -> 1.47M (single tile)
        (192, 384, 1500, 3),   // ock=2304 -> 3.45M > 3M => multi-tile stateful!
    ] {
        let k = 2 * stride;
        let prev_h = det_vec_f32(ic, 0.5, 0.0, 101);
        let x_h = det_vec_f32(ic * t_in, 0.5, 0.0, 102);
        let w_h: Vec<f16> = det_vec_f32(ic * oc * k, 0.05, 0.0, 103)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let b_h = det_vec_f32(oc, 0.1, 0.0, 104);

        let mut prev_dev = rt.upload_f32(&prev_h).unwrap();
        let x_dev = rt.upload_f32(&x_h).unwrap();
        let w_dev = rt.upload_f16(&w_h).unwrap();
        let b_dev = rt.upload_f32(&b_h).unwrap();
        let mut y_dev = unsafe { rt.stream.alloc::<f32>(oc * t_in * stride).unwrap() };

        ops::transconv1d_causal_stateful_f16(
            &mut rt,
            &mut prev_dev,
            true,
            &x_dev,
            &w_dev,
            &b_dev,
            &mut y_dev,
            ic,
            oc,
            t_in,
            k,
            stride,
        )
        .unwrap();
        let y_gpu = rt.stream.clone_dtoh(&y_dev).unwrap();

        // Spot-check sample points across tile boundaries against exact CPU formula.
        let t_out = t_in * stride;
        let mut max_diff = 0.0f32;
        let check_ts = [0usize, 1, stride - 1, stride, t_out / 2, t_out - stride, t_out - 1];
        for c in (0..oc).step_by(oc.max(1) / 8) {
            for &to in &check_ts {
                let t_global = to + stride; // y_out_shift = stride
                let mut acc = b_h[c];
                let k_start = t_global % stride;
                let mut kk = k_start;
                while kk < k {
                    let t_ext = (t_global - kk) / stride;
                    if t_ext <= t_in {
                        for i in 0..ic {
                            let xv = if t_ext == 0 {
                                prev_h[i]
                            } else {
                                x_h[i * t_in + (t_ext - 1)]
                            };
                            let wv = w_h[i * (oc * k) + c * k + kk].to_f32();
                            acc += f16::from_f32(xv).to_f32() * wv;
                        }
                    }
                    kk += stride;
                }
                max_diff = max_diff.max((acc - y_gpu[c * t_out + to]).abs());
            }
        }
        assert!(
            max_diff <= 1e-3,
            "transconv1d_causal_stateful_f16 (ic={ic}, oc={oc}, t_in={t_in}, s={stride}) max_diff={max_diff}"
        );
    }
}

#[test]
fn gpu_gemv_norms_rope_transpose_and_rvq_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut rt) = try_cuda_runtime() else {
        return;
    };
    rt.ensure_q8_1_scratch(2, 4096).unwrap();

    // 1. rms_norm_f32 (single-pass float4) & rms_norm_quantize_q8_1_with_f32_out
    let (rows, dim) = (5usize, 1024usize);
    let x_h = det_vec_f32(rows * dim, 2.0, 0.1, 1);
    let w_h = det_vec_f32(dim, 0.5, 1.0, 2);
    let x_dev = rt.upload_f32(&x_h).unwrap();
    let w_dev = rt.upload_f32(&w_h).unwrap();
    let mut y_rms = unsafe { rt.stream.alloc::<f32>(rows * dim).unwrap() };
    ops::rms_norm_f32(&rt, &x_dev, &w_dev, &mut y_rms, rows, dim, 1e-6).unwrap();
    let rms_h = rt.stream.clone_dtoh(&y_rms).unwrap();

    let mut y_fused = unsafe { rt.stream.alloc::<f32>(rows * dim).unwrap() };
    ops::rms_norm_quantize_q8_1_with_f32_out(&mut rt, &x_dev, &w_dev, &mut y_fused, rows, dim, 1e-6)
        .unwrap();
    let fused_h = rt.stream.clone_dtoh(&y_fused).unwrap();
    assert!(max_abs_diff(&rms_h, &fused_h) <= 1e-5);

    // CPU reference check for rms_norm
    let mut ref_rms = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let ss: f32 = x_h[r * dim..(r + 1) * dim].iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / dim as f32 + 1e-6).sqrt();
        for i in 0..dim {
            ref_rms[r * dim + i] = x_h[r * dim + i] * inv * w_h[i];
        }
    }
    assert!(max_abs_diff(&ref_rms, &rms_h) <= 1e-4);

    // 2. layer_norm_f32 (single-pass float4)
    let b_h = det_vec_f32(dim, 0.3, 0.0, 3);
    let b_dev = rt.upload_f32(&b_h).unwrap();
    let mut y_ln = unsafe { rt.stream.alloc::<f32>(rows * dim).unwrap() };
    ops::layer_norm_f32(&rt, &x_dev, &w_dev, &b_dev, &mut y_ln, rows, dim, 1e-6).unwrap();
    let ln_h = rt.stream.clone_dtoh(&y_ln).unwrap();
    let mut ref_ln = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let mean: f32 = x_h[r * dim..(r + 1) * dim].iter().sum::<f32>() / dim as f32;
        let var: f32 = x_h[r * dim..(r + 1) * dim]
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f32>()
            / dim as f32;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for i in 0..dim {
            ref_ln[r * dim + i] = (x_h[r * dim + i] - mean) * inv * w_h[i] + b_h[i];
        }
    }
    assert!(max_abs_diff(&ref_ln, &ln_h) <= 1e-4);

    // 3. 2-row smem GEMV (n1, n1_add, qkv_n1) & 8-warp 4-row glu_q8_soa_n1
    let (m, k) = (259usize, 1024usize); // odd m to test boundary tail!
    let (wq, wq_f) = det_q8_soa(&rt, m, k, 10);
    let (wk, wk_f) = det_q8_soa(&rt, 129, k, 11);
    let (wv, wv_f) = det_q8_soa(&rt, 129, k, 12);
    let x1_h = det_vec_f32(k, 1.0, 0.0, 13);
    let x1_dev = rt.upload_f32(&x1_h).unwrap();
    let bias1_h = det_vec_f32(m, 0.2, 0.0, 14);
    let bias1_dev = rt.upload_f32(&bias1_h).unwrap();
    ops::quantize_into_scratch(&mut rt, &x1_dev, k, 1).unwrap();
    let mut y1 = unsafe { rt.stream.alloc::<f32>(m).unwrap() };
    ops::gemv_q8_soa_from_q8_1(&rt, &wq, Some(&bias1_dev), &mut y1, 1).unwrap();
    let y1_h = rt.stream.clone_dtoh(&y1).unwrap();
    let x1_q = quantize_q8_32_cpu(&x1_h);
    let mut y1_ref = vec![0.0f32; m];
    for r in 0..m {
        let mut s = bias1_h[r];
        for c in 0..k {
            s += wq_f[r * k + c] * x1_q[c];
        }
        y1_ref[r] = s;
    }
    assert!(
        max_abs_diff(&y1_ref, &y1_h) <= 1e-2,
        "n1 max_diff={}",
        max_abs_diff(&y1_ref, &y1_h)
    );

    // n1_add
    let init_h = det_vec_f32(m, 1.0, 0.0, 15);
    let mut y_add = rt.upload_f32(&init_h).unwrap();
    ops::gemv_q8_soa_n1_add_from_q8_1(&rt, &wq, &mut y_add).unwrap();
    let y_add_h = rt.stream.clone_dtoh(&y_add).unwrap();
    for r in 0..m {
        let expected = init_h[r] + (y1_ref[r] - bias1_h[r]);
        assert!((y_add_h[r] - expected).abs() <= 1e-2);
    }

    // qkv_n1 with odd boundaries
    let mut q_d = unsafe { rt.stream.alloc::<f32>(m).unwrap() };
    let mut k_d = unsafe { rt.stream.alloc::<f32>(129).unwrap() };
    let mut v_d = unsafe { rt.stream.alloc::<f32>(129).unwrap() };
    ops::gemv_q8_soa_qkv_n1_from_q8_1(&rt, &wq, &wk, &wv, &mut q_d, &mut k_d, &mut v_d).unwrap();
    let k_h = rt.stream.clone_dtoh(&k_d).unwrap();
    let v_h = rt.stream.clone_dtoh(&v_d).unwrap();
    for r in 0..129 {
        let mut sk = 0.0f32;
        let mut sv = 0.0f32;
        for c in 0..k {
            sk += wk_f[r * k + c] * x1_q[c];
            sv += wv_f[r * k + c] * x1_q[c];
        }
        assert!((k_h[r] - sk).abs() <= 1e-2);
        assert!((v_h[r] - sv).abs() <= 1e-2);
    }

    // 8-warp 4-row SwiGLU + quantize -> down_proj (exact W8A8 CPU reference)
    let (inter, h_dim) = (256usize, 1024usize);
    let (wg, wg_f) = det_q8_soa(&rt, inter, h_dim, 20);
    let (wu, wu_f) = det_q8_soa(&rt, inter, h_dim, 21);
    let (wd, wd_f) = det_q8_soa(&rt, 128, inter, 22);
    ops::gemv_q8_soa_glu_q8_soa_n1_to_b(&mut rt, &wg, &wu).unwrap();
    let mut y_down = rt.stream.alloc_zeros::<f32>(128).unwrap();
    ops::gemv_q8_soa_n1_add_from_q8_1_b(&rt, &wd, &mut y_down).unwrap();
    let y_down_h = rt.stream.clone_dtoh(&y_down).unwrap();
    let mut mid_ref = vec![0.0f32; inter];
    for r in 0..inter {
        let mut sg = 0.0f32;
        let mut su = 0.0f32;
        for c in 0..h_dim {
            sg += wg_f[r * h_dim + c] * x1_q[c];
            su += wu_f[r * h_dim + c] * x1_q[c];
        }
        mid_ref[r] = (sg / (1.0 + (-sg).exp())) * su;
    }
    let mid_q = quantize_q8_32_cpu(&mid_ref);
    let mut down_ref = vec![0.0f32; 128];
    for r in 0..128 {
        for c in 0..inter {
            down_ref[r] += wd_f[r * inter + c] * mid_q[c];
        }
    }
    let ddiff = max_abs_diff(&down_ref, &y_down_h);
    assert!(ddiff <= 1e-2, "glu_q8_soa_n1 -> down max_diff={ddiff}");

    // 4. 1-warp vectorized qk_norm_rope_table_kv_write_decode_f16 vs reference kernel
    let (nq, nkv, pos, max_seq, theta, eps) = (16usize, 8usize, 17usize, 64usize, 1_000_000.0f32, 1e-6f32);
    let q_init = det_vec_f32(nq * 128, 1.0, 0.0, 30);
    let k_init = det_vec_f32(nkv * 128, 1.0, 0.0, 31);
    let v_init = det_vec_f32(nkv * 128, 1.0, 0.0, 32);
    let qw = det_vec_f32(128, 0.3, 1.0, 33);
    let kw = det_vec_f32(128, 0.3, 1.0, 34);
    let mut cos_h = vec![0.0f32; max_seq * 64];
    let mut sin_h = vec![0.0f32; max_seq * 64];
    for p in 0..max_seq {
        for d in 0..64 {
            let freq = theta.powf(-2.0 * (d as f32) / 128.0);
            let ang = (p as f32) * freq;
            cos_h[p * 64 + d] = ang.cos();
            sin_h[p * 64 + d] = ang.sin();
        }
    }
    let mut q_ref = rt.upload_f32(&q_init).unwrap();
    let mut q_new = rt.upload_f32(&q_init).unwrap();
    let k_d = rt.upload_f32(&k_init).unwrap();
    let v_d = rt.upload_f32(&v_init).unwrap();
    let qw_d = rt.upload_f32(&qw).unwrap();
    let kw_d = rt.upload_f32(&kw).unwrap();
    let cos_d = rt.upload_f32(&cos_h).unwrap();
    let sin_d = rt.upload_f32(&sin_h).unwrap();
    let mut kc_ref = rt.stream.alloc_zeros::<f16>(nkv * max_seq * 128).unwrap();
    let mut vc_ref = rt.stream.alloc_zeros::<f16>(nkv * max_seq * 128).unwrap();
    let mut kc_new = rt.stream.alloc_zeros::<f16>(nkv * max_seq * 128).unwrap();
    let mut vc_new = rt.stream.alloc_zeros::<f16>(nkv * max_seq * 128).unwrap();
    ops::qk_norm_rope_kv_write_decode_f16(
        &rt, &mut q_ref, &k_d, &v_d, &qw_d, &kw_d, &mut kc_ref, &mut vc_ref, nq, nkv, 128, None, pos, max_seq, theta, eps,
    ).unwrap();
    ops::qk_norm_rope_table_kv_write_decode_f16(
        &rt, &mut q_new, &k_d, &v_d, &qw_d, &kw_d, &cos_d, &sin_d, &mut kc_new, &mut vc_new, nq, nkv, None, pos, max_seq, eps,
    ).unwrap();
    assert!(max_abs_diff(&rt.stream.clone_dtoh(&q_ref).unwrap(), &rt.stream.clone_dtoh(&q_new).unwrap()) <= 1e-5);
    let kc_r: Vec<f32> = rt.stream.clone_dtoh(&kc_ref).unwrap().into_iter().map(f16::to_f32).collect();
    let kc_n: Vec<f32> = rt.stream.clone_dtoh(&kc_new).unwrap().into_iter().map(f16::to_f32).collect();
    let kc_diff = max_abs_diff(&kc_r, &kc_n);
    assert!(kc_diff <= 2e-3, "qk_norm_rope_table kc_diff={kc_diff}");
    let vc_r: Vec<f32> = rt.stream.clone_dtoh(&vc_ref).unwrap().into_iter().map(f16::to_f32).collect();
    let vc_n: Vec<f32> = rt.stream.clone_dtoh(&vc_new).unwrap().into_iter().map(f16::to_f32).collect();
    let vc_diff = max_abs_diff(&vc_r, &vc_n);
    assert!(vc_diff <= 1e-5, "qk_norm_rope_table vc_diff={vc_diff}");

    // 5. Coalesced transpose_2d_f32 & transpose_add_scaled_ct_f32
    let (tr, tc) = (73usize, 131usize);
    let src_h = det_vec_f32(tr * tc, 2.0, 0.0, 40);
    let src_d = rt.upload_f32(&src_h).unwrap();
    let mut dst_d = unsafe { rt.stream.alloc::<f32>(tr * tc).unwrap() };
    ops::transpose_2d_f32(&rt, &src_d, &mut dst_d, tr, tc).unwrap();
    let dst_h = rt.stream.clone_dtoh(&dst_d).unwrap();
    for r in 0..tr {
        for c in 0..tc {
            assert_eq!(dst_h[c * tr + r], src_h[r * tc + c]);
        }
    }
    let gamma_h = det_vec_f32(tc, 0.5, 0.2, 41);
    let gamma_d = rt.upload_f32(&gamma_h).unwrap();
    let base_ct = det_vec_f32(tc * tr, 1.0, 0.0, 42);
    let mut out_ct = rt.upload_f32(&base_ct).unwrap();
    ops::transpose_add_scaled_ct_f32(&rt, &mut out_ct, &src_d, &gamma_d, tr, tc).unwrap();
    let out_ct_h = rt.stream.clone_dtoh(&out_ct).unwrap();
    for c in 0..tc {
        for r in 0..tr {
            let exp = base_ct[c * tr + r] + src_h[r * tc + c] * gamma_h[c];
            assert!((out_ct_h[c * tr + r] - exp).abs() <= 1e-5);
        }
    }

    // 6. rvq_gather_sum_f16 parity
    let (nq_r, cb_sz, t_r, d_r) = (4usize, 32usize, 9usize, 256usize);
    let cb_f16: Vec<f16> = det_vec_f32(nq_r * cb_sz * d_r, 1.0, 0.0, 50)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let codes_h: Vec<i32> = (0..nq_r * t_r).map(|i| ((i * 7 + 3) % cb_sz) as i32).collect();
    let cb_d = rt.upload_f16(&cb_f16).unwrap();
    let codes_d = rt.stream.clone_htod(&codes_h).unwrap();
    let mut out_rvq = unsafe { rt.stream.alloc::<f16>(t_r * d_r).unwrap() };
    let codes_view = codes_d.slice(0..nq_r * t_r);
    ops::rvq_gather_sum_f16(&rt, &cb_d, &codes_view, &mut out_rvq, nq_r, cb_sz, t_r, d_r).unwrap();
    let out_rvq_h = rt.stream.clone_dtoh(&out_rvq).unwrap();
    for t in 0..t_r {
        for d in 0..d_r {
            let mut acc = 0.0f32;
            for q in 0..nq_r {
                let c = codes_h[q * t_r + t] as usize;
                acc += cb_f16[(q * cb_sz + c) * d_r + d].to_f32();
            }
            let exp = f16::from_f32(acc).to_f32();
            assert!((out_rvq_h[t * d_r + d].to_f32() - exp).abs() <= 1e-4);
        }
    }
}

#[test]
fn gpu_philox_and_talker_c0_sampler_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rt) = try_cuda_runtime() else {
        return;
    };

    // 1. fill_philox_uniforms_16 bit-exact vs src/philox.rs
    let seed = 0xDEAD_BEEF_1234_5678u64;
    let seed_d = rt.stream.clone_htod(&[seed]).unwrap();
    let mut u0_d = unsafe { rt.stream.alloc::<f32>(1).unwrap() };
    let mut u15_d = unsafe { rt.stream.alloc::<f32>(15).unwrap() };
    for step in [0i32, 1, 7, 123] {
        let step_d = rt.stream.clone_htod(&[step]).unwrap();
        ops::fill_philox_uniforms_16(&rt, &seed_d, &step_d, &mut u0_d, &mut u15_d).unwrap();
        let u0 = rt.stream.clone_dtoh(&u0_d).unwrap()[0];
        let u15 = rt.stream.clone_dtoh(&u15_d).unwrap();
        let exp0 = philox_uniform_one(seed, (step as u64) * 16, 0);
        assert_eq!(u0.to_bits(), exp0.to_bits(), "philox u0 mismatch at step={step}");
        for g in 0..15 {
            let ex = philox_uniform_one(seed, (step as u64) * 16 + 1 + g as u64, 0);
            assert_eq!(u15[g].to_bits(), ex.to_bits(), "philox u15[{g}] mismatch at step={step}");
        }
    }

    // 2. sample_talker_c0_f32 across greedy, rep_pen, top_k, top_p, and P=4096 fallback
    let vocab = 3072usize;
    let suppress_lo = vocab - 1024;
    let eos_id = 2150i32;
    let logits_base = det_vec_f32(vocab, 4.0, 0.0, 777);
    let logits_d = rt.upload_f32(&logits_base).unwrap();
    let mut dst_d = rt.stream.alloc_zeros::<i32>(1).unwrap();

    for (name, temp, top_k, top_p, rep_pen, history) in [
        ("greedy", 0.0f32, 50usize, 1.0f32, 1.0f32, vec![]),
        ("topk_rep", 0.9, 50, 0.9, 1.05, vec![12, 42, 100, 500, 1000]),
        ("fallback_flat", 100.0, 0, 1.0, 1.0, vec![5, 19, 250]),
    ] {
        let mut l_cpu = logits_base.clone();
        apply_suppress(&mut l_cpu, suppress_lo, vocab, eos_id);
        let (cpu_code, u) = sample_top_k_p(&mut l_cpu, temp, top_k, top_p, rep_pen, &history, 42, 0);
        let u_d = rt.stream.clone_htod(&[u]).unwrap();
        let params_d = rt.stream.clone_htod(&[temp, top_k as f32, top_p, rep_pen]).unwrap();
        let mut seen = vec![0u8; vocab];
        for &h in &history {
            seen[h as usize] = 1;
        }
        let mut seen_d = rt.stream.clone_htod(&seen).unwrap();
        let mut dst_v = dst_d.slice_mut(0..1);
        ops::sample_talker_c0_f32(&rt, &logits_d, &u_d, &params_d, &mut seen_d, &mut dst_v, vocab, suppress_lo, eos_id).unwrap();
        let gpu_code = rt.stream.clone_dtoh(&dst_d).unwrap()[0];
        assert_eq!(gpu_code, cpu_code, "sample_talker_c0_f32 mismatch on case '{name}'");
        let seen_after = rt.stream.clone_dtoh(&seen_d).unwrap();
        if gpu_code != eos_id {
            assert_eq!(seen_after[gpu_code as usize], 1, "seen_mask not updated for '{name}'");
        }
    }
}

#[test]
fn gpu_kv_realloc_and_padded_wmma_attention_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rt) = try_cuda_runtime() else {
        return;
    };

    // 1. Padded WMMA prefill attention (non-multiple-of-32 T_ctx = 53 and 97) vs FlashAttention kernel
    let (nq, nkv, hd, max_seq) = (16usize, 8usize, 128usize, 256usize);
    let group = nq / nkv;
    let scale = 1.0f32 / (hd as f32).sqrt();
    for t in [53usize, 97usize] {
        let t_pad = (t + 31) & !31;
        let q_d = rt.upload_f32(&det_vec_f32(t * nq * hd, 0.8, 0.0, t as u32)).unwrap();
        let k_d = rt.upload_f32(&det_vec_f32(t * nkv * hd, 0.8, 0.0, t as u32 + 1)).unwrap();
        let v_d = rt.upload_f32(&det_vec_f32(t * nkv * hd, 0.8, 0.0, t as u32 + 2)).unwrap();
        let mut kc = rt.stream.alloc_zeros::<f16>(nkv * max_seq * hd).unwrap();
        let mut vc = rt.stream.alloc_zeros::<f16>(nkv * max_seq * hd).unwrap();
        ops::kv_cache_write_f16(&rt, &k_d, &v_d, &mut kc, &mut vc, t, nkv, hd, 0, max_seq).unwrap();

        let mut out_flash = unsafe { rt.stream.alloc::<f32>(t * nq * hd).unwrap() };
        ops::gqa_attention_prefill_f16kv(&rt, &q_d, &kc, &vc, &mut out_flash, t, nq, nkv, 0, max_seq, scale).unwrap();

        let mut out_wmma = unsafe { rt.stream.alloc::<f32>(t * nq * hd).unwrap() };
        let mut qg = unsafe { rt.stream.alloc::<f16>(nkv * group * t * hd).unwrap() };
        let mut sc = unsafe { rt.stream.alloc::<f32>(nkv * group * t * t_pad).unwrap() };
        let mut pr = unsafe { rt.stream.alloc::<f16>(nkv * group * t * t_pad).unwrap() };
        let mut og = unsafe { rt.stream.alloc::<f32>(nkv * group * t * hd).unwrap() };
        ops::gqa_attention_prefill_wmma(
            &rt, &q_d, &kc, &vc, &mut out_wmma, &mut qg, &mut sc, &mut pr, &mut og, t, nq, nkv, hd, max_seq, scale,
        ).unwrap();
        let diff = max_abs_diff(&rt.stream.clone_dtoh(&out_flash).unwrap(), &rt.stream.clone_dtoh(&out_wmma).unwrap());
        assert!(diff <= 2e-3, "padded wmma attention (t={t}) max_diff={diff}");
    }

    // 2. Dynamic kv_cache_realloc_copy_f16 (512 -> 1024)
    let (old_cap, new_cap, copy_seq) = (512usize, 1024usize, 512usize);
    let src_h: Vec<f16> = det_vec_f32(nkv * old_cap * hd, 2.0, 0.0, 88)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let src_d = rt.upload_f16(&src_h).unwrap();
    let mut dst_d = rt.stream.alloc_zeros::<f16>(nkv * new_cap * hd).unwrap();
    ops::kv_cache_realloc_copy_f16(&rt, &src_d, &mut dst_d, nkv, copy_seq, hd, old_cap, new_cap).unwrap();
    let dst_h = rt.stream.clone_dtoh(&dst_d).unwrap();
    for h in 0..nkv {
        for s in 0..copy_seq {
            for d in 0..hd {
                assert_eq!(
                    dst_h[(h * new_cap + s) * hd + d].to_bits(),
                    src_h[(h * old_cap + s) * hd + d].to_bits()
                );
            }
        }
    }
}

#[test]
fn bench_orin_vram_and_kernel_speedups() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut rt) = try_cuda_runtime() else {
        return;
    };
    let (free_b, total_b) = rt.mem_info().unwrap();
    let dev_name = rt.device_name().unwrap();
    let (cc_maj, cc_min) = rt.compute_capability().unwrap();
    eprintln!(
        "[Bench] Device={dev_name} sm_{cc_maj}{cc_min} free={:.1} MiB / total={:.1} MiB | startup scratch: w_f16={} B, x_f16={} KiB, codec_col={} B, codec_tile={} B",
        free_b as f64 / (1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0),
        rt.w_f16_scratch.len() * 2,
        rt.x_f16_scratch.len() * 2 / 1024,
        rt.codec_col_f16.len() * 2,
        rt.codec_tile_f32.len() * 4,
    );

    // 1. W8A16 GEMM vs dequant+GEMM on Qwen3-TTS 0.6B Codec/Talker dimensions
    let (m, n, k) = (3072usize, 8usize, 1024usize);
    let (w, _) = det_q8_soa(&rt, m, k, 1);
    let x_d = rt.upload_f32(&det_vec_f32(n * k, 1.0, 0.0, 2)).unwrap();
    let mut w_f16 = unsafe { rt.stream.alloc::<f16>(m * k).unwrap() };
    let mut y = unsafe { rt.stream.alloc::<f32>(n * m).unwrap() };
    ops::cast_x_to_f16_scratch(&mut rt, &x_d, n * k).unwrap();
    // Warmup
    for _ in 0..5 {
        ops::dequant_q8_soa_to_f16(&rt, &w, &mut w_f16).unwrap();
        ops::gemm_f16_to_f32(&rt.kernels, &rt.stream, ops::GemmOp::T, ops::GemmOp::N, m as i32, n as i32, k as i32, &w_f16, k as i32, &rt.x_f16_scratch, k as i32, &mut y, m as i32).unwrap();
        ops::gemm_q8_f16_to_f32_tn(&rt, &w, &rt.x_f16_scratch, None, &mut y, n).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let iters = 100;
    let t0 = Instant::now();
    for _ in 0..iters {
        ops::dequant_q8_soa_to_f16(&rt, &w, &mut w_f16).unwrap();
        ops::gemm_f16_to_f32(&rt.kernels, &rt.stream, ops::GemmOp::T, ops::GemmOp::N, m as i32, n as i32, k as i32, &w_f16, k as i32, &rt.x_f16_scratch, k as i32, &mut y, m as i32).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        ops::gemm_q8_f16_to_f32_tn(&rt, &w, &rt.x_f16_scratch, None, &mut y, n).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let new_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!("[Bench] Linear 3072x1024 T=8: dequant+f16_gemm={old_us:.1} us vs fused_W8A16_128x32={new_us:.1} us ({:.2}x)", old_us / new_us);

    // 2. DAC Stage 3 ResUnit Conv1d (IC=192, OC=192, K=7, T=5120 -> T=8 streaming)
    let (ic, oc, t_conv) = (192usize, 192usize, 5120usize);
    let xc = rt.upload_f32(&det_vec_f32(ic * t_conv, 0.5, 0.0, 5)).unwrap();
    let hc = rt.upload_f32(&det_vec_f32(ic * 6, 0.5, 0.0, 6)).unwrap();
    let wc = rt.upload_f16(&det_vec_f32(oc * ic * 7, 0.05, 0.0, 7).into_iter().map(f16::from_f32).collect::<Vec<_>>()).unwrap();
    let bc = rt.upload_f32(&det_vec_f32(oc, 0.1, 0.0, 8)).unwrap();
    let mut yc = unsafe { rt.stream.alloc::<f32>(oc * t_conv).unwrap() };
    let mut col = unsafe { rt.stream.alloc::<f16>(t_conv * ic * 7).unwrap() };
    for _ in 0..3 {
        ops::launch_conv1d_causal_implicit_f16_f32(&rt, Some(&hc), &xc, &wc, Some(&bc), &mut yc, ic, oc, t_conv, 7, 1, 6).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let t2 = Instant::now();
    for _ in 0..20 {
        unsafe {
            rt.stream.launch_builder(&rt.kernels.im2col_1d_causal_hist_f16)
                .arg(&hc).arg(&xc).arg(&mut col)
                .arg(&(ic as i32)).arg(&6i32).arg(&(t_conv as i32)).arg(&7i32).arg(&1i32).arg(&0i32).arg(&(t_conv as i32))
                .launch(LaunchConfig { grid_dim: (((t_conv * ic * 7) as u32).div_ceil(256).min(65535), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
        }
        ops::gemm_f16_to_f32(&rt.kernels, &rt.stream, ops::GemmOp::T, ops::GemmOp::N, t_conv as i32, oc as i32, (ic * 7) as i32, &col, (ic * 7) as i32, &wc, (ic * 7) as i32, &mut yc, t_conv as i32).unwrap();
        ops::add_bias_ch_first_f32(&rt, &mut yc, &bc, oc, t_conv).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let old_conv_us = t2.elapsed().as_secs_f64() * 1e6 / 20.0;

    let t3 = Instant::now();
    for _ in 0..20 {
        ops::launch_conv1d_causal_implicit_f16_f32(&rt, Some(&hc), &xc, &wc, Some(&bc), &mut yc, ic, oc, t_conv, 7, 1, 6).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let new_conv_us = t3.elapsed().as_secs_f64() * 1e6 / 20.0;
    eprintln!("[Bench] DAC Conv1d 192->192 k=7 T=5120: im2col+gemm+bias={old_conv_us:.1} us vs implicit_gemm={new_conv_us:.1} us ({:.2}x)", old_conv_us / new_conv_us);

    // 3. dac_post OC=1 (IC=96, K=7, T=15360 -> T=8 streaming)
    let t_post = 15360usize;
    let xp = rt.upload_f32(&det_vec_f32(96 * t_post, 0.5, 0.0, 9)).unwrap();
    let hp = rt.upload_f32(&det_vec_f32(96 * 6, 0.5, 0.0, 10)).unwrap();
    let wp = rt.upload_f16(&det_vec_f32(96 * 7, 0.05, 0.0, 11).into_iter().map(f16::from_f32).collect::<Vec<_>>()).unwrap();
    let bp = rt.upload_f32(&[0.05f32]).unwrap();
    let mut yp = unsafe { rt.stream.alloc::<f32>(t_post).unwrap() };
    let mut col_p = unsafe { rt.stream.alloc::<f16>(t_post * 96 * 7).unwrap() };
    rt.stream.synchronize().unwrap();
    let t4 = Instant::now();
    for _ in 0..20 {
        unsafe {
            rt.stream.launch_builder(&rt.kernels.im2col_1d_causal_hist_f16)
                .arg(&hp).arg(&xp).arg(&mut col_p)
                .arg(&96i32).arg(&6i32).arg(&(t_post as i32)).arg(&7i32).arg(&1i32).arg(&0i32).arg(&(t_post as i32))
                .launch(LaunchConfig { grid_dim: (((t_post * 96 * 7) as u32).div_ceil(256).min(65535), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
        }
        ops::gemm_f16_to_f32(&rt.kernels, &rt.stream, ops::GemmOp::T, ops::GemmOp::N, t_post as i32, 1, 96 * 7, &col_p, 96 * 7, &wp, 96 * 7, &mut yp, t_post as i32).unwrap();
        ops::add_bias_ch_first_f32(&rt, &mut yp, &bp, 1, t_post).unwrap();
        ops::clamp_f32(&rt, &mut yp, t_post, -1.0, 1.0).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let old_post_us = t4.elapsed().as_secs_f64() * 1e6 / 20.0;

    let t5 = Instant::now();
    for _ in 0..20 {
        ops::conv1d_oc1_k7_hist_clamp_f32(&rt, Some(&hp), &xp, &wp, Some(&bp), &mut yp, 96, 6, t_post, -1.0, 1.0).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let new_post_us = t5.elapsed().as_secs_f64() * 1e6 / 20.0;
    eprintln!("[Bench] dac_post 96->1 k=7 T=15360: im2col+gemm+bias+clamp={old_post_us:.1} us vs oc1_fused={new_post_us:.1} us ({:.2}x)", old_post_us / new_post_us);

    // 4. Fused SwiGLU+Q8 GEMV (3072 x 1024, 256-thread 4 rows/warp)
    let (wg, _) = det_q8_soa(&rt, 3072, 1024, 30);
    let (wu, _) = det_q8_soa(&rt, 3072, 1024, 31);
    let x1_d = rt.upload_f32(&det_vec_f32(1024, 1.0, 0.0, 32)).unwrap();
    rt.ensure_q8_1_scratch(1, 3072).unwrap();
    ops::quantize_into_scratch(&mut rt, &x1_d, 1024, 1).unwrap();
    for _ in 0..10 {
        ops::gemv_q8_soa_glu_q8_soa_n1_to_b(&mut rt, &wg, &wu).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let t6 = Instant::now();
    for _ in 0..200 {
        ops::gemv_q8_soa_glu_q8_soa_n1_to_b(&mut rt, &wg, &wu).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let glu_us = t6.elapsed().as_secs_f64() * 1e6 / 200.0;
    eprintln!("[Bench] SwiGLU+Q8 GEMV 3072x1024 (256T, 4 row/warp): {glu_us:.1} us");

    // 5. Talker QK-Norm + RoPE + F16 KV write (1-warp/head table vs legacy 128T powf/sinf/cosf)
    let (nq, nkv, max_seq, theta, eps) = (16usize, 8usize, 512usize, 1_000_000.0f32, 1e-6f32);
    let mut q_d = rt.upload_f32(&det_vec_f32(nq * 128, 1.0, 0.0, 40)).unwrap();
    let k_d = rt.upload_f32(&det_vec_f32(nkv * 128, 1.0, 0.0, 41)).unwrap();
    let v_d = rt.upload_f32(&det_vec_f32(nkv * 128, 1.0, 0.0, 42)).unwrap();
    let qw_d = rt.upload_f32(&det_vec_f32(128, 0.3, 1.0, 43)).unwrap();
    let kw_d = rt.upload_f32(&det_vec_f32(128, 0.3, 1.0, 44)).unwrap();
    let cos_d = rt.upload_f32(&det_vec_f32(max_seq * 64, 1.0, 0.0, 45)).unwrap();
    let sin_d = rt.upload_f32(&det_vec_f32(max_seq * 64, 1.0, 0.0, 46)).unwrap();
    let mut kc = rt.stream.alloc_zeros::<f16>(nkv * max_seq * 128).unwrap();
    let mut vc = rt.stream.alloc_zeros::<f16>(nkv * max_seq * 128).unwrap();
    for _ in 0..10 {
        ops::qk_norm_rope_kv_write_decode_f16(&rt, &mut q_d, &k_d, &v_d, &qw_d, &kw_d, &mut kc, &mut vc, nq, nkv, 128, None, 64, max_seq, theta, eps).unwrap();
        ops::qk_norm_rope_table_kv_write_decode_f16(&rt, &mut q_d, &k_d, &v_d, &qw_d, &kw_d, &cos_d, &sin_d, &mut kc, &mut vc, nq, nkv, None, 64, max_seq, eps).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let t7 = Instant::now();
    for _ in 0..500 {
        ops::qk_norm_rope_kv_write_decode_f16(&rt, &mut q_d, &k_d, &v_d, &qw_d, &kw_d, &mut kc, &mut vc, nq, nkv, 128, None, 64, max_seq, theta, eps).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let old_rope_us = t7.elapsed().as_secs_f64() * 1e6 / 500.0;

    let t8 = Instant::now();
    for _ in 0..500 {
        ops::qk_norm_rope_table_kv_write_decode_f16(&rt, &mut q_d, &k_d, &v_d, &qw_d, &kw_d, &cos_d, &sin_d, &mut kc, &mut vc, nq, nkv, None, 64, max_seq, eps).unwrap();
    }
    rt.stream.synchronize().unwrap();
    let new_rope_us = t8.elapsed().as_secs_f64() * 1e6 / 500.0;
    eprintln!("[Bench] QK-Norm+RoPE+KV write (16Q/8KV): legacy={old_rope_us:.1} us vs table_1warp={new_rope_us:.1} us ({:.2}x)", old_rope_us / new_rope_us);
}
