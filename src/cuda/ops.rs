use crate::cuda::{CudaKernels, CudaRuntime, LinearWeight, Q8SoaMatrix};
use anyhow::{bail, Result};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::f16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmOp {
    N,
    T,
}

/// Pure-PTX WMMA FP16->F32 GEMM (no cuBLAS dependency).
/// Column-major: C[m, n] = op(A)[m, k] @ op(B)[k, n].
#[allow(clippy::too_many_arguments)]
pub fn gemm_f16_to_f32<A: DevicePtr<f16>, B: DevicePtr<f16>, C: DevicePtrMut<f32>>(
    kernels: &CudaKernels,
    stream: &CudaStream,
    transa: GemmOp,
    transb: GemmOp,
    m: i32,
    n: i32,
    k: i32,
    a: &A,
    lda: i32,
    b: &B,
    ldb: i32,
    c: &mut C,
    ldc: i32,
) -> Result<()> {
    gemm_strided_batched_f16_to_f32(
        kernels, stream, transa, transb, m, n, k, 1.0, a, lda, 0, b, ldb, 0, c, ldc, 0, 1,
    )
}

/// Pure-PTX strided-batched WMMA FP16->F32 GEMM (no cuBLAS dependency).
/// Column-major: C[m, n] = alpha * op(A)[m, k] @ op(B)[k, n] for each batch in 0..batch_count.
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided_batched_f16_to_f32<
    A: DevicePtr<f16>,
    B: DevicePtr<f16>,
    C: DevicePtrMut<f32>,
>(
    kernels: &CudaKernels,
    stream: &CudaStream,
    transa: GemmOp,
    transb: GemmOp,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a: &A,
    lda: i32,
    stride_a: i64,
    b: &B,
    ldb: i32,
    stride_b: i64,
    c: &mut C,
    ldc: i32,
    stride_c: i64,
    batch_count: i32,
) -> Result<()> {
    if m <= 0 || n <= 0 || batch_count <= 0 {
        return Ok(());
    }
    let use_128x32 = n <= 40;
    let use_128x128 = !use_128x32
        && batch_count == 1
        && m >= 128
        && n >= 96
        && (m as i64) * (n as i64) >= 128 * 256
        && !(transa == GemmOp::N && transb == GemmOp::T && m <= 1024);

    let (bm, bn, func) = match (use_128x32, use_128x128, transa, transb) {
        (true, _, GemmOp::T, GemmOp::N) => (128u32, 32u32, &kernels.gemm_f16_f32_128x32_tn),
        (true, _, GemmOp::N, GemmOp::N) => (128u32, 32u32, &kernels.gemm_f16_f32_128x32_nn),
        (true, _, GemmOp::N, GemmOp::T) => (128u32, 32u32, &kernels.gemm_f16_f32_128x32_nt),
        (false, true, GemmOp::T, GemmOp::N) => (128u32, 128u32, &kernels.gemm_f16_f32_128x128_tn),
        (false, true, GemmOp::N, GemmOp::N) => (128u32, 128u32, &kernels.gemm_f16_f32_128x128_nn),
        (false, true, GemmOp::N, GemmOp::T) => (128u32, 128u32, &kernels.gemm_f16_f32_128x128_nt),
        (false, false, GemmOp::T, GemmOp::N) => (128u32, 64u32, &kernels.gemm_f16_f32_128x64_tn),
        (false, false, GemmOp::N, GemmOp::N) => (128u32, 64u32, &kernels.gemm_f16_f32_128x64_nn),
        (false, false, GemmOp::N, GemmOp::T) => (128u32, 64u32, &kernels.gemm_f16_f32_128x64_nt),
        (_, _, GemmOp::T, GemmOp::T) => bail!("unsupported GemmOp::(T, T) in pure-PTX WMMA GEMM"),
    };

    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(bm), (n as u32).div_ceil(bn), batch_count as u32),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let (a_ptr, _ga) = a.device_ptr(stream);
    let (b_ptr, _gb) = b.device_ptr(stream);
    let (c_ptr, _gc) = c.device_ptr_mut(stream);
    unsafe {
        stream
            .launch_builder(func)
            .arg(&a_ptr)
            .arg(&b_ptr)
            .arg(&c_ptr)
            .arg(&m)
            .arg(&n)
            .arg(&k)
            .arg(&lda)
            .arg(&ldb)
            .arg(&ldc)
            .arg(&stride_a)
            .arg(&stride_b)
            .arg(&stride_c)
            .arg(&alpha)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn f32_to_f16(rt: &CudaRuntime, src: &CudaSlice<f32>, dst: &mut CudaSlice<f16>, n: usize) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let blocks = (n as u32).div_ceil(threads);
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.f32_to_f16)
            .arg(src)
            .arg(dst)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn dequant_q8_soa_to_f16(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    dst: &mut CudaSlice<f16>,
) -> Result<()> {
    let m = w.nrows as i32;
    let k = w.ncols as i32;
    let total_chunks = ((w.nrows * w.ncols) >> 4) as u32;
    let threads = 256u32;
    let blocks = total_chunks.div_ceil(threads).min(65535);
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let w_qs = w.qs_ptr(&rt.stream);
    let w_ds = w.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.dequant_q8_0_soa_to_f16)
            .arg(&w_qs)
            .arg(&w_ds)
            .arg(dst)
            .arg(&m)
            .arg(&k)
            .launch(cfg)?;
    }
    Ok(())
}

/// Direct W8A16 fused Q8_0 SoA -> FP16 WMMA -> FP32 GEMM (TN layout + optional fused bias).
/// C[t_rows, M] = x_f16[t_rows, K] @ W[M, K]^T + bias[M].
pub fn gemm_q8_f16_to_f32_tn(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    x_f16: &CudaSlice<f16>,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    let m = w.nrows;
    let k = w.ncols;
    if m == 0 || t_rows == 0 {
        return Ok(());
    }
    let (bn, func) = if t_rows <= 40 {
        (32u32, &rt.kernels.gemm_q8_f16_f32_128x32_tn)
    } else if t_rows <= 96 || (m as i64) * (t_rows as i64) < 128 * 256 {
        (64u32, &rt.kernels.gemm_q8_f16_f32_128x64_tn)
    } else {
        (128u32, &rt.kernels.gemm_q8_f16_f32_128x128_tn)
    };
    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(128), (t_rows as u32).div_ceil(bn), 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mi = m as i32;
    let ni = t_rows as i32;
    let ki = k as i32;
    let null_ptr: u64 = 0;
    let w_qs = w.qs_ptr(&rt.stream);
    let w_ds = w.ds_ptr(&rt.stream);
    unsafe {
        let mut b = rt.stream.launch_builder(func);
        b.arg(&w_qs).arg(&w_ds).arg(x_f16);
        if let Some(bias_buf) = bias {
            b.arg(bias_buf);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(y).arg(&mi).arg(&ni).arg(&ki).launch(cfg)?;
    }
    Ok(())
}

/// Fused RMSNorm + SoA Q8 quantization (1 block per row, single global read of x).
/// Caller MUST ensure `rt.q8_1_qs` / `rt.q8_1_ds` are sized for `(nrows, dim)` beforehand.
pub fn rms_norm_quantize_q8_1_into_scratch(
    rt: &mut CudaRuntime,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    nrows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let nb = dim / 32;
    debug_assert!(nb <= 128);
    debug_assert!(rt.q8_1_qs.len() >= nrows * dim);
    debug_assert!(rt.q8_1_ds.len() >= nrows * nb);
    let num_warps = nb.min(32) as u32;
    let cfg = LaunchConfig {
        grid_dim: (nrows as u32, 1, 1),
        block_dim: (32, num_warps, 1),
        shared_mem_bytes: 0,
    };
    let nri = nrows as i32;
    let di = dim as i32;
    let null_ptr: u64 = 0;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.rms_norm_quantize_q8_soa_f32)
            .arg(x)
            .arg(w)
            .arg(&mut rt.q8_1_qs)
            .arg(&mut rt.q8_1_ds)
            .arg(&null_ptr)
            .arg(&nri)
            .arg(&di)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused RMSNorm + SoA Q8 quantization ALSO writing the normalized F32 vector to `y_f32_out`.
pub fn rms_norm_quantize_q8_1_with_f32_out(
    rt: &mut CudaRuntime,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    y_f32_out: &mut CudaSlice<f32>,
    nrows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let nb = dim / 32;
    debug_assert!(nb <= 128);
    debug_assert!(rt.q8_1_qs.len() >= nrows * dim);
    debug_assert!(rt.q8_1_ds.len() >= nrows * nb);
    let num_warps = nb.min(32) as u32;
    let cfg = LaunchConfig {
        grid_dim: (nrows as u32, 1, 1),
        block_dim: (32, num_warps, 1),
        shared_mem_bytes: 0,
    };
    let nri = nrows as i32;
    let di = dim as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.rms_norm_quantize_q8_soa_f32)
            .arg(x)
            .arg(w)
            .arg(&mut rt.q8_1_qs)
            .arg(&mut rt.q8_1_ds)
            .arg(y_f32_out)
            .arg(&nri)
            .arg(&di)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

/// Quantize `x [nrows, ncols]` into `rt.q8_1_qs` / `rt.q8_1_ds` (caller must pre-size for CUDA Graphs).
pub fn quantize_into_scratch(
    rt: &mut CudaRuntime,
    x: &CudaSlice<f32>,
    ncols: usize,
    nrows: usize,
) -> Result<()> {
    let nb = ncols / 32;
    debug_assert!(rt.q8_1_qs.len() >= nrows * ncols);
    debug_assert!(rt.q8_1_ds.len() >= nrows * nb);
    let total_warps = (nrows * nb) as u32;
    let warps_per_block = 4u32;
    let cfg = LaunchConfig {
        grid_dim: (total_warps.div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    let nc = ncols as i32;
    let nr = nrows as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.quantize_row_q8_soa)
            .arg(x)
            .arg(&mut rt.q8_1_qs)
            .arg(&mut rt.q8_1_ds)
            .arg(&nc)
            .arg(&nr)
            .launch(cfg)?;
    }
    Ok(())
}

/// Convert `x [elems]` F32 -> `rt.x_f16_scratch` F16 (shared across Q/K/V or Gate/Up projections).
pub fn cast_x_to_f16_scratch(rt: &mut CudaRuntime, x: &CudaSlice<f32>, elems: usize) -> Result<()> {
    rt.ensure_x_f16_scratch(elems)?;
    let ni = elems as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((elems as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.f32_to_f16)
            .arg(x)
            .arg(&mut rt.x_f16_scratch)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

#[inline]
fn gemv_smem_bytes(k: usize, t_rows: usize) -> u32 {
    if k <= 4096 {
        (t_rows * (k + (k >> 3))) as u32
    } else {
        0
    }
}

/// Single GEMV reading pre-quantized SoA Q8 (`rt.q8_1_qs` / `rt.q8_1_ds`).
pub fn gemv_q8_soa_from_q8_1(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    debug_assert!(t_rows == 1 || t_rows == 2);
    let m = w.nrows;
    let k = w.ncols;
    let mi = m as i32;
    let ki = k as i32;
    let (cfg, func) = if t_rows == 1 {
        let use_fine_r1 = m < rt.sm_count * 96;
        let (warps_per_block, rows_per_block, f) = if use_fine_r1 {
            (
                4u32,
                4u32,
                if w.l2_cached {
                    &rt.kernels.gemv_q8_0_soa_n1_r1_l2
                } else {
                    &rt.kernels.gemv_q8_0_soa_n1_r1
                },
            )
        } else {
            (
                8u32,
                16u32,
                if w.l2_cached {
                    &rt.kernels.gemv_q8_0_soa_n1_l2
                } else {
                    &rt.kernels.gemv_q8_0_soa_n1
                },
            )
        };
        (
            LaunchConfig {
                grid_dim: ((m as u32).div_ceil(rows_per_block), 1, 1),
                block_dim: (32, warps_per_block, 1),
                shared_mem_bytes: gemv_smem_bytes(k, 1),
            },
            f,
        )
    } else {
        let warps_per_block = if m < rt.sm_count * 48 { 4u32 } else { 8u32 };
        let f = if w.l2_cached {
            &rt.kernels.gemv_q8_0_soa_n2_l2
        } else {
            &rt.kernels.gemv_q8_0_soa_n2
        };
        (
            LaunchConfig {
                grid_dim: ((m as u32).div_ceil(warps_per_block), 1, 1),
                block_dim: (32, warps_per_block, 1),
                shared_mem_bytes: gemv_smem_bytes(k, 2),
            },
            f,
        )
    };
    let w_qs = w.qs_ptr(&rt.stream);
    let w_ds = w.ds_ptr(&rt.stream);
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt.stream.launch_builder(func);
        b.arg(&w_qs)
            .arg(&w_ds)
            .arg(&rt.q8_1_qs)
            .arg(&rt.q8_1_ds);
        if let Some(bias_buf) = bias {
            b.arg(bias_buf);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(y).arg(&mi).arg(&ki).launch(cfg)?;
    }
    Ok(())
}

fn launch_gemv_n1_add(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    x_qs: &CudaSlice<i8>,
    x_ds: &CudaSlice<f16>,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    let m = w.nrows;
    let k = w.ncols;
    let mi = m as i32;
    let ki = k as i32;
    let use_fine_r1 = m < rt.sm_count * 96;
    let (warps_per_block, rows_per_block, func) = if use_fine_r1 {
        (
            4u32,
            4u32,
            if w.l2_cached {
                &rt.kernels.gemv_q8_0_soa_n1_add_r1_l2
            } else {
                &rt.kernels.gemv_q8_0_soa_n1_add_r1
            },
        )
    } else {
        (
            8u32,
            16u32,
            if w.l2_cached {
                &rt.kernels.gemv_q8_0_soa_n1_add_l2
            } else {
                &rt.kernels.gemv_q8_0_soa_n1_add
            },
        )
    };
    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(rows_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: gemv_smem_bytes(k, 1),
    };
    let w_qs = w.qs_ptr(&rt.stream);
    let w_ds = w.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(func)
            .arg(&w_qs)
            .arg(&w_ds)
            .arg(x_qs)
            .arg(x_ds)
            .arg(y_inout)
            .arg(&mi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused GEMV + in-place residual add (`y_inout[m] += W[m] @ x`) reading `rt.q8_1_qs` / `rt.q8_1_ds`.
pub fn gemv_q8_soa_n1_add_from_q8_1(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    launch_gemv_n1_add(rt, w, &rt.q8_1_qs, &rt.q8_1_ds, y_inout)
}

/// Fused GEMV + in-place residual add reading secondary buffer `rt.q8_1_qs_b` / `rt.q8_1_ds_b`.
pub fn gemv_q8_soa_n1_add_from_q8_1_b(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    launch_gemv_n1_add(rt, w, &rt.q8_1_qs_b, &rt.q8_1_ds_b, y_inout)
}

fn launch_gemv_n2_add(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    x_qs: &CudaSlice<i8>,
    x_ds: &CudaSlice<f16>,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    let m = w.nrows;
    let k = w.ncols;
    let mi = m as i32;
    let ki = k as i32;
    let warps_per_block = if m < rt.sm_count * 48 { 4u32 } else { 8u32 };
    let func = if w.l2_cached {
        &rt.kernels.gemv_q8_0_soa_n2_add_l2
    } else {
        &rt.kernels.gemv_q8_0_soa_n2_add
    };
    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: gemv_smem_bytes(k, 2),
    };
    let w_qs = w.qs_ptr(&rt.stream);
    let w_ds = w.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(func)
            .arg(&w_qs)
            .arg(&w_ds)
            .arg(x_qs)
            .arg(x_ds)
            .arg(y_inout)
            .arg(&mi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused GEMV + in-place residual add for N = 2 reading `rt.q8_1_qs` / `rt.q8_1_ds`.
pub fn gemv_q8_soa_n2_add_from_q8_1(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    launch_gemv_n2_add(rt, w, &rt.q8_1_qs, &rt.q8_1_ds, y_inout)
}

/// Fused GEMV + in-place residual add for N = 2 reading secondary buffer `rt.q8_1_qs_b` / `rt.q8_1_ds_b`.
pub fn gemv_q8_soa_n2_add_from_q8_1_b(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    launch_gemv_n2_add(rt, w, &rt.q8_1_qs_b, &rt.q8_1_ds_b, y_inout)
}

/// Fused Q/K/V GEMV for N = 1 reading `rt.q8_1_qs` / `rt.q8_1_ds` once.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_soa_qkv_n1_from_q8_1(
    rt: &CudaRuntime,
    wq: &Q8SoaMatrix,
    wk: &Q8SoaMatrix,
    wv: &Q8SoaMatrix,
    q: &mut CudaSlice<f32>,
    k: &mut CudaSlice<f32>,
    v: &mut CudaSlice<f32>,
) -> Result<()> {
    let mq = wq.nrows;
    let mk = wk.nrows;
    let mv = wv.nrows;
    let kk = wq.ncols;
    let m_tot = mq + mk + mv;
    let l2 = wq.l2_cached && wk.l2_cached && wv.l2_cached;
    let use_fine_r1 = m_tot < rt.sm_count * 96;
    let (warps_per_block, rows_per_block, func) = if use_fine_r1 {
        (
            4u32,
            4u32,
            if l2 {
                &rt.kernels.gemv_q8_0_soa_qkv_n1_r1_l2
            } else {
                &rt.kernels.gemv_q8_0_soa_qkv_n1_r1
            },
        )
    } else {
        (
            8u32,
            16u32,
            if l2 {
                &rt.kernels.gemv_q8_0_soa_qkv_n1_l2
            } else {
                &rt.kernels.gemv_q8_0_soa_qkv_n1
            },
        )
    };
    let cfg = LaunchConfig {
        grid_dim: ((m_tot as u32).div_ceil(rows_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: gemv_smem_bytes(kk, 1),
    };
    let mqi = mq as i32;
    let mki = mk as i32;
    let mvi = mv as i32;
    let ki = kk as i32;
    let wq_qs = wq.qs_ptr(&rt.stream);
    let wq_ds = wq.ds_ptr(&rt.stream);
    let wk_qs = wk.qs_ptr(&rt.stream);
    let wk_ds = wk.ds_ptr(&rt.stream);
    let wv_qs = wv.qs_ptr(&rt.stream);
    let wv_ds = wv.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(func)
            .arg(&wq_qs)
            .arg(&wq_ds)
            .arg(&wk_qs)
            .arg(&wk_ds)
            .arg(&wv_qs)
            .arg(&wv_ds)
            .arg(&rt.q8_1_qs)
            .arg(&rt.q8_1_ds)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(&mqi)
            .arg(&mki)
            .arg(&mvi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused Q/K/V GEMV for N = 2 reading `rt.q8_1_qs` / `rt.q8_1_ds` once.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_soa_qkv_n2_from_q8_1(
    rt: &CudaRuntime,
    wq: &Q8SoaMatrix,
    wk: &Q8SoaMatrix,
    wv: &Q8SoaMatrix,
    q: &mut CudaSlice<f32>,
    k: &mut CudaSlice<f32>,
    v: &mut CudaSlice<f32>,
) -> Result<()> {
    let mq = wq.nrows;
    let mk = wk.nrows;
    let mv = wv.nrows;
    let kk = wq.ncols;
    let m_tot = mq + mk + mv;
    let l2 = wq.l2_cached && wk.l2_cached && wv.l2_cached;
    let warps_per_block = if m_tot < rt.sm_count * 48 { 4u32 } else { 8u32 };
    let func = if l2 {
        &rt.kernels.gemv_q8_0_soa_qkv_n2_l2
    } else {
        &rt.kernels.gemv_q8_0_soa_qkv_n2
    };
    let cfg = LaunchConfig {
        grid_dim: ((m_tot as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: gemv_smem_bytes(kk, 2),
    };
    let mqi = mq as i32;
    let mki = mk as i32;
    let mvi = mv as i32;
    let ki = kk as i32;
    let wq_qs = wq.qs_ptr(&rt.stream);
    let wq_ds = wq.ds_ptr(&rt.stream);
    let wk_qs = wk.qs_ptr(&rt.stream);
    let wk_ds = wk.ds_ptr(&rt.stream);
    let wv_qs = wv.qs_ptr(&rt.stream);
    let wv_ds = wv.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(func)
            .arg(&wq_qs)
            .arg(&wq_ds)
            .arg(&wk_qs)
            .arg(&wk_ds)
            .arg(&wv_qs)
            .arg(&wv_ds)
            .arg(&rt.q8_1_qs)
            .arg(&rt.q8_1_ds)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(&mqi)
            .arg(&mki)
            .arg(&mvi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused SwiGLU GEMV + SoA Q8 quantization for N = 1: reads buffer A, writes buffer B.
pub fn gemv_q8_soa_glu_q8_soa_n1_to_b(
    rt: &mut CudaRuntime,
    wg: &Q8SoaMatrix,
    wu: &Q8SoaMatrix,
) -> Result<()> {
    let m = wg.nrows;
    let k = wg.ncols;
    debug_assert_eq!(m % 32, 0);
    debug_assert!(rt.q8_1_qs_b.len() >= m && rt.q8_1_ds_b.len() >= m / 32);
    let mi = m as i32;
    let ki = k as i32;
    let l2 = wg.l2_cached && wu.l2_cached;
    let use_fine_glu = (m / 32) < rt.sm_count * 6 && rt.glu_f32_scratch.len() >= m;
    let wg_qs = wg.qs_ptr(&rt.stream);
    let wg_ds = wg.ds_ptr(&rt.stream);
    let wu_qs = wu.qs_ptr(&rt.stream);
    let wu_ds = wu.ds_ptr(&rt.stream);

    if use_fine_glu {
        let func = if l2 {
            &rt.kernels.gemv_q8_0_soa_glu_f32_n1_l2
        } else {
            &rt.kernels.gemv_q8_0_soa_glu_f32_n1
        };
        let cfg = LaunchConfig {
            grid_dim: ((m as u32).div_ceil(4), 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: gemv_smem_bytes(k, 1),
        };
        let (glu_ptr, _g) = rt.glu_f32_scratch.device_ptr(&rt.stream);
        unsafe {
            rt.stream
                .launch_builder(func)
                .arg(&wg_qs)
                .arg(&wg_ds)
                .arg(&wu_qs)
                .arg(&wu_ds)
                .arg(&rt.q8_1_qs)
                .arg(&rt.q8_1_ds)
                .arg(&glu_ptr)
                .arg(&mi)
                .arg(&ki)
                .launch(cfg)?;
            let one_i = 1i32;
            let qcfg = LaunchConfig {
                grid_dim: (((m / 32) as u32).div_ceil(4), 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            rt.stream
                .launch_builder(&rt.kernels.quantize_row_q8_soa)
                .arg(&glu_ptr)
                .arg(&mut rt.q8_1_qs_b)
                .arg(&mut rt.q8_1_ds_b)
                .arg(&mi)
                .arg(&one_i)
                .launch(qcfg)?;
        }
        return Ok(());
    }

    let func = if l2 {
        &rt.kernels.gemv_q8_0_soa_glu_q8_soa_n1_l2
    } else {
        &rt.kernels.gemv_q8_0_soa_glu_q8_soa_n1
    };
    let cfg = LaunchConfig {
        grid_dim: ((m / 32) as u32, 1, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: gemv_smem_bytes(k, 1),
    };
    unsafe {
        rt.stream
            .launch_builder(func)
            .arg(&wg_qs)
            .arg(&wg_ds)
            .arg(&wu_qs)
            .arg(&wu_ds)
            .arg(&rt.q8_1_qs)
            .arg(&rt.q8_1_ds)
            .arg(&mut rt.q8_1_qs_b)
            .arg(&mut rt.q8_1_ds_b)
            .arg(&mi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused SwiGLU GEMV + SoA Q8 quantization for N = 2: reads buffer A, writes buffer B.
pub fn gemv_q8_soa_glu_q8_soa_n2_to_b(
    rt: &mut CudaRuntime,
    wg: &Q8SoaMatrix,
    wu: &Q8SoaMatrix,
) -> Result<()> {
    let m = wg.nrows;
    let k = wg.ncols;
    debug_assert_eq!(m % 32, 0);
    debug_assert!(rt.q8_1_qs_b.len() >= 2 * m && rt.q8_1_ds_b.len() >= 2 * (m / 32));
    let mi = m as i32;
    let ki = k as i32;
    let l2 = wg.l2_cached && wu.l2_cached;
    let use_fine_glu = (m / 32) < rt.sm_count * 6 && rt.glu_f32_scratch.len() >= 2 * m;
    let wg_qs = wg.qs_ptr(&rt.stream);
    let wg_ds = wg.ds_ptr(&rt.stream);
    let wu_qs = wu.qs_ptr(&rt.stream);
    let wu_ds = wu.ds_ptr(&rt.stream);

    if use_fine_glu {
        let func = if l2 {
            &rt.kernels.gemv_q8_0_soa_glu_f32_n2_l2
        } else {
            &rt.kernels.gemv_q8_0_soa_glu_f32_n2
        };
        let cfg = LaunchConfig {
            grid_dim: ((m as u32).div_ceil(4), 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: gemv_smem_bytes(k, 2),
        };
        let (glu_ptr, _g) = rt.glu_f32_scratch.device_ptr(&rt.stream);
        unsafe {
            rt.stream
                .launch_builder(func)
                .arg(&wg_qs)
                .arg(&wg_ds)
                .arg(&wu_qs)
                .arg(&wu_ds)
                .arg(&rt.q8_1_qs)
                .arg(&rt.q8_1_ds)
                .arg(&glu_ptr)
                .arg(&mi)
                .arg(&ki)
                .launch(cfg)?;
            let two_i = 2i32;
            let qcfg = LaunchConfig {
                grid_dim: (((2 * (m / 32)) as u32).div_ceil(4), 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            rt.stream
                .launch_builder(&rt.kernels.quantize_row_q8_soa)
                .arg(&glu_ptr)
                .arg(&mut rt.q8_1_qs_b)
                .arg(&mut rt.q8_1_ds_b)
                .arg(&mi)
                .arg(&two_i)
                .launch(qcfg)?;
        }
        return Ok(());
    }

    let func = if l2 {
        &rt.kernels.gemv_q8_0_soa_glu_q8_soa_n2_l2
    } else {
        &rt.kernels.gemv_q8_0_soa_glu_q8_soa_n2
    };
    let cfg = LaunchConfig {
        grid_dim: ((m / 32) as u32, 1, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: gemv_smem_bytes(k, 2),
    };
    unsafe {
        rt.stream
            .launch_builder(func)
            .arg(&wg_qs)
            .arg(&wg_ds)
            .arg(&wu_qs)
            .arg(&wu_ds)
            .arg(&rt.q8_1_qs)
            .arg(&rt.q8_1_ds)
            .arg(&mut rt.q8_1_qs_b)
            .arg(&mut rt.q8_1_ds_b)
            .arg(&mi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Linear layer using pre-converted `rt.x_f16_scratch` via fused W8A16 WMMA GEMM.
/// Eliminates `w_f16_scratch` allocation, global dequant write/read, and separate bias kernel.
pub fn linear_q8_soa_from_f16_x(
    rt: &mut CudaRuntime,
    w: &Q8SoaMatrix,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    gemm_q8_f16_to_f32_tn(rt, w, &rt.x_f16_scratch, bias, y, t_rows)
}

/// Linear layer that ALWAYS runs the fused W8A16 WMMA path for all `t_rows >= 1`.
/// Ensures universal chunk-size bit-exactness in `CodecDecoder` streaming.
pub fn linear_q8_soa_wmma(
    rt: &mut CudaRuntime,
    w: &Q8SoaMatrix,
    x: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    let k = w.ncols;
    cast_x_to_f16_scratch(rt, x, t_rows * k)?;
    gemm_q8_f16_to_f32_tn(rt, w, &rt.x_f16_scratch, bias, y, t_rows)
}

/// Linear layer: y[T, M] = x[T, K] @ W^T[K, M] + bias[M].
/// Uses SoA dp4a GEMV for T=1/2 and fused W8A16 WMMA GEMM (F32 compute) for T>2.
pub fn linear_q8_soa(
    rt: &mut CudaRuntime,
    w: &Q8SoaMatrix,
    x: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    let k = w.ncols;
    if t_rows == 1 || t_rows == 2 {
        rt.ensure_q8_1_scratch(t_rows, k)?;
        quantize_into_scratch(rt, x, k, t_rows)?;
        return gemv_q8_soa_from_q8_1(rt, w, bias, y, t_rows);
    }
    cast_x_to_f16_scratch(rt, x, t_rows * k)?;
    linear_q8_soa_from_f16_x(rt, w, bias, y, t_rows)
}

#[allow(dead_code)]
pub fn linear_any(
    rt: &mut CudaRuntime,
    w: &LinearWeight,
    x: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    match w {
        LinearWeight::Q8Soa(m) => linear_q8_soa(rt, m, x, bias, y, t_rows),
        LinearWeight::F16 { data, nrows, ncols } => {
            cast_x_to_f16_scratch(rt, x, t_rows * *ncols)?;
            gemm_f16_to_f32(
                &rt.kernels,
                &rt.stream,
                GemmOp::T,
                GemmOp::N,
                *nrows as i32,
                t_rows as i32,
                *ncols as i32,
                data,
                *ncols as i32,
                &rt.x_f16_scratch,
                *ncols as i32,
                y,
                *nrows as i32,
            )?;
            if let Some(bias_buf) = bias {
                add_bias_f32(rt, y, bias_buf, t_rows, *nrows)?;
            }
            Ok(())
        }
    }
}

pub fn rms_norm_f32(
    rt: &CudaRuntime,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let ri = rows as i32;
    let di = dim as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.rms_norm_f32)
            .arg(x)
            .arg(w)
            .arg(y)
            .arg(&ri)
            .arg(&di)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_neox_f32(
    rt: &CudaRuntime,
    q: &mut CudaSlice<f32>,
    k: &mut CudaSlice<f32>,
    q_norm_w: Option<&CudaSlice<f32>>,
    k_norm_w: Option<&CudaSlice<f32>>,
    t_len: usize,
    n_head_q: usize,
    n_head_kv: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    eps: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: ((n_head_q + n_head_kv) as u32, t_len as u32, 1),
        block_dim: (head_dim as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let ti = t_len as i32;
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let hd = head_dim as i32;
    let po = pos_offset as i32;
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt.stream.launch_builder(&rt.kernels.qk_norm_rope_neox_f32);
        b.arg(q).arg(k);
        if let Some(qw) = q_norm_w {
            b.arg(qw);
        } else {
            b.arg(&null_ptr);
        }
        if let Some(kw) = k_norm_w {
            b.arg(kw);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(&ti)
            .arg(&nq)
            .arg(&nkv)
            .arg(&hd)
            .arg(&po)
            .arg(&rope_theta)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused QK-norm + NEOX RoPE + F16 KV cache write for single-token decode (T = 1).
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_write_decode_f16(
    rt: &CudaRuntime,
    q: &mut CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    q_norm_w: &CudaSlice<f32>,
    k_norm_w: &CudaSlice<f32>,
    k_cache: &mut CudaSlice<f16>,
    v_cache: &mut CudaSlice<f16>,
    n_head_q: usize,
    n_head_kv: usize,
    head_dim: usize,
    pos_ptr: Option<&CudaSlice<i32>>,
    fixed_pos: usize,
    max_seq: usize,
    rope_theta: f32,
    eps: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: ((n_head_q + n_head_kv) as u32, 1, 1),
        block_dim: (head_dim as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let hd = head_dim as i32;
    let fp = fixed_pos as i32;
    let ms = max_seq as i32;
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt
            .stream
            .launch_builder(&rt.kernels.qk_norm_rope_kv_write_decode_f16);
        b.arg(q)
            .arg(k)
            .arg(v)
            .arg(q_norm_w)
            .arg(k_norm_w)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&nq)
            .arg(&nkv)
            .arg(&hd);
        if let Some(pp) = pos_ptr {
            b.arg(pp);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(&fp)
            .arg(&ms)
            .arg(&rope_theta)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

/// 1-warp/head vectorized QK-norm + table NEOX RoPE + F16 KV write for decode (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_table_kv_write_decode_f16(
    rt: &CudaRuntime,
    q: &mut CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    q_norm_w: &CudaSlice<f32>,
    k_norm_w: &CudaSlice<f32>,
    rope_cos: &CudaSlice<f32>,
    rope_sin: &CudaSlice<f32>,
    k_cache: &mut CudaSlice<f16>,
    v_cache: &mut CudaSlice<f16>,
    n_head_q: usize,
    n_head_kv: usize,
    pos_ptr: Option<&CudaSlice<i32>>,
    fixed_pos: usize,
    max_seq: usize,
    eps: f32,
) -> Result<()> {
    let total_heads = (n_head_q + n_head_kv) as u32;
    let cfg = LaunchConfig {
        grid_dim: (total_heads.div_ceil(8), 1, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let fp = fixed_pos as i32;
    let ms = max_seq as i32;
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt
            .stream
            .launch_builder(&rt.kernels.qk_norm_rope_table_kv_write_decode_f16);
        b.arg(q)
            .arg(k)
            .arg(v)
            .arg(q_norm_w)
            .arg(k_norm_w)
            .arg(rope_cos)
            .arg(rope_sin)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&nq)
            .arg(&nkv);
        if let Some(pp) = pos_ptr {
            b.arg(pp);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(&fp).arg(&ms).arg(&eps).launch(cfg)?;
    }
    Ok(())
}

/// Vectorized copy for layer-by-layer dynamic KV cache growth.
pub fn kv_cache_realloc_copy_f16(
    rt: &CudaRuntime,
    src: &CudaSlice<f16>,
    dst: &mut CudaSlice<f16>,
    n_kv: usize,
    copy_seq: usize,
    head_dim: usize,
    old_max_seq: usize,
    new_max_seq: usize,
) -> Result<()> {
    if copy_seq == 0 {
        return Ok(());
    }
    debug_assert_eq!(head_dim & 3, 0);
    let total4 = (n_kv * copy_seq * (head_dim >> 2)) as u32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (total4.div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let nkvi = n_kv as i32;
    let csi = copy_seq as i32;
    let hdi = head_dim as i32;
    let omi = old_max_seq as i32;
    let nmi = new_max_seq as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.kv_cache_realloc_copy_f16)
            .arg(src)
            .arg(dst)
            .arg(&nkvi)
            .arg(&csi)
            .arg(&hdi)
            .arg(&omi)
            .arg(&nmi)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn kv_cache_write_f16(
    rt: &CudaRuntime,
    k_f32: &CudaSlice<f32>,
    v_f32: &CudaSlice<f32>,
    k_cache: &mut CudaSlice<f16>,
    v_cache: &mut CudaSlice<f16>,
    t_len: usize,
    n_kv: usize,
    head_dim: usize,
    pos_offset: usize,
    max_seq: usize,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_kv as u32, t_len as u32, 1),
        block_dim: (head_dim as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let ti = t_len as i32;
    let nkvi = n_kv as i32;
    let hdi = head_dim as i32;
    let poi = pos_offset as i32;
    let msi = max_seq as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.kv_cache_write_f16)
            .arg(k_f32)
            .arg(v_f32)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&ti)
            .arg(&nkvi)
            .arg(&hdi)
            .arg(&poi)
            .arg(&msi)
            .launch(cfg)?;
    }
    Ok(())
}

/// GQA-grouped coalesced 8-warp online FlashAttention for decode (head_dim == 128).
/// Grid: (n_head_kv, 1, 1) — shares each KV head load across its query group.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_decode_f16kv_ptr(
    rt: &CudaRuntime,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f16>,
    v_cache: &CudaSlice<f16>,
    out: &mut CudaSlice<f32>,
    n_head_q: usize,
    n_head_kv: usize,
    pos_ptr: Option<&CudaSlice<i32>>,
    fixed_seq_len: usize,
    max_seq: usize,
    scale: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_head_kv as u32, 1, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let fsl = fixed_seq_len as i32;
    let ms = max_seq as i32;
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt
            .stream
            .launch_builder(&rt.kernels.gqa_attention_decode_f16kv_ptr);
        b.arg(q)
            .arg(k_cache)
            .arg(v_cache)
            .arg(out)
            .arg(&nq)
            .arg(&nkv);
        if let Some(pp) = pos_ptr {
            b.arg(pp);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(&fsl).arg(&ms).arg(&scale).launch(cfg)?;
    }
    Ok(())
}

/// FlashDecoding Split-K GQA decode attention (group == 2, head_dim == 128).
/// Saturates SM-limited GPUs (e.g., Orin Nano 8 SMs) while reading each KV head only once.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_decode_splitk_f16kv_ptr(
    rt: &mut CudaRuntime,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f16>,
    v_cache: &CudaSlice<f16>,
    out: &mut CudaSlice<f32>,
    n_head_q: usize,
    n_head_kv: usize,
    num_splits: usize,
    pos_ptr: Option<&CudaSlice<i32>>,
    fixed_seq_len: usize,
    max_seq: usize,
    scale: f32,
) -> Result<()> {
    debug_assert_eq!(n_head_q, 2 * n_head_kv);
    debug_assert!(n_head_q <= 32 && num_splits <= 16);
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let ns = num_splits as i32;
    let fsl = fixed_seq_len as i32;
    let ms = max_seq as i32;
    let null_ptr: u64 = 0;

    let cfg1 = LaunchConfig {
        grid_dim: (n_head_kv as u32, num_splits as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        let mut b = rt
            .stream
            .launch_builder(&rt.kernels.gqa_attention_decode_splitk_f16kv_ptr);
        b.arg(q)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&mut rt.attn_splitk_o)
            .arg(&mut rt.attn_splitk_m)
            .arg(&mut rt.attn_splitk_l)
            .arg(&nq)
            .arg(&nkv)
            .arg(&ns);
        if let Some(pp) = pos_ptr {
            b.arg(pp);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(&fsl).arg(&ms).arg(&scale_log2).launch(cfg1)?;
    }

    let cfg2 = LaunchConfig {
        grid_dim: (n_head_q as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gqa_attention_decode_splitk_reduce)
            .arg(&rt.attn_splitk_o)
            .arg(&rt.attn_splitk_m)
            .arg(&rt.attn_splitk_l)
            .arg(out)
            .arg(&nq)
            .arg(&ns)
            .launch(cfg2)?;
    }
    Ok(())
}

/// FlashDecoding Split-K GQA decode attention writing quantized SoA Q8 directly to `rt.q8_1_{qs,ds}`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_decode_splitk_f16kv_to_q8_soa(
    rt: &mut CudaRuntime,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f16>,
    v_cache: &CudaSlice<f16>,
    n_head_q: usize,
    n_head_kv: usize,
    num_splits: usize,
    pos_ptr: Option<&CudaSlice<i32>>,
    fixed_seq_len: usize,
    max_seq: usize,
    scale: f32,
) -> Result<()> {
    debug_assert_eq!(n_head_q, 2 * n_head_kv);
    debug_assert!(n_head_q <= 32 && num_splits <= 16);
    debug_assert!(rt.q8_1_qs.len() >= n_head_q * 128 && rt.q8_1_ds.len() >= n_head_q * 4);
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let ns = num_splits as i32;
    let fsl = fixed_seq_len as i32;
    let ms = max_seq as i32;
    let null_ptr: u64 = 0;

    let cfg1 = LaunchConfig {
        grid_dim: (n_head_kv as u32, num_splits as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        let mut b = rt
            .stream
            .launch_builder(&rt.kernels.gqa_attention_decode_splitk_f16kv_ptr);
        b.arg(q)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&mut rt.attn_splitk_o)
            .arg(&mut rt.attn_splitk_m)
            .arg(&mut rt.attn_splitk_l)
            .arg(&nq)
            .arg(&nkv)
            .arg(&ns);
        if let Some(pp) = pos_ptr {
            b.arg(pp);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(&fsl).arg(&ms).arg(&scale_log2).launch(cfg1)?;
    }

    let cfg2 = LaunchConfig {
        grid_dim: (n_head_q as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gqa_attention_decode_splitk_reduce_q8_soa)
            .arg(&rt.attn_splitk_o)
            .arg(&rt.attn_splitk_m)
            .arg(&rt.attn_splitk_l)
            .arg(&mut rt.q8_1_qs)
            .arg(&mut rt.q8_1_ds)
            .arg(&nq)
            .arg(&ns)
            .launch(cfg2)?;
    }
    Ok(())
}

/// Fused CodePredictor QK-Norm + NEOX RoPE + F16 KV write + GQA decode attention + SoA Q8 quantize.
/// Specialized for group == 2, head_dim == 128, pos >= 1.
#[allow(clippy::too_many_arguments)]
pub fn cp_qk_rope_attn_q8_soa_f16kv(
    rt: &mut CudaRuntime,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    q_norm_w: &CudaSlice<f32>,
    k_norm_w: &CudaSlice<f32>,
    rope_cos: &CudaSlice<f32>,
    rope_sin: &CudaSlice<f32>,
    k_cache: &mut CudaSlice<f16>,
    v_cache: &mut CudaSlice<f16>,
    n_head_kv: usize,
    pos: usize,
    max_seq: usize,
    scale: f32,
    eps: f32,
) -> Result<()> {
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let nkv = n_head_kv as i32;
    let posi = pos as i32;
    let ms = max_seq as i32;
    let cfg = LaunchConfig {
        grid_dim: (n_head_kv as u32, 1, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.cp_qk_rope_attn_q8_soa_f16kv)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(q_norm_w)
            .arg(k_norm_w)
            .arg(rope_cos)
            .arg(rope_sin)
            .arg(k_cache)
            .arg(v_cache)
            .arg(&mut rt.q8_1_qs)
            .arg(&mut rt.q8_1_ds)
            .arg(&nkv)
            .arg(&posi)
            .arg(&ms)
            .arg(&scale_log2)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

/// Pure-PTX strided-batched FP16 Tensor Core WMMA GQA causal prefill attention (pos_offset == 0).
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_prefill_wmma(
    rt: &CudaRuntime,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f16>,
    v_cache: &CudaSlice<f16>,
    attn_out: &mut CudaSlice<f32>,
    q_grp_f16: &mut CudaSlice<f16>,
    scores_f32: &mut CudaSlice<f32>,
    probs_f16: &mut CudaSlice<f16>,
    o_grp_f32: &mut CudaSlice<f32>,
    t: usize,
    n_head_q: usize,
    n_head_kv: usize,
    head_dim: usize,
    max_seq: usize,
    scale: f32,
) -> Result<()> {
    let group = n_head_q / n_head_kv;
    let t_pad = (t + 31) & !31;
    debug_assert!(t_pad <= max_seq);
    debug_assert!(scores_f32.len() >= n_head_kv * group * t * t_pad);
    debug_assert!(probs_f16.len() >= n_head_kv * group * t * t_pad);
    let ti = t as i32;
    let tpi = t_pad as i32;
    let nqi = n_head_q as i32;
    let nkvi = n_head_kv as i32;
    let hdi = head_dim as i32;
    let gi = group as i32;
    let g_t = (group * t) as i32;

    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.q_to_gqa_grouped_f16)
            .arg(q)
            .arg(&mut *q_grp_f16)
            .arg(&ti)
            .arg(&nqi)
            .arg(&nkvi)
            .arg(&hdi)
            .launch(LaunchConfig {
                grid_dim: (t as u32, n_head_q as u32, 1),
                block_dim: (head_dim as u32, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    let stride_kv = (max_seq * head_dim) as i64;
    let stride_q = (group * t * head_dim) as i64;
    let stride_s = (group * t * t_pad) as i64;
    gemm_strided_batched_f16_to_f32(
        &rt.kernels,
        &rt.stream,
        GemmOp::T,
        GemmOp::N,
        ti,
        g_t,
        hdi,
        scale,
        k_cache,
        hdi,
        stride_kv,
        &*q_grp_f16,
        hdi,
        stride_q,
        scores_f32,
        tpi,
        stride_s,
        nkvi,
    )?;

    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.causal_softmax_f32_to_f16)
            .arg(&*scores_f32)
            .arg(&mut *probs_f16)
            .arg(&ti)
            .arg(&tpi)
            .arg(&gi)
            .arg(&nkvi)
            .launch(LaunchConfig {
                grid_dim: ((group * t) as u32, n_head_kv as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    gemm_strided_batched_f16_to_f32(
        &rt.kernels,
        &rt.stream,
        GemmOp::N,
        GemmOp::N,
        hdi,
        g_t,
        tpi,
        1.0,
        v_cache,
        hdi,
        stride_kv,
        &*probs_f16,
        tpi,
        stride_s,
        o_grp_f32,
        hdi,
        stride_q,
        nkvi,
    )?;

    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gqa_grouped_to_attn_f32)
            .arg(&*o_grp_f32)
            .arg(attn_out)
            .arg(&ti)
            .arg(&nqi)
            .arg(&nkvi)
            .arg(&hdi)
            .launch(LaunchConfig {
                grid_dim: (t as u32, n_head_q as u32, 1),
                block_dim: (head_dim as u32, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

/// Tiled 4-warp coalesced online FlashAttention for GQA causal prefill (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_prefill_f16kv(
    rt: &CudaRuntime,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f16>,
    v_cache: &CudaSlice<f16>,
    out: &mut CudaSlice<f32>,
    t_q: usize,
    n_head_q: usize,
    n_head_kv: usize,
    pos_offset: usize,
    max_seq: usize,
    scale: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_head_q as u32, (t_q as u32).div_ceil(4), 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let tqi = t_q as i32;
    let nq = n_head_q as i32;
    let nkv = n_head_kv as i32;
    let po = pos_offset as i32;
    let ms = max_seq as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gqa_attention_prefill_f16kv)
            .arg(q)
            .arg(k_cache)
            .arg(v_cache)
            .arg(out)
            .arg(&tqi)
            .arg(&nq)
            .arg(&nkv)
            .arg(&po)
            .arg(&ms)
            .arg(&scale)
            .launch(cfg)?;
    }
    Ok(())
}

/// Tiled 4-warp coalesced online FlashAttention for codec pre_tfm (head_dim == 64).
#[allow(clippy::too_many_arguments)]
pub fn causal_sliding_attention_f32(
    rt: &CudaRuntime,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    t_len: usize,
    n_head: usize,
    window: usize,
    scale: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_head as u32, (t_len as u32).div_ceil(4), 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let ti = t_len as i32;
    let nh = n_head as i32;
    let wi = window as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.causal_sliding_attention_f32)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(&ti)
            .arg(&nh)
            .arg(&wi)
            .arg(&scale)
            .launch(cfg)?;
    }
    Ok(())
}

/// Stateful tiled 4-warp coalesced online FlashAttention for streaming codec pre_tfm (head_dim == 64).
#[allow(clippy::too_many_arguments)]
pub fn causal_sliding_attention_f32_hist(
    rt: &CudaRuntime,
    q: &CudaSlice<f32>,
    k_full: &CudaSlice<f32>,
    v_full: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    hist_len: usize,
    t_len: usize,
    n_head: usize,
    window: usize,
    scale: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_head as u32, (t_len as u32).div_ceil(4), 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let hl = hist_len as i32;
    let ti = t_len as i32;
    let nh = n_head as i32;
    let wi = window as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.causal_sliding_attention_f32_hist)
            .arg(q)
            .arg(k_full)
            .arg(v_full)
            .arg(out)
            .arg(&hl)
            .arg(&ti)
            .arg(&nh)
            .arg(&wi)
            .arg(&scale)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn update_conv_hist_f32(
    rt: &CudaRuntime,
    hist_ct: &mut CudaSlice<f32>,
    x_ct: &CudaSlice<f32>,
    ic: usize,
    hist_len: usize,
    t: usize,
) -> Result<()> {
    debug_assert!(hist_len <= 64);
    let ici = ic as i32;
    let hl = hist_len as i32;
    let ti = t as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.update_conv_hist_f32)
            .arg(hist_ct)
            .arg(x_ct)
            .arg(&ici)
            .arg(&hl)
            .arg(&ti)
            .launch(LaunchConfig {
                grid_dim: (ic as u32, 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

/// In-place NEOX RoPE on Q [T, n_head * 64] + K/V ring-buffer F16 write for codec pre_tfm.
#[allow(clippy::too_many_arguments)]
pub fn rope_neox_kv_ring_write_f16(
    rt: &CudaRuntime,
    q: &mut CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    k_ring: &mut CudaSlice<f16>,
    v_ring: &mut CudaSlice<f16>,
    t_len: usize,
    n_head: usize,
    pos_offset: usize,
    ring_mask: usize,
    rope_theta: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_head as u32, t_len as u32, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let ti = t_len as i32;
    let nh = n_head as i32;
    let po = pos_offset as i32;
    let rm = ring_mask as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.rope_neox_kv_ring_write_f16)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(k_ring)
            .arg(v_ring)
            .arg(&ti)
            .arg(&nh)
            .arg(&po)
            .arg(&rm)
            .arg(&rope_theta)
            .launch(cfg)?;
    }
    Ok(())
}

/// Ring-buffer FP16 sliding-window causal attention for streaming codec pre_tfm (head_dim == 64).
#[allow(clippy::too_many_arguments)]
pub fn causal_sliding_attention_f16_ring(
    rt: &CudaRuntime,
    q: &CudaSlice<f32>,
    k_ring: &CudaSlice<f16>,
    v_ring: &CudaSlice<f16>,
    out: &mut CudaSlice<f32>,
    pos_offset: usize,
    t_len: usize,
    n_head: usize,
    window: usize,
    ring_mask: usize,
    scale: f32,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (n_head as u32, (t_len as u32).div_ceil(4), 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let po = pos_offset as i32;
    let ti = t_len as i32;
    let nh = n_head as i32;
    let wi = window as i32;
    let rm = ring_mask as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.causal_sliding_attention_f16_ring)
            .arg(q)
            .arg(k_ring)
            .arg(v_ring)
            .arg(out)
            .arg(&po)
            .arg(&ti)
            .arg(&nh)
            .arg(&wi)
            .arg(&rm)
            .arg(&scale)
            .launch(cfg)?;
    }
    Ok(())
}

/// Helper to launch implicit-im2col causal 1D Conv WMMA GEMM (eliminates im2col scratchpad).
#[allow(clippy::too_many_arguments)]
pub fn launch_conv1d_causal_implicit_f16_f32(
    rt: &CudaRuntime,
    hist_ct: Option<&CudaSlice<f32>>,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: Option<&CudaSlice<f32>>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    t: usize,
    k: usize,
    dilation: usize,
    hist_len: usize,
) -> Result<()> {
    if t == 0 || oc == 0 {
        return Ok(());
    }
    let (bn, func) = if oc <= 40 {
        (32u32, &rt.kernels.conv1d_causal_implicit_f16_f32_128x32)
    } else if oc <= 96 || (t as i64) * (oc as i64) < 128 * 256 {
        (64u32, &rt.kernels.conv1d_causal_implicit_f16_f32_128x64)
    } else {
        (128u32, &rt.kernels.conv1d_causal_implicit_f16_f32_128x128)
    };
    let cfg = LaunchConfig {
        grid_dim: ((t as u32).div_ceil(128), (oc as u32).div_ceil(bn), 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let ici = ic as i32;
    let oci = oc as i32;
    let ti = t as i32;
    let ki = k as i32;
    let di = dilation as i32;
    let hli = hist_len as i32;
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt.stream.launch_builder(func);
        if let Some(h) = hist_ct {
            b.arg(h);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(x_ct).arg(w_f16);
        if let Some(bi) = bias {
            b.arg(bi);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(y_ct)
            .arg(&ici)
            .arg(&oci)
            .arg(&ti)
            .arg(&ki)
            .arg(&di)
            .arg(&hli)
            .launch(cfg)?;
    }
    Ok(())
}

/// Dedicated causal Conv1d for OC == 1, K == 7, dilation == 1 with history & fused clamp.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_oc1_k7_hist_clamp_f32(
    rt: &CudaRuntime,
    hist_ct: Option<&CudaSlice<f32>>,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    ic: usize,
    hist_len: usize,
    t: usize,
    lo: f32,
    hi: f32,
) -> Result<()> {
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((t as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: (ic * 7 * std::mem::size_of::<f32>()) as u32,
    };
    let ici = ic as i32;
    let hli = hist_len as i32;
    let ti = t as i32;
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt
            .stream
            .launch_builder(&rt.kernels.conv1d_oc1_k7_hist_clamp_f32);
        if let Some(h) = hist_ct {
            b.arg(h);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(x_ct).arg(w_f16);
        if let Some(bi) = bias {
            b.arg(bi);
        } else {
            b.arg(&null_ptr);
        }
        b.arg(y)
            .arg(&ici)
            .arg(&hli)
            .arg(&ti)
            .arg(&lo)
            .arg(&hi)
            .launch(cfg)?;
    }
    Ok(())
}

/// GPU FP16 RVQ codebook gather + FP32 accumulate -> FP16 [T, dim].
#[allow(clippy::too_many_arguments)]
pub fn rvq_gather_sum_f16(
    rt: &CudaRuntime,
    codebooks_f16: &CudaSlice<f16>,
    codes_kt: &CudaView<'_, i32>,
    out_tc_f16: &mut CudaSlice<f16>,
    num_q: usize,
    cb_size: usize,
    t: usize,
    dim: usize,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (t as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let nqi = num_q as i32;
    let csi = cb_size as i32;
    let ti = t as i32;
    let di = dim as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.rvq_gather_sum_f16)
            .arg(codebooks_f16)
            .arg(codes_kt)
            .arg(out_tc_f16)
            .arg(&nqi)
            .arg(&csi)
            .arg(&ti)
            .arg(&di)
            .launch(cfg)?;
    }
    Ok(())
}

/// Stateful causal Conv1d reading left history `hist_ct [IC, hist_len]` and updating it in-place.
/// Uses implicit-im2col WMMA GEMM (zero im2col buffer & 7x less DRAM traffic).
#[allow(clippy::too_many_arguments)]
pub fn conv1d_causal_stateful_f16(
    rt: &mut CudaRuntime,
    hist_ct: &mut CudaSlice<f32>,
    hist_len: usize,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    t: usize,
    k: usize,
    dilation: usize,
) -> Result<()> {
    if k == 1 && dilation == 1 {
        return conv1d_causal_f16(rt, x_ct, w_f16, bias, y_ct, ic, oc, t, 1, 1);
    }

    launch_conv1d_causal_implicit_f16_f32(
        rt,
        if hist_len > 0 { Some(&*hist_ct) } else { None },
        x_ct,
        w_f16,
        Some(bias),
        y_ct,
        ic,
        oc,
        t,
        k,
        dilation,
        hist_len,
    )?;

    if hist_len > 0 {
        update_conv_hist_f32(rt, hist_ct, x_ct, ic, hist_len, t)?;
    }
    Ok(())
}

/// Stateful causal depthwise Conv1d k=7 reading & updating `hist_ct [C, 6]`.
#[allow(clippy::too_many_arguments)]
pub fn dwconv1d_causal_k7_stateful_f32(
    rt: &CudaRuntime,
    hist_ct: &mut CudaSlice<f32>,
    x_ct: &CudaSlice<f32>,
    w_ck: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    c: usize,
    t: usize,
) -> Result<()> {
    let ci = c as i32;
    let hl = 6i32;
    let ti = t as i32;
    let threads = 256u32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.dwconv1d_causal_k7_hist_f32)
            .arg(&*hist_ct)
            .arg(x_ct)
            .arg(w_ck)
            .arg(bias)
            .arg(y_ct)
            .arg(&ci)
            .arg(&hl)
            .arg(&ti)
            .launch(LaunchConfig {
                grid_dim: ((t as u32).div_ceil(threads), c as u32, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    update_conv_hist_f32(rt, hist_ct, x_ct, c, 6, t)
}

/// Stateful causal ConvTranspose1d (K == 2 * stride) using `prev1_ct [IC, 1]` and `has_prev`.
/// Pads activation row stride to a multiple of 8 for 100% cp.async alignment and tiles <= 12 MiB.
#[allow(clippy::too_many_arguments)]
pub fn transconv1d_causal_stateful_f16(
    rt: &mut CudaRuntime,
    prev1_ct: &mut CudaSlice<f32>,
    has_prev: bool,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    t_in: usize,
    k: usize,
    stride: usize,
) -> Result<()> {
    if !has_prev {
        transconv1d_causal_f16(rt, x_ct, w_f16, bias, y_ct, ic, oc, t_in, k, stride)?;
        update_conv_hist_f32(rt, prev1_ct, x_ct, ic, 1, t_in)?;
        return Ok(());
    }

    let ock = oc * k;
    let y_stride_t = t_in * stride;
    const MAX_GEMM_ELEMS: usize = 3_000_000; // 12 MB in F32
    let tile_in = (MAX_GEMM_ELEMS / ock).max(2).min(t_in);
    let ici = ic as i32;
    let oci = oc as i32;
    let ki = k as i32;
    let si = stride as i32;
    let yst = y_stride_t as i32;
    let tii = t_in as i32;
    let threads = 256u32;

    let max_halo = tile_in + 1;
    let max_ld_x = (max_halo + 7) & !7;
    rt.ensure_x_f16_scratch(ic * max_ld_x)?;
    rt.ensure_codec_gemm_f32(max_halo * ock)?;

    let mut t_in_start = 0usize;
    while t_in_start < t_in {
        let t_in_end = (t_in_start + tile_in).min(t_in);
        let cur_in = t_in_end - t_in_start;
        let halo_len = cur_in + 1;
        let ld_x = (halo_len + 7) & !7;
        let ld_x_i = ld_x as i32;

        if t_in_start == 0 {
            let cur_i = cur_in as i32;
            let total_cat = (ic * ld_x) as u32;
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.concat_prev1_ct_f32_to_f16_padded)
                    .arg(&*prev1_ct)
                    .arg(x_ct)
                    .arg(&mut rt.x_f16_scratch)
                    .arg(&ici)
                    .arg(&tii)
                    .arg(&cur_i)
                    .arg(&ld_x_i)
                    .launch(LaunchConfig {
                        grid_dim: (total_cat.div_ceil(threads).min(65535), 1, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            let src_start_i = (t_in_start - 1) as i32;
            let hl_i = halo_len as i32;
            let total_cp = (ic * ld_x) as u32;
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.copy_ct_f32_to_f16_padded)
                    .arg(x_ct)
                    .arg(&mut rt.x_f16_scratch)
                    .arg(&ici)
                    .arg(&tii)
                    .arg(&src_start_i)
                    .arg(&hl_i)
                    .arg(&ld_x_i)
                    .launch(LaunchConfig {
                        grid_dim: (total_cp.div_ceil(threads).min(65535), 1, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }

        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::N,
            GemmOp::T,
            ock as i32,
            halo_len as i32,
            ici,
            w_f16,
            ock as i32,
            &rt.x_f16_scratch,
            ld_x_i,
            &mut rt.codec_gemm_f32,
            ock as i32,
        )?;

        let hs_i = t_in_start as i32;
        let hl_i = halo_len as i32;
        let tos_i = ((t_in_start + 1) * stride) as i32;
        let toe_i = ((t_in_end + 1) * stride) as i32;
        let out_len = (toe_i - tos_i) as usize;
        let total_out = (oc * out_len) as u32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.col2im_transconv1d_causal_f32)
                .arg(&rt.codec_gemm_f32)
                .arg(bias)
                .arg(&mut *y_ct)
                .arg(&oci)
                .arg(&ki)
                .arg(&si)
                .arg(&yst)
                .arg(&si)
                .arg(&hs_i)
                .arg(&hl_i)
                .arg(&tos_i)
                .arg(&toe_i)
                .launch(LaunchConfig {
                    grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        t_in_start = t_in_end;
    }

    update_conv_hist_f32(rt, prev1_ct, x_ct, ic, 1, t_in)
}

pub fn swiglu_f32(
    rt: &CudaRuntime,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.swiglu_f32)
            .arg(gate)
            .arg(up)
            .arg(out)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn silu_inplace_f32(rt: &CudaRuntime, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.silu_inplace_f32)
            .arg(x)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn add_f32(
    rt: &CudaRuntime,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.add_f32)
            .arg(a)
            .arg(b)
            .arg(out)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn add_scaled_residual_f32(
    rt: &CudaRuntime,
    residual: &CudaSlice<f32>,
    x: &CudaSlice<f32>,
    scale: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    t_len: usize,
    dim: usize,
) -> Result<()> {
    let ti = t_len as i32;
    let di = dim as i32;
    let threads = 256u32;
    let total = (t_len * dim) as u32;
    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.add_scaled_residual_f32)
            .arg(residual)
            .arg(x)
            .arg(scale)
            .arg(out)
            .arg(&ti)
            .arg(&di)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn add_bias_f32(
    rt: &CudaRuntime,
    x: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    rows: usize,
    dim: usize,
) -> Result<()> {
    let ri = rows as i32;
    let di = dim as i32;
    let total = (rows * dim) as u32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.add_bias_f32)
            .arg(x)
            .arg(bias)
            .arg(&ri)
            .arg(&di)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn add_bias_ch_first_f32(
    rt: &CudaRuntime,
    x: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    c: usize,
    t: usize,
) -> Result<()> {
    let ci = c as i32;
    let ti = t as i32;
    let total = (c * t) as u32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.add_bias_ch_first_f32)
            .arg(x)
            .arg(bias)
            .arg(&ci)
            .arg(&ti)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(dead_code)]
pub fn embed_gather_q8_soa(
    rt: &CudaRuntime,
    table: &Q8SoaMatrix,
    row_id: i32,
    out: &mut CudaSlice<f32>,
    accumulate: bool,
) -> Result<()> {
    let dim = table.ncols as i32;
    let acc_i: i32 = if accumulate { 1 } else { 0 };
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((table.ncols as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let t_qs = table.qs_ptr(&rt.stream);
    let t_ds = table.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.embed_gather_q8_0_soa)
            .arg(&t_qs)
            .arg(&t_ds)
            .arg(&row_id)
            .arg(out)
            .arg(&dim)
            .arg(&acc_i)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn embed_gather_q8_soa_indirect(
    rt: &CudaRuntime,
    table: &Q8SoaMatrix,
    id_ptr: &CudaView<'_, i32>,
    out: &mut CudaSlice<f32>,
) -> Result<()> {
    let dim = table.ncols as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((table.ncols as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let t_qs = table.qs_ptr(&rt.stream);
    let t_ds = table.ds_ptr(&rt.stream);
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.embed_gather_q8_0_soa_indirect)
            .arg(&t_qs)
            .arg(&t_ds)
            .arg(id_ptr)
            .arg(out)
            .arg(&dim)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn compose_talker_embed_16(
    rt: &CudaRuntime,
    qs_ptrs: &CudaSlice<u64>,
    ds_ptrs: &CudaSlice<u64>,
    codes16: &CudaSlice<i32>,
    overlay: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    dim: usize,
) -> Result<()> {
    let di = dim as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((dim as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.compose_talker_embed_16)
            .arg(qs_ptrs)
            .arg(ds_ptrs)
            .arg(codes16)
            .arg(overlay)
            .arg(out)
            .arg(&di)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn compose_talker_embed_16_indexed(
    rt: &CudaRuntime,
    qs_ptrs: &CudaSlice<u64>,
    ds_ptrs: &CudaSlice<u64>,
    codes16: &CudaSlice<i32>,
    trailing_text: &CudaSlice<f32>,
    tts_pad: &CudaSlice<f32>,
    step_ptr: &CudaSlice<i32>,
    t_trailing_ptr: &CudaSlice<i32>,
    out: &mut CudaSlice<f32>,
    dim: usize,
) -> Result<()> {
    let di = dim as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((dim as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.compose_talker_embed_16_indexed)
            .arg(qs_ptrs)
            .arg(ds_ptrs)
            .arg(codes16)
            .arg(trailing_text)
            .arg(tts_pad)
            .arg(step_ptr)
            .arg(t_trailing_ptr)
            .arg(out)
            .arg(&di)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn advance_decode_counters(
    rt: &CudaRuntime,
    pos_ptr: &mut CudaSlice<i32>,
    step_ptr: &mut CudaSlice<i32>,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.advance_decode_counters)
            .arg(pos_ptr)
            .arg(step_ptr)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn fill_philox_uniforms_16(
    rt: &CudaRuntime,
    seed_ptr: &CudaSlice<u64>,
    step_ptr: &CudaSlice<i32>,
    u0_out: &mut CudaSlice<f32>,
    u15_out: &mut CudaSlice<f32>,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.fill_philox_uniforms_16)
            .arg(seed_ptr)
            .arg(step_ptr)
            .arg(u0_out)
            .arg(u15_out)
            .launch(cfg)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn sample_talker_c0_f32(
    rt: &CudaRuntime,
    logits: &CudaSlice<f32>,
    u_ptr: &CudaSlice<f32>,
    params4: &CudaSlice<f32>,
    seen_mask: &mut CudaSlice<u8>,
    dst_code: &mut CudaViewMut<'_, i32>,
    vocab_size: usize,
    suppress_lo: usize,
    eos_id: i32,
) -> Result<()> {
    let vi = vocab_size as i32;
    let slo = suppress_lo as i32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.sample_talker_c0_f32)
            .arg(logits)
            .arg(u_ptr)
            .arg(params4)
            .arg(seen_mask)
            .arg(dst_code)
            .arg(&vi)
            .arg(&slo)
            .arg(&eos_id)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn sum_ref_codes_batch(
    rt: &CudaRuntime,
    talker_codec_embd: &Q8SoaMatrix,
    cp_codec_embds: &[Q8SoaMatrix],
    ref_codes_kt: &[i32],
    ref_t: usize,
    num_groups: usize,
) -> Result<Vec<f32>> {
    let dim = talker_codec_embd.ncols;
    let mut qs_host = Vec::with_capacity(num_groups);
    let mut ds_host = Vec::with_capacity(num_groups);
    {
        qs_host.push(talker_codec_embd.qs_ptr(&rt.stream));
        ds_host.push(talker_codec_embd.ds_ptr(&rt.stream));
    }
    for g in 0..(num_groups - 1) {
        qs_host.push(cp_codec_embds[g].qs_ptr(&rt.stream));
        ds_host.push(cp_codec_embds[g].ds_ptr(&rt.stream));
    }
    let qs_dev = rt.stream.clone_htod(&qs_host)?;
    let ds_dev = rt.stream.clone_htod(&ds_host)?;
    let codes_dev = rt.stream.clone_htod(ref_codes_kt)?;
    let mut out_dev = unsafe { rt.stream.alloc::<f32>(ref_t * dim)? };

    let cfg = LaunchConfig {
        grid_dim: (ref_t as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let rti = ref_t as i32;
    let ngi = num_groups as i32;
    let di = dim as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.sum_ref_codes_batch)
            .arg(&qs_dev)
            .arg(&ds_dev)
            .arg(&codes_dev)
            .arg(&mut out_dev)
            .arg(&rti)
            .arg(&ngi)
            .arg(&di)
            .launch(cfg)?;
    }
    Ok(rt.stream.clone_dtoh(&out_dev)?)
}

pub fn sample_top_kp_f32_v2048(
    rt: &CudaRuntime,
    logits: &CudaSlice<f32>,
    u_ptr: &CudaView<'_, f32>,
    params3: &CudaSlice<f32>,
    dst_code: &mut CudaViewMut<'_, i32>,
    vocab_size: usize,
) -> Result<()> {
    let vi = vocab_size as i32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.sample_top_kp_f32_v2048)
            .arg(logits)
            .arg(u_ptr)
            .arg(params3)
            .arg(dst_code)
            .arg(&vi)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn transpose_2d_f32(
    rt: &CudaRuntime,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let ri = rows as i32;
    let ci = cols as i32;
    let cfg = LaunchConfig {
        grid_dim: ((cols as u32).div_ceil(32), (rows as u32).div_ceil(32), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.transpose_2d_f32)
            .arg(src)
            .arg(dst)
            .arg(&ri)
            .arg(&ci)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused in-place transpose + scaled residual add: dst_ct[c, t] += src_tc[t, c] * gamma[c].
pub fn transpose_add_scaled_ct_f32(
    rt: &CudaRuntime,
    dst_ct: &mut CudaSlice<f32>,
    src_tc: &CudaSlice<f32>,
    gamma: &CudaSlice<f32>,
    t_len: usize,
    c_dim: usize,
) -> Result<()> {
    let ti = t_len as i32;
    let ci = c_dim as i32;
    let cfg = LaunchConfig {
        grid_dim: ((c_dim as u32).div_ceil(32), (t_len as u32).div_ceil(32), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.transpose_add_scaled_ct_f32)
            .arg(dst_ct)
            .arg(src_tc)
            .arg(gamma)
            .arg(&ti)
            .arg(&ci)
            .launch(cfg)?;
    }
    Ok(())
}

/// Causal Conv1d on channel-major x_ct [IC, T] -> y_ct [OC, T].
/// w_f16 has GGUF shape (K, IC, OC) = contiguous [OC, IC * K] F16.
/// Includes a direct no-im2col fast path for (K == 1, dilation == 1) and uses
/// reusable uninitialized scratchpads with automatic T-tiling (<= ~32 MB F16).
#[allow(clippy::too_many_arguments)]
pub fn conv1d_causal_f16(
    rt: &mut CudaRuntime,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    t: usize,
    k: usize,
    dilation: usize,
) -> Result<()> {
    let ick = ic * k;
    const MAX_COL_ELEMS: usize = 4_000_000; // 8 MB in F16 (reuses x_f16_scratch for k=1)
    let tile_t = (MAX_COL_ELEMS / ick).max(1).min(t);
    let ici = ic as i32;
    let oci = oc as i32;
    let ti = t as i32;
    let threads = 256u32;

    if k == 1 && dilation == 1 {
        // Direct pointwise Conv1d fast-path (no im2col transpose):
        // X_row [IC, cur] = X_col [cur, IC], W_row [OC, IC] = W_col [IC, OC]
        // C_col [cur, OC] = X_col @ W_col = C_row [OC, cur].
        if tile_t == t {
            rt.ensure_x_f16_scratch(t * ic)?;
            let n = t * ic;
            let ni = n as i32;
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(threads).min(65535), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.f32_to_f16)
                    .arg(x_ct)
                    .arg(&mut rt.x_f16_scratch)
                    .arg(&ni)
                    .launch(cfg)?;
            }
            gemm_f16_to_f32(
                &rt.kernels,
                &rt.stream,
                GemmOp::N,
                GemmOp::N,
                ti,
                oci,
                ici,
                &rt.x_f16_scratch,
                ti,
                w_f16,
                ici,
                y_ct,
                ti,
            )?;
            add_bias_ch_first_f32(rt, y_ct, bias, oc, t)?;
            return Ok(());
        }

        rt.ensure_x_f16_scratch(tile_t * ic)?;
        rt.ensure_codec_tile_f32(oc * tile_t)?;
        let mut t_start = 0usize;
        while t_start < t {
            let cur = (t - t_start).min(tile_t);
            let cur_i = cur as i32;
            let t_start_i = t_start as i32;

            let total_sl = (ic * cur) as u32;
            let cfg_sl = LaunchConfig {
                grid_dim: (total_sl.div_ceil(threads).min(65535), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.slice_ct_f32_to_f16)
                    .arg(x_ct)
                    .arg(&mut rt.x_f16_scratch)
                    .arg(&ici)
                    .arg(&ti)
                    .arg(&t_start_i)
                    .arg(&cur_i)
                    .launch(cfg_sl)?;
            }

            gemm_f16_to_f32(
                &rt.kernels,
                &rt.stream,
                GemmOp::N,
                GemmOp::N,
                cur_i,
                oci,
                ici,
                &rt.x_f16_scratch,
                cur_i,
                w_f16,
                ici,
                &mut rt.codec_tile_f32,
                cur_i,
            )?;

            let total_out = (oc * cur) as u32;
            let cfg_out = LaunchConfig {
                grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.scatter_ct_tile_bias_f32)
                    .arg(&rt.codec_tile_f32)
                    .arg(bias)
                    .arg(&mut *y_ct)
                    .arg(&oci)
                    .arg(&ti)
                    .arg(&t_start_i)
                    .arg(&cur_i)
                    .launch(cfg_out)?;
            }
            t_start += cur;
        }
        return Ok(());
    }

    // k > 1: implicit-im2col causal 1D Conv WMMA GEMM (zero im2col buffer & 7x less DRAM traffic).
    launch_conv1d_causal_implicit_f16_f32(
        rt, None, x_ct, w_f16, Some(bias), y_ct, ic, oc, t, k, dilation, 0,
    )
}

/// Causal ConvTranspose1d on channel-major x_ct [IC, T_in] -> y_ct [OC, T_in * stride].
/// w_f16 has GGUF shape (K, OC, IC) = contiguous [IC, OC * K] F16.
/// Pads activation row stride to multiple of 8 for cp.async and tiles <= 12 MiB.
#[allow(clippy::too_many_arguments)]
pub fn transconv1d_causal_f16(
    rt: &mut CudaRuntime,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    t_in: usize,
    k: usize,
    stride: usize,
) -> Result<()> {
    let ock = oc * k;
    let t_out = t_in * stride;
    const MAX_GEMM_ELEMS: usize = 3_000_000; // 12 MB in F32
    let left_halo = (k.saturating_sub(1)) / stride;
    let tile_in = (MAX_GEMM_ELEMS / ock).max(left_halo + 2).min(t_in);
    let threads = 256u32;
    let oci = oc as i32;
    let ki = k as i32;
    let si = stride as i32;
    let toi = t_out as i32;
    let ici = ic as i32;
    let tii = t_in as i32;

    let max_halo = (tile_in + left_halo).min(t_in);
    let max_ld_x = (max_halo + 7) & !7;
    rt.ensure_x_f16_scratch(ic * max_ld_x)?;
    rt.ensure_codec_gemm_f32(max_halo * ock)?;

    let mut t_in_start = 0usize;
    while t_in_start < t_in {
        let t_in_end = (t_in_start + tile_in).min(t_in);
        let halo_start = t_in_start.saturating_sub(left_halo);
        let halo_len = t_in_end - halo_start;
        let ld_x = (halo_len + 7) & !7;
        let ld_x_i = ld_x as i32;
        let t_out_start = t_in_start * stride;
        let t_out_end = t_in_end * stride;

        let total_slice = (ic * ld_x) as u32;
        let cfg_slice = LaunchConfig {
            grid_dim: (total_slice.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let hs_i = halo_start as i32;
        let hl_i = halo_len as i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.copy_ct_f32_to_f16_padded)
                .arg(x_ct)
                .arg(&mut rt.x_f16_scratch)
                .arg(&ici)
                .arg(&tii)
                .arg(&hs_i)
                .arg(&hl_i)
                .arg(&ld_x_i)
                .launch(cfg_slice)?;
        }

        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::N,
            GemmOp::T,
            ock as i32,
            hl_i,
            ici,
            w_f16,
            ock as i32,
            &rt.x_f16_scratch,
            ld_x_i,
            &mut rt.codec_gemm_f32,
            ock as i32,
        )?;

        let out_len = t_out_end - t_out_start;
        let total_out = (oc * out_len) as u32;
        let cfg_out = LaunchConfig {
            grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let tos_i = t_out_start as i32;
        let toe_i = t_out_end as i32;
        let zero_i = 0i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.col2im_transconv1d_causal_f32)
                .arg(&rt.codec_gemm_f32)
                .arg(bias)
                .arg(&mut *y_ct)
                .arg(&oci)
                .arg(&ki)
                .arg(&si)
                .arg(&toi)
                .arg(&zero_i)
                .arg(&hs_i)
                .arg(&hl_i)
                .arg(&tos_i)
                .arg(&toe_i)
                .launch(cfg_out)?;
        }

        t_in_start = t_in_end;
    }
    Ok(())
}

pub fn snake_beta_f32(
    rt: &CudaRuntime,
    x_ct: &CudaSlice<f32>,
    a: &CudaSlice<f32>,
    inv_b: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    c: usize,
    t: usize,
) -> Result<()> {
    let ci = c as i32;
    let ti = t as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((t as u32).div_ceil(threads), c as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.snake_beta_f32)
            .arg(x_ct)
            .arg(a)
            .arg(inv_b)
            .arg(y_ct)
            .arg(&ci)
            .arg(&ti)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn dwconv1d_causal_k7_f32(
    rt: &CudaRuntime,
    x_ct: &CudaSlice<f32>,
    w_ck: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    c: usize,
    t: usize,
) -> Result<()> {
    let ci = c as i32;
    let ti = t as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((t as u32).div_ceil(threads), c as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.dwconv1d_causal_k7_f32)
            .arg(x_ct)
            .arg(w_ck)
            .arg(bias)
            .arg(y_ct)
            .arg(&ci)
            .arg(&ti)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn layer_norm_f32(
    rt: &CudaRuntime,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let ri = rows as i32;
    let di = dim as i32;
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.layer_norm_f32)
            .arg(x)
            .arg(w)
            .arg(b)
            .arg(y)
            .arg(&ri)
            .arg(&di)
            .arg(&eps)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn gelu_tanh_f32(rt: &CudaRuntime, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gelu_tanh_f32)
            .arg(x)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn clamp_f32(
    rt: &CudaRuntime,
    x: &mut CudaSlice<f32>,
    n: usize,
    lo: f32,
    hi: f32,
) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.clamp_f32)
            .arg(x)
            .arg(&ni)
            .arg(&lo)
            .arg(&hi)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn relu_inplace_f32(rt: &CudaRuntime, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.relu_inplace_f32)
            .arg(x)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn elu_inplace_f32(rt: &CudaRuntime, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.elu_inplace_f32)
            .arg(x)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

pub fn gelu_erf_f32(rt: &CudaRuntime, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
    let ni = n as i32;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads).min(65535), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gelu_erf_f32)
            .arg(x)
            .arg(&ni)
            .launch(cfg)?;
    }
    Ok(())
}

/// Reflect-padded 1D Conv (stride=1) for ECAPA-TDNN, channel-major [IC, T] -> [OC, T].
/// Weight layout: F16 [OC, IC, K] row-major.
pub fn conv1d_reflect_f16(
    rt: &mut CudaRuntime,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: &CudaSlice<f32>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    k: usize,
    dilation: usize,
    t: usize,
) -> Result<()> {
    let ick = ic * k;
    let ici = ic as i32;
    let oci = oc as i32;
    let ki = k as i32;
    let di = dilation as i32;
    let ti = t as i32;
    let threads = 256u32;
    let max_col_elems = 16_000_000usize; // 32 MB F16 cap
    let tile_t = (max_col_elems / ick.max(1)).clamp(1, t);

    if tile_t == t {
        rt.ensure_codec_col_f16(t * ick)?;
        let total = (t * ick) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let t_start_i = 0i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.im2col_1d_reflect_f16)
                .arg(x_ct)
                .arg(&mut rt.codec_col_f16)
                .arg(&ici)
                .arg(&ti)
                .arg(&ki)
                .arg(&di)
                .arg(&t_start_i)
                .arg(&ti)
                .launch(cfg)?;
        }
        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::T,
            GemmOp::N,
            ti,
            oci,
            ick as i32,
            &rt.codec_col_f16,
            ick as i32,
            w_f16,
            ick as i32,
            y_ct,
            ti,
        )?;
        add_bias_ch_first_f32(rt, y_ct, bias, oc, t)?;
        return Ok(());
    }

    rt.ensure_codec_col_f16(tile_t * ick)?;
    rt.ensure_codec_tile_f32(oc * tile_t)?;
    let mut t_start = 0usize;
    while t_start < t {
        let cur = (t - t_start).min(tile_t);
        let cur_i = cur as i32;
        let t_start_i = t_start as i32;

        let total_col = (cur * ick) as u32;
        let cfg_col = LaunchConfig {
            grid_dim: (total_col.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.im2col_1d_reflect_f16)
                .arg(x_ct)
                .arg(&mut rt.codec_col_f16)
                .arg(&ici)
                .arg(&ti)
                .arg(&ki)
                .arg(&di)
                .arg(&t_start_i)
                .arg(&cur_i)
                .launch(cfg_col)?;
        }
        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::T,
            GemmOp::N,
            cur_i,
            oci,
            ick as i32,
            &rt.codec_col_f16,
            ick as i32,
            w_f16,
            ick as i32,
            &mut rt.codec_tile_f32,
            cur_i,
        )?;
        let total_out = (oc * cur) as u32;
        let cfg_out = LaunchConfig {
            grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.scatter_ct_tile_bias_f32)
                .arg(&rt.codec_tile_f32)
                .arg(bias)
                .arg(&mut *y_ct)
                .arg(&oci)
                .arg(&ti)
                .arg(&t_start_i)
                .arg(&cur_i)
                .launch(cfg_out)?;
        }
        t_start += cur;
    }
    Ok(())
}

/// Causal strided 1D Conv for SEANet encoder & downsample, channel-major [IC, T_in] -> [OC, ceil(T_in/stride)].
/// `pad_mode`: 0 = constant zero, 1 = replicate edge.
/// `bias`: optional (if `None`, pass zero bias buffer or skip add_bias).
pub fn conv1d_causal_stride_f16(
    rt: &mut CudaRuntime,
    x_ct: &CudaSlice<f32>,
    w_f16: &CudaSlice<f16>,
    bias: Option<&CudaSlice<f32>>,
    y_ct: &mut CudaSlice<f32>,
    ic: usize,
    oc: usize,
    k: usize,
    dilation: usize,
    stride: usize,
    pad_mode: i32,
    t_in: usize,
) -> Result<()> {
    let t_out = t_in.div_ceil(stride);
    let ick = ic * k;
    let ici = ic as i32;
    let oci = oc as i32;
    let ki = k as i32;
    let di = dilation as i32;
    let si = stride as i32;
    let tii = t_in as i32;
    let toi = t_out as i32;
    let threads = 256u32;
    let max_col_elems = 16_000_000usize; // 32 MB F16 cap
    let tile_t = (max_col_elems / ick.max(1)).clamp(1, t_out);

    if tile_t == t_out {
        rt.ensure_codec_col_f16(t_out * ick)?;
        let total = (t_out * ick) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let t_start_i = 0i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.im2col_1d_causal_stride_f16)
                .arg(x_ct)
                .arg(&mut rt.codec_col_f16)
                .arg(&ici)
                .arg(&tii)
                .arg(&ki)
                .arg(&di)
                .arg(&si)
                .arg(&pad_mode)
                .arg(&t_start_i)
                .arg(&toi)
                .launch(cfg)?;
        }
        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::T,
            GemmOp::N,
            toi,
            oci,
            ick as i32,
            &rt.codec_col_f16,
            ick as i32,
            w_f16,
            ick as i32,
            y_ct,
            toi,
        )?;
        if let Some(b) = bias {
            add_bias_ch_first_f32(rt, y_ct, b, oc, t_out)?;
        }
        return Ok(());
    }

    rt.ensure_codec_col_f16(tile_t * ick)?;
    rt.ensure_codec_tile_f32(oc * tile_t)?;
    let zero_bias = if bias.is_none() {
        Some(rt.stream.alloc_zeros::<f32>(oc)?)
    } else {
        None
    };
    let bias_arg: &CudaSlice<f32> = match (bias, zero_bias.as_ref()) {
        (Some(b), _) => b,
        (None, Some(z)) => z,
        _ => unreachable!(),
    };
    let mut t_start = 0usize;
    while t_start < t_out {
        let cur = (t_out - t_start).min(tile_t);
        let cur_i = cur as i32;
        let t_start_i = t_start as i32;

        let total_col = (cur * ick) as u32;
        let cfg_col = LaunchConfig {
            grid_dim: (total_col.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.im2col_1d_causal_stride_f16)
                .arg(x_ct)
                .arg(&mut rt.codec_col_f16)
                .arg(&ici)
                .arg(&tii)
                .arg(&ki)
                .arg(&di)
                .arg(&si)
                .arg(&pad_mode)
                .arg(&t_start_i)
                .arg(&cur_i)
                .launch(cfg_col)?;
        }
        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::T,
            GemmOp::N,
            cur_i,
            oci,
            ick as i32,
            &rt.codec_col_f16,
            ick as i32,
            w_f16,
            ick as i32,
            &mut rt.codec_tile_f32,
            cur_i,
        )?;
        let total_out = (oc * cur) as u32;
        let cfg_out = LaunchConfig {
            grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.scatter_ct_tile_bias_f32)
                .arg(&rt.codec_tile_f32)
                .arg(bias_arg)
                .arg(&mut *y_ct)
                .arg(&oci)
                .arg(&toi)
                .arg(&t_start_i)
                .arg(&cur_i)
                .launch(cfg_out)?;
        }
        t_start += cur;
    }
    Ok(())
}
