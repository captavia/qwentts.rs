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
    let use_128x128 = batch_count == 1
        && m >= 128
        && n >= 96
        && (m as i64) * (n as i64) >= 128 * 256
        && !(transa == GemmOp::N && transb == GemmOp::T && m <= 1024);

    let (bm, bn, func) = match (use_128x128, transa, transb) {
        (true, GemmOp::T, GemmOp::N) => (128u32, 128u32, &kernels.gemm_f16_f32_128x128_tn),
        (true, GemmOp::N, GemmOp::N) => (128u32, 128u32, &kernels.gemm_f16_f32_128x128_nn),
        (true, GemmOp::N, GemmOp::T) => (128u32, 128u32, &kernels.gemm_f16_f32_128x128_nt),
        (false, GemmOp::T, GemmOp::N) => (128u32, 64u32, &kernels.gemm_f16_f32_128x64_tn),
        (false, GemmOp::N, GemmOp::N) => (128u32, 64u32, &kernels.gemm_f16_f32_128x64_nn),
        (false, GemmOp::N, GemmOp::T) => (128u32, 64u32, &kernels.gemm_f16_f32_128x64_nt),
        (_, GemmOp::T, GemmOp::T) => bail!("unsupported GemmOp::(T, T) in pure-PTX WMMA GEMM"),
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
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.dequant_q8_0_soa_to_f16)
            .arg(&w.qs)
            .arg(&w.ds)
            .arg(dst)
            .arg(&m)
            .arg(&k)
            .launch(cfg)?;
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
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.rms_norm_quantize_q8_soa_f32)
            .arg(x)
            .arg(w)
            .arg(&mut rt.q8_1_qs)
            .arg(&mut rt.q8_1_ds)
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
    let warps_per_block = 8u32;
    let grid_warps = m as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_warps.div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    let func = if t_rows == 1 {
        &rt.kernels.gemv_q8_0_soa_n1
    } else {
        &rt.kernels.gemv_q8_0_soa_n2
    };
    let null_ptr: u64 = 0;
    unsafe {
        let mut b = rt.stream.launch_builder(func);
        b.arg(&w.qs)
            .arg(&w.ds)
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
    let warps_per_block = 8u32;
    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_n1_add)
            .arg(&w.qs)
            .arg(&w.ds)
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

/// Fused GEMV + in-place residual add for N = 2 reading `rt.q8_1_qs` / `rt.q8_1_ds`.
pub fn gemv_q8_soa_n2_add_from_q8_1(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    let m = w.nrows;
    let k = w.ncols;
    let mi = m as i32;
    let ki = k as i32;
    let warps_per_block = 8u32;
    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_n2_add)
            .arg(&w.qs)
            .arg(&w.ds)
            .arg(&rt.q8_1_qs)
            .arg(&rt.q8_1_ds)
            .arg(y_inout)
            .arg(&mi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
}

/// Fused GEMV + in-place residual add for N = 2 reading secondary buffer `rt.q8_1_qs_b` / `rt.q8_1_ds_b`.
pub fn gemv_q8_soa_n2_add_from_q8_1_b(
    rt: &CudaRuntime,
    w: &Q8SoaMatrix,
    y_inout: &mut CudaSlice<f32>,
) -> Result<()> {
    let m = w.nrows;
    let k = w.ncols;
    let mi = m as i32;
    let ki = k as i32;
    let warps_per_block = 8u32;
    let cfg = LaunchConfig {
        grid_dim: ((m as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_n2_add)
            .arg(&w.qs)
            .arg(&w.ds)
            .arg(&rt.q8_1_qs_b)
            .arg(&rt.q8_1_ds_b)
            .arg(y_inout)
            .arg(&mi)
            .arg(&ki)
            .launch(cfg)?;
    }
    Ok(())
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
    let warps_per_block = 8u32;
    let cfg = LaunchConfig {
        grid_dim: ((m_tot as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    let mqi = mq as i32;
    let mki = mk as i32;
    let mvi = mv as i32;
    let ki = kk as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_qkv_n1)
            .arg(&wq.qs)
            .arg(&wq.ds)
            .arg(&wk.qs)
            .arg(&wk.ds)
            .arg(&wv.qs)
            .arg(&wv.ds)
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
    let warps_per_block = 8u32;
    let cfg = LaunchConfig {
        grid_dim: ((m_tot as u32).div_ceil(warps_per_block), 1, 1),
        block_dim: (32, warps_per_block, 1),
        shared_mem_bytes: 0,
    };
    let mqi = mq as i32;
    let mki = mk as i32;
    let mvi = mv as i32;
    let ki = kk as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_qkv_n2)
            .arg(&wq.qs)
            .arg(&wq.ds)
            .arg(&wk.qs)
            .arg(&wk.ds)
            .arg(&wv.qs)
            .arg(&wv.ds)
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
    let cfg = LaunchConfig {
        grid_dim: ((m / 32) as u32, 1, 1),
        block_dim: (32, 32, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_glu_q8_soa_n1)
            .arg(&wg.qs)
            .arg(&wg.ds)
            .arg(&wu.qs)
            .arg(&wu.ds)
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
    let cfg = LaunchConfig {
        grid_dim: ((m / 32) as u32, 1, 1),
        block_dim: (32, 32, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.gemv_q8_0_soa_glu_q8_soa_n2)
            .arg(&wg.qs)
            .arg(&wg.ds)
            .arg(&wu.qs)
            .arg(&wu.ds)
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

/// Linear layer for T > 2 using pre-converted `rt.x_f16_scratch` (avoids redundant F32->F16 casts).
pub fn linear_q8_soa_from_f16_x(
    rt: &mut CudaRuntime,
    w: &Q8SoaMatrix,
    bias: Option<&CudaSlice<f32>>,
    y: &mut CudaSlice<f32>,
    t_rows: usize,
) -> Result<()> {
    let m = w.nrows;
    let k = w.ncols;
    let mi = m as i32;
    let ki = k as i32;
    rt.ensure_w_f16_scratch(m * k)?;
    {
        let total_chunks = ((m * k) >> 4) as u32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (total_chunks.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.dequant_q8_0_soa_to_f16)
                .arg(&w.qs)
                .arg(&w.ds)
                .arg(&mut rt.w_f16_scratch)
                .arg(&mi)
                .arg(&ki)
                .launch(cfg)?;
        }
    }
    gemm_f16_to_f32(
        &rt.kernels,
        &rt.stream,
        GemmOp::T,
        GemmOp::N,
        mi,
        t_rows as i32,
        ki,
        &rt.w_f16_scratch,
        ki,
        &rt.x_f16_scratch,
        ki,
        y,
        mi,
    )?;
    if let Some(bias_buf) = bias {
        add_bias_f32(rt, y, bias_buf, t_rows, m)?;
    }
    Ok(())
}

/// Linear layer: y[T, M] = x[T, K] @ W^T[K, M] + bias[M].
/// Uses SoA dp4a GEMV for T=1/2 and dequant-to-F16 + pure-PTX WMMA GEMM (F32 compute) for T>2.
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
    let ti = t as i32;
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
    let stride_s = (group * t * t) as i64;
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
        ti,
        stride_s,
        nkvi,
    )?;

    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.causal_softmax_f32_to_f16)
            .arg(&*scores_f32)
            .arg(&mut *probs_f16)
            .arg(&ti)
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
        ti,
        1.0,
        v_cache,
        hdi,
        stride_kv,
        &*probs_f16,
        ti,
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

/// Stateful causal Conv1d reading left history `hist_ct [IC, hist_len]` and updating it in-place.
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

    let ick = ic * k;
    const MAX_COL_ELEMS: usize = 16_000_000;
    let tile_t = (MAX_COL_ELEMS / ick).max(1).min(t);
    let ici = ic as i32;
    let oci = oc as i32;
    let hl = hist_len as i32;
    let ti = t as i32;
    let ki = k as i32;
    let di = dilation as i32;
    let threads = 256u32;

    if tile_t == t {
        rt.ensure_codec_col_f16(t * ick)?;
        let total = (t * ick) as u32;
        let zero_i = 0i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.im2col_1d_causal_hist_f16)
                .arg(&*hist_ct)
                .arg(x_ct)
                .arg(&mut rt.codec_col_f16)
                .arg(&ici)
                .arg(&hl)
                .arg(&ti)
                .arg(&ki)
                .arg(&di)
                .arg(&zero_i)
                .arg(&ti)
                .launch(LaunchConfig {
                    grid_dim: (total.div_ceil(threads).min(65535), 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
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
    } else {
        rt.ensure_codec_col_f16(tile_t * ick)?;
        rt.ensure_codec_tile_f32(oc * tile_t)?;
        let mut t_start = 0usize;
        while t_start < t {
            let cur = (t - t_start).min(tile_t);
            let cur_i = cur as i32;
            let ts_i = t_start as i32;
            let total_col = (cur * ick) as u32;
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.im2col_1d_causal_hist_f16)
                    .arg(&*hist_ct)
                    .arg(x_ct)
                    .arg(&mut rt.codec_col_f16)
                    .arg(&ici)
                    .arg(&hl)
                    .arg(&ti)
                    .arg(&ki)
                    .arg(&di)
                    .arg(&ts_i)
                    .arg(&cur_i)
                    .launch(LaunchConfig {
                        grid_dim: (total_col.div_ceil(threads).min(65535), 1, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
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
            unsafe {
                rt.stream
                    .launch_builder(&rt.kernels.scatter_ct_tile_bias_f32)
                    .arg(&rt.codec_tile_f32)
                    .arg(bias)
                    .arg(&mut *y_ct)
                    .arg(&oci)
                    .arg(&ti)
                    .arg(&ts_i)
                    .arg(&cur_i)
                    .launch(LaunchConfig {
                        grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            t_start += cur;
        }
    }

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

    let t_ext = t_in + 1;
    let ock = oc * k;
    let y_stride_t = t_in * stride;
    let ici = ic as i32;
    let oci = oc as i32;
    let ki = k as i32;
    let si = stride as i32;
    let yst = y_stride_t as i32;
    let threads = 256u32;

    rt.ensure_x_f16_scratch(ic * t_ext)?;
    rt.ensure_codec_gemm_f32(t_ext * ock)?;

    let total_cat = (ic * t_ext) as u32;
    let ti = t_in as i32;
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.concat_prev1_ct_f32_to_f16)
            .arg(&*prev1_ct)
            .arg(x_ct)
            .arg(&mut rt.x_f16_scratch)
            .arg(&ici)
            .arg(&ti)
            .launch(LaunchConfig {
                grid_dim: (total_cat.div_ceil(threads).min(65535), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    gemm_f16_to_f32(
        &rt.kernels,
        &rt.stream,
        GemmOp::N,
        GemmOp::T,
        ock as i32,
        t_ext as i32,
        ici,
        w_f16,
        ock as i32,
        &rt.x_f16_scratch,
        t_ext as i32,
        &mut rt.codec_gemm_f32,
        ock as i32,
    )?;

    let zero_i = 0i32;
    let te_i = t_ext as i32;
    let tos_i = stride as i32;
    let toe_i = (t_ext * stride) as i32;
    let total_out = (oc * y_stride_t) as u32;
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
            .arg(&zero_i)
            .arg(&te_i)
            .arg(&tos_i)
            .arg(&toe_i)
            .launch(LaunchConfig {
                grid_dim: (total_out.div_ceil(threads).min(65535), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })?;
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
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.embed_gather_q8_0_soa)
            .arg(&table.qs)
            .arg(&table.ds)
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
    unsafe {
        rt.stream
            .launch_builder(&rt.kernels.embed_gather_q8_0_soa_indirect)
            .arg(&table.qs)
            .arg(&table.ds)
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
        let (qp, _gq) = talker_codec_embd.qs.device_ptr(&rt.stream);
        let (dp, _gd) = talker_codec_embd.ds.device_ptr(&rt.stream);
        qs_host.push(qp);
        ds_host.push(dp);
    }
    for g in 0..(num_groups - 1) {
        let (qp, _gq) = cp_codec_embds[g].qs.device_ptr(&rt.stream);
        let (dp, _gd) = cp_codec_embds[g].ds.device_ptr(&rt.stream);
        qs_host.push(qp);
        ds_host.push(dp);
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
        grid_dim: ((cols as u32).div_ceil(16), (rows as u32).div_ceil(16), 1),
        block_dim: (16, 16, 1),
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
    const MAX_COL_ELEMS: usize = 16_000_000; // 32 MB in F16
    let tile_t = (MAX_COL_ELEMS / ick).max(1).min(t);
    let ici = ic as i32;
    let oci = oc as i32;
    let ti = t as i32;
    let ki = k as i32;
    let di = dilation as i32;
    let threads = 256u32;

    if k == 1 && dilation == 1 {
        // Direct pointwise Conv1d fast-path (no im2col transpose):
        // X_row [IC, cur] = X_col [cur, IC], W_row [OC, IC] = W_col [IC, OC]
        // C_col [cur, OC] = X_col @ W_col = C_row [OC, cur].
        if tile_t == t {
            rt.ensure_codec_col_f16(t * ic)?;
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
                    .arg(&mut rt.codec_col_f16)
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
                &rt.codec_col_f16,
                ti,
                w_f16,
                ici,
                y_ct,
                ti,
            )?;
            add_bias_ch_first_f32(rt, y_ct, bias, oc, t)?;
            return Ok(());
        }

        rt.ensure_codec_col_f16(tile_t * ic)?;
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
                    .arg(&mut rt.codec_col_f16)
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
                &rt.codec_col_f16,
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
                .launch_builder(&rt.kernels.im2col_1d_causal_f16)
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

    // Tiled path using reusable scratchpads (keeps peak VRAM bounded on 8 GB Jetson).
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
                .launch_builder(&rt.kernels.im2col_1d_causal_f16)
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

/// Causal ConvTranspose1d on channel-major x_ct [IC, T_in] -> y_ct [OC, T_in * stride].
/// w_f16 has GGUF shape (K, OC, IC) = contiguous [IC, OC * K] F16.
/// Automatically tiles along T_in with left halo using reusable scratchpads (<= ~48 MB F32).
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
    const MAX_GEMM_ELEMS: usize = 12_000_000; // 48 MB in F32
    let left_halo = (k.saturating_sub(1)) / stride;
    let tile_in = (MAX_GEMM_ELEMS / ock).max(left_halo + 2).min(t_in);
    let threads = 256u32;
    let oci = oc as i32;
    let ki = k as i32;
    let si = stride as i32;
    let toi = t_out as i32;

    if tile_in == t_in {
        rt.ensure_x_f16_scratch(ic * t_in)?;
        rt.ensure_codec_gemm_f32(t_in * ock)?;
        {
            let n = ic * t_in;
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
        }

        gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            GemmOp::N,
            GemmOp::T,
            ock as i32,
            t_in as i32,
            ic as i32,
            w_f16,
            ock as i32,
            &rt.x_f16_scratch,
            t_in as i32,
            &mut rt.codec_gemm_f32,
            ock as i32,
        )?;

        let total = (oc * t_out) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let zero_i = 0i32;
        let tii = t_in as i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.col2im_transconv1d_causal_f32)
                .arg(&rt.codec_gemm_f32)
                .arg(bias)
                .arg(y_ct)
                .arg(&oci)
                .arg(&ki)
                .arg(&si)
                .arg(&toi)
                .arg(&zero_i)
                .arg(&zero_i)
                .arg(&tii)
                .arg(&zero_i)
                .arg(&toi)
                .launch(cfg)?;
        }
        return Ok(());
    }

    let max_halo = tile_in + left_halo;
    rt.ensure_x_f16_scratch(ic * max_halo)?;
    rt.ensure_codec_gemm_f32(max_halo * ock)?;
    let ici = ic as i32;
    let tii = t_in as i32;

    let mut t_in_start = 0usize;
    while t_in_start < t_in {
        let t_in_end = (t_in_start + tile_in).min(t_in);
        let halo_start = t_in_start.saturating_sub(left_halo);
        let halo_len = t_in_end - halo_start;
        let t_out_start = t_in_start * stride;
        let t_out_end = t_in_end * stride;

        let total_slice = (ic * halo_len) as u32;
        let cfg_slice = LaunchConfig {
            grid_dim: (total_slice.div_ceil(threads).min(65535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let hs_i = halo_start as i32;
        let hl_i = halo_len as i32;
        unsafe {
            rt.stream
                .launch_builder(&rt.kernels.slice_ct_f32_to_f16)
                .arg(x_ct)
                .arg(&mut rt.x_f16_scratch)
                .arg(&ici)
                .arg(&tii)
                .arg(&hs_i)
                .arg(&hl_i)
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
            hl_i,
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
