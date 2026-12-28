#include "common.cuh"

// Repack GGUF Q8_0 rows [nrows, ncols] into 16B-aligned SoA:
//   dst_qs: [nrows, ncols] int8_t (row stride = ncols, multiple of 32)
//   dst_ds: [nrows, ncols / 32] half
// Safe against 2B-aligned 34-byte Q8_0 block stride.
extern "C" __global__ void q8_0_repack_to_soa(
    const uint8_t* __restrict__ raw_q8_0,
    int8_t* __restrict__ dst_qs,
    half* __restrict__ dst_ds,
    int nrows,
    int ncols
) {
    const int nb = ncols / QK8_0;
    const size_t total_blocks = static_cast<size_t>(nrows) * static_cast<size_t>(nb);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total_blocks; idx += stride) {
        const uint8_t* src = raw_q8_0 + idx * BLOCK_Q8_0_BYTES;
        dst_ds[idx] = load_half_unaligned2(src);

        int8_t* out = dst_qs + idx * QK8_0;
        const uint8_t* qs = src + 2;
#pragma unroll
        for (int i = 0; i < QK8_0; ++i) {
            out[i] = static_cast<int8_t>(qs[i]);
        }
    }
}

// Quantize F32 matrix [nrows, ncols] into 16B-aligned SoA Q8 (no unused Q8_1 sum):
//   dst_qs: [nrows, ncols] int8_t
//   dst_ds: [nrows, ncols / 32] half
extern "C" __global__ void quantize_row_q8_soa(
    const float* __restrict__ x,
    int8_t* __restrict__ dst_qs,
    half* __restrict__ dst_ds,
    int ncols,
    int nrows
) {
    const int lane = threadIdx.x; // 0..31
    const int nb = ncols / QK8_0;
    const int total_blocks = nrows * nb;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;

    if (warp_id >= total_blocks) return;

    const float v = x[static_cast<size_t>(warp_id) * QK8_0 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q_i = __float2int_rn(v * inv_d);
    const int8_t q = static_cast<int8_t>(max(-127, min(127, q_i)));

    if (lane == 0) {
        dst_ds[warp_id] = __float2half(d);
    }
    dst_qs[static_cast<size_t>(warp_id) * QK8_0 + lane] = q;
}

// Fused RMSNorm + SoA Q8 quantization (1 block per row, single global read of x).
// Optional y_f32_out writes the normalized F32 vector in the same pass when non-null.
// Grid: (nrows, 1, 1), Block: (32, num_warps, 1) where num_warps = min(dim / 32, 32).
// Supports dim up to 4096 (max 4 Q8 blocks per warp).
extern "C" __global__ void rms_norm_quantize_q8_soa_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int8_t* __restrict__ dst_qs,
    half* __restrict__ dst_ds,
    float* __restrict__ y_f32_out,
    int nrows,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;

    const int lane = threadIdx.x; // 0..31
    const int wid = threadIdx.y;  // 0..num_warps-1
    const int num_warps = blockDim.y;
    const int nb = dim / QK8_0;
    const float* xr = x + static_cast<size_t>(row) * dim;
    int8_t* qr = dst_qs + static_cast<size_t>(row) * dim;
    half* dr = dst_ds + static_cast<size_t>(row) * nb;
    float* yr = y_f32_out ? (y_f32_out + static_cast<size_t>(row) * dim) : nullptr;

    float xv[4];
    float sum_sq = 0.0f;
    int n_it = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int kb = wid + j * num_warps;
        if (kb < nb) {
            const float v = xr[kb * QK8_0 + lane];
            xv[j] = v;
            sum_sq += v * v;
            n_it = j + 1;
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < num_warps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < n_it) {
            const int kb = wid + j * num_warps;
            const int idx = kb * QK8_0 + lane;
            const float v = xv[j] * inv * w[idx];
            if (yr != nullptr) {
                yr[idx] = v;
            }
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q_i = __float2int_rn(v * inv_d);
            const int8_t q = static_cast<int8_t>(max(-127, min(127, q_i)));
            if (lane == 0) {
                dr[kb] = __float2half(d);
            }
            qr[idx] = q;
        }
    }
}

// Streaming 128-bit load for weight rows (avoids polluting Orin Nano's 2 MB L2 cache).
__device__ __forceinline__ int4 ldcs_i4(const int4* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ int dp4a_i4(const int4 a, const int4 x) {
    int s = 0;
    s = __dp4a(a.x, x.x, s);
    s = __dp4a(a.y, x.y, s);
    s = __dp4a(a.z, x.z, s);
    s = __dp4a(a.w, x.w, s);
    return s;
}

// 1-row-per-warp dot product: 2 lanes per Q8_0 block (512B contiguous coalesced int4 loads).
// Uses ld.global.cs on w_qs only; keeps w_ds and x_qs/x_ds normally cached in L1/L2.
__device__ __forceinline__ float dot1_q8_0_soa_cs(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    int m,
    int K,
    int nb,
    int lane
) {
    const int n16 = K >> 4;
    const int4* w4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(m) * K);
    const half* wd = w_ds + static_cast<size_t>(m) * nb;
    const int4* x4 = reinterpret_cast<const int4*>(x_qs);
    float acc = 0.0f;
    for (int c = lane; c < n16; c += 32) {
        const int kb = c >> 1;
        const int4 wv = ldcs_i4(w4 + c);
        const int4 xv = x4[c];
        acc += __half2float(wd[kb]) * __half2float(x_ds[kb]) * static_cast<float>(dp4a_i4(wv, xv));
    }
    return warp_reduce_sum(acc);
}

// Preload Q8 activation vector x (up to K=4096) into shared memory (int4 qs + float ds).
__device__ __forceinline__ void load_x_q8_smem(
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    int4* s_x4,
    float* s_xds,
    int n16,
    int nb,
    int tid,
    int num_threads
) {
    const int4* x4 = reinterpret_cast<const int4*>(x_qs);
    for (int i = tid; i < n16; i += num_threads) {
        s_x4[i] = x4[i];
    }
    for (int i = tid; i < nb; i += num_threads) {
        s_xds[i] = __half2float(x_ds[i]);
    }
}

// 2-row-per-warp dot product reading x from shared memory.
__device__ __forceinline__ void dot2_q8_0_soa_smem(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int4* s_x4,
    const float* s_xds,
    int m0,
    int m1,
    int K,
    int nb,
    int lane,
    float& out0,
    float& out1
) {
    const int n16 = K >> 4;
    const int4* w4_0 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(m0) * K);
    const half* wd_0 = w_ds + static_cast<size_t>(m0) * nb;
    const int4* w4_1 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(m1) * K);
    const half* wd_1 = w_ds + static_cast<size_t>(m1) * nb;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int c = lane; c < n16; c += 32) {
        const int kb = c >> 1;
        const int4 xv = s_x4[c];
        const float dx = s_xds[kb];
        const int4 wv0 = ldcs_i4(w4_0 + c);
        const int4 wv1 = ldcs_i4(w4_1 + c);
        acc0 += __half2float(wd_0[kb]) * dx * static_cast<float>(dp4a_i4(wv0, xv));
        acc1 += __half2float(wd_1[kb]) * dx * static_cast<float>(dp4a_i4(wv1, xv));
    }
    out0 = warp_reduce_sum(acc0);
    out1 = warp_reduce_sum(acc1);
}

// 1-row-per-warp dot product reading x from shared memory.
__device__ __forceinline__ float dot1_q8_0_soa_smem(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int4* s_x4,
    const float* s_xds,
    int m,
    int K,
    int nb,
    int lane
) {
    const int n16 = K >> 4;
    const int4* w4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(m) * K);
    const half* wd = w_ds + static_cast<size_t>(m) * nb;
    float acc = 0.0f;
    for (int c = lane; c < n16; c += 32) {
        const int kb = c >> 1;
        const int4 wv = ldcs_i4(w4 + c);
        const int4 xv = s_x4[c];
        acc += __half2float(wd[kb]) * s_xds[kb] * static_cast<float>(dp4a_i4(wv, xv));
    }
    return warp_reduce_sum(acc);
}

// GEMV for N = 1 (2 rows per warp, shared-memory x preload for K <= 4096):
//   y[M] = W[M, K] @ x[K] + (bias ? bias[M] : 0)
// Grid: (ceil(M / 16), 1, 1), Block: (32, 8, 1)
extern "C" __global__ void gemv_q8_0_soa_n1(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int K
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int nb = K >> 5;
    const int n16 = K >> 4;
    const int m0 = (blockIdx.x * blockDim.y + wid) * 2;

    if (K <= 4096) {
        __shared__ __align__(16) int4 s_x4[256];
        __shared__ float s_xds[128];
        load_x_q8_smem(x_qs, x_ds, s_x4, s_xds, n16, nb, wid * 32 + lane, blockDim.y * 32);
        __syncthreads();
        if (m0 >= M) return;
        if (m0 + 1 < M) {
            float s0, s1;
            dot2_q8_0_soa_smem(w_qs, w_ds, s_x4, s_xds, m0, m0 + 1, K, nb, lane, s0, s1);
            if (lane == 0) {
                y[m0] = bias ? (s0 + bias[m0]) : s0;
                y[m0 + 1] = bias ? (s1 + bias[m0 + 1]) : s1;
            }
        } else {
            const float s0 = dot1_q8_0_soa_smem(w_qs, w_ds, s_x4, s_xds, m0, K, nb, lane);
            if (lane == 0) {
                y[m0] = bias ? (s0 + bias[m0]) : s0;
            }
        }
        return;
    }

    if (m0 >= M) return;
    const float s0 = dot1_q8_0_soa_cs(w_qs, w_ds, x_qs, x_ds, m0, K, nb, lane);
    if (lane == 0) y[m0] = bias ? (s0 + bias[m0]) : s0;
    if (m0 + 1 < M) {
        const float s1 = dot1_q8_0_soa_cs(w_qs, w_ds, x_qs, x_ds, m0 + 1, K, nb, lane);
        if (lane == 0) y[m0 + 1] = bias ? (s1 + bias[m0 + 1]) : s1;
    }
}

// Fused GEMV + in-place residual add for N = 1 (2 rows per warp, shared-memory x preload).
// Grid: (ceil(M / 16), 1, 1), Block: (32, 8, 1)
extern "C" __global__ void gemv_q8_0_soa_n1_add(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    float* __restrict__ y_inout,
    int M,
    int K
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int nb = K >> 5;
    const int n16 = K >> 4;
    const int m0 = (blockIdx.x * blockDim.y + wid) * 2;

    if (K <= 4096) {
        __shared__ __align__(16) int4 s_x4[256];
        __shared__ float s_xds[128];
        load_x_q8_smem(x_qs, x_ds, s_x4, s_xds, n16, nb, wid * 32 + lane, blockDim.y * 32);
        __syncthreads();
        if (m0 >= M) return;
        if (m0 + 1 < M) {
            float s0, s1;
            dot2_q8_0_soa_smem(w_qs, w_ds, s_x4, s_xds, m0, m0 + 1, K, nb, lane, s0, s1);
            if (lane == 0) {
                y_inout[m0] += s0;
                y_inout[m0 + 1] += s1;
            }
        } else {
            const float s0 = dot1_q8_0_soa_smem(w_qs, w_ds, s_x4, s_xds, m0, K, nb, lane);
            if (lane == 0) {
                y_inout[m0] += s0;
            }
        }
        return;
    }

    if (m0 >= M) return;
    const float s0 = dot1_q8_0_soa_cs(w_qs, w_ds, x_qs, x_ds, m0, K, nb, lane);
    if (lane == 0) y_inout[m0] += s0;
    if (m0 + 1 < M) {
        const float s1 = dot1_q8_0_soa_cs(w_qs, w_ds, x_qs, x_ds, m0 + 1, K, nb, lane);
        if (lane == 0) y_inout[m0 + 1] += s1;
    }
}

// Fused Q/K/V GEMV for N = 1 (2 rows per warp, shared-memory x preload).
// Grid: (ceil((Mq + Mk + Mv) / 16), 1, 1), Block: (32, 8, 1)
extern "C" __global__ void gemv_q8_0_soa_qkv_n1(
    const int8_t* __restrict__ wq_qs,
    const half* __restrict__ wq_ds,
    const int8_t* __restrict__ wk_qs,
    const half* __restrict__ wk_ds,
    const int8_t* __restrict__ wv_qs,
    const half* __restrict__ wv_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int Mq,
    int Mk,
    int Mv,
    int K
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int nb = K >> 5;
    const int n16 = K >> 4;
    const int m0 = (blockIdx.x * blockDim.y + wid) * 2;
    const int m_tot = Mq + Mk + Mv;

    if (K <= 4096) {
        __shared__ __align__(16) int4 s_x4[256];
        __shared__ float s_xds[128];
        load_x_q8_smem(x_qs, x_ds, s_x4, s_xds, n16, nb, wid * 32 + lane, blockDim.y * 32);
        __syncthreads();
        if (m0 >= m_tot) return;

        if (m0 + 1 < Mq) {
            float s0, s1;
            dot2_q8_0_soa_smem(wq_qs, wq_ds, s_x4, s_xds, m0, m0 + 1, K, nb, lane, s0, s1);
            if (lane == 0) { q[m0] = s0; q[m0 + 1] = s1; }
        } else if (m0 >= Mq && m0 + 1 < Mq + Mk) {
            const int r = m0 - Mq;
            float s0, s1;
            dot2_q8_0_soa_smem(wk_qs, wk_ds, s_x4, s_xds, r, r + 1, K, nb, lane, s0, s1);
            if (lane == 0) { k[r] = s0; k[r + 1] = s1; }
        } else if (m0 >= Mq + Mk && m0 + 1 < m_tot) {
            const int r = m0 - Mq - Mk;
            float s0, s1;
            dot2_q8_0_soa_smem(wv_qs, wv_ds, s_x4, s_xds, r, r + 1, K, nb, lane, s0, s1);
            if (lane == 0) { v[r] = s0; v[r + 1] = s1; }
        } else {
#pragma unroll
            for (int off = 0; off < 2; ++off) {
                const int m = m0 + off;
                if (m < Mq) {
                    const float s = dot1_q8_0_soa_smem(wq_qs, wq_ds, s_x4, s_xds, m, K, nb, lane);
                    if (lane == 0) q[m] = s;
                } else if (m < Mq + Mk) {
                    const int r = m - Mq;
                    const float s = dot1_q8_0_soa_smem(wk_qs, wk_ds, s_x4, s_xds, r, K, nb, lane);
                    if (lane == 0) k[r] = s;
                } else if (m < m_tot) {
                    const int r = m - Mq - Mk;
                    const float s = dot1_q8_0_soa_smem(wv_qs, wv_ds, s_x4, s_xds, r, K, nb, lane);
                    if (lane == 0) v[r] = s;
                }
            }
        }
        return;
    }

#pragma unroll
    for (int off = 0; off < 2; ++off) {
        const int m = m0 + off;
        if (m < Mq) {
            const float s = dot1_q8_0_soa_cs(wq_qs, wq_ds, x_qs, x_ds, m, K, nb, lane);
            if (lane == 0) q[m] = s;
        } else if (m < Mq + Mk) {
            const int r = m - Mq;
            const float s = dot1_q8_0_soa_cs(wk_qs, wk_ds, x_qs, x_ds, r, K, nb, lane);
            if (lane == 0) k[r] = s;
        } else if (m < m_tot) {
            const int r = m - Mq - Mk;
            const float s = dot1_q8_0_soa_cs(wv_qs, wv_ds, x_qs, x_ds, r, K, nb, lane);
            if (lane == 0) v[r] = s;
        }
    }
}

// Fused SwiGLU GEMV + SoA Q8 quantization for N = 1 (requires M % 32 == 0).
// IMPORTANT: dst_qs/dst_ds MUST NOT alias x_qs/x_ds.
// Grid: (M / 32, 1, 1), Block: (32, 8, 1) -> 4 rows/warp (100% SM occupancy), smem x preload.
extern "C" __global__ void gemv_q8_0_soa_glu_q8_soa_n1(
    const int8_t* __restrict__ wg_qs,
    const half* __restrict__ wg_ds,
    const int8_t* __restrict__ wu_qs,
    const half* __restrict__ wu_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    int8_t* __restrict__ dst_qs,
    half* __restrict__ dst_ds,
    int M,
    int K
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y; // 0..7
    const int blk = blockIdx.x;  // 0..(M/32 - 1)
    const int m_base = blk * 32 + wid * 4;
    const int n16 = K >> 4;
    const int nb = K >> 5;

    const int4* g4[4];
    const half* gd[4];
    const int4* u4[4];
    const half* ud[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t row_off = static_cast<size_t>(m_base + r) * K;
        const size_t ds_off = static_cast<size_t>(m_base + r) * nb;
        g4[r] = reinterpret_cast<const int4*>(wg_qs + row_off);
        gd[r] = wg_ds + ds_off;
        u4[r] = reinterpret_cast<const int4*>(wu_qs + row_off);
        ud[r] = wu_ds + ds_off;
    }

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (K <= 4096) {
        __shared__ __align__(16) int4 s_x4[256];
        __shared__ float s_xds[128];
        load_x_q8_smem(x_qs, x_ds, s_x4, s_xds, n16, nb, wid * 32 + lane, 256);
        __syncthreads();

        for (int c = lane; c < n16; c += 32) {
            const int kb = c >> 1;
            const int4 xv = s_x4[c];
            const float dx = s_xds[kb];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int4 gv = ldcs_i4(g4[r] + c);
                const int4 uv = ldcs_i4(u4[r] + c);
                acc_g[r] += __half2float(gd[r][kb]) * dx * static_cast<float>(dp4a_i4(gv, xv));
                acc_u[r] += __half2float(ud[r][kb]) * dx * static_cast<float>(dp4a_i4(uv, xv));
            }
        }
    } else {
        const int4* x4 = reinterpret_cast<const int4*>(x_qs);
        for (int c = lane; c < n16; c += 32) {
            const int kb = c >> 1;
            const int4 xv = x4[c];
            const float dx = __half2float(x_ds[kb]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int4 gv = ldcs_i4(g4[r] + c);
                const int4 uv = ldcs_i4(u4[r] + c);
                acc_g[r] += __half2float(gd[r][kb]) * dx * static_cast<float>(dp4a_i4(gv, xv));
                acc_u[r] += __half2float(ud[r][kb]) * dx * static_cast<float>(dp4a_i4(uv, xv));
            }
        }
    }

    __shared__ float s_y[32];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float ag = warp_reduce_sum(acc_g[r]);
        const float au = warp_reduce_sum(acc_u[r]);
        if (lane == 0) {
            const float silu_g = ag / (1.0f + expf(-ag));
            s_y[wid * 4 + r] = silu_g * au;
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float v = s_y[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_i = __float2int_rn(v * inv_d);
        const int8_t q = static_cast<int8_t>(max(-127, min(127, q_i)));
        if (lane == 0) {
            dst_ds[blk] = __float2half(d);
        }
        dst_qs[static_cast<size_t>(blk) * QK8_0 + lane] = q;
    }
}

// Helper: 1-row-per-warp dot product for T = 2 with contiguous int4 ldcs_i4 weight loads.
__device__ __forceinline__ void dot1_n2_q8_0_soa(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    int m,
    int K,
    int nb,
    int lane,
    float& out0,
    float& out1
) {
    const int n16 = K >> 4;
    const int4* w4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(m) * K);
    const half* wd = w_ds + static_cast<size_t>(m) * nb;
    const int4* x4_0 = reinterpret_cast<const int4*>(x_qs);
    const int4* x4_1 = reinterpret_cast<const int4*>(x_qs + K);
    const half* xd0 = x_ds;
    const half* xd1 = x_ds + nb;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int c = lane; c < n16; c += 32) {
        const int kb = c >> 1;
        const int4 wv = ldcs_i4(w4 + c);
        const float dw = __half2float(wd[kb]);
        const int4 x0v = x4_0[c];
        const int4 x1v = x4_1[c];
        acc0 += dw * __half2float(xd0[kb]) * static_cast<float>(dp4a_i4(wv, x0v));
        acc1 += dw * __half2float(xd1[kb]) * static_cast<float>(dp4a_i4(wv, x1v));
    }
    out0 = warp_reduce_sum(acc0);
    out1 = warp_reduce_sum(acc1);
}

// GEMV for N = 2: y[2, M] = x[2, K] @ W^T[K, M] + (bias ? bias[M] : 0)
extern "C" __global__ void gemv_q8_0_soa_n2(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int K
) {
    const int lane = threadIdx.x;
    const int m = blockIdx.x * blockDim.y + threadIdx.y;
    if (m >= M) return;

    const int nb = K / QK8_0;
    float acc0, acc1;
    dot1_n2_q8_0_soa(w_qs, w_ds, x_qs, x_ds, m, K, nb, lane, acc0, acc1);
    if (lane == 0) {
        const float b = bias ? bias[m] : 0.0f;
        y[m] = acc0 + b;
        y[M + m] = acc1 + b;
    }
}

// Fused GEMV + in-place residual add for N = 2.
extern "C" __global__ void gemv_q8_0_soa_n2_add(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    float* __restrict__ y_inout,
    int M,
    int K
) {
    const int lane = threadIdx.x;
    const int m = blockIdx.x * blockDim.y + threadIdx.y;
    if (m >= M) return;

    const int nb = K / QK8_0;
    float acc0, acc1;
    dot1_n2_q8_0_soa(w_qs, w_ds, x_qs, x_ds, m, K, nb, lane, acc0, acc1);
    if (lane == 0) {
        y_inout[m] += acc0;
        y_inout[M + m] += acc1;
    }
}

// Fused Q/K/V GEMV for N = 2 (1 row per warp across Mq + Mk + Mv).
extern "C" __global__ void gemv_q8_0_soa_qkv_n2(
    const int8_t* __restrict__ wq_qs,
    const half* __restrict__ wq_ds,
    const int8_t* __restrict__ wk_qs,
    const half* __restrict__ wk_ds,
    const int8_t* __restrict__ wv_qs,
    const half* __restrict__ wv_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int Mq,
    int Mk,
    int Mv,
    int K
) {
    const int lane = threadIdx.x;
    const int m = blockIdx.x * blockDim.y + threadIdx.y;
    const int nb = K / QK8_0;

    if (m < Mq) {
        float s0, s1;
        dot1_n2_q8_0_soa(wq_qs, wq_ds, x_qs, x_ds, m, K, nb, lane, s0, s1);
        if (lane == 0) {
            q[m] = s0;
            q[Mq + m] = s1;
        }
    } else if (m < Mq + Mk) {
        const int r = m - Mq;
        float s0, s1;
        dot1_n2_q8_0_soa(wk_qs, wk_ds, x_qs, x_ds, r, K, nb, lane, s0, s1);
        if (lane == 0) {
            k[r] = s0;
            k[Mk + r] = s1;
        }
    } else if (m < Mq + Mk + Mv) {
        const int r = m - Mq - Mk;
        float s0, s1;
        dot1_n2_q8_0_soa(wv_qs, wv_ds, x_qs, x_ds, r, K, nb, lane, s0, s1);
        if (lane == 0) {
            v[r] = s0;
            v[Mv + r] = s1;
        }
    }
}

// Fused SwiGLU GEMV + SoA Q8 quantization for N = 2 (requires M % 32 == 0).
// IMPORTANT: dst_qs/dst_ds MUST NOT alias x_qs/x_ds.
// Grid: (M / 32, 1, 1), Block: (32, 32, 1) -> 1 row/warp, warps 0/1 quantize rows 0/1.
extern "C" __global__ void gemv_q8_0_soa_glu_q8_soa_n2(
    const int8_t* __restrict__ wg_qs,
    const half* __restrict__ wg_ds,
    const int8_t* __restrict__ wu_qs,
    const half* __restrict__ wu_ds,
    const int8_t* __restrict__ x_qs,
    const half* __restrict__ x_ds,
    int8_t* __restrict__ dst_qs,
    half* __restrict__ dst_ds,
    int M,
    int K
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y; // 0..31
    const int blk = blockIdx.x;  // 0..(M/32 - 1)
    const int m = blk * 32 + wid;
    const int n16 = K >> 4;
    const int nb = K >> 5;

    const int4* x4_0 = reinterpret_cast<const int4*>(x_qs);
    const int4* x4_1 = reinterpret_cast<const int4*>(x_qs + K);
    const half* xd0 = x_ds;
    const half* xd1 = x_ds + nb;

    const int4* g4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(m) * K);
    const half* gd = wg_ds + static_cast<size_t>(m) * nb;
    const int4* u4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(m) * K);
    const half* ud = wu_ds + static_cast<size_t>(m) * nb;

    float g0_acc = 0.0f, u0_acc = 0.0f;
    float g1_acc = 0.0f, u1_acc = 0.0f;
    for (int c = lane; c < n16; c += 32) {
        const int kb = c >> 1;
        const int4 gv = ldcs_i4(g4 + c);
        const int4 uv = ldcs_i4(u4 + c);
        const float dg = __half2float(gd[kb]);
        const float du = __half2float(ud[kb]);

        const int4 x0v = x4_0[c];
        const float dx0 = __half2float(xd0[kb]);
        const int4 x1v = x4_1[c];
        const float dx1 = __half2float(xd1[kb]);

        g0_acc += dg * dx0 * static_cast<float>(dp4a_i4(gv, x0v));
        u0_acc += du * dx0 * static_cast<float>(dp4a_i4(uv, x0v));
        g1_acc += dg * dx1 * static_cast<float>(dp4a_i4(gv, x1v));
        u1_acc += du * dx1 * static_cast<float>(dp4a_i4(uv, x1v));
    }

    g0_acc = warp_reduce_sum(g0_acc);
    u0_acc = warp_reduce_sum(u0_acc);
    g1_acc = warp_reduce_sum(g1_acc);
    u1_acc = warp_reduce_sum(u1_acc);

    __shared__ float s_y[2][32];
    if (lane == 0) {
        s_y[0][wid] = (g0_acc / (1.0f + expf(-g0_acc))) * u0_acc;
        s_y[1][wid] = (g1_acc / (1.0f + expf(-g1_acc))) * u1_acc;
    }
    __syncthreads();

    if (wid < 2) {
        const float v = s_y[wid][lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_i = __float2int_rn(v * inv_d);
        const int8_t q = static_cast<int8_t>(max(-127, min(127, q_i)));
        const int out_blk = wid * (M / 32) + blk;
        if (lane == 0) {
            dst_ds[out_blk] = __float2half(d);
        }
        dst_qs[static_cast<size_t>(out_blk) * QK8_0 + lane] = q;
    }
}

// Vectorized 16-element-per-thread dequantize SoA Q8_0 [M, K] -> F16 [M, K] row-major.
extern "C" __global__ void dequant_q8_0_soa_to_f16(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    half* __restrict__ dst_f16,
    int M,
    int K
) {
    const size_t total_chunks = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 4;
    size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const int4* src4 = reinterpret_cast<const int4*>(w_qs);
    uint4* dst8 = reinterpret_cast<uint4*>(dst_f16);

    for (; c < total_chunks; c += stride) {
        const float d = __half2float(w_ds[c >> 1]);
        const int4 qv = src4[c];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
        half2 h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = __halves2half2(
                __float2half(d * static_cast<float>(qb[2 * i])),
                __float2half(d * static_cast<float>(qb[2 * i + 1]))
            );
        }
        uint4 out0, out1;
        out0.x = *reinterpret_cast<const unsigned int*>(&h[0]);
        out0.y = *reinterpret_cast<const unsigned int*>(&h[1]);
        out0.z = *reinterpret_cast<const unsigned int*>(&h[2]);
        out0.w = *reinterpret_cast<const unsigned int*>(&h[3]);
        out1.x = *reinterpret_cast<const unsigned int*>(&h[4]);
        out1.y = *reinterpret_cast<const unsigned int*>(&h[5]);
        out1.z = *reinterpret_cast<const unsigned int*>(&h[6]);
        out1.w = *reinterpret_cast<const unsigned int*>(&h[7]);
        dst8[2 * c + 0] = out0;
        dst8[2 * c + 1] = out1;
    }
}

extern "C" __global__ void f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, int n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < static_cast<size_t>(n); idx += stride) {
        dst[idx] = __float2half(src[idx]);
    }
}

extern "C" __global__ void f16_to_f32(const half* __restrict__ src, float* __restrict__ dst, int n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < static_cast<size_t>(n); idx += stride) {
        dst[idx] = __half2float(src[idx]);
    }
}
