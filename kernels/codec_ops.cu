#include "common.cuh"

// Causal 1D im2col with T-tiling support:
//   x_ct:    [IC, T] F32 (channel-major)
//   col_f16: [t_tile, IC * K] F16 (row-major)
//   Causal left padding = (K - 1) * dilation.
//   k = 0 is oldest (t - (K - 1) * dilation), k = K - 1 is current (t).
extern "C" __global__ void im2col_1d_causal_f16(
    const float* __restrict__ x_ct,
    half* __restrict__ col_f16,
    int IC,
    int T,
    int K,
    int dilation,
    int t_start,
    int t_tile
) {
    const int ick = IC * K;
    const size_t total = static_cast<size_t>(t_tile) * static_cast<size_t>(ick);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += stride) {
        const int local_t = static_cast<int>(idx / ick);
        const int rem = static_cast<int>(idx - static_cast<size_t>(local_t) * ick);
        const int ic = rem / K;
        const int k = rem - ic * K;
        const int src_t = (t_start + local_t) - (K - 1 - k) * dilation;
        const float val = (src_t >= 0) ? x_ct[static_cast<size_t>(ic) * T + src_t] : 0.0f;
        col_f16[idx] = __float2half(val);
    }
}

// Scatter channel-major tile [OC, t_tile] + optional bias into dst_ct[OC, T_total] at t_start.
extern "C" __global__ void scatter_ct_tile_bias_f32(
    const float* __restrict__ tile_ct,
    const float* __restrict__ bias,
    float* __restrict__ dst_ct,
    int OC,
    int T_total,
    int t_start,
    int t_tile
) {
    const size_t total = static_cast<size_t>(OC) * static_cast<size_t>(t_tile);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gstride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += gstride) {
        const int oc = static_cast<int>(idx / t_tile);
        const int local_t = static_cast<int>(idx - static_cast<size_t>(oc) * t_tile);
        const float b = bias ? bias[oc] : 0.0f;
        dst_ct[static_cast<size_t>(oc) * T_total + t_start + local_t] = tile_ct[idx] + b;
    }
}

// Extract [IC, t_len] slice starting at t_start from channel-major x_ct[IC, T_in] as F16.
extern "C" __global__ void slice_ct_f32_to_f16(
    const float* __restrict__ x_ct,
    half* __restrict__ dst_f16,
    int IC,
    int T_in,
    int t_start,
    int t_len
) {
    const size_t total = static_cast<size_t>(IC) * static_cast<size_t>(t_len);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gstride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += gstride) {
        const int ic = static_cast<int>(idx / t_len);
        const int local_t = static_cast<int>(idx - static_cast<size_t>(ic) * t_len);
        dst_f16[idx] = __float2half(x_ct[static_cast<size_t>(ic) * T_in + t_start + local_t]);
    }
}

// Stateful causal 1D im2col with left history buffer + T-tiling:
//   hist_ct: [IC, hist_len] F32 (nullable; channel-major)
//   x_ct:    [IC, T] F32 (channel-major)
//   col_f16: [t_tile, IC * K] F16 (row-major)
extern "C" __global__ void im2col_1d_causal_hist_f16(
    const float* __restrict__ hist_ct,
    const float* __restrict__ x_ct,
    half* __restrict__ col_f16,
    int IC,
    int hist_len,
    int T,
    int K,
    int dilation,
    int t_start,
    int t_tile
) {
    const int ick = IC * K;
    const size_t total = static_cast<size_t>(t_tile) * static_cast<size_t>(ick);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += stride) {
        const int local_t = static_cast<int>(idx / ick);
        const int rem = static_cast<int>(idx - static_cast<size_t>(local_t) * ick);
        const int ic = rem / K;
        const int k = rem - ic * K;
        const int src_t = (t_start + local_t) - (K - 1 - k) * dilation;
        float val = 0.0f;
        if (src_t >= 0) {
            val = x_ct[static_cast<size_t>(ic) * T + src_t];
        } else if (hist_ct != nullptr && hist_len + src_t >= 0) {
            val = hist_ct[static_cast<size_t>(ic) * hist_len + (hist_len + src_t)];
        }
        col_f16[idx] = __float2half(val);
    }
}

// Update channel-major rolling history buffer [IC, hist_len] in-place with tail of x_ct [IC, T].
// Grid: (IC, 1, 1), Block: (64, 1, 1) (supports hist_len <= 64).
extern "C" __global__ void update_conv_hist_f32(
    float* __restrict__ hist_ct,
    const float* __restrict__ x_ct,
    int IC,
    int hist_len,
    int T
) {
    const int c = blockIdx.x;
    const int i = threadIdx.x;
    if (c >= IC) return;

    float v = 0.0f;
    if (i < hist_len) {
        if (T >= hist_len) {
            v = x_ct[static_cast<size_t>(c) * T + (T - hist_len + i)];
        } else if (i < hist_len - T) {
            v = hist_ct[static_cast<size_t>(c) * hist_len + (i + T)];
        } else {
            v = x_ct[static_cast<size_t>(c) * T + (i - (hist_len - T))];
        }
    }
    __syncthreads();
    if (i < hist_len) {
        hist_ct[static_cast<size_t>(c) * hist_len + i] = v;
    }
}

// Build [IC, T + 1] F16 from prev1_ct [IC, 1] followed by x_ct [IC, T] for stateful transconv1d.
extern "C" __global__ void concat_prev1_ct_f32_to_f16(
    const float* __restrict__ prev1_ct,
    const float* __restrict__ x_ct,
    half* __restrict__ dst_f16,
    int IC,
    int T
) {
    const int t1 = T + 1;
    const size_t total = static_cast<size_t>(IC) * static_cast<size_t>(t1);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gstride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += gstride) {
        const int ic = static_cast<int>(idx / t1);
        const int col = static_cast<int>(idx - static_cast<size_t>(ic) * t1);
        const float val = (col == 0) ? prev1_ct[ic] : x_ct[static_cast<size_t>(ic) * T + (col - 1)];
        dst_f16[idx] = __float2half(val);
    }
}

// Causal ConvTranspose1d overlap-add with T-tiling + halo + shifted output stride support:
//   gemm_out: [halo_len, OC * K] F32 (row-major), input frames [halo_start, halo_start + halo_len)
//   bias:     [OC] F32
//   y_ct:     [OC, y_stride_t] F32, writes t_out in [t_out_start, t_out_end) to (t_out - y_out_shift)
extern "C" __global__ void col2im_transconv1d_causal_f32(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ y_ct,
    int OC,
    int K,
    int stride,
    int y_stride_t,
    int y_out_shift,
    int halo_start,
    int halo_len,
    int t_out_start,
    int t_out_end
) {
    const int out_len = t_out_end - t_out_start;
    const size_t total = static_cast<size_t>(OC) * static_cast<size_t>(out_len);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gstride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const int ock = OC * K;
    const int halo_end = halo_start + halo_len;

    for (; idx < total; idx += gstride) {
        const int oc = static_cast<int>(idx / out_len);
        const int local_out = static_cast<int>(idx - static_cast<size_t>(oc) * out_len);
        const int t_out = t_out_start + local_out;
        float acc = bias ? bias[oc] : 0.0f;
        const int k_start = t_out % stride;
        for (int k = k_start; k < K; k += stride) {
            const int t_in = (t_out - k) / stride;
            if (t_in >= halo_start && t_in < halo_end) {
                acc += gemm_out[static_cast<size_t>(t_in - halo_start) * ock + oc * K + k];
            }
        }
        y_ct[static_cast<size_t>(oc) * y_stride_t + (t_out - y_out_shift)] = acc;
    }
}

// SnakeBeta activation on [C, T] channel-major tensor.
// 2D grid: (ceil(T / 256), C, 1) — eliminates per-element integer division.
// a[c] = exp(alpha[c]), inv_b[c] = 1 / (exp(beta[c]) + 1e-9) precomputed on CPU.
extern "C" __global__ void snake_beta_f32(
    const float* __restrict__ x_ct,
    const float* __restrict__ a,
    const float* __restrict__ inv_b,
    float* __restrict__ y_ct,
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;

    const size_t idx = static_cast<size_t>(c) * T + t;
    const float x = x_ct[idx];
    const float s = sinf(a[c] * x);
    y_ct[idx] = x + s * s * inv_b[c];
}

// Causal depthwise Conv1d k=7 on [C, T] channel-major tensor.
// 2D grid: (ceil(T / 256), C, 1) — preloads 7 weights + bias into shared memory per channel.
// w_ck: [C, 7] F16 (GGUF dims (7, 1, C)).
extern "C" __global__ void dwconv1d_causal_k7_f32(
    const float* __restrict__ x_ct,
    const half* __restrict__ w_ck,
    const float* __restrict__ bias,
    float* __restrict__ y_ct,
    int C,
    int T
) {
    const int c = blockIdx.y;
    if (c >= C) return;

    __shared__ float sw[7];
    __shared__ float sb;
    if (threadIdx.x < 7) {
        sw[threadIdx.x] = __half2float(w_ck[static_cast<size_t>(c) * 7 + threadIdx.x]);
    }
    if (threadIdx.x == 0) {
        sb = bias ? bias[c] : 0.0f;
    }
    __syncthreads();

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    const float* xc = x_ct + static_cast<size_t>(c) * T;
    float acc = sb;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        const int src_t = t - (6 - k);
        if (src_t >= 0) {
            acc += xc[src_t] * sw[k];
        }
    }
    y_ct[static_cast<size_t>(c) * T + t] = acc;
}

// Stateful causal depthwise Conv1d k=7 with left history [C, hist_len].
extern "C" __global__ void dwconv1d_causal_k7_hist_f32(
    const float* __restrict__ hist_ct,
    const float* __restrict__ x_ct,
    const half* __restrict__ w_ck,
    const float* __restrict__ bias,
    float* __restrict__ y_ct,
    int C,
    int hist_len,
    int T
) {
    const int c = blockIdx.y;
    if (c >= C) return;

    __shared__ float sw[7];
    __shared__ float sb;
    if (threadIdx.x < 7) {
        sw[threadIdx.x] = __half2float(w_ck[static_cast<size_t>(c) * 7 + threadIdx.x]);
    }
    if (threadIdx.x == 0) {
        sb = bias ? bias[c] : 0.0f;
    }
    __syncthreads();

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    const float* xc = x_ct + static_cast<size_t>(c) * T;
    const float* hc = hist_ct + static_cast<size_t>(c) * hist_len;
    float acc = sb;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        const int src_t = t - (6 - k);
        if (src_t >= 0) {
            acc += xc[src_t] * sw[k];
        } else if (hist_ct != nullptr && hist_len + src_t >= 0) {
            acc += hc[hist_len + src_t] * sw[k];
        }
    }
    y_ct[static_cast<size_t>(c) * T + t] = acc;
}

// Standard LayerNorm: 1 block (256 threads) per row.
extern "C" __global__ void layer_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = y + static_cast<size_t>(row) * dim;

    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += xr[i];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < num_warps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = smem[0];

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        var_sum += d * d;
    }
    var_sum = warp_reduce_sum(var_sum);
    if (lane == 0) smem[wid] = var_sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < num_warps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_std = smem[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * inv_std * w[i] + b[i];
    }
}

// GELU tanh approximation matching ggml_gelu.
extern "C" __global__ void gelu_tanh_f32(float* __restrict__ x, int n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < static_cast<size_t>(n); i += stride) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

extern "C" __global__ void clamp_f32(float* __restrict__ x, int n, float lo, float hi) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < static_cast<size_t>(n); i += stride) {
        x[i] = fminf(fmaxf(x[i], lo), hi);
    }
}

// Symmetric reflect-padded 1D im2col with T-tiling (ECAPA-TDNN):
//   x_ct:    [IC, T] F32 (channel-major)
//   col_f16: [t_tile, IC * K] F16 (row-major)
//   pad = (K - 1) * dilation / 2 on each side.
extern "C" __global__ void im2col_1d_reflect_f16(
    const float* __restrict__ x_ct,
    half* __restrict__ col_f16,
    int IC,
    int T,
    int K,
    int dilation,
    int t_start,
    int t_tile
) {
    const int ick = IC * K;
    const int pad = ((K - 1) * dilation) / 2;
    const size_t total = static_cast<size_t>(t_tile) * static_cast<size_t>(ick);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += stride) {
        const int local_t = static_cast<int>(idx / ick);
        const int rem = static_cast<int>(idx - static_cast<size_t>(local_t) * ick);
        const int ic = rem / K;
        const int k = rem - ic * K;
        int src_t = (t_start + local_t) - pad + k * dilation;
        if (T <= 1) {
            src_t = 0;
        } else {
            while (src_t < 0 || src_t >= T) {
                if (src_t < 0) src_t = -src_t;
                else src_t = 2 * (T - 1) - src_t;
            }
        }
        col_f16[idx] = __float2half(x_ct[static_cast<size_t>(ic) * T + src_t]);
    }
}

// Causal strided 1D im2col with T-tiling (SEANet encoder & downsample):
//   x_ct:    [IC, T_in] F32 (channel-major)
//   col_f16: [t_tile, IC * K] F16 (row-major)
//   pad_mode: 0 = constant zero, 1 = replicate edge.
//   padding_tot = (K - 1) * dilation + 1 - S.
extern "C" __global__ void im2col_1d_causal_stride_f16(
    const float* __restrict__ x_ct,
    half* __restrict__ col_f16,
    int IC,
    int T_in,
    int K,
    int dilation,
    int stride_s,
    int pad_mode,
    int t_out_start,
    int t_tile
) {
    const int ick = IC * K;
    const int pad_tot = (K - 1) * dilation + 1 - stride_s;
    const size_t total = static_cast<size_t>(t_tile) * static_cast<size_t>(ick);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gstride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += gstride) {
        const int local_t = static_cast<int>(idx / ick);
        const int rem = static_cast<int>(idx - static_cast<size_t>(local_t) * ick);
        const int ic = rem / K;
        const int k = rem - ic * K;
        int src_t = (t_out_start + local_t) * stride_s - pad_tot + k * dilation;
        float val = 0.0f;
        if (pad_mode == 1) {
            if (src_t < 0) src_t = 0;
            else if (src_t >= T_in) src_t = T_in - 1;
            val = x_ct[static_cast<size_t>(ic) * T_in + src_t];
        } else if (src_t >= 0 && src_t < T_in) {
            val = x_ct[static_cast<size_t>(ic) * T_in + src_t];
        }
        col_f16[idx] = __float2half(val);
    }
}

extern "C" __global__ void relu_inplace_f32(float* __restrict__ x, int n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < static_cast<size_t>(n); i += stride) {
        x[i] = fmaxf(x[i], 0.0f);
    }
}

extern "C" __global__ void elu_inplace_f32(float* __restrict__ x, int n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < static_cast<size_t>(n); i += stride) {
        const float v = x[i];
        x[i] = (v > 0.0f) ? v : expm1f(v);
    }
}

// Exact GELU using erff (matches Mimi encoder transformer).
extern "C" __global__ void gelu_erf_f32(float* __restrict__ x, int n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < static_cast<size_t>(n); i += stride) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}
