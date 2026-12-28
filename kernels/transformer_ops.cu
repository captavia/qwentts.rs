#include "common.cuh"

// RMSNorm: 1 block (256 threads) per row.
// Single-pass float4 register-cached fast path for dim <= 4096 and dim % 4 == 0.
extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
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

    if ((dim & 3) == 0 && dim <= 4096 &&
        ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(w) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(yr) & 15) == 0)) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        float4 rv[4];
        float sum_sq = 0.0f;
        int n_it = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = threadIdx.x + j * blockDim.x;
            if (idx < dim4) {
                const float4 v = x4[idx];
                rv[j] = v;
                sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                n_it = j + 1;
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) smem[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float total = (lane < num_warps) ? smem[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float inv = smem[0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < n_it) {
                const int idx = threadIdx.x + j * blockDim.x;
                const float4 wv = w4[idx];
                y4[idx] = make_float4(
                    rv[j].x * inv * wv.x,
                    rv[j].y * inv * wv.y,
                    rv[j].z * inv * wv.z,
                    rv[j].w * inv * wv.w
                );
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// Per-head optional RMSNorm + 1D NEOX RoPE (half-split) in-place on q and k.
// q: [T, n_head_q * head_dim], k: [T, n_head_kv * head_dim]
extern "C" __global__ void qk_norm_rope_neox_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int T,
    int n_head_q,
    int n_head_kv,
    int head_dim,
    int pos_offset,
    float rope_theta,
    float eps
) {
    const int h_all = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;

    const bool is_q = (h_all < n_head_q);
    float* vec = is_q
        ? (q + (static_cast<size_t>(t) * n_head_q + h_all) * head_dim)
        : (k + (static_cast<size_t>(t) * n_head_kv + (h_all - n_head_q)) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    const int d = threadIdx.x;
    if (d >= head_dim) return;

    __shared__ float s_vec[256];
    float val = vec[d];

    if (nw != nullptr) {
        float ss = val * val;
        ss = warp_reduce_sum(ss);
        __shared__ float s_warp[8];
        const int lane = d & 31;
        const int wid = d >> 5;
        if (lane == 0) s_warp[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            const int n_warps = head_dim >> 5;
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        val = val * s_warp[0] * nw[d];
    }

    s_vec[d] = val;
    __syncthreads();

    const int half_d = head_dim >> 1;
    if (d < half_d) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos_offset + t) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_d];
        vec[d] = x0 * c - x1 * s;
        vec[d + half_d] = x0 * s + x1 * c;
    }
}

// Fused QK-norm + NEOX RoPE + F16 KV cache write for single-token decode (T = 1).
// Grid: (n_head_q + n_head_kv, 1, 1), Block: (head_dim, 1, 1).
// Uses *pos_ptr if non-null, otherwise fixed_pos.
extern "C" __global__ void qk_norm_rope_kv_write_decode_f16(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int n_head_q,
    int n_head_kv,
    int head_dim,
    const int* __restrict__ pos_ptr,
    int fixed_pos,
    int max_seq,
    float rope_theta,
    float eps
) {
    const int h_all = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int pos = pos_ptr ? *pos_ptr : fixed_pos;
    const bool is_q = (h_all < n_head_q);
    const int hkv = is_q ? 0 : (h_all - n_head_q);
    const float* src = is_q
        ? (q + static_cast<size_t>(h_all) * head_dim)
        : (k + static_cast<size_t>(hkv) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    __shared__ float s_vec[256];
    float val = src[d];

    if (nw != nullptr) {
        float ss = val * val;
        ss = warp_reduce_sum(ss);
        __shared__ float s_warp[8];
        const int lane = d & 31;
        const int wid = d >> 5;
        if (lane == 0) s_warp[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            const int n_warps = head_dim >> 5;
            float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        val = val * s_warp[0] * nw[d];
    }

    s_vec[d] = val;
    __syncthreads();

    const int half_d = head_dim >> 1;
    if (d < half_d) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_d];
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        if (is_q) {
            float* dst = q + static_cast<size_t>(h_all) * head_dim;
            dst[d] = r0;
            dst[d + half_d] = r1;
        } else {
            const size_t base = (static_cast<size_t>(hkv) * max_seq + pos) * head_dim;
            k_cache[base + d] = __float2half(r0);
            k_cache[base + d + half_d] = __float2half(r1);
            const float* vh = v + static_cast<size_t>(hkv) * head_dim;
            v_cache[base + d] = __float2half(vh[d]);
            v_cache[base + d + half_d] = __float2half(vh[d + half_d]);
        }
    }
}

// Write [T, n_kv, head_dim] F32 K/V into head-major F16 KV cache [n_kv, max_seq, head_dim].
extern "C" __global__ void kv_cache_write_f16(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int T,
    int n_kv,
    int head_dim,
    int pos_offset,
    int max_seq
) {
    const int d = threadIdx.x;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (d >= head_dim || h >= n_kv || t >= T) return;

    const size_t src_idx = (static_cast<size_t>(t) * n_kv + h) * head_dim + d;
    const size_t dst_idx = (static_cast<size_t>(h) * max_seq + (pos_offset + t)) * head_dim + d;
    k_cache[dst_idx] = __float2half(k_f32[src_idx]);
    v_cache[dst_idx] = __float2half(v_f32[src_idx]);
}

// GQA-grouped coalesced 8-warp online FlashAttention for Decode (T = 1, head_dim == 128).
// Reads K/V cache ONCE per KV head and shares across its query head group (group == 2 fast path).
// Grid: (n_head_kv, 1, 1), Block: (32, 8, 1).
extern "C" __global__ void gqa_attention_decode_f16kv_ptr(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head_q,
    int n_head_kv,
    const int* __restrict__ pos_ptr,
    int fixed_seq_len,
    int max_seq,
    float scale
) {
    const int hkv = blockIdx.x;
    if (hkv >= n_head_kv) return;

    const int lane = threadIdx.x; // 0..31 (4 dims per lane)
    const int wid = threadIdx.y;  // 0..7
    const int d4 = lane * 4;
    const int group = n_head_q / n_head_kv;
    const int seq_len = pos_ptr ? (*pos_ptr + 1) : fixed_seq_len;

    const half* kh = k_cache + static_cast<size_t>(hkv) * max_seq * 128;
    const half* vh = v_cache + static_cast<size_t>(hkv) * max_seq * 128;

    if (group == 2) {
        const int hq0 = hkv * 2;
        const int hq1 = hq0 + 1;
        const float4 qv0 = *reinterpret_cast<const float4*>(q + static_cast<size_t>(hq0) * 128 + d4);
        const float4 qv1 = *reinterpret_cast<const float4*>(q + static_cast<size_t>(hq1) * 128 + d4);

        float m0 = -INFINITY, l0 = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

        for (int t = wid; t < seq_len; t += 8) {
            const uint2 k_raw = *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(t) * 128 + d4);
            const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.y));

            float d0 = qv0.x * kf0.x + qv0.y * kf0.y + qv0.z * kf1.x + qv0.w * kf1.y;
            float d1 = qv1.x * kf0.x + qv1.y * kf0.y + qv1.z * kf1.x + qv1.w * kf1.y;
            d0 = warp_reduce_sum(d0) * scale;
            d1 = warp_reduce_sum(d1) * scale;

            const uint2 v_raw = *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(t) * 128 + d4);
            const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.y));

            const float m0_new = fmaxf(m0, d0);
            const float al0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - m0_new);
            const float bt0 = expf(d0 - m0_new);
            l0 = l0 * al0 + bt0;
            a0 = a0 * al0 + bt0 * vf0.x;
            a1 = a1 * al0 + bt0 * vf0.y;
            a2 = a2 * al0 + bt0 * vf1.x;
            a3 = a3 * al0 + bt0 * vf1.y;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, d1);
            const float al1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - m1_new);
            const float bt1 = expf(d1 - m1_new);
            l1 = l1 * al1 + bt1;
            b0 = b0 * al1 + bt1 * vf0.x;
            b1 = b1 * al1 + bt1 * vf0.y;
            b2 = b2 * al1 + bt1 * vf1.x;
            b3 = b3 * al1 + bt1 * vf1.y;
            m1 = m1_new;
        }

        __shared__ float s_m[2][8];
        __shared__ float s_l[2][8];
        __shared__ float s_o[2][8][128];

        if (lane == 0) {
            s_m[0][wid] = m0; s_l[0][wid] = l0;
            s_m[1][wid] = m1; s_l[1][wid] = l1;
        }
        s_o[0][wid][d4 + 0] = a0; s_o[0][wid][d4 + 1] = a1;
        s_o[0][wid][d4 + 2] = a2; s_o[0][wid][d4 + 3] = a3;
        s_o[1][wid][d4 + 0] = b0; s_o[1][wid][d4 + 1] = b1;
        s_o[1][wid][d4 + 2] = b2; s_o[1][wid][d4 + 3] = b3;
        __syncthreads();

        if (wid < 2) {
            const int g = wid;
            float m_all = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_m[g][w] > m_all) m_all = s_m[g][w];
            }
            float l_all = 0.0f;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_m[g][w] > -INFINITY) {
                    const float fac = expf(s_m[g][w] - m_all);
                    l_all += s_l[g][w] * fac;
                    r0 += s_o[g][w][d4 + 0] * fac;
                    r1 += s_o[g][w][d4 + 1] * fac;
                    r2 += s_o[g][w][d4 + 2] * fac;
                    r3 += s_o[g][w][d4 + 3] * fac;
                }
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float4 out4 = { r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l };
            *reinterpret_cast<float4*>(out + static_cast<size_t>(hkv * 2 + g) * 128 + d4) = out4;
        }
        return;
    }

    // Generic fallback for any group size != 2
    __shared__ float s_m_gen[8];
    __shared__ float s_l_gen[8];
    __shared__ float s_o_gen[8][128];
    for (int g = 0; g < group; ++g) {
        const int hq = hkv * group + g;
        const float4 qv = *reinterpret_cast<const float4*>(q + static_cast<size_t>(hq) * 128 + d4);
        float m_w = -INFINITY, l_w = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int t = wid; t < seq_len; t += 8) {
            const uint2 k_raw = *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(t) * 128 + d4);
            const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.y));
            float dot = warp_reduce_sum(qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y) * scale;
            const uint2 v_raw = *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(t) * 128 + d4);
            const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.y));
            const float m_new = fmaxf(m_w, dot);
            const float al = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            const float bt = expf(dot - m_new);
            l_w = l_w * al + bt;
            o0 = o0 * al + bt * vf0.x; o1 = o1 * al + bt * vf0.y;
            o2 = o2 * al + bt * vf1.x; o3 = o3 * al + bt * vf1.y;
            m_w = m_new;
        }
        if (lane == 0) { s_m_gen[wid] = m_w; s_l_gen[wid] = l_w; }
        s_o_gen[wid][d4 + 0] = o0; s_o_gen[wid][d4 + 1] = o1;
        s_o_gen[wid][d4 + 2] = o2; s_o_gen[wid][d4 + 3] = o3;
        __syncthreads();
        if (wid == 0) {
            float m_all = -INFINITY;
            for (int w = 0; w < 8; ++w) if (s_m_gen[w] > m_all) m_all = s_m_gen[w];
            float l_all = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int w = 0; w < 8; ++w) if (s_m_gen[w] > -INFINITY) {
                const float fac = expf(s_m_gen[w] - m_all);
                l_all += s_l_gen[w] * fac;
                r0 += s_o_gen[w][d4 + 0] * fac; r1 += s_o_gen[w][d4 + 1] * fac;
                r2 += s_o_gen[w][d4 + 2] * fac; r3 += s_o_gen[w][d4 + 3] * fac;
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            *reinterpret_cast<float4*>(out + static_cast<size_t>(hq) * 128 + d4) =
                make_float4(r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
        }
        __syncthreads();
    }
}

// FlashDecoding Split-K GQA decode attention (specialized group == 2, head_dim == 128).
// Launches (n_head_kv, num_splits, 1) blocks of (32, 4) threads so all SMs stay busy
// while still reading each KV head only once per query group.
// part_o: [n_head_q, num_splits, 128], part_m: [n_head_q, num_splits], part_l: [n_head_q, num_splits]
extern "C" __global__ void gqa_attention_decode_splitk_f16kv_ptr(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head_q,
    int n_head_kv,
    int num_splits,
    const int* __restrict__ pos_ptr,
    int fixed_seq_len,
    int max_seq,
    float scale_log2
) {
    const int hkv = blockIdx.x;
    const int split = blockIdx.y;
    if (hkv >= n_head_kv || split >= num_splits) return;

    const int lane = threadIdx.x; // 0..31 (4 dims per lane)
    const int wid = threadIdx.y;  // 0..3 (4 warps per block)
    const int d4 = lane * 4;
    const int seq_len = pos_ptr ? (*pos_ptr + 1) : fixed_seq_len;

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split * chunk;
    const int t_end = min(seq_len, t_start + chunk);

    const int hq0 = hkv * 2;
    const int hq1 = hq0 + 1;

    if (t_start >= t_end) {
        if (wid < 2 && lane == 0) {
            const int hq = hq0 + wid;
            part_m[static_cast<size_t>(hq) * num_splits + split] = -INFINITY;
            part_l[static_cast<size_t>(hq) * num_splits + split] = 0.0f;
        }
        return;
    }

    const half* kh = k_cache + static_cast<size_t>(hkv) * max_seq * 128;
    const half* vh = v_cache + static_cast<size_t>(hkv) * max_seq * 128;

    const float4 qv0 = *reinterpret_cast<const float4*>(q + static_cast<size_t>(hq0) * 128 + d4);
    const float4 qv1 = *reinterpret_cast<const float4*>(q + static_cast<size_t>(hq1) * 128 + d4);

    float m0 = -INFINITY, l0 = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    const int t0 = t_start + wid;
    if (t0 < t_end) {
        // Peel first iteration to eliminate -INFINITY branch inside the loop.
        const uint2 k_raw = *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(t0) * 128 + d4);
        const uint2 v_raw = *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(t0) * 128 + d4);
        const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.y));
        const float d0 = warp_reduce_sum(qv0.x * kf0.x + qv0.y * kf0.y + qv0.z * kf1.x + qv0.w * kf1.y) * scale_log2;
        const float d1 = warp_reduce_sum(qv1.x * kf0.x + qv1.y * kf0.y + qv1.z * kf1.x + qv1.w * kf1.y) * scale_log2;
        const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.y));

        m0 = d0; l0 = 1.0f;
        a0 = vf0.x; a1 = vf0.y; a2 = vf1.x; a3 = vf1.y;
        m1 = d1; l1 = 1.0f;
        b0 = vf0.x; b1 = vf0.y; b2 = vf1.x; b3 = vf1.y;

        for (int t = t0 + 4; t < t_end; t += 4) {
            const uint2 kr = *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(t) * 128 + d4);
            const uint2 vr = *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(t) * 128 + d4);
            const float2 kp0 = __half22float2(*reinterpret_cast<const half2*>(&kr.x));
            const float2 kp1 = __half22float2(*reinterpret_cast<const half2*>(&kr.y));

            float s0 = qv0.x * kp0.x + qv0.y * kp0.y + qv0.z * kp1.x + qv0.w * kp1.y;
            float s1 = qv1.x * kp0.x + qv1.y * kp0.y + qv1.z * kp1.x + qv1.w * kp1.y;
            s0 = warp_reduce_sum(s0) * scale_log2;
            s1 = warp_reduce_sum(s1) * scale_log2;

            const float2 vp0 = __half22float2(*reinterpret_cast<const half2*>(&vr.x));
            const float2 vp1 = __half22float2(*reinterpret_cast<const half2*>(&vr.y));

            const float m0_new = fmaxf(m0, s0);
            const float al0 = exp2f(m0 - m0_new);
            const float bt0 = exp2f(s0 - m0_new);
            l0 = l0 * al0 + bt0;
            a0 = a0 * al0 + bt0 * vp0.x;
            a1 = a1 * al0 + bt0 * vp0.y;
            a2 = a2 * al0 + bt0 * vp1.x;
            a3 = a3 * al0 + bt0 * vp1.y;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, s1);
            const float al1 = exp2f(m1 - m1_new);
            const float bt1 = exp2f(s1 - m1_new);
            l1 = l1 * al1 + bt1;
            b0 = b0 * al1 + bt1 * vp0.x;
            b1 = b1 * al1 + bt1 * vp0.y;
            b2 = b2 * al1 + bt1 * vp1.x;
            b3 = b3 * al1 + bt1 * vp1.y;
            m1 = m1_new;
        }
    }

    __shared__ float s_m[2][4];
    __shared__ float s_l[2][4];
    __shared__ float s_o[2][4][128];

    if (lane == 0) {
        s_m[0][wid] = m0; s_l[0][wid] = l0;
        s_m[1][wid] = m1; s_l[1][wid] = l1;
    }
    s_o[0][wid][d4 + 0] = a0; s_o[0][wid][d4 + 1] = a1;
    s_o[0][wid][d4 + 2] = a2; s_o[0][wid][d4 + 3] = a3;
    s_o[1][wid][d4 + 0] = b0; s_o[1][wid][d4 + 1] = b1;
    s_o[1][wid][d4 + 2] = b2; s_o[1][wid][d4 + 3] = b3;
    __syncthreads();

    if (wid < 2) {
        const int g = wid;
        const int hq = hq0 + g;
        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_m[g][w] > m_all) m_all = s_m[g][w];
        }
        float l_all = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_m[g][w] > -INFINITY) {
                const float fac = exp2f(s_m[g][w] - m_all);
                l_all += s_l[g][w] * fac;
                r0 += s_o[g][w][d4 + 0] * fac;
                r1 += s_o[g][w][d4 + 1] * fac;
                r2 += s_o[g][w][d4 + 2] * fac;
                r3 += s_o[g][w][d4 + 3] * fac;
            }
        }
        const size_t idx = static_cast<size_t>(hq) * num_splits + split;
        if (lane == 0) {
            part_m[idx] = m_all;
            part_l[idx] = l_all;
        }
        *reinterpret_cast<float4*>(part_o + idx * 128 + d4) = make_float4(r0, r1, r2, r3);
    }
}

// Reduction for FlashDecoding Split-K. Grid: (n_head_q, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void gqa_attention_decode_splitk_reduce(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out,
    int n_head_q,
    int num_splits
) {
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    if (hq >= n_head_q || d >= 128) return;

    const size_t base = static_cast<size_t>(hq) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = part_m[base + s];
        if (ms > m_all) m_all = ms;
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = part_m[base + s];
        if (ms > -INFINITY) {
            const float fac = exp2f(ms - m_all);
            l_all += part_l[base + s] * fac;
            acc += part_o[(base + s) * 128 + d] * fac;
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    out[static_cast<size_t>(hq) * 128 + d] = acc * inv_l;
}

// Reduction for FlashDecoding Split-K writing directly to SoA Q8 (eliminates separate quantize kernel).
// Grid: (n_head_q, 1, 1), Block: (128, 1, 1) -> 4 warps = 4 Q8_0 blocks per Q head.
extern "C" __global__ void gqa_attention_decode_splitk_reduce_q8_soa(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int8_t* __restrict__ dst_qs,
    half* __restrict__ dst_ds,
    int n_head_q,
    int num_splits
) {
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    if (hq >= n_head_q || d >= 128) return;

    const size_t base = static_cast<size_t>(hq) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = part_m[base + s];
        if (ms > m_all) m_all = ms;
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = part_m[base + s];
        if (ms > -INFINITY) {
            const float fac = exp2f(ms - m_all);
            l_all += part_l[base + s] * fac;
            acc += part_o[(base + s) * 128 + d] * fac;
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const float val = acc * inv_l;

    const int lane = d & 31;
    const int wid = d >> 5;
    const float amax = warp_reduce_max(fabsf(val));
    const float scale_d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q_i = __float2int_rn(val * inv_d);
    const int8_t q = static_cast<int8_t>(max(-127, min(127, q_i)));
    const int blk = hq * 4 + wid;
    if (lane == 0) {
        dst_ds[blk] = __float2half(scale_d);
    }
    dst_qs[static_cast<size_t>(blk) * QK8_0 + lane] = q;
}

// Helper: warp-level RMSNorm + NEOX half-split RoPE for head_dim == 128 (4 dims/lane, zero smem).
__device__ __forceinline__ float4 rmsnorm_neox_rope_128(
    const float* __restrict__ vec,
    const float* __restrict__ nw,
    const float* __restrict__ rope_cos_pos,
    const float* __restrict__ rope_sin_pos,
    int lane,
    float eps
) {
    const int d4 = lane * 4;
    float4 v = *reinterpret_cast<const float4*>(vec + d4);
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    ss = warp_reduce_sum(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    if (nw != nullptr) {
        const float4 w = *reinterpret_cast<const float4*>(nw + d4);
        v.x *= inv * w.x;
        v.y *= inv * w.y;
        v.z *= inv * w.z;
        v.w *= inv * w.w;
    } else {
        v.x *= inv;
        v.y *= inv;
        v.z *= inv;
        v.w *= inv;
    }

    // Half-split partner (lane ^ 16 swaps dims [0..63] <-> [64..127])
    const unsigned int mask = 0xffffffffu;
    const float px = __shfl_xor_sync(mask, v.x, 16);
    const float py = __shfl_xor_sync(mask, v.y, 16);
    const float pz = __shfl_xor_sync(mask, v.z, 16);
    const float pw = __shfl_xor_sync(mask, v.w, 16);

    const int rc_off = (lane & 15) * 4;
    const float4 c = *reinterpret_cast<const float4*>(rope_cos_pos + rc_off);
    const float4 s = *reinterpret_cast<const float4*>(rope_sin_pos + rc_off);

    float4 out;
    if (lane < 16) {
        out.x = v.x * c.x - px * s.x;
        out.y = v.y * c.y - py * s.y;
        out.z = v.z * c.z - pz * s.z;
        out.w = v.w * c.w - pw * s.w;
    } else {
        out.x = px * s.x + v.x * c.x;
        out.y = py * s.y + v.y * c.y;
        out.z = pz * s.z + v.z * c.z;
        out.w = pw * s.w + v.w * c.w;
    }
    return out;
}

__device__ __forceinline__ uint2 pack_f4_to_u2_f16(const float4 v) {
    const half2 h0 = __floats2half2_rn(v.x, v.y);
    const half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const unsigned int*>(&h0);
    u.y = *reinterpret_cast<const unsigned int*>(&h1);
    return u;
}

// 1-warp/head vectorized QK-norm + table NEOX RoPE + F16 KV write for decode (head_dim == 128).
// Zero shared memory, zero __syncthreads(), zero powf/sinf/cosf.
// Grid: (ceil((n_head_q + n_head_kv) / 8), 1, 1), Block: (32, 8, 1).
extern "C" __global__ void qk_norm_rope_table_kv_write_decode_f16(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int n_head_q,
    int n_head_kv,
    const int* __restrict__ pos_ptr,
    int fixed_pos,
    int max_seq,
    float eps
) {
    const int h_all = blockIdx.x * 8 + threadIdx.y;
    if (h_all >= n_head_q + n_head_kv) return;

    const int lane = threadIdx.x;
    const int d4 = lane * 4;
    const int pos = pos_ptr ? *pos_ptr : fixed_pos;
    const float* rcos = rope_cos + static_cast<size_t>(pos) * 64;
    const float* rsin = rope_sin + static_cast<size_t>(pos) * 64;

    if (h_all < n_head_q) {
        float* qh = q + static_cast<size_t>(h_all) * 128;
        const float4 qv = rmsnorm_neox_rope_128(qh, q_norm_w, rcos, rsin, lane, eps);
        *reinterpret_cast<float4*>(qh + d4) = qv;
    } else {
        const int hkv = h_all - n_head_q;
        const float4 kv = rmsnorm_neox_rope_128(k + static_cast<size_t>(hkv) * 128, k_norm_w, rcos, rsin, lane, eps);
        const float4 vv = *reinterpret_cast<const float4*>(v + static_cast<size_t>(hkv) * 128 + d4);
        const size_t base = (static_cast<size_t>(hkv) * max_seq + pos) * 128 + d4;
        *reinterpret_cast<uint2*>(k_cache + base) = pack_f4_to_u2_f16(kv);
        *reinterpret_cast<uint2*>(v_cache + base) = pack_f4_to_u2_f16(vv);
    }
}

// Fused CodePredictor QK-Norm + NEOX RoPE + F16 KV write + GQA decode attention + SoA Q8 quantize.
// Specialized for group == 2, head_dim == 128, pos >= 1.
// Grid: (n_head_kv, 1, 1), Block: (32, 8, 1) (8 warps/block -> 1-2 seq iters/warp).
extern "C" __global__ void cp_qk_rope_attn_q8_soa_f16kv(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int8_t* __restrict__ dst_q8_qs,
    half* __restrict__ dst_q8_ds,
    int n_head_kv,
    int pos,
    int max_seq,
    float scale_log2,
    float eps
) {
    const int hkv = blockIdx.x;
    if (hkv >= n_head_kv) return;

    const int lane = threadIdx.x; // 0..31
    const int wid = threadIdx.y;  // 0..7
    const int d4 = lane * 4;
    const int hq0 = hkv * 2;
    const int hq1 = hq0 + 1;

    const float* rcos = rope_cos + static_cast<size_t>(pos) * 64;
    const float* rsin = rope_sin + static_cast<size_t>(pos) * 64;
    half* kh = k_cache + static_cast<size_t>(hkv) * max_seq * 128;
    half* vh = v_cache + static_cast<size_t>(hkv) * max_seq * 128;

    __shared__ float s_q[2][128];
    __shared__ uint2 s_k_cur[32];
    __shared__ uint2 s_v_cur[32];
    __shared__ float s_m[2][8];
    __shared__ float s_l[2][8];
    __shared__ float s_o[2][8][128];

    // Phase 1: warps 0..3 compute Q0, Q1, K, V in parallel.
    if (wid == 0) {
        const float4 qv = rmsnorm_neox_rope_128(q + static_cast<size_t>(hq0) * 128, q_norm_w, rcos, rsin, lane, eps);
        *reinterpret_cast<float4*>(s_q[0] + d4) = qv;
    } else if (wid == 1) {
        const float4 qv = rmsnorm_neox_rope_128(q + static_cast<size_t>(hq1) * 128, q_norm_w, rcos, rsin, lane, eps);
        *reinterpret_cast<float4*>(s_q[1] + d4) = qv;
    } else if (wid == 2) {
        const float4 kv = rmsnorm_neox_rope_128(k + static_cast<size_t>(hkv) * 128, k_norm_w, rcos, rsin, lane, eps);
        const uint2 ku = pack_f4_to_u2_f16(kv);
        *reinterpret_cast<uint2*>(kh + static_cast<size_t>(pos) * 128 + d4) = ku;
        s_k_cur[lane] = ku;
    } else if (wid == 3) {
        const float4 vv = *reinterpret_cast<const float4*>(v + static_cast<size_t>(hkv) * 128 + d4);
        const uint2 vu = pack_f4_to_u2_f16(vv);
        *reinterpret_cast<uint2*>(vh + static_cast<size_t>(pos) * 128 + d4) = vu;
        s_v_cur[lane] = vu;
    }
    __syncthreads();

    // Phase 2: all 8 warps process t = wid; t <= pos; t += 8 (only 1-2 iterations per warp).
    const float4 qv0 = *reinterpret_cast<const float4*>(s_q[0] + d4);
    const float4 qv1 = *reinterpret_cast<const float4*>(s_q[1] + d4);
    float m0 = -INFINITY, l0 = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    if (wid <= pos) {
        // Peel first token t = wid (zero -INFINITY branch).
        const uint2 kr0 = (wid == pos) ? s_k_cur[lane] : *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(wid) * 128 + d4);
        const uint2 vr0 = (wid == pos) ? s_v_cur[lane] : *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(wid) * 128 + d4);
        const float2 kp0 = __half22float2(*reinterpret_cast<const half2*>(&kr0.x));
        const float2 kp1 = __half22float2(*reinterpret_cast<const half2*>(&kr0.y));
        const float2 vp0 = __half22float2(*reinterpret_cast<const half2*>(&vr0.x));
        const float2 vp1 = __half22float2(*reinterpret_cast<const half2*>(&vr0.y));

        m0 = warp_reduce_sum(qv0.x * kp0.x + qv0.y * kp0.y + qv0.z * kp1.x + qv0.w * kp1.y) * scale_log2;
        m1 = warp_reduce_sum(qv1.x * kp0.x + qv1.y * kp0.y + qv1.z * kp1.x + qv1.w * kp1.y) * scale_log2;
        l0 = 1.0f; l1 = 1.0f;
        a0 = vp0.x; a1 = vp0.y; a2 = vp1.x; a3 = vp1.y;
        b0 = vp0.x; b1 = vp0.y; b2 = vp1.x; b3 = vp1.y;

        for (int t = wid + 8; t <= pos; t += 8) {
            const uint2 kr = (t == pos) ? s_k_cur[lane] : *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(t) * 128 + d4);
            const uint2 vr = (t == pos) ? s_v_cur[lane] : *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(t) * 128 + d4);
            const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&kr.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&kr.y));
            const float s0 = warp_reduce_sum(qv0.x * kf0.x + qv0.y * kf0.y + qv0.z * kf1.x + qv0.w * kf1.y) * scale_log2;
            const float s1 = warp_reduce_sum(qv1.x * kf0.x + qv1.y * kf0.y + qv1.z * kf1.x + qv1.w * kf1.y) * scale_log2;
            const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&vr.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&vr.y));

            const float m0_new = fmaxf(m0, s0);
            const float al0 = exp2f(m0 - m0_new);
            const float bt0 = exp2f(s0 - m0_new);
            l0 = l0 * al0 + bt0;
            a0 = a0 * al0 + bt0 * vf0.x;
            a1 = a1 * al0 + bt0 * vf0.y;
            a2 = a2 * al0 + bt0 * vf1.x;
            a3 = a3 * al0 + bt0 * vf1.y;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, s1);
            const float al1 = exp2f(m1 - m1_new);
            const float bt1 = exp2f(s1 - m1_new);
            l1 = l1 * al1 + bt1;
            b0 = b0 * al1 + bt1 * vf0.x;
            b1 = b1 * al1 + bt1 * vf0.y;
            b2 = b2 * al1 + bt1 * vf1.x;
            b3 = b3 * al1 + bt1 * vf1.y;
            m1 = m1_new;
        }
    }

    if (lane == 0) {
        s_m[0][wid] = m0; s_l[0][wid] = l0;
        s_m[1][wid] = m1; s_l[1][wid] = l1;
    }
    s_o[0][wid][d4 + 0] = a0; s_o[0][wid][d4 + 1] = a1;
    s_o[0][wid][d4 + 2] = a2; s_o[0][wid][d4 + 3] = a3;
    s_o[1][wid][d4 + 0] = b0; s_o[1][wid][d4 + 1] = b1;
    s_o[1][wid][d4 + 2] = b2; s_o[1][wid][d4 + 3] = b3;
    __syncthreads();

    // Phase 3a: warps 0 and 1 reduce across 8 partial warp outputs and reuse s_q[g].
    if (wid < 2) {
        const int g = wid;
        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_m[g][w] > m_all) m_all = s_m[g][w];
        }
        float l_all = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_m[g][w] > -INFINITY) {
                const float fac = exp2f(s_m[g][w] - m_all);
                l_all += s_l[g][w] * fac;
                r0 += s_o[g][w][d4 + 0] * fac;
                r1 += s_o[g][w][d4 + 1] * fac;
                r2 += s_o[g][w][d4 + 2] * fac;
                r3 += s_o[g][w][d4 + 3] * fac;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        *reinterpret_cast<float4*>(s_q[g] + d4) = make_float4(r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
    }
    __syncthreads();

    // Phase 3b: all 8 warps each quantize 1 exact Q8_0 block directly to SoA Q8 scratch.
    const int hl = wid >> 2;
    const int bh = wid & 3;
    const float val = s_q[hl][bh * 32 + lane];
    const float amax = warp_reduce_max(fabsf(val));
    const float scale_d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q_i = __float2int_rn(val * inv_d);
    const int8_t q_val = static_cast<int8_t>(max(-127, min(127, q_i)));
    const int out_blk = hq0 * 4 + wid;
    if (lane == 0) {
        dst_q8_ds[out_blk] = __float2half(scale_d);
    }
    dst_q8_qs[static_cast<size_t>(out_blk) * QK8_0 + lane] = q_val;
}

// Rearrange Q [T, n_head_q, head_dim] F32 -> q_grp [n_head_kv, group * T, head_dim] F16.
extern "C" __global__ void q_to_gqa_grouped_f16(
    const float* __restrict__ q,
    half* __restrict__ q_grp,
    int T,
    int n_head_q,
    int n_head_kv,
    int head_dim
) {
    const int d = threadIdx.x;
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    if (d >= head_dim || t >= T || hq >= n_head_q) return;

    const int group = n_head_q / n_head_kv;
    const int hkv = hq / group;
    const int g = hq % group;
    const size_t src_idx = (static_cast<size_t>(t) * n_head_q + hq) * head_dim + d;
    const size_t dst_idx = ((static_cast<size_t>(hkv) * group + g) * T + t) * head_dim + d;
    q_grp[dst_idx] = __float2half(q[src_idx]);
}

// Copy [n_kv, copy_seq, head_dim] from [n_kv, old_max_seq, head_dim] to [n_kv, new_max_seq, head_dim].
// Used for layer-by-layer dynamic KV cache growth (low peak overhead).
extern "C" __global__ void kv_cache_realloc_copy_f16(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int n_kv,
    int copy_seq,
    int head_dim,
    int old_max_seq,
    int new_max_seq
) {
    const int hd4 = head_dim >> 2;
    const size_t total4 = static_cast<size_t>(n_kv) * copy_seq * hd4;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint2* s2 = reinterpret_cast<const uint2*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    const size_t plane = static_cast<size_t>(copy_seq) * hd4;
    for (; idx < total4; idx += stride) {
        const size_t h = idx / plane;
        const size_t rem = idx - h * plane;
        const size_t t = rem / hd4;
        const size_t d = rem - t * hd4;
        const size_t s_off = (h * old_max_seq + t) * hd4 + d;
        const size_t d_off = (h * new_max_seq + t) * hd4 + d;
        d2[d_off] = s2[s_off];
    }
}

// Causal row-wise softmax on scaled scores [n_head_kv, group * T, row_stride] F32 -> probs_f16 F16.
// Writes 0.0h for j in [causal_len, row_stride) so GEMM 2 can use 32-aligned padded K.
// Grid: (group * T, n_head_kv, 1), Block: (256, 1, 1).
extern "C" __global__ void causal_softmax_f32_to_f16(
    const float* __restrict__ scores,
    half* __restrict__ probs_f16,
    int T,
    int row_stride,
    int group,
    int n_head_kv
) {
    const int row = blockIdx.x; // 0 .. group * T - 1
    const int hkv = blockIdx.y;
    if (hkv >= n_head_kv) return;

    const int tq = row % T;
    const int causal_len = tq + 1;
    const size_t base = (static_cast<size_t>(hkv) * group * T + row) * row_stride;
    const float* sr = scores + base;
    half* pr = probs_f16 + base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_red[8];

    float lmax = -INFINITY;
    for (int j = tid; j < causal_len; j += 256) {
        const float v = sr[j];
        if (v > lmax) lmax = v;
    }
    lmax = warp_reduce_max(lmax);
    if (lane == 0) s_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_red[lane] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane == 0) s_red[0] = m;
    }
    __syncthreads();
    const float max_s = s_red[0];

    float lsum = 0.0f;
    for (int j = tid; j < causal_len; j += 256) {
        lsum += expf(sr[j] - max_s);
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) s_red[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) s_red[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    for (int j = tid; j < row_stride; j += 256) {
        pr[j] = (j < causal_len) ? __float2half(expf(sr[j] - max_s) * inv_sum) : __float2half(0.0f);
    }
}

// Rearrange o_grp [n_head_kv, group * T, head_dim] F32 -> attn [T, n_head_q, head_dim] F32.
extern "C" __global__ void gqa_grouped_to_attn_f32(
    const float* __restrict__ o_grp,
    float* __restrict__ attn,
    int T,
    int n_head_q,
    int n_head_kv,
    int head_dim
) {
    const int d = threadIdx.x;
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    if (d >= head_dim || t >= T || hq >= n_head_q) return;

    const int group = n_head_q / n_head_kv;
    const int hkv = hq / group;
    const int g = hq % group;
    const size_t src_idx = ((static_cast<size_t>(hkv) * group + g) * T + t) * head_dim + d;
    const size_t dst_idx = (static_cast<size_t>(t) * n_head_q + hq) * head_dim + d;
    attn[dst_idx] = o_grp[src_idx];
}

// Tiled 4-warp coalesced online FlashAttention for GQA Causal Prefill (Br=4, Bc=16, head_dim == 128).
// Grid: (n_head_q, (T_q + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void gqa_attention_prefill_f16kv(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ out,
    int T_q,
    int n_head_q,
    int n_head_kv,
    int pos_offset,
    int max_seq,
    float scale
) {
    const int hq = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 (each lane handles 4 dims)
    const int wid = threadIdx.y;  // 0..3 (each warp handles 1 query)
    const int tq = blockIdx.y * 4 + wid;
    const int d4 = lane * 4;
    if (hq >= n_head_q) return;

    const int group = n_head_q / n_head_kv;
    const int hkv = hq / group;

    const half* kh = k_cache + static_cast<size_t>(hkv) * max_seq * 128;
    const half* vh = v_cache + static_cast<size_t>(hkv) * max_seq * 128;

    float4 qv = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (tq < T_q) {
        qv = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(tq) * n_head_q + hq) * 128 + d4
        );
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    __shared__ half s_k[16][128];
    __shared__ half s_v[16][128];

    const int last_tq = min(static_cast<int>(blockIdx.y) * 4 + 3, T_q - 1);
    const int block_max_k = pos_offset + last_tq + 1;
    const int my_max_k = (tq < T_q) ? (pos_offset + tq + 1) : 0;

    for (int k0 = 0; k0 < block_max_k; k0 += 16) {
        const int tile_len = min(16, block_max_k - k0);
        for (int r = wid; r < tile_len; r += 4) {
            const uint2 k_raw = *reinterpret_cast<const uint2*>(kh + static_cast<size_t>(k0 + r) * 128 + d4);
            const uint2 v_raw = *reinterpret_cast<const uint2*>(vh + static_cast<size_t>(k0 + r) * 128 + d4);
            *reinterpret_cast<uint2*>(&s_k[r][d4]) = k_raw;
            *reinterpret_cast<uint2*>(&s_v[r][d4]) = v_raw;
        }
        __syncthreads();

        if (tq < T_q) {
            const int limit = min(tile_len, my_max_k - k0);
            for (int j = 0; j < limit; ++j) {
                const uint2 k_raw = *reinterpret_cast<const uint2*>(&s_k[j][d4]);
                const half2 k0h = *reinterpret_cast<const half2*>(&k_raw.x);
                const half2 k1h = *reinterpret_cast<const half2*>(&k_raw.y);
                const float2 kf0 = __half22float2(k0h);
                const float2 kf1 = __half22float2(k1h);

                float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
                dot = warp_reduce_sum(dot) * scale;

                const uint2 v_raw = *reinterpret_cast<const uint2*>(&s_v[j][d4]);
                const half2 v0h = *reinterpret_cast<const half2*>(&v_raw.x);
                const half2 v1h = *reinterpret_cast<const half2*>(&v_raw.y);
                const float2 vf0 = __half22float2(v0h);
                const float2 vf1 = __half22float2(v1h);

                const float m_new = fmaxf(m_w, dot);
                const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
                const float beta = expf(dot - m_new);
                l_w = l_w * alpha + beta;
                o0 = o0 * alpha + beta * vf0.x;
                o1 = o1 * alpha + beta * vf0.y;
                o2 = o2 * alpha + beta * vf1.x;
                o3 = o3 * alpha + beta * vf1.y;
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (tq < T_q) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        float4 out4 = { o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l };
        *reinterpret_cast<float4*>(
            out + (static_cast<size_t>(tq) * n_head_q + hq) * 128 + d4
        ) = out4;
    }
}

// Tiled 4-warp coalesced online FlashAttention for 12 Hz codec pre_tfm (head_dim == 64, F32 Q/K/V).
// Grid: (n_head, (T + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void causal_sliding_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int T,
    int n_head,
    int window,
    float scale
) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 (2 floats per lane => 64 dims)
    const int wid = threadIdx.y;  // 0..3
    const int tq = blockIdx.y * 4 + wid;
    const int d2 = lane * 2;
    if (h >= n_head) return;

    const int qk_stride = n_head * 64;
    float2 qv = { 0.0f, 0.0f };
    if (tq < T) {
        qv = *reinterpret_cast<const float2*>(q + static_cast<size_t>(tq) * qk_stride + h * 64 + d2);
    }

    const int first_tq = blockIdx.y * 4;
    const int last_tq = min(first_tq + 3, T - 1);
    const int block_k_start = max(0, first_tq - window + 1);
    const int block_k_end = last_tq + 1;

    const int my_start = (tq < T) ? max(0, tq - window + 1) : 0;
    const int my_end = (tq < T) ? (tq + 1) : 0;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    __shared__ float s_k[16][64];
    __shared__ float s_v[16][64];

    for (int k0 = block_k_start; k0 < block_k_end; k0 += 16) {
        const int tile_len = min(16, block_k_end - k0);
        for (int r = wid; r < tile_len; r += 4) {
            const int kj = k0 + r;
            const float2 kv = *reinterpret_cast<const float2*>(k + static_cast<size_t>(kj) * qk_stride + h * 64 + d2);
            const float2 vv = *reinterpret_cast<const float2*>(v + static_cast<size_t>(kj) * qk_stride + h * 64 + d2);
            *reinterpret_cast<float2*>(&s_k[r][d2]) = kv;
            *reinterpret_cast<float2*>(&s_v[r][d2]) = vv;
        }
        __syncthreads();

        if (tq < T) {
            const int j_lo = max(0, my_start - k0);
            const int j_hi = min(tile_len, my_end - k0);
            for (int j = j_lo; j < j_hi; ++j) {
                const float2 kv = *reinterpret_cast<const float2*>(&s_k[j][d2]);
                float dot = qv.x * kv.x + qv.y * kv.y;
                dot = warp_reduce_sum(dot) * scale;

                const float2 vv = *reinterpret_cast<const float2*>(&s_v[j][d2]);
                const float m_new = fmaxf(m_w, dot);
                const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
                const float beta = expf(dot - m_new);
                l_w = l_w * alpha + beta;
                o0 = o0 * alpha + beta * vv.x;
                o1 = o1 * alpha + beta * vv.y;
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (tq < T) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        float2 out2 = { o0 * inv_l, o1 * inv_l };
        *reinterpret_cast<float2*>(out + static_cast<size_t>(tq) * qk_stride + h * 64 + d2) = out2;
    }
}

// Stateful tiled 4-warp coalesced online FlashAttention for streaming codec pre_tfm (head_dim == 64).
// k_full / v_full hold [hist_len + T, n_head * 64].
// Query tq in [0, T) sits at global index (hist_len + tq) and attends to [max(0, q_idx - window + 1) ..= q_idx].
extern "C" __global__ void causal_sliding_attention_f32_hist(
    const float* __restrict__ q,
    const float* __restrict__ k_full,
    const float* __restrict__ v_full,
    float* __restrict__ out,
    int hist_len,
    int T,
    int n_head,
    int window,
    float scale
) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int tq = blockIdx.y * 4 + wid;
    const int d2 = lane * 2;
    if (h >= n_head) return;

    const int qk_stride = n_head * 64;
    float2 qv = { 0.0f, 0.0f };
    if (tq < T) {
        qv = *reinterpret_cast<const float2*>(q + static_cast<size_t>(tq) * qk_stride + h * 64 + d2);
    }

    const int first_q = hist_len + blockIdx.y * 4;
    const int last_q = hist_len + min(static_cast<int>(blockIdx.y) * 4 + 3, T - 1);
    const int block_k_start = max(0, first_q - window + 1);
    const int block_k_end = last_q + 1;

    const int q_idx = hist_len + tq;
    const int my_start = (tq < T) ? max(0, q_idx - window + 1) : 0;
    const int my_end = (tq < T) ? (q_idx + 1) : 0;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    __shared__ float s_k[16][64];
    __shared__ float s_v[16][64];

    for (int k0 = block_k_start; k0 < block_k_end; k0 += 16) {
        const int tile_len = min(16, block_k_end - k0);
        for (int r = wid; r < tile_len; r += 4) {
            const int kj = k0 + r;
            const float2 kv = *reinterpret_cast<const float2*>(k_full + static_cast<size_t>(kj) * qk_stride + h * 64 + d2);
            const float2 vv = *reinterpret_cast<const float2*>(v_full + static_cast<size_t>(kj) * qk_stride + h * 64 + d2);
            *reinterpret_cast<float2*>(&s_k[r][d2]) = kv;
            *reinterpret_cast<float2*>(&s_v[r][d2]) = vv;
        }
        __syncthreads();

        if (tq < T) {
            const int j_lo = max(0, my_start - k0);
            const int j_hi = min(tile_len, my_end - k0);
            for (int j = j_lo; j < j_hi; ++j) {
                const float2 kv = *reinterpret_cast<const float2*>(&s_k[j][d2]);
                float dot = qv.x * kv.x + qv.y * kv.y;
                dot = warp_reduce_sum(dot) * scale;

                const float2 vv = *reinterpret_cast<const float2*>(&s_v[j][d2]);
                const float m_new = fmaxf(m_w, dot);
                const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
                const float beta = expf(dot - m_new);
                l_w = l_w * alpha + beta;
                o0 = o0 * alpha + beta * vv.x;
                o1 = o1 * alpha + beta * vv.y;
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (tq < T) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        *reinterpret_cast<float2*>(out + static_cast<size_t>(tq) * qk_stride + h * 64 + d2) =
            make_float2(o0 * inv_l, o1 * inv_l);
    }
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void silu_inplace_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// out[t, d] = residual[t, d] + x[t, d] * scale[d]
extern "C" __global__ void add_scaled_residual_f32(
    const float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    int T,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * dim) {
        const int d = idx % dim;
        out[idx] = residual[idx] + x[idx] * scale[d];
    }
}

extern "C" __global__ void add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int rows,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * dim) {
        x[idx] += bias[idx % dim];
    }
}

extern "C" __global__ void add_bias_ch_first_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int C,
    int T
) {
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(T);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        x[idx] += bias[idx / static_cast<size_t>(T)];
    }
}

extern "C" __global__ void embed_gather_q8_0_soa(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    int row_id,
    float* __restrict__ out,
    int dim,
    int accumulate
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        const int nb = dim / QK8_0;
        const float d = __half2float(w_ds[static_cast<size_t>(row_id) * nb + (i >> 5)]);
        const float v = d * static_cast<float>(w_qs[static_cast<size_t>(row_id) * dim + i]);
        if (accumulate) {
            out[i] += v;
        } else {
            out[i] = v;
        }
    }
}

// Indirect gather using device-side row id (for CUDA Graph capture inside CodePredictor).
extern "C" __global__ void embed_gather_q8_0_soa_indirect(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const int32_t* __restrict__ id_ptr,
    float* __restrict__ out,
    int dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        const int row_id = *id_ptr;
        const int nb = dim / QK8_0;
        const float d = __half2float(w_ds[static_cast<size_t>(row_id) * nb + (i >> 5)]);
        out[i] = d * static_cast<float>(w_qs[static_cast<size_t>(row_id) * dim + i]);
    }
}

// Single-kernel composition of next Talker decode input embedding:
//   out[i] = overlay[i] + sum_{g=0..15} dequant(table[g], codes16[g], i)
extern "C" __global__ void compose_talker_embed_16(
    const int8_t* const* __restrict__ qs_ptrs,
    const half* const* __restrict__ ds_ptrs,
    const int32_t* __restrict__ codes16,
    const float* __restrict__ overlay,
    float* __restrict__ out,
    int dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;

    const int nb = dim / QK8_0;
    const int blk = i >> 5;
    float acc = overlay[i];
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const int r = codes16[g];
        const float d = __half2float(ds_ptrs[g][static_cast<size_t>(r) * nb + blk]);
        acc += d * static_cast<float>(qs_ptrs[g][static_cast<size_t>(r) * dim + i]);
    }
    out[i] = acc;
}

// Batched ICL reference code embedding sum:
//   out[t, i] = sum_{g=0..num_groups-1} dequant(table[g], ref_codes_kt[g * ref_t + t], i)
// Grid: (ref_t, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void sum_ref_codes_batch(
    const int8_t* const* __restrict__ qs_ptrs,
    const half* const* __restrict__ ds_ptrs,
    const int32_t* __restrict__ ref_codes_kt,
    float* __restrict__ out,
    int ref_t,
    int num_groups,
    int dim
) {
    const int t = blockIdx.x;
    if (t >= ref_t) return;

    const int nb = dim / QK8_0;
    float* dst = out + static_cast<size_t>(t) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const int blk = i >> 5;
        float acc = 0.0f;
        for (int g = 0; g < num_groups; ++g) {
            const int r = ref_codes_kt[static_cast<size_t>(g) * ref_t + t];
            const float d = __half2float(ds_ptrs[g][static_cast<size_t>(r) * nb + blk]);
            acc += d * static_cast<float>(qs_ptrs[g][static_cast<size_t>(r) * dim + i]);
        }
        dst[i] = acc;
    }
}

// In-place NEOX RoPE on Q [T, n_head * 64] + K/V ring-buffer F16 write for codec pre_tfm.
// Grid: (n_head, T, 1), Block: (32, 1, 1) (2 dims per lane; half_d = 32).
extern "C" __global__ void rope_neox_kv_ring_write_f16(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    half* __restrict__ k_ring,
    half* __restrict__ v_ring,
    int T,
    int n_head,
    int pos_offset,
    int ring_mask,
    float rope_theta
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..31 (pairs d and d + 32)
    if (h >= n_head || t >= T || d >= 32) return;

    const int pos = pos_offset + t;
    const int slot = pos & ring_mask;
    const int qk_stride = n_head * 64;
    const size_t src_base = static_cast<size_t>(t) * qk_stride + h * 64;
    const size_t dst_base = static_cast<size_t>(slot) * qk_stride + h * 64;

    const float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / 64.0f);
    const float angle = static_cast<float>(pos) * freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const float q0 = q[src_base + d];
    const float q1 = q[src_base + d + 32];
    q[src_base + d] = q0 * c - q1 * s;
    q[src_base + d + 32] = q0 * s + q1 * c;

    const float k0 = k[src_base + d];
    const float k1 = k[src_base + d + 32];
    k_ring[dst_base + d] = __float2half(k0 * c - k1 * s);
    k_ring[dst_base + d + 32] = __float2half(k0 * s + k1 * c);

    v_ring[dst_base + d] = __float2half(v[src_base + d]);
    v_ring[dst_base + d + 32] = __float2half(v[src_base + d + 32]);
}

// Ring-buffer FP16 sliding-window causal attention for streaming codec pre_tfm (head_dim == 64).
// Eliminates all 48 memcpy_dtod calls per chunk and halves KV memory bandwidth.
// Grid: (n_head, (T + 3) / 4, 1), Block: (32, 4, 1).
extern "C" __global__ void causal_sliding_attention_f16_ring(
    const float* __restrict__ q,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    float* __restrict__ out,
    int pos_offset,
    int T,
    int n_head,
    int window,
    int ring_mask,
    float scale
) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 (2 dims/lane => 64 dims)
    const int wid = threadIdx.y;  // 0..3
    const int tq = blockIdx.y * 4 + wid;
    const int d2 = lane * 2;
    if (h >= n_head) return;

    const int qk_stride = n_head * 64;
    float2 qv = { 0.0f, 0.0f };
    if (tq < T) {
        qv = *reinterpret_cast<const float2*>(q + static_cast<size_t>(tq) * qk_stride + h * 64 + d2);
    }

    const int first_q = pos_offset + static_cast<int>(blockIdx.y) * 4;
    const int last_q = pos_offset + min(static_cast<int>(blockIdx.y) * 4 + 3, T - 1);
    const int block_k_start = max(0, first_q - window + 1);
    const int block_k_end = last_q + 1;

    const int q_pos = pos_offset + tq;
    const int my_start = (tq < T) ? max(0, q_pos - window + 1) : 0;
    const int my_end = (tq < T) ? (q_pos + 1) : 0;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    __shared__ half s_k[16][64];
    __shared__ half s_v[16][64];

    for (int k0 = block_k_start; k0 < block_k_end; k0 += 16) {
        const int tile_len = min(16, block_k_end - k0);
        for (int r = wid; r < tile_len; r += 4) {
            const int slot = (k0 + r) & ring_mask;
            const half2 kv = *reinterpret_cast<const half2*>(k_ring + static_cast<size_t>(slot) * qk_stride + h * 64 + d2);
            const half2 vv = *reinterpret_cast<const half2*>(v_ring + static_cast<size_t>(slot) * qk_stride + h * 64 + d2);
            *reinterpret_cast<half2*>(&s_k[r][d2]) = kv;
            *reinterpret_cast<half2*>(&s_v[r][d2]) = vv;
        }
        __syncthreads();

        if (tq < T) {
            const int j_lo = max(0, my_start - k0);
            const int j_hi = min(tile_len, my_end - k0);
            for (int j = j_lo; j < j_hi; ++j) {
                const float2 kv = __half22float2(*reinterpret_cast<const half2*>(&s_k[j][d2]));
                float dot = qv.x * kv.x + qv.y * kv.y;
                dot = warp_reduce_sum(dot) * scale;

                const float2 vv = __half22float2(*reinterpret_cast<const half2*>(&s_v[j][d2]));
                const float m_new = fmaxf(m_w, dot);
                const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
                const float beta = expf(dot - m_new);
                l_w = l_w * alpha + beta;
                o0 = o0 * alpha + beta * vv.x;
                o1 = o1 * alpha + beta * vv.y;
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (tq < T) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        *reinterpret_cast<float2*>(out + static_cast<size_t>(tq) * qk_stride + h * 64 + d2) =
            make_float2(o0 * inv_l, o1 * inv_l);
    }
}

// Coalesced shared-memory tiled 2D transpose [rows, cols] -> [cols, rows].
// Grid: (ceil(cols / 32), ceil(rows / 32), 1), Block: (32, 8, 1).
extern "C" __global__ void transpose_2d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    __shared__ float tile[32][33];
    const int bx = blockIdx.x * 32;
    const int by = blockIdx.y * 32;
    const int x = bx + threadIdx.x;
    const int y = by + threadIdx.y;

#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (x < cols && (y + j) < rows) {
            tile[threadIdx.y + j][threadIdx.x] = src[static_cast<size_t>(y + j) * cols + x];
        }
    }
    __syncthreads();

    const int ox = by + threadIdx.x;
    const int oy = bx + threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (ox < rows && (oy + j) < cols) {
            dst[static_cast<size_t>(oy + j) * rows + ox] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// Fused transpose + scaled residual add in-place:
//   dst_ct[c, t] += src_tc[t, c] * gamma[c]
// Eliminates two transposes + add_scaled_residual in ConvNeXt UpsampleBlock.
// Grid: (ceil(c_dim / 32), ceil(t_len / 32), 1), Block: (32, 8, 1).
extern "C" __global__ void transpose_add_scaled_ct_f32(
    float* __restrict__ dst_ct,
    const float* __restrict__ src_tc,
    const float* __restrict__ gamma,
    int t_len,
    int c_dim
) {
    __shared__ float tile[32][33];
    const int bx = blockIdx.x * 32; // c dimension
    const int by = blockIdx.y * 32; // t dimension
    const int c_in = bx + threadIdx.x;
    const int t_in = by + threadIdx.y;

#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (c_in < c_dim && (t_in + j) < t_len) {
            tile[threadIdx.y + j][threadIdx.x] = src_tc[static_cast<size_t>(t_in + j) * c_dim + c_in];
        }
    }
    __syncthreads();

    const int t_out = by + threadIdx.x;
    const int c_out = bx + threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int cc = c_out + j;
        if (t_out < t_len && cc < c_dim) {
            dst_ct[static_cast<size_t>(cc) * t_len + t_out] += tile[threadIdx.x][threadIdx.y + j] * gamma[cc];
        }
    }
}

// Zero-H2D composition of next Talker decode input embedding reading step & trailing text on device:
//   overlay = (*step_ptr < *t_trailing_ptr) ? trailing_text[*step_ptr] : tts_pad
//   out[i]  = overlay[i] + sum_{g=0..15} dequant(table[g], codes16[g], i)
extern "C" __global__ void compose_talker_embed_16_indexed(
    const int8_t* const* __restrict__ qs_ptrs,
    const half* const* __restrict__ ds_ptrs,
    const int32_t* __restrict__ codes16,
    const float* __restrict__ trailing_text,
    const float* __restrict__ tts_pad,
    const int32_t* __restrict__ step_ptr,
    const int32_t* __restrict__ t_trailing_ptr,
    float* __restrict__ out,
    int dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;

    const int step = *step_ptr;
    const float* overlay = (step < *t_trailing_ptr)
        ? (trailing_text + static_cast<size_t>(step) * dim)
        : tts_pad;

    const int nb = dim / QK8_0;
    const int blk = i >> 5;
    float acc = overlay[i];
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const int r = codes16[g];
        const float d = __half2float(ds_ptrs[g][static_cast<size_t>(r) * nb + blk]);
        acc += d * static_cast<float>(qs_ptrs[g][static_cast<size_t>(r) * dim + i]);
    }
    out[i] = acc;
}

extern "C" __global__ void advance_decode_counters(
    int32_t* __restrict__ pos_ptr,
    int32_t* __restrict__ step_ptr
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *pos_ptr += 1;
        *step_ptr += 1;
    }
}

// Device-side Philox4x32-10 matching src/philox.rs bit-for-bit.
__device__ __forceinline__ float dev_philox_uniform_one(uint64_t seed, uint64_t subseq, uint32_t ctr_lo) {
    uint32_t cx = ctr_lo;
    uint32_t cy = 0u;
    uint32_t cz = static_cast<uint32_t>(subseq);
    uint32_t cw = static_cast<uint32_t>(subseq >> 32);
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, cx);
        const uint32_t lo0 = M0 * cx;
        const uint32_t hi1 = __umulhi(M1, cz);
        const uint32_t lo1 = M1 * cz;
        cx = hi1 ^ cy ^ k0;
        cy = lo1;
        cz = hi0 ^ cw ^ k1;
        cw = lo0;
        if (r < 9) {
            k0 += W0;
            k1 += W1;
        }
    }
    return (static_cast<float>(cx) + 0.5f) * 2.3283064e-10f;
}

// Fill u0 (Talker c0) and u15 (CodePredictor c1..c15) on device with zero H2D transfer.
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void fill_philox_uniforms_16(
    const uint64_t* __restrict__ seed_ptr,
    const int32_t* __restrict__ step_ptr,
    float* __restrict__ u0_out,
    float* __restrict__ u15_out
) {
    const int tid = threadIdx.x;
    if (tid >= 16) return;
    const uint64_t seed = *seed_ptr;
    const uint64_t subseq_base = static_cast<uint64_t>(*step_ptr) * 16ULL;
    const float u = dev_philox_uniform_one(seed, subseq_base + static_cast<uint64_t>(tid), 0u);
    if (tid == 0) {
        *u0_out = u;
    } else {
        u15_out[tid - 1] = u;
    }
}

// ---------------------------------------------------------------------------
// On-GPU Top-K / Top-P / Greedy Sampler (P = 2048, exact match to sampling.rs)
// Ported from qwentts.cpp/ggml/src/ggml-cuda/sample-top-kp.cu
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float block_reduce_sum_256(float val, float* s_warp) {
    val = warp_reduce_sum(val);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s_warp[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) s_warp[0] = val;
    }
    __syncthreads();
    return s_warp[0];
}

static __device__ __forceinline__ float block_reduce_max_256(float val, float* s_warp) {
    val = warp_reduce_max(val);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s_warp[lane] : -INFINITY;
        val = warp_reduce_max(val);
        if (lane == 0) s_warp[0] = val;
    }
    __syncthreads();
    return s_warp[0];
}

static __device__ __forceinline__ int block_reduce_sum_int_256(int val, int32_t* s_warp_i) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp_i[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s_warp_i[lane] : 0;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffffu, val, offset);
        }
        if (lane == 0) s_warp_i[0] = val;
    }
    __syncthreads();
    return s_warp_i[0];
}

static __device__ __forceinline__ void bitonic_sort_desc_small(float* s_val, uint16_t* s_idx, int P_sort, int tid) {
    const int half_P = P_sort >> 1;
    for (int k = 2; k <= P_sort; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            if (tid < half_P) {
                const int i = ((tid & ~mask) << 1) | (tid & mask);
                const int ixj = i | j;
                const bool descending = ((i & k) == 0);
                const float va = s_val[i];
                const float vb = s_val[ixj];
                const uint16_t ia = s_idx[i];
                const uint16_t ib = s_idx[ixj];
                const bool a_before = (va > vb) || (va == vb && ia < ib);
                if (descending != a_before) {
                    s_val[i] = vb; s_val[ixj] = va;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ void bitonic_sort_idx_asc_small(float* s_prob, uint16_t* s_idx, int P_sort, int tid) {
    const int half_P = P_sort >> 1;
    for (int k = 2; k <= P_sort; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            if (tid < half_P) {
                const int i = ((tid & ~mask) << 1) | (tid & mask);
                const int ixj = i | j;
                const bool ascending = ((i & k) == 0);
                const uint16_t ia = s_idx[i];
                const uint16_t ib = s_idx[ixj];
                const bool a_before = (ia < ib);
                if (ascending != a_before) {
                    const float pa = s_prob[i];
                    const float pb = s_prob[ixj];
                    s_prob[i] = pb; s_prob[ixj] = pa;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void sample_top_kp_f32_v2048(
    const float* __restrict__ logits,
    const float* __restrict__ u_ptr,
    const float* __restrict__ params3, // [temperature, top_k, top_p]
    int32_t* __restrict__ dst_code,
    int V
) {
    constexpr int P = 2048;
    const int tid = threadIdx.x;
    const float temperature = params3[0];
    const int top_k = static_cast<int>(params3[1]);
    const float top_p = params3[2];
    const float u = *u_ptr;

    __shared__ float s_val[P];
    __shared__ uint16_t s_idx[P];
    __shared__ float s_prob[P];
    __shared__ float s_warp[8];
    __shared__ int s_keep;
    __shared__ int s_cnt;

    if (temperature <= 0.0f) {
        float best_val = -INFINITY;
        int best_idx = 0;
        for (int i = tid; i < V; i += 256) {
            const float v = logits[i];
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            s_warp[warp] = best_val;
            s_idx[warp] = static_cast<uint16_t>(best_idx);
        }
        __syncthreads();
        if (warp == 0) {
            if (lane < 8) {
                best_val = s_warp[lane];
                best_idx = static_cast<int>(s_idx[lane]);
            } else {
                best_val = -INFINITY;
                best_idx = V;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
                if (ov > best_val || (ov == best_val && oi < best_idx)) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0) *dst_code = best_idx;
        }
        return;
    }

    const float inv_temp = 1.0f / temperature;
    constexpr int EPT = P / 256;
    float r_val[EPT];
    float local_max = -INFINITY;
    float local_min = INFINITY;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int idx = tid + e * 256;
        const float v = (idx < V) ? (logits[idx] * inv_temp) : -INFINITY;
        r_val[e] = v;
        if (v > local_max) local_max = v;
        if (idx < V && v < local_min) local_min = v;
    }
    const float max_logit = block_reduce_max_256(local_max, s_warp);
    const float min_logit = -block_reduce_max_256(-local_min, s_warp);

    const float cutoff = max_logit - 16.0f;
    float filter_thresh = cutoff;

    int local_cnt = 0;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        if (r_val[e] >= filter_thresh) local_cnt++;
    }
    int K = block_reduce_sum_int_256(local_cnt, reinterpret_cast<int32_t*>(s_warp));

    if (K > 256 && top_k > 0 && top_k <= 200) {
        __shared__ int s_hist[32];
        __shared__ float s_hist_lo;
        __shared__ float s_hist_hi;
        __shared__ int s_hist_direct;

        float lo = fmaxf(cutoff, min_logit);
        float hi = max_logit;
        const float span = hi - lo;
        if (span > 1e-6f) {
            if (tid < 32) s_hist[tid] = 0;
            __syncthreads();
            const float inv_span = 32.0f / span;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                const float v = r_val[e];
                if (v >= lo) {
                    int b = static_cast<int>((v - lo) * inv_span);
                    if (b < 0) b = 0;
                    else if (b > 31) b = 31;
                    atomicAdd(&s_hist[b], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int b_cut = 0;
                for (int b = 31; b >= 0; --b) {
                    cum += s_hist[b];
                    if (cum >= top_k) {
                        b_cut = b;
                        break;
                    }
                }
                const float bin_w = span / 32.0f;
                s_hist_lo = lo + static_cast<float>(b_cut) * bin_w;
                s_hist_hi = (b_cut == 31) ? hi : (lo + static_cast<float>(b_cut + 1) * bin_w);
                s_hist_direct = (cum <= 256) ? 1 : 0;
            }
            __syncthreads();
            lo = s_hist_lo;
            hi = s_hist_hi;
            if (s_hist_direct) {
                int c_dir = 0;
#pragma unroll
                for (int e = 0; e < EPT; ++e) {
                    if (r_val[e] >= lo) c_dir++;
                }
                const int tot = block_reduce_sum_int_256(c_dir, reinterpret_cast<int32_t*>(s_warp));
                if (tot >= top_k && tot <= 256) {
                    K = tot;
                    filter_thresh = lo;
                    goto hist_done;
                }
            }
        }

        for (int it = 0; it < 10; ++it) {
            const float mid = 0.5f * (lo + hi);
            int c = 0;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if (r_val[e] >= mid) c++;
            }
            const int tot = block_reduce_sum_int_256(c, reinterpret_cast<int32_t*>(s_warp));
            if (tot >= top_k) {
                lo = mid;
                if (tot <= 256) {
                    K = tot;
                    break;
                }
            } else {
                hi = mid;
            }
        }
        filter_thresh = lo;
        {
            int c2 = 0;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if (r_val[e] >= filter_thresh) c2++;
            }
            K = block_reduce_sum_int_256(c2, reinterpret_cast<int32_t*>(s_warp));
        }
    }
hist_done:;

    if (K > 0 && K <= 256) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (r_val[e] >= filter_thresh) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < 256) {
                    s_val[pos] = r_val[e];
                    s_idx[pos] = static_cast<uint16_t>(tid + e * 256);
                }
            }
        }
        __syncthreads();

        int P_small = 32;
        if (K > 128) P_small = 256;
        else if (K > 64) P_small = 128;
        else if (K > 32) P_small = 64;

        if (tid >= K && tid < P_small) {
            s_val[tid] = -INFINITY;
            s_idx[tid] = static_cast<uint16_t>(V);
        }
        __syncthreads();

        bitonic_sort_desc_small(s_val, s_idx, P_small, tid);

        if (top_k > 0 && top_k < K) {
            const float thresh = s_val[top_k - 1];
            if (tid < P_small && s_val[tid] < thresh) s_val[tid] = -INFINITY;
            __syncthreads();
        }

        float e = 0.0f;
        if (tid < P_small && s_val[tid] > -INFINITY) e = expf(s_val[tid] - max_logit);
        if (tid < P_small) s_prob[tid] = e;
        const float sum_exp = block_reduce_sum_256(e, s_warp);

        if (tid == 0) {
            int keep = K;
            if (top_k > 0 && top_k < K) {
                keep = top_k;
                while (keep < K && s_val[keep] > -INFINITY) keep++;
            }
            if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f) {
                const float inv_sum = 1.0f / sum_exp;
                float cum = 0.0f;
                int p_keep = 0;
                for (int i = 0; i < keep; ++i) {
                    if (i > 0 && cum >= top_p) break;
                    cum += s_prob[i] * inv_sum;
                    p_keep = i + 1;
                }
                keep = p_keep;
            }
            s_keep = keep;
        }
        __syncthreads();

        const int keep_n = s_keep;
        int P_keep = 32;
        if (keep_n > 128) P_keep = 256;
        else if (keep_n > 64) P_keep = 128;
        else if (keep_n > 32) P_keep = 64;
        if (tid < P_keep && tid >= keep_n) {
            s_prob[tid] = 0.0f;
            s_idx[tid] = static_cast<uint16_t>(V);
        }
        __syncthreads();

        bitonic_sort_idx_asc_small(s_prob, s_idx, P_keep, tid);

        const float final_local = (tid < keep_n) ? s_prob[tid] : 0.0f;
        const float final_sum = block_reduce_sum_256(final_local, s_warp);

        if (tid == 0) {
            const float r = u * final_sum;
            float acc = 0.0f;
            int chosen = (keep_n > 0) ? static_cast<int>(s_idx[keep_n - 1]) : (V - 1);
            for (int i = 0; i < keep_n; ++i) {
                acc += s_prob[i];
                if (acc >= r) {
                    chosen = static_cast<int>(s_idx[i]);
                    break;
                }
            }
            *dst_code = chosen;
        }
        return;
    }

    // Fallback: full P=2048 bitonic sort
    for (int i = tid; i < P; i += 256) {
        s_val[i] = (i < V) ? (logits[i] * inv_temp) : -INFINITY;
        s_idx[i] = static_cast<uint16_t>(i);
    }
    __syncthreads();

    constexpr int half_P = P / 2;
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            for (int pair = tid; pair < half_P; pair += 256) {
                const int i = ((pair & ~mask) << 1) | (pair & mask);
                const int ixj = i | j;
                const bool descending = ((i & k) == 0);
                const float va = s_val[i];
                const float vb = s_val[ixj];
                const uint16_t ia = s_idx[i];
                const uint16_t ib = s_idx[ixj];
                const bool a_before = (va > vb) || (va == vb && ia < ib);
                if (descending != a_before) {
                    s_val[i] = vb; s_val[ixj] = va;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (top_k > 0 && top_k < V) {
        const float thresh = s_val[top_k - 1];
        for (int i = tid; i < P; i += 256) {
            if (s_val[i] < thresh) s_val[i] = -INFINITY;
        }
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (int i = tid; i < P; i += 256) {
        const float v = s_val[i];
        const float e = (v > -INFINITY) ? expf(v - max_logit) : 0.0f;
        s_prob[i] = e;
        local_sum += e;
    }
    const float sum_exp = block_reduce_sum_256(local_sum, s_warp);

    if (tid == 0) {
        if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f) {
            const float inv_sum = 1.0f / sum_exp;
            float cum = 0.0f;
            int keep = 0;
            for (int i = 0; i < V; ++i) {
                if (s_val[i] < cutoff) break;
                if (i > 0 && cum >= top_p) break;
                cum += s_prob[i] * inv_sum;
                keep = i + 1;
            }
            s_keep = keep;
        } else {
            s_keep = V;
        }
    }
    __syncthreads();

    const int keep_n = s_keep;
    for (int i = tid; i < P; i += 256) {
        if (i >= keep_n) s_prob[i] = 0.0f;
    }
    __syncthreads();

    // Compute CDF over surviving keep_n entries in fallback path (rare extreme temp).
    if (tid == 0) {
        float final_sum = 0.0f;
        for (int i = 0; i < keep_n; ++i) final_sum += s_prob[i];
        const float r = u * final_sum;
        float acc = 0.0f;
        int chosen = (keep_n > 0) ? static_cast<int>(s_idx[keep_n - 1]) : (V - 1);
        for (int i = 0; i < keep_n; ++i) {
            acc += s_prob[i];
            if (acc >= r) {
                chosen = static_cast<int>(s_idx[i]);
                break;
            }
        }
        *dst_code = chosen;
    }
}

// On-GPU Talker c0 sampler (P = 4096):
//   Fuses suppress mask + repetition penalty + seen_mask update + Top-K / Top-P / Greedy.
//   params4 = [temperature, top_k, top_p, rep_pen].
//   Static shared memory ~41.1 KiB (< 48 KiB limit).
extern "C" __global__ void sample_talker_c0_f32(
    const float* __restrict__ logits,
    const float* __restrict__ u_ptr,
    const float* __restrict__ params4,
    uint8_t* __restrict__ seen_mask,
    int32_t* __restrict__ dst_code,
    int V,
    int suppress_lo,
    int eos_id
) {
    constexpr int P = 4096;
    constexpr int EPT = P / 256; // 16
    const int tid = threadIdx.x;
    const float temperature = params4[0];
    const int top_k = static_cast<int>(params4[1]);
    const float top_p = params4[2];
    const float rep_pen = params4[3];
    const float u = *u_ptr;

    __shared__ float s_val[P];
    __shared__ uint16_t s_idx[P];
    __shared__ float s_prob[P];
    __shared__ float s_warp[8];
    __shared__ int s_keep;
    __shared__ int s_cnt;

    if (temperature <= 0.0f) {
        float best_val = -INFINITY;
        int best_idx = 0;
        for (int i = tid; i < V; i += 256) {
            const bool valid = !(i >= suppress_lo && i != eos_id);
            if (!valid) continue;
            const float v = logits[i];
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            s_warp[warp] = best_val;
            s_idx[warp] = static_cast<uint16_t>(best_idx);
        }
        __syncthreads();
        if (warp == 0) {
            if (lane < 8) {
                best_val = s_warp[lane];
                best_idx = static_cast<int>(s_idx[lane]);
            } else {
                best_val = -INFINITY;
                best_idx = V;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
                if (ov > best_val || (ov == best_val && oi < best_idx)) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0) {
                *dst_code = best_idx;
                if (best_idx != eos_id && best_idx >= 0 && best_idx < V) {
                    seen_mask[best_idx] = 1;
                }
            }
        }
        return;
    }

    const float inv_temp = 1.0f / temperature;
    float r_val[EPT];
    float local_max = -INFINITY;
    float local_min = INFINITY;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int idx = tid + e * 256;
        const bool valid = (idx < V) && !(idx >= suppress_lo && idx != eos_id);
        float v = -INFINITY;
        if (valid) {
            float s = logits[idx];
            if (rep_pen != 1.0f && seen_mask[idx] != 0) {
                s = (s < 0.0f) ? (s * rep_pen) : (s / rep_pen);
            }
            v = s * inv_temp;
            if (v > local_max) local_max = v;
            if (v < local_min) local_min = v;
        }
        r_val[e] = v;
    }
    const float max_logit = block_reduce_max_256(local_max, s_warp);
    const float min_logit = -block_reduce_max_256(-local_min, s_warp);

    const float cutoff = max_logit - 16.0f;
    float filter_thresh = cutoff;

    int local_cnt = 0;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        if (r_val[e] >= filter_thresh) local_cnt++;
    }
    int K = block_reduce_sum_int_256(local_cnt, reinterpret_cast<int32_t*>(s_warp));

    if (K > 256 && top_k > 0 && top_k <= 200) {
        __shared__ int s_hist[32];
        __shared__ float s_hist_lo;
        __shared__ float s_hist_hi;
        __shared__ int s_hist_direct;

        float lo = fmaxf(cutoff, min_logit);
        float hi = max_logit;
        const float span = hi - lo;
        if (span > 1e-6f) {
            if (tid < 32) s_hist[tid] = 0;
            __syncthreads();
            const float inv_span = 32.0f / span;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                const float v = r_val[e];
                if (v >= lo) {
                    int b = static_cast<int>((v - lo) * inv_span);
                    if (b < 0) b = 0;
                    else if (b > 31) b = 31;
                    atomicAdd(&s_hist[b], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int b_cut = 0;
                for (int b = 31; b >= 0; --b) {
                    cum += s_hist[b];
                    if (cum >= top_k) {
                        b_cut = b;
                        break;
                    }
                }
                const float bin_w = span / 32.0f;
                s_hist_lo = lo + static_cast<float>(b_cut) * bin_w;
                s_hist_hi = (b_cut == 31) ? hi : (lo + static_cast<float>(b_cut + 1) * bin_w);
                s_hist_direct = (cum <= 256) ? 1 : 0;
            }
            __syncthreads();
            lo = s_hist_lo;
            hi = s_hist_hi;
            if (s_hist_direct) {
                int c_dir = 0;
#pragma unroll
                for (int e = 0; e < EPT; ++e) {
                    if (r_val[e] >= lo) c_dir++;
                }
                const int tot = block_reduce_sum_int_256(c_dir, reinterpret_cast<int32_t*>(s_warp));
                if (tot >= top_k && tot <= 256) {
                    K = tot;
                    filter_thresh = lo;
                    goto c0_hist_done;
                }
            }
        }

        for (int it = 0; it < 10; ++it) {
            const float mid = 0.5f * (lo + hi);
            int c = 0;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if (r_val[e] >= mid) c++;
            }
            const int tot = block_reduce_sum_int_256(c, reinterpret_cast<int32_t*>(s_warp));
            if (tot >= top_k) {
                lo = mid;
                if (tot <= 256) {
                    K = tot;
                    break;
                }
            } else {
                hi = mid;
            }
        }
        filter_thresh = lo;
        {
            int c2 = 0;
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if (r_val[e] >= filter_thresh) c2++;
            }
            K = block_reduce_sum_int_256(c2, reinterpret_cast<int32_t*>(s_warp));
        }
    }
c0_hist_done:;

    if (K > 0 && K <= 256) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (r_val[e] >= filter_thresh) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < 256) {
                    s_val[pos] = r_val[e];
                    s_idx[pos] = static_cast<uint16_t>(tid + e * 256);
                }
            }
        }
        __syncthreads();

        int P_small = 32;
        if (K > 128) P_small = 256;
        else if (K > 64) P_small = 128;
        else if (K > 32) P_small = 64;

        if (tid >= K && tid < P_small) {
            s_val[tid] = -INFINITY;
            s_idx[tid] = static_cast<uint16_t>(V);
        }
        __syncthreads();

        bitonic_sort_desc_small(s_val, s_idx, P_small, tid);

        if (top_k > 0 && top_k < K) {
            const float thresh = s_val[top_k - 1];
            if (tid < P_small && s_val[tid] < thresh) s_val[tid] = -INFINITY;
            __syncthreads();
        }

        float e = 0.0f;
        if (tid < P_small && s_val[tid] > -INFINITY) e = expf(s_val[tid] - max_logit);
        if (tid < P_small) s_prob[tid] = e;
        const float sum_exp = block_reduce_sum_256(e, s_warp);

        if (tid == 0) {
            int keep = K;
            if (top_k > 0 && top_k < K) {
                keep = top_k;
                while (keep < K && s_val[keep] > -INFINITY) keep++;
            }
            if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f) {
                const float inv_sum = 1.0f / sum_exp;
                float cum = 0.0f;
                int p_keep = 0;
                for (int i = 0; i < keep; ++i) {
                    if (i > 0 && cum >= top_p) break;
                    cum += s_prob[i] * inv_sum;
                    p_keep = i + 1;
                }
                keep = p_keep;
            }
            s_keep = keep;
        }
        __syncthreads();

        const int keep_n = s_keep;
        int P_keep = 32;
        if (keep_n > 128) P_keep = 256;
        else if (keep_n > 64) P_keep = 128;
        else if (keep_n > 32) P_keep = 64;
        if (tid < P_keep && tid >= keep_n) {
            s_prob[tid] = 0.0f;
            s_idx[tid] = static_cast<uint16_t>(V);
        }
        __syncthreads();

        bitonic_sort_idx_asc_small(s_prob, s_idx, P_keep, tid);

        const float final_local = (tid < keep_n) ? s_prob[tid] : 0.0f;
        const float final_sum = block_reduce_sum_256(final_local, s_warp);

        if (tid == 0) {
            const float r = u * final_sum;
            float acc = 0.0f;
            int chosen = (keep_n > 0) ? static_cast<int>(s_idx[keep_n - 1]) : (V - 1);
            for (int i = 0; i < keep_n; ++i) {
                acc += s_prob[i];
                if (acc >= r) {
                    chosen = static_cast<int>(s_idx[i]);
                    break;
                }
            }
            *dst_code = chosen;
            if (chosen != eos_id && chosen >= 0 && chosen < V) {
                seen_mask[chosen] = 1;
            }
        }
        return;
    }

    // Fallback: full P=4096 bitonic sort (preserves suppress mask & rep_pen from r_val[]).
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int idx = tid + e * 256;
        s_val[idx] = r_val[e];
        s_idx[idx] = static_cast<uint16_t>(idx);
    }
    __syncthreads();

    constexpr int half_P = P / 2;
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            for (int pair = tid; pair < half_P; pair += 256) {
                const int i = ((pair & ~mask) << 1) | (pair & mask);
                const int ixj = i | j;
                const bool descending = ((i & k) == 0);
                const float va = s_val[i];
                const float vb = s_val[ixj];
                const uint16_t ia = s_idx[i];
                const uint16_t ib = s_idx[ixj];
                const bool a_before = (va > vb) || (va == vb && ia < ib);
                if (descending != a_before) {
                    s_val[i] = vb; s_val[ixj] = va;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (top_k > 0 && top_k < V) {
        const float thresh = s_val[top_k - 1];
        for (int i = tid; i < P; i += 256) {
            if (s_val[i] < thresh) s_val[i] = -INFINITY;
        }
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (int i = tid; i < P; i += 256) {
        const float v = s_val[i];
        const float ev = (v > -INFINITY) ? expf(v - max_logit) : 0.0f;
        s_prob[i] = ev;
        local_sum += ev;
    }
    const float sum_exp = block_reduce_sum_256(local_sum, s_warp);

    if (tid == 0) {
        if (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f) {
            const float inv_sum = 1.0f / sum_exp;
            float cum = 0.0f;
            int keep = 0;
            for (int i = 0; i < V; ++i) {
                if (s_val[i] < cutoff) break;
                if (i > 0 && cum >= top_p) break;
                cum += s_prob[i] * inv_sum;
                keep = i + 1;
            }
            s_keep = keep;
        } else {
            s_keep = V;
        }
    }
    __syncthreads();

    const int keep_n = s_keep;
    for (int i = tid; i < P; i += 256) {
        if (i >= keep_n) {
            s_prob[i] = 0.0f;
            s_idx[i] = static_cast<uint16_t>(V);
        }
    }
    __syncthreads();

    // Sort surviving entries ascending by token index to match sampling.rs CDF order.
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int mask = j - 1;
            for (int pair = tid; pair < half_P; pair += 256) {
                const int i = ((pair & ~mask) << 1) | (pair & mask);
                const int ixj = i | j;
                const bool ascending = ((i & k) == 0);
                const uint16_t ia = s_idx[i];
                const uint16_t ib = s_idx[ixj];
                const bool a_before = (ia < ib);
                if (ascending != a_before) {
                    const float pa = s_prob[i];
                    const float pb = s_prob[ixj];
                    s_prob[i] = pb; s_prob[ixj] = pa;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    float final_local = 0.0f;
    for (int i = tid; i < keep_n; i += 256) {
        final_local += s_prob[i];
    }
    const float final_sum = block_reduce_sum_256(final_local, s_warp);

    if (tid == 0) {
        const float r = u * final_sum;
        float acc = 0.0f;
        int chosen = (keep_n > 0) ? static_cast<int>(s_idx[keep_n - 1]) : (V - 1);
        for (int i = 0; i < keep_n; ++i) {
            acc += s_prob[i];
            if (acc >= r) {
                chosen = static_cast<int>(s_idx[i]);
                break;
            }
        }
        *dst_code = chosen;
        if (chosen != eos_id && chosen >= 0 && chosen < V) {
            seen_mask[chosen] = 1;
        }
    }
}
