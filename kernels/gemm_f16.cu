#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

template <bool Cond, typename T, typename F>
struct gemm_cond { using type = T; };
template <typename T, typename F>
struct gemm_cond<false, T, F> { using type = F; };

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    const unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
#else
    *reinterpret_cast<uint4*>(smem_ptr) = pred ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Double-buffered cp.async + WMMA FP16 -> F32 GEMM (column-major):
//   C[M, N] = alpha * op(A)[M, K] @ op(B)[K, N]  (beta = 0)
// Grid: (ceil(M / BM), ceil(N / BN), batch_count), Block: (WY * WX * 32, 1, 1)
template <int BM, int BN, int BK, int WY, int WX, bool TRANS_A, bool TRANS_B>
__device__ __forceinline__ void wmma_gemm_async_f16_f32_impl(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    long long stride_a, long long stride_b, long long stride_c,
    float alpha
) {
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int batch = blockIdx.z;
    if (bm >= M || bn >= N) return;

    const half* Ab = A + static_cast<long long>(batch) * stride_a;
    const half* Bb = B + static_cast<long long>(batch) * stride_b;
    float* Cb = C + static_cast<long long>(batch) * stride_c;

    constexpr int NUM_WARPS = WY * WX;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WY;
    constexpr int WN = BN / WX;
    constexpr int TILES_M = WM / 16;
    constexpr int TILES_N = WN / 16;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid / WX;
    const int wx = wid % WX;

    // Coalesced shared memory layouts (+8 half pad => 16B aligned & bank-conflict free):
    //   TRANS_A=true  (A col [K,M]): sA[BM][BK+8] (wmma::row_major)
    //   TRANS_A=false (A col [M,K]): sA[BK][BM+8] (wmma::col_major)
    //   TRANS_B=false (B col [K,N]): sB[BN][BK+8] (wmma::col_major)
    //   TRANS_B=true  (B col [N,K]): sB[BK][BN+8] (wmma::row_major)
    constexpr int SA_ROWS = TRANS_A ? BM : BK;
    constexpr int SA_COLS = TRANS_A ? BK : BM;
    constexpr int SA_LD   = SA_COLS + 8;
    constexpr int SB_ROWS = TRANS_B ? BK : BN;
    constexpr int SB_COLS = TRANS_B ? BN : BK;
    constexpr int SB_LD   = SB_COLS + 8;

    __shared__ __align__(16) union {
        struct {
            half sA[2][SA_ROWS * SA_LD];
            half sB[2][SB_ROWS * SB_LD];
        } ab;
        float sC[NUM_WARPS * 256];
    } smem;

    using LayoutA = typename gemm_cond<TRANS_A, wmma::row_major, wmma::col_major>::type;
    using LayoutB = typename gemm_cond<TRANS_B, wmma::row_major, wmma::col_major>::type;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TILES_M][TILES_N];
#pragma unroll
    for (int i = 0; i < TILES_M; ++i)
#pragma unroll
        for (int j = 0; j < TILES_N; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    const bool a_vec_ok = ((lda & 7) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & 15) == 0) && (TRANS_A || ((bm & 7) == 0));
    const bool b_vec_ok = ((ldb & 7) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & 15) == 0) && (!TRANS_B || ((bn & 7) == 0));

    auto load_tile = [&](int stage, int bk) {
        const bool full_k = (bk + BK <= K);
        if (TRANS_A) {
            if (a_vec_ok && full_k) {
                constexpr int VECS = (BM * BK) / 8;
                constexpr int VROW = BK / 8;
#pragma unroll
                for (int idx = tid; idx < VECS; idx += NUM_THREADS) {
                    const int r = idx / VROW;
                    const int c = (idx % VROW) * 8;
                    const int gm = bm + r;
                    const bool ok = (gm < M);
                    cp_async_cg_16(smem.ab.sA[stage] + r * SA_LD + c, Ab + static_cast<size_t>(gm) * lda + (bk + c), ok);
                }
            } else {
                for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
                    const int r = idx / BK;
                    const int c = idx % BK;
                    const int gm = bm + r;
                    const int gk = bk + c;
                    smem.ab.sA[stage][r * SA_LD + c] = (gm < M && gk < K) ? Ab[static_cast<size_t>(gm) * lda + gk] : __float2half(0.0f);
                }
            }
        } else {
            if (a_vec_ok && (bm + BM <= M)) {
                constexpr int VECS = (BK * BM) / 8;
                constexpr int VROW = BM / 8;
#pragma unroll
                for (int idx = tid; idx < VECS; idx += NUM_THREADS) {
                    const int r = idx / VROW;
                    const int c = (idx % VROW) * 8;
                    const int gk = bk + r;
                    const bool ok = (gk < K);
                    cp_async_cg_16(smem.ab.sA[stage] + r * SA_LD + c, Ab + static_cast<size_t>(gk) * lda + (bm + c), ok);
                }
            } else {
                for (int idx = tid; idx < BK * BM; idx += NUM_THREADS) {
                    const int r = idx / BM;
                    const int c = idx % BM;
                    const int gk = bk + r;
                    const int gm = bm + c;
                    smem.ab.sA[stage][r * SA_LD + c] = (gm < M && gk < K) ? Ab[static_cast<size_t>(gk) * lda + gm] : __float2half(0.0f);
                }
            }
        }

        if (!TRANS_B) {
            if (b_vec_ok && full_k) {
                constexpr int VECS = (BN * BK) / 8;
                constexpr int VROW = BK / 8;
#pragma unroll
                for (int idx = tid; idx < VECS; idx += NUM_THREADS) {
                    const int r = idx / VROW;
                    const int c = (idx % VROW) * 8;
                    const int gn = bn + r;
                    const bool ok = (gn < N);
                    cp_async_cg_16(smem.ab.sB[stage] + r * SB_LD + c, Bb + static_cast<size_t>(gn) * ldb + (bk + c), ok);
                }
            } else {
                for (int idx = tid; idx < BN * BK; idx += NUM_THREADS) {
                    const int r = idx / BK;
                    const int c = idx % BK;
                    const int gn = bn + r;
                    const int gk = bk + c;
                    smem.ab.sB[stage][r * SB_LD + c] = (gn < N && gk < K) ? Bb[static_cast<size_t>(gn) * ldb + gk] : __float2half(0.0f);
                }
            }
        } else {
            if (b_vec_ok && (bn + BN <= N)) {
                constexpr int VECS = (BK * BN) / 8;
                constexpr int VROW = BN / 8;
#pragma unroll
                for (int idx = tid; idx < VECS; idx += NUM_THREADS) {
                    const int r = idx / VROW;
                    const int c = (idx % VROW) * 8;
                    const int gk = bk + r;
                    const bool ok = (gk < K);
                    cp_async_cg_16(smem.ab.sB[stage] + r * SB_LD + c, Bb + static_cast<size_t>(gk) * ldb + (bn + c), ok);
                }
            } else {
                for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
                    const int r = idx / BN;
                    const int c = idx % BN;
                    const int gk = bk + r;
                    const int gn = bn + c;
                    smem.ab.sB[stage][r * SB_LD + c] = (gn < N && gk < K) ? Bb[static_cast<size_t>(gk) * ldb + gn] : __float2half(0.0f);
                }
            }
        }
    };

    const int n_tiles = (K + BK - 1) / BK;
    if (n_tiles > 0) {
        load_tile(0, 0);
        cp_async_commit();

        for (int kt = 0; kt < n_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < n_tiles) {
                load_tile(nxt, (kt + 1) * BK);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, LayoutA> fa[TILES_M];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, LayoutB> fb[TILES_N];
#pragma unroll
                for (int i = 0; i < TILES_M; ++i) {
                    const int m_off = wy * WM + i * 16;
                    const half* ptr = TRANS_A
                        ? (smem.ab.sA[cur] + m_off * SA_LD + kk)
                        : (smem.ab.sA[cur] + kk * SA_LD + m_off);
                    wmma::load_matrix_sync(fa[i], ptr, SA_LD);
                }
#pragma unroll
                for (int j = 0; j < TILES_N; ++j) {
                    const int n_off = wx * WN + j * 16;
                    const half* ptr = TRANS_B
                        ? (smem.ab.sB[cur] + kk * SB_LD + n_off)
                        : (smem.ab.sB[cur] + n_off * SB_LD + kk);
                    wmma::load_matrix_sync(fb[j], ptr, SB_LD);
                }
#pragma unroll
                for (int i = 0; i < TILES_M; ++i)
#pragma unroll
                    for (int j = 0; j < TILES_N; ++j)
                        wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

    const bool full_m = (bm + BM <= M);
    const bool full_n = (bn + BN <= N);
    if (full_m && full_n && alpha == 1.0f) {
#pragma unroll
        for (int i = 0; i < TILES_M; ++i) {
            const int gm = bm + wy * WM + i * 16;
#pragma unroll
            for (int j = 0; j < TILES_N; ++j) {
                const int gn = bn + wx * WN + j * 16;
                wmma::store_matrix_sync(Cb + static_cast<size_t>(gn) * ldc + gm, acc[i][j], ldc, wmma::mem_col_major);
            }
        }
        return;
    }

    float* sC = smem.sC + wid * 256;
#pragma unroll
    for (int i = 0; i < TILES_M; ++i) {
        const int gm0 = bm + wy * WM + i * 16;
#pragma unroll
        for (int j = 0; j < TILES_N; ++j) {
            const int gn0 = bn + wx * WN + j * 16;
            wmma::store_matrix_sync(sC, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
#pragma unroll
            for (int e = lane; e < 256; e += 32) {
                const int r = e & 15;
                const int c = e >> 4;
                const int gm = gm0 + r;
                const int gn = gn0 + c;
                if (gm < M && gn < N) {
                    Cb[static_cast<size_t>(gn) * ldc + gm] = alpha * sC[e];
                }
            }
        }
    }
}

extern "C" __global__ void gemm_f16_f32_128x128_tn(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 128, 32, 2, 4, true, false>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x128_nn(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 128, 32, 2, 4, false, false>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x128_nt(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 128, 32, 2, 4, false, true>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x64_tn(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 64, 32, 4, 2, true, false>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x64_nn(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 64, 32, 4, 2, false, false>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x64_nt(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 64, 32, 4, 2, false, true>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x32_tn(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 32, 32, 4, 2, true, false>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x32_nn(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 32, 32, 4, 2, false, false>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

extern "C" __global__ void gemm_f16_f32_128x32_nt(
    const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int lda, int ldb, int ldc,
    long long sa, long long sb, long long sc, float alpha
) { wmma_gemm_async_f16_f32_impl<128, 32, 32, 4, 2, false, true>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, alpha); }

// Direct W8A16 fused Q8_0 SoA -> FP16 WMMA -> FP32 GEMM (TN layout + optional fused bias).
//   w_qs:  [M, K] row-major int8 (K % 32 == 0)
//   w_ds:  [M, K/32] row-major half
//   x_f16: [N, K] row-major half (col-major [K, N], ldb = K)
//   bias:  nullable [M] float
//   C:     [N, M] row-major float (col-major [M, N], ldc = M)
template <int BM, int BN, int BK, int WY, int WX>
__device__ __forceinline__ void wmma_gemm_q8_f16_f32_tn_impl(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_ds,
    const half* __restrict__ x_f16,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K
) {
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    constexpr int NUM_WARPS = WY * WX;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WY;
    constexpr int WN = BN / WX;
    constexpr int TILES_M = WM / 16;
    constexpr int TILES_N = WN / 16;
    constexpr int SA_LD = BK + 8; // 40 halfs (16B aligned, bank-conflict free)
    constexpr int SB_LD = BK + 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid / WX;
    const int wx = wid % WX;

    __shared__ __align__(16) union {
        struct {
            half sA[2][BM * SA_LD];
            half sB[2][BN * SB_LD];
        } ab;
        float sC[NUM_WARPS * 256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TILES_M][TILES_N];
#pragma unroll
    for (int i = 0; i < TILES_M; ++i)
#pragma unroll
        for (int j = 0; j < TILES_N; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    const int nb = K >> 5;
    const bool b_vec_ok = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_f16) & 15) == 0);
    const bool a_vec_ok = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_qs) & 15) == 0);

    auto load_tile = [&](int stage, int bk) {
        // 1. Issue async global->shared copy for B (x_f16).
        if (b_vec_ok && (bk + BK <= K)) {
            constexpr int VECS = (BN * BK) / 8;
            constexpr int VROW = BK / 8;
#pragma unroll
            for (int idx = tid; idx < VECS; idx += NUM_THREADS) {
                const int r = idx / VROW;
                const int c = (idx % VROW) * 8;
                const int gn = bn + r;
                const bool ok = (gn < N);
                cp_async_cg_16(
                    smem.ab.sB[stage] + r * SB_LD + c,
                    x_f16 + static_cast<size_t>(gn) * K + (bk + c),
                    ok
                );
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NUM_THREADS) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gn = bn + r;
                const int gk = bk + c;
                smem.ab.sB[stage][r * SB_LD + c] =
                    (gn < N && gk < K) ? x_f16[static_cast<size_t>(gn) * K + gk] : __float2half(0.0f);
            }
        }

        // 2. While B's cp.async is in flight, dequantize Q8_0 SoA tile A (128x32) directly into sA.
        //    256 threads x 16 int8s (1 int4) = 4096 elements.
        const int r = tid >> 1;        // 0..127
        const int c = (tid & 1) << 4;  // 0 or 16
        const int gm = bm + r;
        half* dst_smem = smem.ab.sA[stage] + r * SA_LD + c;
        if (gm < M && a_vec_ok && (bk + c + 16 <= K)) {
            const int4 qv = *reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gm) * K + bk + c);
            const float d = __half2float(w_ds[static_cast<size_t>(gm) * nb + (bk >> 5)]);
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
            reinterpret_cast<uint4*>(dst_smem)[0] = out0;
            reinterpret_cast<uint4*>(dst_smem)[1] = out1;
        } else if (gm < M) {
            const float d = __half2float(w_ds[static_cast<size_t>(gm) * nb + (bk >> 5)]);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int gk = bk + c + i;
                dst_smem[i] = (gk < K)
                    ? __float2half(d * static_cast<float>(w_qs[static_cast<size_t>(gm) * K + gk]))
                    : __float2half(0.0f);
            }
        } else {
            reinterpret_cast<uint4*>(dst_smem)[0] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(dst_smem)[1] = make_uint4(0, 0, 0, 0);
        }
    };

    const int n_tiles = (K + BK - 1) / BK;
    if (n_tiles > 0) {
        load_tile(0, 0);
        cp_async_commit();

        for (int kt = 0; kt < n_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < n_tiles) {
                load_tile(nxt, (kt + 1) * BK);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[TILES_M];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[TILES_N];
#pragma unroll
                for (int i = 0; i < TILES_M; ++i) {
                    const int m_off = wy * WM + i * 16;
                    wmma::load_matrix_sync(fa[i], smem.ab.sA[cur] + m_off * SA_LD + kk, SA_LD);
                }
#pragma unroll
                for (int j = 0; j < TILES_N; ++j) {
                    const int n_off = wx * WN + j * 16;
                    wmma::load_matrix_sync(fb[j], smem.ab.sB[cur] + n_off * SB_LD + kk, SB_LD);
                }
#pragma unroll
                for (int i = 0; i < TILES_M; ++i)
#pragma unroll
                    for (int j = 0; j < TILES_N; ++j)
                        wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

    const bool full_m = (bm + BM <= M);
    const bool full_n = (bn + BN <= N);
    if (full_m && full_n && bias == nullptr && ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(C) & 15) == 0)) {
#pragma unroll
        for (int i = 0; i < TILES_M; ++i) {
            const int gm = bm + wy * WM + i * 16;
#pragma unroll
            for (int j = 0; j < TILES_N; ++j) {
                const int gn = bn + wx * WN + j * 16;
                wmma::store_matrix_sync(C + static_cast<size_t>(gn) * M + gm, acc[i][j], M, wmma::mem_col_major);
            }
        }
        return;
    }

    float* sC = smem.sC + wid * 256;
#pragma unroll
    for (int i = 0; i < TILES_M; ++i) {
        const int gm0 = bm + wy * WM + i * 16;
#pragma unroll
        for (int j = 0; j < TILES_N; ++j) {
            const int gn0 = bn + wx * WN + j * 16;
            wmma::store_matrix_sync(sC, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
#pragma unroll
            for (int e = lane; e < 256; e += 32) {
                const int r = e & 15;
                const int c = e >> 4;
                const int gm = gm0 + r;
                const int gn = gn0 + c;
                if (gm < M && gn < N) {
                    const float b = bias ? bias[gm] : 0.0f;
                    C[static_cast<size_t>(gn) * M + gm] = sC[e] + b;
                }
            }
        }
    }
}

extern "C" __global__ void gemm_q8_f16_f32_128x128_tn(
    const int8_t* __restrict__ w_qs, const half* __restrict__ w_ds,
    const half* __restrict__ x_f16, const float* __restrict__ bias,
    float* __restrict__ C, int M, int N, int K
) { wmma_gemm_q8_f16_f32_tn_impl<128, 128, 32, 2, 4>(w_qs, w_ds, x_f16, bias, C, M, N, K); }

extern "C" __global__ void gemm_q8_f16_f32_128x64_tn(
    const int8_t* __restrict__ w_qs, const half* __restrict__ w_ds,
    const half* __restrict__ x_f16, const float* __restrict__ bias,
    float* __restrict__ C, int M, int N, int K
) { wmma_gemm_q8_f16_f32_tn_impl<128, 64, 32, 4, 2>(w_qs, w_ds, x_f16, bias, C, M, N, K); }

extern "C" __global__ void gemm_q8_f16_f32_128x32_tn(
    const int8_t* __restrict__ w_qs, const half* __restrict__ w_ds,
    const half* __restrict__ x_f16, const float* __restrict__ bias,
    float* __restrict__ C, int M, int N, int K
) { wmma_gemm_q8_f16_f32_tn_impl<128, 32, 32, 4, 2>(w_qs, w_ds, x_f16, bias, C, M, N, K); }

// Implicit-im2col causal 1D Conv WMMA GEMM (eliminates im2col buffer & 7x DRAM inflation):
//   hist_ct: nullable [IC, hist_len] float (channel-major)
//   x_ct:    [IC, T] float (channel-major)
//   w_f16:   [OC, IC * K_conv] half (col-major B [ICK, OC], TRANS_B = false)
//   bias:    nullable [OC] float (indexed by gn = oc)
//   y_ct:    [OC, T] float (col-major C [T, OC], ldc = T)
template <int BM, int BN, int BK, int WY, int WX>
__device__ __forceinline__ void conv1d_causal_implicit_f16_f32_impl(
    const float* __restrict__ hist_ct,
    const float* __restrict__ x_ct,
    const half* __restrict__ w_f16,
    const float* __restrict__ bias,
    float* __restrict__ y_ct,
    int IC, int OC, int T, int K_conv, int dilation, int hist_len
) {
    const int bm = blockIdx.x * BM; // T dimension
    const int bn = blockIdx.y * BN; // OC dimension
    if (bm >= T || bn >= OC) return;

    const int ICK = IC * K_conv;
    constexpr int NUM_WARPS = WY * WX;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WY;
    constexpr int WN = BN / WX;
    constexpr int TILES_M = WM / 16;
    constexpr int TILES_N = WN / 16;
    constexpr int SA_LD = BK + 8; // 40 halfs
    constexpr int SB_LD = BK + 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid / WX;
    const int wx = wid % WX;

    __shared__ __align__(16) union {
        struct {
            half sA[2][BM * SA_LD];
            half sB[2][BN * SB_LD];
        } ab;
        float sC[NUM_WARPS * 256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TILES_M][TILES_N];
#pragma unroll
    for (int i = 0; i < TILES_M; ++i)
#pragma unroll
        for (int j = 0; j < TILES_N; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    const bool b_vec_ok = ((ICK & 7) == 0) && ((reinterpret_cast<uintptr_t>(w_f16) & 15) == 0);
    // Map lane -> time (contiguous stride-1 reads in x_ct [IC, T]) and wid -> 4 consecutive gk columns.
    const int c_base = wid * 4;
    const int max_lag = (K_conv - 1) * dilation;
    const bool interior_t = (bm >= max_lag) && (bm + BM <= T);

    auto load_tile = [&](int stage, int bk) {
        const bool full_k = (bk + BK <= ICK);
        if (b_vec_ok && full_k) {
            constexpr int VECS = (BN * BK) / 8;
            constexpr int VROW = BK / 8;
#pragma unroll
            for (int idx = tid; idx < VECS; idx += NUM_THREADS) {
                const int r = idx / VROW;
                const int c = (idx % VROW) * 8;
                const int gn = bn + r;
                const bool ok = (gn < OC);
                cp_async_cg_16(
                    smem.ab.sB[stage] + r * SB_LD + c,
                    w_f16 + static_cast<size_t>(gn) * ICK + (bk + c),
                    ok
                );
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NUM_THREADS) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gn = bn + r;
                const int gk = bk + c;
                smem.ab.sB[stage][r * SB_LD + c] =
                    (gn < OC && gk < ICK) ? w_f16[static_cast<size_t>(gn) * ICK + gk] : __float2half(0.0f);
            }
        }

        const int gk0 = bk + c_base;
        const bool full_k4 = (gk0 + 4 <= ICK);
        int lag[4];
        const float* xc_ptr[4];
        const float* hc_ptr[4];
        bool valid_k[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int gk = gk0 + m;
            if (gk < ICK) {
                const int ic = gk / K_conv;
                const int kw = gk - ic * K_conv;
                lag[m] = (K_conv - 1 - kw) * dilation;
                xc_ptr[m] = x_ct + static_cast<size_t>(ic) * T;
                hc_ptr[m] = hist_ct ? (hist_ct + static_cast<size_t>(ic) * hist_len) : nullptr;
                valid_k[m] = true;
            } else {
                lag[m] = 0;
                xc_ptr[m] = nullptr;
                hc_ptr[m] = nullptr;
                valid_k[m] = false;
            }
        }

        if (interior_t && full_k4) {
            const float* p0 = xc_ptr[0] + (bm - lag[0]);
            const float* p1 = xc_ptr[1] + (bm - lag[1]);
            const float* p2 = xc_ptr[2] + (bm - lag[2]);
            const float* p3 = xc_ptr[3] + (bm - lag[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = lane + j * 32;
                const float v0 = p0[r];
                const float v1 = p1[r];
                const float v2 = p2[r];
                const float v3 = p3[r];
                const half2 h01 = __floats2half2_rn(v0, v1);
                const half2 h23 = __floats2half2_rn(v2, v3);
                uint2 u;
                u.x = *reinterpret_cast<const unsigned int*>(&h01);
                u.y = *reinterpret_cast<const unsigned int*>(&h23);
                *reinterpret_cast<uint2*>(&smem.ab.sA[stage][r * SA_LD + c_base]) = u;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = lane + j * 32;
                const int gm = bm + r;
                float vals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                if (gm < T) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (valid_k[m]) {
                            const int src_t = gm - lag[m];
                            if (src_t >= 0) {
                                vals[m] = xc_ptr[m][src_t];
                            } else if (hc_ptr[m] != nullptr && hist_len + src_t >= 0) {
                                vals[m] = hc_ptr[m][hist_len + src_t];
                            }
                        }
                    }
                }
                const half2 h01 = __floats2half2_rn(vals[0], vals[1]);
                const half2 h23 = __floats2half2_rn(vals[2], vals[3]);
                uint2 u;
                u.x = *reinterpret_cast<const unsigned int*>(&h01);
                u.y = *reinterpret_cast<const unsigned int*>(&h23);
                *reinterpret_cast<uint2*>(&smem.ab.sA[stage][r * SA_LD + c_base]) = u;
            }
        }
    };

    const int n_tiles = (ICK + BK - 1) / BK;
    if (n_tiles > 0) {
        load_tile(0, 0);
        cp_async_commit();

        for (int kt = 0; kt < n_tiles; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < n_tiles) {
                load_tile(nxt, (kt + 1) * BK);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[TILES_M];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[TILES_N];
#pragma unroll
                for (int i = 0; i < TILES_M; ++i) {
                    const int m_off = wy * WM + i * 16;
                    wmma::load_matrix_sync(fa[i], smem.ab.sA[cur] + m_off * SA_LD + kk, SA_LD);
                }
#pragma unroll
                for (int j = 0; j < TILES_N; ++j) {
                    const int n_off = wx * WN + j * 16;
                    wmma::load_matrix_sync(fb[j], smem.ab.sB[cur] + n_off * SB_LD + kk, SB_LD);
                }
#pragma unroll
                for (int i = 0; i < TILES_M; ++i)
#pragma unroll
                    for (int j = 0; j < TILES_N; ++j)
                        wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

    const bool full_m = (bm + BM <= T);
    const bool full_n = (bn + BN <= OC);
    if (full_m && full_n && bias == nullptr && ((T & 3) == 0) && ((reinterpret_cast<uintptr_t>(y_ct) & 15) == 0)) {
#pragma unroll
        for (int i = 0; i < TILES_M; ++i) {
            const int gm = bm + wy * WM + i * 16;
#pragma unroll
            for (int j = 0; j < TILES_N; ++j) {
                const int gn = bn + wx * WN + j * 16;
                wmma::store_matrix_sync(y_ct + static_cast<size_t>(gn) * T + gm, acc[i][j], T, wmma::mem_col_major);
            }
        }
        return;
    }

    float* sC = smem.sC + wid * 256;
#pragma unroll
    for (int i = 0; i < TILES_M; ++i) {
        const int gm0 = bm + wy * WM + i * 16;
#pragma unroll
        for (int j = 0; j < TILES_N; ++j) {
            const int gn0 = bn + wx * WN + j * 16;
            wmma::store_matrix_sync(sC, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
#pragma unroll
            for (int e = lane; e < 256; e += 32) {
                const int r = e & 15;
                const int c = e >> 4;
                const int gm = gm0 + r;
                const int gn = gn0 + c;
                if (gm < T && gn < OC) {
                    const float b = bias ? bias[gn] : 0.0f;
                    y_ct[static_cast<size_t>(gn) * T + gm] = sC[e] + b;
                }
            }
        }
    }
}

extern "C" __global__ void conv1d_causal_implicit_f16_f32_128x128(
    const float* __restrict__ hist_ct, const float* __restrict__ x_ct,
    const half* __restrict__ w_f16, const float* __restrict__ bias,
    float* __restrict__ y_ct, int IC, int OC, int T, int K_conv, int dilation, int hist_len
) { conv1d_causal_implicit_f16_f32_impl<128, 128, 32, 2, 4>(hist_ct, x_ct, w_f16, bias, y_ct, IC, OC, T, K_conv, dilation, hist_len); }

extern "C" __global__ void conv1d_causal_implicit_f16_f32_128x64(
    const float* __restrict__ hist_ct, const float* __restrict__ x_ct,
    const half* __restrict__ w_f16, const float* __restrict__ bias,
    float* __restrict__ y_ct, int IC, int OC, int T, int K_conv, int dilation, int hist_len
) { conv1d_causal_implicit_f16_f32_impl<128, 64, 32, 4, 2>(hist_ct, x_ct, w_f16, bias, y_ct, IC, OC, T, K_conv, dilation, hist_len); }

extern "C" __global__ void conv1d_causal_implicit_f16_f32_128x32(
    const float* __restrict__ hist_ct, const float* __restrict__ x_ct,
    const half* __restrict__ w_f16, const float* __restrict__ bias,
    float* __restrict__ y_ct, int IC, int OC, int T, int K_conv, int dilation, int hist_len
) { conv1d_causal_implicit_f16_f32_impl<128, 32, 32, 4, 2>(hist_ct, x_ct, w_f16, bias, y_ct, IC, OC, T, K_conv, dilation, hist_len); }
