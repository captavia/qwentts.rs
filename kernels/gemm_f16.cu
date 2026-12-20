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
