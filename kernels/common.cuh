#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr int QK8_0 = 32;
static constexpr int QK8_1 = 32;
static constexpr int BLOCK_Q8_0_BYTES = 34; // 2 (half d) + 32 (int8 qs)
static constexpr int BLOCK_Q8_1_BYTES = 36; // 4 (half2 ds) + 32 (int8 qs)

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int load_int_unaligned4(const uint8_t* ptr) {
    return *reinterpret_cast<const int*>(ptr);
}

__device__ __forceinline__ half load_half_unaligned2(const uint8_t* ptr) {
    uint16_t bits = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
    return __ushort_as_half(bits);
}
