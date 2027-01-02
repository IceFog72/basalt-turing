// include/turing/turing_nvfp4.cuh - Turing (sm_75) native HMMA (ldmatrix + 2x m16n8k8) kernels for NVFP4.
//
// Because every E2M1 * UE4M3 product is exact in FP16 (max 6*448 = 2688, min normal 2^-10 >= 2^-14),
// dequantizing each 16-value sub-block to FP16 in shared memory and running native Turing HMMA produces
// the exact block-scaled NVFP4 dot product without Blackwell mxf4nvf4 instructions, TMA, or mbarriers.
#pragma once

#if defined(__CUDACC__)

#include "turing/turing_compat.cuh"
#include "turing/turing_hmma.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::turing::nvfp4 {

// Exact UE4M3 magnitude byte (bit 7 ignored, 0x7f NaN -> 0) as FP16.
__device__ __forceinline__ __half ue4m3_to_f16(uint32_t b) {
    const uint32_t u = b & 0x7fu;
    if (u == 0x7fu) return __float2half_rn(0.0f);
    const uint16_t bits = e4m3_f16bits(u);
    return __hmul(*reinterpret_cast<const __half*>(&bits), __float2half_rn(256.0f));
}

// Dequantize 16 NVFP4 values in consecutive byte order (low nibble = 2j, high nibble = 2j+1) into 16 __halfs.
__device__ __forceinline__ void dequant16_seq_words(uint32_t w0, uint32_t w1, uint8_t scale_b, __half* dst16) {
    const __half sh = ue4m3_to_f16(scale_b);
    const __half2 sc2 = __halves2half2(sh, sh);
    const uint32_t bytes[2] = {w0, w1};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t out[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t hbits = cvt_rn_f16x2_e2m1x2((bytes[w] >> (8 * i)) & 0xffu);
            const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&hbits), sc2);
            out[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
        *reinterpret_cast<uint4*>(dst16 + w * 8) = make_uint4(out[0], out[1], out[2], out[3]);
    }
}

__device__ __forceinline__ void dequant16_seq(const uint8_t* codes8, uint8_t scale_b, __half* dst16) {
    const uint2 v = *reinterpret_cast<const uint2*>(codes8);
    dequant16_seq_words(v.x, v.y, scale_b, dst16);
}

// Dequantize 16 NVFP4 values in ggml/sub-block order (low nibble of byte j = val j, high nibble = val j+8) into 16 __halfs.
// Note: 36-byte NVFP4 blocks are 4-byte (not 8-byte) aligned, so load two uint32_t words rather than uint2.
__device__ __forceinline__ void dequant16_split(const uint8_t* codes8, uint8_t scale_b, __half* dst16) {
    const __half sh = ue4m3_to_f16(scale_b);
    const __half2 sc2 = __halves2half2(sh, sh);
    const uint32_t words[2] = {*reinterpret_cast<const uint32_t*>(codes8),
                               *reinterpret_cast<const uint32_t*>(codes8 + 4)};
    uint32_t lo_out[4], hi_out[4];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t h0 = cvt_rn_f16x2_e2m1x2((words[w] >> (16 * i)) & 0xffu);
            const uint32_t h1 = cvt_rn_f16x2_e2m1x2((words[w] >> (16 * i + 8)) & 0xffu);
            const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc2);
            const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc2);
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&m0);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&m1);
            lo_out[w * 2 + i] = __byte_perm(u0, u1, 0x5410u);
            hi_out[w * 2 + i] = __byte_perm(u0, u1, 0x7632u);
        }
    }
    *reinterpret_cast<uint4*>(dst16) = make_uint4(lo_out[0], lo_out[1], lo_out[2], lo_out[3]);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(hi_out[0], hi_out[1], hi_out[2], hi_out[3]);
}

// Generic 64x64x64 NVFP4 HMMA kernel (128 threads, 4 warps 2x2, BK=64 + ldmatrix.x4 on both A and W).
// LoaderA(r, k0, dst16) and LoaderW(r, k0, dst16) each dequantize 16 elements of row r starting at k0.
// Supports dual-branch (SWIGLU) cleanly by passing separate W0/W1 loaders. Requires K % 64 == 0.
template <bool DUAL, typename LoadA, typename LoadW0, typename LoadW1, typename Epilogue>
__global__ __launch_bounds__(128) void nvfp4_gemm_64x64_kernel(
    int ntok, int nrows, int K, LoadA load_a, LoadW0 load_w0, LoadW1 load_w1, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 64, DS = 72;
    __shared__ __align__(16) __half sA[BT][DS];
    __shared__ __align__(16) __half sW0[BR][DS];
    __shared__ __align__(16) __half sW1[DUAL ? BR : 1][DS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int b_lcol = ((lane >> 3) & 1) * 8;

    float acc0[2][4][4] = {};
    float acc1[DUAL ? 2 : 1][DUAL ? 4 : 1][4] = {};

    // 64 rows * 2 halves of 32 = 128 threads -> 2 consecutive sub-blocks of 16 per thread.
    const int r = tid >> 1;
    const int k_sub = (tid & 1) * 32;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tok0 + r < ntok) {
            load_a(tok0 + r, k0 + k_sub, &sA[r][k_sub]);
            load_a(tok0 + r, k0 + k_sub + 16, &sA[r][k_sub + 16]);
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(&sA[r][k_sub + q * 8]) = make_uint4(0, 0, 0, 0);
        }
        if (row0 + r < nrows) {
            load_w0(row0 + r, k0 + k_sub, &sW0[r][k_sub]);
            load_w0(row0 + r, k0 + k_sub + 16, &sW0[r][k_sub + 16]);
            if constexpr (DUAL) {
                load_w1(row0 + r, k0 + k_sub, &sW1[r][k_sub]);
                load_w1(row0 + r, k0 + k_sub + 16, &sW1[r][k_sub + 16]);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                *reinterpret_cast<uint4*>(&sW0[r][k_sub + q * 8]) = make_uint4(0, 0, 0, 0);
                if constexpr (DUAL) *reinterpret_cast<uint4*>(&sW1[r][k_sub + q * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                hmma::ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &sA[a_lrow + mt * 16][kk + a_lcol]);
#pragma unroll
            for (int mr2 = 0; mr2 < 2; ++mr2) {
                uint32_t b0, b1, b2, b3;
                hmma::ldsm_x4(b0, b1, b2, b3, &sW0[b_lrow + mr2 * 16][kk + b_lcol]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_16816_f32_f16(acc0[mt][2 * mr2], af[mt], b0, b1);
                    mma_16816_f32_f16(acc0[mt][2 * mr2 + 1], af[mt], b2, b3);
                }
                if constexpr (DUAL) {
                    hmma::ldsm_x4(b0, b1, b2, b3, &sW1[b_lrow + mr2 * 16][kk + b_lcol]);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_16816_f32_f16(acc1[mt][2 * mr2], af[mt], b0, b1);
                        mma_16816_f32_f16(acc1[mt][2 * mr2 + 1], af[mt], b2, b3);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int t0 = tok0 + wm * 32 + mt * 16 + g;
        const int t1 = t0 + 8;
#pragma unroll
        for (int mr = 0; mr < 4; ++mr) {
            const int r0 = row0 + wn * 32 + mr * 8 + 2 * t;
            const int r1 = r0 + 1;
            if (t0 < ntok) {
                if (r0 < nrows) epi(t0, r0, acc0[mt][mr][0], DUAL ? acc1[mt][mr][0] : 0.0f);
                if (r1 < nrows) epi(t0, r1, acc0[mt][mr][1], DUAL ? acc1[mt][mr][1] : 0.0f);
            }
            if (t1 < ntok) {
                if (r0 < nrows) epi(t1, r0, acc0[mt][mr][2], DUAL ? acc1[mt][mr][2] : 0.0f);
                if (r1 < nrows) epi(t1, r1, acc0[mt][mr][3], DUAL ? acc1[mt][mr][3] : 0.0f);
            }
        }
    }
}

}  // namespace basalt::turing::nvfp4

#endif  // __CUDACC__
