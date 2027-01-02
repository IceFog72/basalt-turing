// include/turing/turing_hmma.cuh - Reusable Turing (sm_75) native Tensor Core GEMM kernels.
//
// Uses native ldmatrix.sync.aligned.m8n8 + 2x m16n8k8 (f16) / 4x m8n8k16 (s8) decompositions
// from turing_compat.cuh. No cp.async, no TMA, no mbarrier, and static shared memory <= 48 KiB.
#pragma once

#if defined(__CUDACC__)

#include "turing/turing_compat.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::turing::hmma {

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_u32(p)));
}

// Converts 4 E4M3 bytes packed in a uint32_t to two packed f16x2 words (exact for every finite E4M3 value).
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t v, uint32_t& h0, uint32_t& h1) {
    h0 = cvt_rn_f16x2_e4m3x2(v & 0xffffu);
    h1 = cvt_rn_f16x2_e4m3x2((v >> 16) & 0xffffu);
}

// Block tile: 64 tokens x 64 weight rows, BK = 32, 4 warps (2x2), each warp 32x32 (2x4 of m16n8).
// Computes C[tok, row] = sum_{k=0..K-1} dequant(A[tok, k]) * dequant(W[row, k]) in FP32 using native HMMA.
// E4M3 x E4M3 -> FP32 (A: [ntok][K] E4M3, W: [nrows][K] E4M3, K multiple of 32).
template <typename Epilogue>
__global__ __launch_bounds__(128) void e4m3_gemm_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ W,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 32, DS = 40;  // 40 halves = 80B (16B aligned, conflict-free)
    __shared__ __align__(16) __half sA[BT][DS];
    __shared__ __align__(16) __half sW[BR][DS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;  // 2 token warps x 2 row warps
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = wn * 32 + (lane & 7);
    const int b_lcol = ((lane >> 3) & 1) * 8;

    float acc[2][4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Stage 64x32 E4M3 -> f16 for A and W (128 threads, 64*8=512 uint32 loads -> 4 each).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c4 = (idx & 7) * 4;
            uint32_t va = 0u, vw = 0u;
            if (tok0 + r < ntok) va = *reinterpret_cast<const uint32_t*>(A + (int64_t)(tok0 + r) * K + k0 + c4);
            if (row0 + r < nrows) vw = *reinterpret_cast<const uint32_t*>(W + (int64_t)(row0 + r) * K + k0 + c4);
            uint32_t ha0, ha1, hw0, hw1;
            e4m3x4_to_f16x2(va, ha0, ha1);
            e4m3x4_to_f16x2(vw, hw0, hw1);
            *reinterpret_cast<uint2*>(&sA[r][c4]) = make_uint2(ha0, ha1);
            *reinterpret_cast<uint2*>(&sW[r][c4]) = make_uint2(hw0, hw1);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &sA[a_lrow + mt * 16][kk + a_lcol]);
            }
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sW[b_lrow + mr * 8][kk + b_lcol]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_16816_f32_f16(acc[mt][mr], af[mt], b0, b1);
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
                if (r0 < nrows) epi(t0, r0, acc[mt][mr][0]);
                if (r1 < nrows) epi(t0, r1, acc[mt][mr][1]);
            }
            if (t1 < ntok) {
                if (r0 < nrows) epi(t1, r0, acc[mt][mr][2]);
                if (r1 < nrows) epi(t1, r1, acc[mt][mr][3]);
            }
        }
    }
}

// BF16 x BF16 -> FP32 GEMM (64x64 tile, BK = 32, 4 warps 2x2, native ldmatrix + 2x m16n8k8 f16).
// Computes Y[m, n] = sum_{k=0..K-1} bf16(A[m, k]) * bf16(W[n, k]) for arbitrary M, N, K (clamped to FP16 range).
template <typename Epilogue>
__global__ __launch_bounds__(128) void bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 32, DS = 40;
    __shared__ __align__(16) __half sA[BT][DS];
    __shared__ __align__(16) __half sW[BR][DS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = wn * 32 + (lane & 7);
    const int b_lcol = ((lane >> 3) & 1) * 8;

    float acc[2][4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 4;          // 0..63
            const int c2 = (idx & 15) << 1;  // 0, 2, ..., 30
            const int gk = k0 + c2;
            uint32_t ha = 0u, hw = 0u;
            if (tok0 + r < ntok && gk < K) {
                const __nv_bfloat16* pa = A + (int64_t)(tok0 + r) * K + gk;
                const uint32_t b0 = __bfloat16_as_ushort(pa[0]);
                const uint32_t b1 = (gk + 1 < K) ? __bfloat16_as_ushort(pa[1]) : 0u;
                ha = bf16x2_to_f16x2_clamped(b0 | (b1 << 16));
            }
            if (row0 + r < nrows && gk < K) {
                const __nv_bfloat16* pw = W + (int64_t)(row0 + r) * K + gk;
                const uint32_t b0 = __bfloat16_as_ushort(pw[0]);
                const uint32_t b1 = (gk + 1 < K) ? __bfloat16_as_ushort(pw[1]) : 0u;
                hw = bf16x2_to_f16x2_clamped(b0 | (b1 << 16));
            }
            *reinterpret_cast<uint32_t*>(&sA[r][c2]) = ha;
            *reinterpret_cast<uint32_t*>(&sW[r][c2]) = hw;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &sA[a_lrow + mt * 16][kk + a_lcol]);
            }
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sW[b_lrow + mr * 8][kk + b_lcol]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_16816_f32_f16(acc[mt][mr], af[mt], b0, b1);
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
                if (r0 < nrows) epi(t0, r0, acc[mt][mr][0]);
                if (r1 < nrows) epi(t0, r1, acc[mt][mr][1]);
            }
            if (t1 < ntok) {
                if (r0 < nrows) epi(t1, r0, acc[mt][mr][2]);
                if (r1 < nrows) epi(t1, r1, acc[mt][mr][3]);
            }
        }
    }
}

__device__ __forceinline__ int swz128(int row, int byte16) {
    return row * 128 + (byte16 ^ ((row & 7) << 4));
}

// INT8 x INT8 -> INT32 exact GEMM (64x64 tile, BK = 128, 16 KiB swizzled smem, 4 warps 2x2,
// uint4 coalesced global loads + ldmatrix.x4 for A and 2-tile B + 4x native m8n8k16 s8 per k32 step).
// A: [ntok][K] int8 (16B aligned rows), W: [nrows][K] int8 (16B aligned rows), K multiple of 32.
template <typename Epilogue>
__global__ __launch_bounds__(128) void i8_gemm_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 128;
    __shared__ __align__(16) int8_t sA[BT * BK];
    __shared__ __align__(16) int8_t sW[BR * BK];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 16;
    const int b_lrow = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int b_lcol = ((lane >> 3) & 1) * 16;

    int acc[2][4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c16 = (idx & 7) << 4;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (k0 + c16 < K) {
                if (tok0 + r < ntok) va = *reinterpret_cast<const uint4*>(A + (int64_t)(tok0 + r) * K + k0 + c16);
                if (row0 + r < nrows) vw = *reinterpret_cast<const uint4*>(W + (int64_t)(row0 + r) * K + k0 + c16);
            }
            *reinterpret_cast<uint4*>(&sA[swz128(r, c16)]) = va;
            *reinterpret_cast<uint4*>(&sW[swz128(r, c16)]) = vw;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 32) {
            int af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                unsigned r0, r1, r2, r3;
                ldsm_x4(r0, r1, r2, r3, &sA[swz128(a_lrow + mt * 16, kk + a_lcol)]);
                af[mt][0] = (int)r0; af[mt][1] = (int)r1; af[mt][2] = (int)r2; af[mt][3] = (int)r3;
            }
#pragma unroll
            for (int mr2 = 0; mr2 < 2; ++mr2) {
                unsigned w0, w1, w2, w3;
                ldsm_x4(w0, w1, w2, w3, &sW[swz128(b_lrow + mr2 * 16, kk + b_lcol)]);
                const int bf0[2] = {(int)w0, (int)w1};
                const int bf1[2] = {(int)w2, (int)w3};
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_16832_s32_s8(acc[mt][2 * mr2], af[mt], bf0);
                    mma_16832_s32_s8(acc[mt][2 * mr2 + 1], af[mt], bf1);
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
                if (r0 < nrows) epi(t0, r0, acc[mt][mr][0]);
                if (r1 < nrows) epi(t0, r1, acc[mt][mr][1]);
            }
            if (t1 < ntok) {
                if (r0 < nrows) epi(t1, r0, acc[mt][mr][2]);
                if (r1 < nrows) epi(t1, r1, acc[mt][mr][3]);
            }
        }
    }
}

// Block-32 Q8_0 x Q8_0 -> FP32 GEMM (64x64 tile, BK = 32 = 1 block, exact K-order FP32 accumulation).
// Scales: a_scale [K/32][a_sc_ld] (fp32), w_scale [K/32][w_sc_ld] (fp16).
template <typename Epilogue>
__global__ __launch_bounds__(128) void q8_gemm_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ a_scale, int a_sc_ld,
    const int8_t* __restrict__ W, const __half* __restrict__ w_scale, int w_sc_ld,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 32, DS = 36;
    __shared__ __align__(16) int8_t sA[BT][DS];
    __shared__ __align__(16) int8_t sW[BR][DS];
    __shared__ float sAs[BT];
    __shared__ float sWs[BR];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    float acc[2][4][4] = {};
    const int nblk = K >> 5;

    for (int kb = 0; kb < nblk; ++kb) {
        const int k0 = kb << 5;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c4 = (idx & 7) * 4;
            int va = 0, vw = 0;
            if (tok0 + r < ntok) va = *reinterpret_cast<const int*>(A + (int64_t)(tok0 + r) * K + k0 + c4);
            if (row0 + r < nrows) vw = *reinterpret_cast<const int*>(W + (int64_t)(row0 + r) * K + k0 + c4);
            *reinterpret_cast<int*>(&sA[r][c4]) = va;
            *reinterpret_cast<int*>(&sW[r][c4]) = vw;
        }
        if (tid < BT) {
            sAs[tid] = (tok0 + tid < ntok) ? a_scale[(int64_t)kb * a_sc_ld + tok0 + tid] : 0.0f;
            sWs[tid] = (row0 + tid < nrows) ? __half2float(w_scale[(int64_t)kb * w_sc_ld + row0 + tid]) : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int ar = wm * 32 + mt * 16 + g;
            const int af[4] = {
                *reinterpret_cast<const int*>(&sA[ar][t * 4]),
                *reinterpret_cast<const int*>(&sA[ar + 8][t * 4]),
                *reinterpret_cast<const int*>(&sA[ar][16 + t * 4]),
                *reinterpret_cast<const int*>(&sA[ar + 8][16 + t * 4]),
            };
            const float as0 = sAs[ar], as1 = sAs[ar + 8];
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const int br = wn * 32 + mr * 8 + g;
                const int bf[2] = {
                    *reinterpret_cast<const int*>(&sW[br][t * 4]),
                    *reinterpret_cast<const int*>(&sW[br][16 + t * 4]),
                };
                int d[4] = {0, 0, 0, 0};
                mma_16832_s32_s8(d, af, bf);
                const int wr0 = wn * 32 + mr * 8 + 2 * t;
                const float ws0 = sWs[wr0], ws1 = sWs[wr0 + 1];
                acc[mt][mr][0] = __fmaf_rn((float)d[0], as0 * ws0, acc[mt][mr][0]);
                acc[mt][mr][1] = __fmaf_rn((float)d[1], as0 * ws1, acc[mt][mr][1]);
                acc[mt][mr][2] = __fmaf_rn((float)d[2], as1 * ws0, acc[mt][mr][2]);
                acc[mt][mr][3] = __fmaf_rn((float)d[3], as1 * ws1, acc[mt][mr][3]);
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
                if (r0 < nrows) epi(t0, r0, acc[mt][mr][0]);
                if (r1 < nrows) epi(t0, r1, acc[mt][mr][1]);
            }
            if (t1 < ntok) {
                if (r0 < nrows) epi(t1, r0, acc[mt][mr][2]);
                if (r1 < nrows) epi(t1, r1, acc[mt][mr][3]);
            }
        }
    }
}

}  // namespace basalt::turing::hmma

#endif  // __CUDACC__
