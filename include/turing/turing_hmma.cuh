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

// Block tile: 64 tokens x 64 weight rows, BK = 64, 18 KiB conflict-free smem, 4 warps (2x2),
// uint2 (8B) coalesced E4M3 loads + ldmatrix.x4 for A and 2-tile B + 2x m16n8k8 f16.
// E4M3 x E4M3 -> FP32 (A: [ntok][K] E4M3, W: [nrows][K] E4M3, K multiple of 32).
template <typename Epilogue>
__global__ __launch_bounds__(128) void e4m3_gemm_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ W,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 64, DS = 72;  // 72 halves = 144B (36 banks -> 0-way conflict across 8 rows)
    __shared__ __align__(16) __half sA[BT][DS];
    __shared__ __align__(16) __half sW[BR][DS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;  // 2 token warps x 2 row warps
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int b_lcol = ((lane >> 3) & 1) * 8;

    float acc[2][4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Stage 64x64 E4M3 -> f16 for A and W (128 threads, 64*8=512 uint2 loads -> 4 each).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c8 = (idx & 7) * 8;
            uint2 va = make_uint2(0u, 0u), vw = make_uint2(0u, 0u);
            if (k0 + c8 < K) {
                if (tok0 + r < ntok) va = *reinterpret_cast<const uint2*>(A + (int64_t)(tok0 + r) * K + k0 + c8);
                if (row0 + r < nrows) vw = *reinterpret_cast<const uint2*>(W + (int64_t)(row0 + r) * K + k0 + c8);
            }
            uint32_t ha0, ha1, ha2, ha3, hw0, hw1, hw2, hw3;
            e4m3x4_to_f16x2(va.x, ha0, ha1);
            e4m3x4_to_f16x2(va.y, ha2, ha3);
            e4m3x4_to_f16x2(vw.x, hw0, hw1);
            e4m3x4_to_f16x2(vw.y, hw2, hw3);
            *reinterpret_cast<uint4*>(&sA[r][c8]) = make_uint4(ha0, ha1, ha2, ha3);
            *reinterpret_cast<uint4*>(&sW[r][c8]) = make_uint4(hw0, hw1, hw2, hw3);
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
            for (int mr2 = 0; mr2 < 2; ++mr2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, &sW[b_lrow + mr2 * 16][kk + b_lcol]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_16816_f32_f16(acc[mt][2 * mr2], af[mt], b0, b1);
                    mma_16816_f32_f16(acc[mt][2 * mr2 + 1], af[mt], b2, b3);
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

// BF16 x BF16 -> FP32 GEMM (64x64 tile, BK = 64, 18 KiB conflict-free smem, 4 warps 2x2,
// uint4 16B coalesced loads when K % 8 == 0 + ldmatrix.x4 for A and 2-tile B + 2x m16n8k8 f16).
// Computes Y[m, n] = sum_{k=0..K-1} bf16(A[m, k]) * bf16(W[n, k]) for arbitrary M, N, K (clamped to FP16 range).
template <typename Epilogue>
__global__ __launch_bounds__(128) void bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 64, DS = 72;
    __shared__ __align__(16) __half sA[BT][DS];
    __shared__ __align__(16) __half sW[BR][DS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int b_lcol = ((lane >> 3) & 1) * 8;
    const bool vec_a = (K & 7) == 0 && (reinterpret_cast<uintptr_t>(A) & 15u) == 0;
    const bool vec_w = (K & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0;

    float acc[2][4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;         // 0..63
            const int c8 = (idx & 7) << 3;  // 0, 8, ..., 56
            const int gk = k0 + c8;
            uint4 ha = make_uint4(0u, 0u, 0u, 0u), hw = make_uint4(0u, 0u, 0u, 0u);
            if (tok0 + r < ntok && gk < K) {
                const __nv_bfloat16* pa = A + (int64_t)(tok0 + r) * K + gk;
                if (vec_a) {
                    const uint4 v = *reinterpret_cast<const uint4*>(pa);
                    ha = make_uint4(bf16x2_to_f16x2_clamped(v.x), bf16x2_to_f16x2_clamped(v.y),
                                    bf16x2_to_f16x2_clamped(v.z), bf16x2_to_f16x2_clamped(v.w));
                } else {
                    uint32_t out[4] = {};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int off = 2 * j;
                        if (gk + off < K) {
                            const uint32_t b0 = __bfloat16_as_ushort(pa[off]);
                            const uint32_t b1 = (gk + off + 1 < K) ? __bfloat16_as_ushort(pa[off + 1]) : 0u;
                            out[j] = bf16x2_to_f16x2_clamped(b0 | (b1 << 16));
                        }
                    }
                    ha = make_uint4(out[0], out[1], out[2], out[3]);
                }
            }
            if (row0 + r < nrows && gk < K) {
                const __nv_bfloat16* pw = W + (int64_t)(row0 + r) * K + gk;
                if (vec_w) {
                    const uint4 v = *reinterpret_cast<const uint4*>(pw);
                    hw = make_uint4(bf16x2_to_f16x2_clamped(v.x), bf16x2_to_f16x2_clamped(v.y),
                                    bf16x2_to_f16x2_clamped(v.z), bf16x2_to_f16x2_clamped(v.w));
                } else {
                    uint32_t out[4] = {};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int off = 2 * j;
                        if (gk + off < K) {
                            const uint32_t b0 = __bfloat16_as_ushort(pw[off]);
                            const uint32_t b1 = (gk + off + 1 < K) ? __bfloat16_as_ushort(pw[off + 1]) : 0u;
                            out[j] = bf16x2_to_f16x2_clamped(b0 | (b1 << 16));
                        }
                    }
                    hw = make_uint4(out[0], out[1], out[2], out[3]);
                }
            }
            *reinterpret_cast<uint4*>(&sA[r][c8]) = ha;
            *reinterpret_cast<uint4*>(&sW[r][c8]) = hw;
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
            for (int mr2 = 0; mr2 < 2; ++mr2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, &sW[b_lrow + mr2 * 16][kk + b_lcol]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_16816_f32_f16(acc[mt][2 * mr2], af[mt], b0, b1);
                    mma_16816_f32_f16(acc[mt][2 * mr2 + 1], af[mt], b2, b3);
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

// Block-32 Q8_0 x Q8_0 -> FP32 GEMM (64x64 tile, BK = 128 = 4 blocks, 18 KiB swizzled smem,
// uint4 coalesced loads + ldmatrix.x4 for A and 2-tile B, exact block-32 K-order FP32 accumulation).
// Scales: a_scale [K/32][a_sc_ld] (fp32), w_scale [K/32][w_sc_ld] (fp16).
template <typename Epilogue>
__global__ __launch_bounds__(128) void q8_gemm_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ a_scale, int a_sc_ld,
    const int8_t* __restrict__ W, const __half* __restrict__ w_scale, int w_sc_ld,
    int ntok, int nrows, int K, Epilogue epi) {
    constexpr int BT = 64, BR = 64, BK = 128;
    __shared__ __align__(16) int8_t sA[BT * BK];
    __shared__ __align__(16) int8_t sW[BR * BK];
    __shared__ float sAs[4][BT];
    __shared__ float sWs[4][BR];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = blockIdx.x * BT;
    const int row0 = blockIdx.y * BR;

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 16;
    const int b_lrow = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int b_lcol = ((lane >> 3) & 1) * 16;

    float acc[2][4][4] = {};
    const int nblk = K >> 5;

    for (int kb0 = 0; kb0 < nblk; kb0 += 4) {
        const int k0 = kb0 << 5;
        const int rem = min(4, nblk - kb0);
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
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int b = idx >> 6;
            const int r = idx & 63;
            const int kb = kb0 + b;
            sAs[b][r] = (b < rem && tok0 + r < ntok) ? a_scale[(int64_t)kb * a_sc_ld + tok0 + r] : 0.0f;
            sWs[b][r] = (b < rem && row0 + r < nrows) ? __half2float(w_scale[(int64_t)kb * w_sc_ld + row0 + r]) : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b >= rem) break;
            const int kk = b << 5;
            int af[2][4];
            float as0[2], as1[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                unsigned r0, r1, r2, r3;
                ldsm_x4(r0, r1, r2, r3, &sA[swz128(a_lrow + mt * 16, kk + a_lcol)]);
                af[mt][0] = (int)r0; af[mt][1] = (int)r1; af[mt][2] = (int)r2; af[mt][3] = (int)r3;
                const int ar = wm * 32 + mt * 16 + g;
                as0[mt] = sAs[b][ar];
                as1[mt] = sAs[b][ar + 8];
            }
#pragma unroll
            for (int mr2 = 0; mr2 < 2; ++mr2) {
                unsigned w0, w1, w2, w3;
                ldsm_x4(w0, w1, w2, w3, &sW[swz128(b_lrow + mr2 * 16, kk + b_lcol)]);
                const int bf0[2] = {(int)w0, (int)w1};
                const int bf1[2] = {(int)w2, (int)w3};
                const int wr0 = wn * 32 + (2 * mr2) * 8 + 2 * t;
                const int wr1 = wr0 + 8;
                const float ws00 = sWs[b][wr0], ws01 = sWs[b][wr0 + 1];
                const float ws10 = sWs[b][wr1], ws11 = sWs[b][wr1 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int d0[4] = {0, 0, 0, 0};
                    mma_16832_s32_s8(d0, af[mt], bf0);
                    acc[mt][2 * mr2][0] = __fmaf_rn((float)d0[0], as0[mt] * ws00, acc[mt][2 * mr2][0]);
                    acc[mt][2 * mr2][1] = __fmaf_rn((float)d0[1], as0[mt] * ws01, acc[mt][2 * mr2][1]);
                    acc[mt][2 * mr2][2] = __fmaf_rn((float)d0[2], as1[mt] * ws00, acc[mt][2 * mr2][2]);
                    acc[mt][2 * mr2][3] = __fmaf_rn((float)d0[3], as1[mt] * ws01, acc[mt][2 * mr2][3]);

                    int d1[4] = {0, 0, 0, 0};
                    mma_16832_s32_s8(d1, af[mt], bf1);
                    acc[mt][2 * mr2 + 1][0] = __fmaf_rn((float)d1[0], as0[mt] * ws10, acc[mt][2 * mr2 + 1][0]);
                    acc[mt][2 * mr2 + 1][1] = __fmaf_rn((float)d1[1], as0[mt] * ws11, acc[mt][2 * mr2 + 1][1]);
                    acc[mt][2 * mr2 + 1][2] = __fmaf_rn((float)d1[2], as1[mt] * ws10, acc[mt][2 * mr2 + 1][2]);
                    acc[mt][2 * mr2 + 1][3] = __fmaf_rn((float)d1[3], as1[mt] * ws11, acc[mt][2 * mr2 + 1][3]);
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

}  // namespace basalt::turing::hmma

#endif  // __CUDACC__
