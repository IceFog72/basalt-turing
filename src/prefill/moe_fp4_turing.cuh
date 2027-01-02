// src/prefill/moe_fp4_turing.cuh - Turing (sm_75) native HMMA (ldmatrix + 2x m16n8k8) kernels for prefill::fp4.
//
// Handles all moe_fp4 modes (run / run_experts / run_group / run_batch / run_batches_tp), including
// GATHER (token planes), tiled activations (one or two FP4 terms), SWIGLU / GELU / clamped SwiGLU / softcap,
// FLAT (base/blobs + blk_off), dst_ids, dst_f16, and dst_bf16.
#pragma once

#if defined(BASALT_TURING)

#include "moe_fp4_common.cuh"
#include "turing/turing_nvfp4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {

struct TuringMoeArgs {
    const uint8_t* blob[kMaxBatch];
    const uint8_t* base;
    size_t stride;
    const unsigned long long* blobs;
    const int32_t* blk_off;
    int n;
    size_t w_off;
    int w_cols, half, total_rows_out;
    const uint8_t* a4;
    const uint8_t* a4s;
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* ids;
    const int32_t* dst_ids;
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int64_t ld_dst;
    size_t tail_off;
    float cg, cu, swiglu_limit;
    int gelu;
};

__device__ __forceinline__ float turing_swiglu_tail(float g, float u, float4 s) {
    g *= s.x;
    u *= s.y;
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(g, sig), u) * s.z;
}

__device__ __forceinline__ float turing_flat_gate(const TuringMoeArgs& a, float g, float u, float4 s) {
    if (a.gelu) {
        g *= s.x;
        return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
    }
    if (a.swiglu_limit > 0.0f) {
        const float lim = a.swiglu_limit;
        g = fminf(g * s.x, lim);
        u = fminf(fmaxf(u * s.y, -lim), lim);
        const float sig = 1.0f / (1.0f + expf(-g));
        return g * sig * u * s.z;
    }
    if (!(a.cg > 0.0f) && !(a.cu > 0.0f)) return turing_swiglu_tail(g, u, s);
    g *= s.x;
    u *= s.y;
    float gc = g;
    if (a.cg > 0.0f) {
        float tg;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g / a.cg));
        gc = a.cg * tg;
    }
    float uc = u;
    if (a.cu > 0.0f) {
        float tu;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u / a.cu));
        uc = a.cu * tu;
    }
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(gc, sig), uc) * s.z;
}

template <bool GATHER, bool SWIGLU, bool FLAT, bool TWO>
__global__ __launch_bounds__(128) void turing_moe_nvfp4_kernel(const TuringMoeArgs a) {
    // Grid: x = row tile (64 rows of output), y = block inside expert (or flat block), z = expert (non-FLAT).
    int j, tp;
    if constexpr (FLAT) {
        const int y = (int) (blockIdx.y >> 1);
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid;
            else hi = mid;
        }
        j = lo;
        tp = (y - a.blk_off[lo]) * kBlockTiles + (int) (blockIdx.y & 1);
    } else {
        j = (int) blockIdx.z;
        tp = (int) blockIdx.y;
    }

    const int b_start = a.bounds[j];
    const int cnt = a.bounds[j + 1] - b_start;
    const int first_row_in_exp = tp * 64;
    if (first_row_in_exp >= cnt) return;
    const int live_tok = min(64, cnt - first_row_in_exp);
    const int row0_out = (int) blockIdx.x * 64;
    const int out_limit = SWIGLU ? a.half : a.total_rows_out;
    if (row0_out >= out_limit) return;

    const uint8_t* blob;
    if constexpr (FLAT) {
        blob = a.blobs ? reinterpret_cast<const uint8_t*>(a.blobs[j]) : (a.base + (size_t) j * a.stride);
    } else {
        blob = a.blob[j];
    }
    const uint8_t* w_base = blob + a.w_off;
    const int K = a.w_cols;
    const int blocks_per_row = K / 64;
    const size_t w_row_bytes = (size_t) blocks_per_row * 36;
    const int nkt_a = (TWO ? 2 : 1) * ((K + kKTile - 1) / kKTile);
    const int64_t tile_stride = (int64_t) nkt_a * kAStage;
    const int64_t tile_base = GATHER ? 0 : (int64_t) a.tile_off[j] + tp;

    constexpr int BT = 64, BR = 64, BK = 64, DS = 72;
    __shared__ __align__(16) __half sA[BT][DS];
    __shared__ __align__(16) __half sW0[BR][DS];
    __shared__ __align__(16) __half sW1[SWIGLU ? BR : 1][DS];
    __shared__ int32_t tok_s[BT];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1, wn = warp >> 1;
    const int g = lane >> 2, t = lane & 3;

    if (tid < live_tok && GATHER) tok_s[tid] = a.ids[b_start + first_row_in_exp + tid];
    __syncthreads();

    const int a_lrow = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int b_lcol = ((lane >> 3) & 1) * 8;

    float acc0[2][4][4] = {};
    float acc1[SWIGLU ? 2 : 1][SWIGLU ? 4 : 1][4] = {};

    const int r = tid >> 1;
    const int k_sub = (tid & 1) * 32;

    const auto load_w = [&](int w_row, int k_idx, __half* dst16) {
        const int blk = k_idx >> 6;
        const int sb = (k_idx >> 4) & 3;
        const uint8_t* bp = w_base + (size_t) w_row * w_row_bytes + (size_t) blk * 36;
        basalt::turing::nvfp4::dequant16_split(bp + 4 + sb * 8, bp[sb], dst16);
    };

    const auto load_a = [&](int rr, int k_idx, int term, __half* dst16) {
        if constexpr (GATHER) {
            const int tok = tok_s[rr];
            const int g16 = k_idx >> 4;
            if constexpr (TWO) {
                const int kt = k_idx >> 7;
                const int slot = (kt * 2 + term) * 8 + (g16 & 7);
                const uint8_t* cp = a.a4 + (size_t) tok * (size_t) K + (size_t) slot * 8;
                const uint8_t sb = a.a4s[(size_t) tok * (size_t) (2 * K / 16) + slot];
                basalt::turing::nvfp4::dequant16_split(cp, sb, dst16);
            } else {
                (void) term;
                const uint8_t* cp = a.a4 + (size_t) tok * (size_t) (K / 2) + (size_t) g16 * 8;
                const uint8_t sb = a.a4s[(size_t) tok * (size_t) (K / 16) + g16];
                basalt::turing::nvfp4::dequant16_split(cp, sb, dst16);
            }
        } else {
            const int kt = (k_idx >> 7) * (TWO ? 2 : 1) + term;
            const int sb = (k_idx >> 4) & 7;
            const uint8_t* ktp = a.a4 + tile_base * tile_stride + (int64_t) kt * kAStage;
            basalt::turing::nvfp4::dequant16_split(ktp + rr * 64 + swz(rr, sb * 8), ktp[kACodeBytes + rr * 8 + sb], dst16);
        }
    };

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k_idx = k0 + k_sub;
        if (row0_out + r < out_limit) {
            load_w(row0_out + r, k_idx, &sW0[r][k_sub]);
            load_w(row0_out + r, k_idx + 16, &sW0[r][k_sub + 16]);
            if constexpr (SWIGLU) {
                load_w(a.half + row0_out + r, k_idx, &sW1[r][k_sub]);
                load_w(a.half + row0_out + r, k_idx + 16, &sW1[r][k_sub + 16]);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                *reinterpret_cast<uint4*>(&sW0[r][k_sub + q * 8]) = make_uint4(0, 0, 0, 0);
                if constexpr (SWIGLU) *reinterpret_cast<uint4*>(&sW1[r][k_sub + q * 8]) = make_uint4(0, 0, 0, 0);
            }
        }

#pragma unroll
        for (int term = 0; term < (TWO ? 2 : 1); ++term) {
            if (r < live_tok) {
                load_a(r, k_idx, term, &sA[r][k_sub]);
                load_a(r, k_idx + 16, term, &sA[r][k_sub + 16]);
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(&sA[r][k_sub + q * 8]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t af[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    basalt::turing::hmma::ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &sA[a_lrow + mt * 16][kk + a_lcol]);
#pragma unroll
                for (int mr2 = 0; mr2 < 2; ++mr2) {
                    uint32_t b0, b1, b2, b3;
                    basalt::turing::hmma::ldsm_x4(b0, b1, b2, b3, &sW0[b_lrow + mr2 * 16][kk + b_lcol]);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        basalt::turing::mma_16816_f32_f16(acc0[mt][2 * mr2], af[mt], b0, b1);
                        basalt::turing::mma_16816_f32_f16(acc0[mt][2 * mr2 + 1], af[mt], b2, b3);
                    }
                    if constexpr (SWIGLU) {
                        basalt::turing::hmma::ldsm_x4(b0, b1, b2, b3, &sW1[b_lrow + mr2 * 16][kk + b_lcol]);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            basalt::turing::mma_16816_f32_f16(acc1[mt][2 * mr2], af[mt], b0, b1);
                            basalt::turing::mma_16816_f32_f16(acc1[mt][2 * mr2 + 1], af[mt], b2, b3);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    float4 tail = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (SWIGLU) tail = *reinterpret_cast<const float4*>(blob + a.tail_off);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = wm * 32 + mt * 16 + g + h * 8;
            if (rr >= live_tok) continue;
            const int64_t row_abs = b_start + first_row_in_exp + rr;
            const float gs_val = GATHER ? a.gs[tok_s[rr]] : a.gs[tile_base * kTileTokens + rr];
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const int c0 = row0_out + wn * 32 + mr * 8 + 2 * t;
                const int c1 = c0 + 1;
                const float g0 = acc0[mt][mr][2 * h] * gs_val;
                const float g1 = acc0[mt][mr][2 * h + 1] * gs_val;
                if constexpr (SWIGLU) {
                    const float u0 = acc1[mt][mr][2 * h] * gs_val;
                    const float u1 = acc1[mt][mr][2 * h + 1] * gs_val;
                    const float v0 = FLAT ? turing_flat_gate(a, g0, u0, tail) : turing_swiglu_tail(g0, u0, tail);
                    const float v1 = FLAT ? turing_flat_gate(a, g1, u1, tail) : turing_swiglu_tail(g1, u1, tail);
                    if (a.dst_bf16) {
                        if (c0 < out_limit) a.dst_bf16[row_abs * a.ld_dst + c0] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                        if (c1 < out_limit) a.dst_bf16[row_abs * a.ld_dst + c1] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                    } else if (a.dst_f16) {
                        if (c0 < out_limit) a.dst_f16[row_abs * a.ld_dst + c0] = __half_as_ushort(__float2half_rn(v0));
                        if (c1 < out_limit) a.dst_f16[row_abs * a.ld_dst + c1] = __half_as_ushort(__float2half_rn(v1));
                    } else {
                        if (c0 < out_limit) a.dst[row_abs * a.ld_dst + c0] = v0;
                        if (c1 < out_limit) a.dst[row_abs * a.ld_dst + c1] = v1;
                    }
                } else {
                    const int64_t orow = a.dst_ids ? a.dst_ids[row_abs] : row_abs;
                    if (a.dst_f16) {
                        if (c0 < out_limit) a.dst_f16[orow * a.ld_dst + c0] = __half_as_ushort(__float2half_rn(g0));
                        if (c1 < out_limit) a.dst_f16[orow * a.ld_dst + c1] = __half_as_ushort(__float2half_rn(g1));
                    } else {
                        if (c0 < out_limit) a.dst[orow * a.ld_dst + c0] = g0;
                        if (c1 < out_limit) a.dst[orow * a.ld_dst + c1] = g1;
                    }
                }
            }
        }
    }
}

}  // namespace
}  // namespace basalt::prefill::fp4

#endif  // BASALT_TURING
