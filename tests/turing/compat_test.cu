// tests/turing/compat_test.cu - Turing (sm_75) compatibility unit tests executed on RTX 2060.
//
// Verifies:
//   - native ldmatrix.sync.aligned.m8n8.{x2,x4,x4.trans}.shared.b16
//   - native movmatrix.sync.aligned.m8n8.trans.b16
//   - mma_16816_s32_s8 (2x m8n8k16) and mma_16832_s32_s8 (4x m8n8k16) vs exact CPU reference
//   - mma_16816_f32_f16 (2x m16n8k8) and mma_f16::mma16816h vs CPU reference
//   - mma_16816_f32_bf16 vs CPU reference (including saturation above FP16 max)
//   - synchronous cp_async_{4,8,16,16_z} and ptx::cp_async_* wrappers
//   - exhaustive E2M1x2 -> f16x2, E4M3x2 -> f16x2, i8x2_to_h2
//   - BF16 <-> f32, RNA TF32, mma_f16::e4m3x2_to_h2{,_f32scale}
//   - warp __reduce_{add,max,min,or,and}_sync on full and partial masks
#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/ptx_async.cuh"
#include "turing/turing_compat.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace tc = basalt::turing;
namespace ptx = basalt::kernels::ptx;
namespace mf = basalt::kernels::mma_f16;

namespace {

int g_failures = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void report(const char* name, int bad, int total) {
    if (bad == 0) {
        std::printf("[PASS] %-42s (%d checks)\n", name, total);
    } else {
        std::printf("[FAIL] %-42s (%d/%d bad)\n", name, bad, total);
        g_failures += bad;
    }
}

// ---- Host IEEE helpers --------------------------------------------------------------------------------------------
float half_bits_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int shift = 0;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0) { mm <<= 1; ++shift; }
            mm &= 0x3ffu;
            const uint32_t fe = 127 - 15 - shift + 1;
            f = s | (fe << 23) | (mm << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t f32_to_half_bits_rn(float x) {
    uint32_t f;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t s = (f >> 16) & 0x8000u;
    const int e = (int) ((f >> 23) & 0xffu) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (((f >> 23) & 0xffu) == 0xffu) {
        return (uint16_t) (s | 0x7c00u | (m ? 0x0200u : 0u));
    }
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint16_t) (s | q);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t q = m >> 13;
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            const int ne = e + 1;
            if (ne >= 31) return (uint16_t) (s | 0x7c00u);
            return (uint16_t) (s | ((uint32_t) ne << 10));
        }
    }
    return (uint16_t) (s | ((uint32_t) e << 10) | q);
}

uint16_t f32_to_bf16_bits_rn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float e2m1_ref(uint32_t n) {
    static constexpr float kLut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = kLut[n & 7u];
    return (n & 8u) ? -v : v;
}

bool e4m3_is_nan(uint32_t b) { return (b & 0x7fu) == 0x7fu; }

float e4m3_ref(uint32_t b) {
    const float sign = (b & 0x80u) ? -1.f : 1.f;
    const int e = (int) ((b >> 3) & 0xfu);
    const int m = (int) (b & 0x7u);
    if (e == 0xf && m == 0x7) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return sign * std::ldexp((float) m, -9);
    return sign * std::ldexp(1.f + (float) m / 8.f, e - 7);
}

uint32_t rna_tf32_ref(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;
    return (u + 0x1000u) & 0xffffe000u;
}

// ---- Kernels ------------------------------------------------------------------------------------------------------

__global__ void test_ldmatrix_kernel(
    const uint16_t* in_x4, uint32_t* out_x2, uint32_t* out_x4, uint32_t* out_x4t) {
    __shared__ __align__(16) uint16_t smem[4][64];
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) {
        reinterpret_cast<uint16_t*>(smem)[i] = in_x4[i];
    }
    __syncthreads();

    // Address for matrix m = lane / 8, row r = lane % 8 (each row is 8 uint16_t = 16 bytes)
    const int m = lane / 8;
    const int r = lane % 8;
    const uint32_t addr = tc::smem_u32(&smem[m][r * 8]);

    uint32_t r2[2] = {};
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r2[0]), "=r"(r2[1])
                 : "r"(addr));
    out_x2[lane * 2 + 0] = r2[0];
    out_x2[lane * 2 + 1] = r2[1];

    uint32_t r4[4] = {};
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r4[0]), "=r"(r4[1]), "=r"(r4[2]), "=r"(r4[3])
                 : "r"(addr));
    for (int k = 0; k < 4; ++k) out_x4[lane * 4 + k] = r4[k];

    uint32_t r4t[4] = {};
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r4t[0]), "=r"(r4t[1]), "=r"(r4t[2]), "=r"(r4t[3])
                 : "r"(addr));
    for (int k = 0; k < 4; ++k) out_x4t[lane * 4 + k] = r4t[k];
}

__global__ void test_movmatrix_kernel(const uint32_t* in, uint32_t* out) {
    const int lane = threadIdx.x;
    const uint32_t a = in[lane];
    uint32_t d = 0;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
    out[lane] = d;
}

__global__ void test_mma_s8_16816_kernel(
    const int8_t* A, const int8_t* B, const int* C, int* D_out, int* D_inplace) {
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    int a[2];
    std::memcpy(&a[0], A + g * 16 + t * 4, 4);
    std::memcpy(&a[1], A + (g + 8) * 16 + t * 4, 4);
    int b0 = 0;
    std::memcpy(&b0, B + g * 16 + t * 4, 4);  // B is column-major [K=16, N=8] -> col g at offset g*16
    int c[4] = {
        C[g * 8 + 2 * t],
        C[g * 8 + 2 * t + 1],
        C[(g + 8) * 8 + 2 * t],
        C[(g + 8) * 8 + 2 * t + 1],
    };
    int d[4];
    tc::mma_16816_s32_s8(d, a, b0, c);
    D_out[g * 8 + 2 * t] = d[0];
    D_out[g * 8 + 2 * t + 1] = d[1];
    D_out[(g + 8) * 8 + 2 * t] = d[2];
    D_out[(g + 8) * 8 + 2 * t + 1] = d[3];

    tc::mma_16816_s32_s8(c, a, b0);
    D_inplace[g * 8 + 2 * t] = c[0];
    D_inplace[g * 8 + 2 * t + 1] = c[1];
    D_inplace[(g + 8) * 8 + 2 * t] = c[2];
    D_inplace[(g + 8) * 8 + 2 * t + 1] = c[3];
}

__global__ void test_mma_s8_16832_kernel(
    const int8_t* A, const int8_t* B, const int* C, int* D_out, int* D_inplace) {
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    int a[4];
    std::memcpy(&a[0], A + g * 32 + t * 4, 4);
    std::memcpy(&a[1], A + (g + 8) * 32 + t * 4, 4);
    std::memcpy(&a[2], A + g * 32 + t * 4 + 16, 4);
    std::memcpy(&a[3], A + (g + 8) * 32 + t * 4 + 16, 4);
    int b[2];
    std::memcpy(&b[0], B + g * 32 + t * 4, 4);
    std::memcpy(&b[1], B + g * 32 + t * 4 + 16, 4);
    int c[4] = {
        C[g * 8 + 2 * t],
        C[g * 8 + 2 * t + 1],
        C[(g + 8) * 8 + 2 * t],
        C[(g + 8) * 8 + 2 * t + 1],
    };
    int d[4];
    tc::mma_16832_s32_s8(d, a, b, c);
    D_out[g * 8 + 2 * t] = d[0];
    D_out[g * 8 + 2 * t + 1] = d[1];
    D_out[(g + 8) * 8 + 2 * t] = d[2];
    D_out[(g + 8) * 8 + 2 * t + 1] = d[3];

    tc::mma_16832_s32_s8(c, a, b);
    D_inplace[g * 8 + 2 * t] = c[0];
    D_inplace[g * 8 + 2 * t + 1] = c[1];
    D_inplace[(g + 8) * 8 + 2 * t] = c[2];
    D_inplace[(g + 8) * 8 + 2 * t + 1] = c[3];
}

__global__ void test_mma_f16_16816_kernel(
    const uint16_t* A, const uint16_t* B, const float* C, float* D_tc, float* D_mf) {
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint32_t a[4];
    std::memcpy(&a[0], A + g * 16 + 2 * t, 4);
    std::memcpy(&a[1], A + (g + 8) * 16 + 2 * t, 4);
    std::memcpy(&a[2], A + g * 16 + 2 * t + 8, 4);
    std::memcpy(&a[3], A + (g + 8) * 16 + 2 * t + 8, 4);
    uint32_t b0, b1;
    std::memcpy(&b0, B + g * 16 + 2 * t, 4);
    std::memcpy(&b1, B + g * 16 + 2 * t + 8, 4);
    float c0[4] = {
        C[g * 8 + 2 * t],
        C[g * 8 + 2 * t + 1],
        C[(g + 8) * 8 + 2 * t],
        C[(g + 8) * 8 + 2 * t + 1],
    };
    float c1[4] = {c0[0], c0[1], c0[2], c0[3]};
    float d[4];
    tc::mma_16816_f32_f16(d, a, b0, b1, c0);
    D_tc[g * 8 + 2 * t] = d[0];
    D_tc[g * 8 + 2 * t + 1] = d[1];
    D_tc[(g + 8) * 8 + 2 * t] = d[2];
    D_tc[(g + 8) * 8 + 2 * t + 1] = d[3];

    mf::mma16816h(c1, a, b0, b1);
    D_mf[g * 8 + 2 * t] = c1[0];
    D_mf[g * 8 + 2 * t + 1] = c1[1];
    D_mf[(g + 8) * 8 + 2 * t] = c1[2];
    D_mf[(g + 8) * 8 + 2 * t + 1] = c1[3];
}

__global__ void test_mma_bf16_16816_kernel(
    const uint16_t* A, const uint16_t* B, const float* C, float* D) {
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint32_t a[4];
    std::memcpy(&a[0], A + g * 16 + 2 * t, 4);
    std::memcpy(&a[1], A + (g + 8) * 16 + 2 * t, 4);
    std::memcpy(&a[2], A + g * 16 + 2 * t + 8, 4);
    std::memcpy(&a[3], A + (g + 8) * 16 + 2 * t + 8, 4);
    uint32_t b0, b1;
    std::memcpy(&b0, B + g * 16 + 2 * t, 4);
    std::memcpy(&b1, B + g * 16 + 2 * t + 8, 4);
    float c[4] = {
        C[g * 8 + 2 * t],
        C[g * 8 + 2 * t + 1],
        C[(g + 8) * 8 + 2 * t],
        C[(g + 8) * 8 + 2 * t + 1],
    };
    float d[4];
    tc::mma_16816_f32_bf16(d, a, b0, b1, c);
    D[g * 8 + 2 * t] = d[0];
    D[g * 8 + 2 * t + 1] = d[1];
    D[(g + 8) * 8 + 2 * t] = d[2];
    D[(g + 8) * 8 + 2 * t + 1] = d[3];
}

__global__ void test_cp_async_kernel(const uint8_t* src, uint8_t* out) {
    __shared__ __align__(16) uint8_t smem[512];
    const int tid = threadIdx.x;
    // 0..127: cp_async_16 (8 threads x 16)
    if (tid < 8) ptx::cp_async_ca_16(smem + tid * 16, src + tid * 16);
    // 128..191: cp_async_cg_16 (4 threads x 16)
    if (tid >= 8 && tid < 12) ptx::cp_async_cg_16(smem + 128 + (tid - 8) * 16, src + 128 + (tid - 8) * 16);
    // 192..255: cp_async_ca_8 (8 threads x 8)
    if (tid >= 12 && tid < 20) ptx::cp_async_ca_8(smem + 192 + (tid - 12) * 8, src + 192 + (tid - 12) * 8);
    // 256..287: cp_async_ca_4 (8 threads x 4)
    if (tid >= 20 && tid < 28) ptx::cp_async_ca_4(smem + 256 + (tid - 20) * 4, src + 256 + (tid - 20) * 4);
    ptx::cp_async_commit();
    ptx::cp_async_wait<0>();
    __syncthreads();
    // 288..479: partial zero-fill cp_async_16_z with src_bytes = 0, 1, 5, 11, 16, ...
    if (tid < 12) {
        static constexpr int kSb[12] = {0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 15, 16};
        tc::cp_async_16_z(smem + 288 + tid * 16, src + 288 + tid * 16, kSb[tid]);
    }
    tc::cp_async_commit();
    tc::cp_async_wait_all();
    __syncthreads();
    for (int i = tid; i < 480; i += 32) out[i] = smem[i];
}

__global__ void test_cvt_e2m1_kernel(uint32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256) out[i] = tc::cvt_rn_f16x2_e2m1x2((uint32_t) i);
}

__global__ void test_cvt_e4m3_kernel(uint32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) out[i] = tc::cvt_rn_f16x2_e4m3x2((uint32_t) i);
}

__global__ void test_cvt_i8_kernel(uint32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) out[i] = tc::i8x2_to_h2((uint32_t) i);
}

__global__ void test_cvt_misc_kernel(
    const float* f_hi, const float* f_lo, const uint32_t* bf_pairs,
    const uint32_t* e4_codes, const float* e4_scales, int n,
    uint32_t* out_bf, uint32_t* out_bf_bits, uint32_t* out_bf_to_h2,
    uint32_t* out_mf_bf_to_h2, uint32_t* out_tf32,
    uint32_t* out_e4_hscale, uint32_t* out_e4_fscale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float hi = f_hi[i];
    const float lo = f_lo[i];
    out_bf[i] = tc::cvt_rn_bf16x2_f32(hi, lo);
    out_bf_bits[i] = tc::cvt_rn_bf16x2_f32(__float_as_uint(hi), __float_as_uint(lo));
    out_bf_to_h2[i] = tc::bf16x2_to_f16x2_clamped(bf_pairs[i]);
    out_mf_bf_to_h2[i] = mf::bf2_to_h2(bf_pairs[i]);
    out_tf32[i] = tc::cvt_rna_tf32_f32(lo);
    const float sc = e4_scales[i];
    out_e4_hscale[i] = mf::e4m3x2_to_h2(e4_codes[i], __float2half2_rn(sc));
    out_e4_fscale[i] = mf::e4m3x2_to_h2_f32scale(e4_codes[i], sc);
}

__global__ void test_reduce_kernel(
    const int* in_s, const unsigned* in_u, const unsigned* masks, int n_masks,
    int* out_s, unsigned* out_u) {
    const int lane = threadIdx.x;
    const int vs = in_s[lane];
    const unsigned vu = in_u[lane];
    for (int m = 0; m < n_masks; ++m) {
        const unsigned mask = masks[m];
        if ((mask >> lane) & 1u) {
            const int base_s = (m * 32 + lane) * 5;
            out_s[base_s + 0] = __reduce_add_sync(mask, vs);
            out_s[base_s + 1] = __reduce_max_sync(mask, vs);
            out_s[base_s + 2] = __reduce_min_sync(mask, vs);
            out_s[base_s + 3] = __reduce_or_sync(mask, vs);
            out_s[base_s + 4] = __reduce_and_sync(mask, vs);

            const int base_u = (m * 32 + lane) * 5;
            out_u[base_u + 0] = __reduce_add_sync(mask, vu);
            out_u[base_u + 1] = __reduce_max_sync(mask, vu);
            out_u[base_u + 2] = __reduce_min_sync(mask, vu);
            out_u[base_u + 3] = __reduce_or_sync(mask, vu);
            out_u[base_u + 4] = __reduce_and_sync(mask, vu);
        }
    }
}

// ---- Test drivers -------------------------------------------------------------------------------------------------

void run_ldmatrix_test(std::mt19937& rng) {
    std::vector<uint16_t> h_in(256);
    for (auto& v : h_in) v = (uint16_t) (rng() & 0xffffu);
    uint16_t* d_in = nullptr;
    uint32_t *d_x2 = nullptr, *d_x4 = nullptr, *d_x4t = nullptr;
    check_cuda(cudaMalloc(&d_in, 256 * sizeof(uint16_t)), "malloc d_in");
    check_cuda(cudaMalloc(&d_x2, 64 * sizeof(uint32_t)), "malloc d_x2");
    check_cuda(cudaMalloc(&d_x4, 128 * sizeof(uint32_t)), "malloc d_x4");
    check_cuda(cudaMalloc(&d_x4t, 128 * sizeof(uint32_t)), "malloc d_x4t");
    check_cuda(cudaMemcpy(d_in, h_in.data(), 256 * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D ldmatrix");
    test_ldmatrix_kernel<<<1, 32>>>(d_in, d_x2, d_x4, d_x4t);
    check_cuda(cudaDeviceSynchronize(), "sync ldmatrix");

    std::vector<uint32_t> h_x2(64), h_x4(128), h_x4t(128);
    check_cuda(cudaMemcpy(h_x2.data(), d_x2, 64 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H x2");
    check_cuda(cudaMemcpy(h_x4.data(), d_x4, 128 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H x4");
    check_cuda(cudaMemcpy(h_x4t.data(), d_x4t, 128 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H x4t");

    int bad_x2 = 0, bad_x4 = 0, bad_x4t = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int r = lane / 4;
        const int c = 2 * (lane % 4);
        for (int m = 0; m < 2; ++m) {
            const uint32_t exp = (uint32_t) h_in[m * 64 + r * 8 + c] |
                                 ((uint32_t) h_in[m * 64 + r * 8 + c + 1] << 16);
            if (h_x2[lane * 2 + m] != exp) ++bad_x2;
        }
        for (int m = 0; m < 4; ++m) {
            const uint32_t exp = (uint32_t) h_in[m * 64 + r * 8 + c] |
                                 ((uint32_t) h_in[m * 64 + r * 8 + c + 1] << 16);
            if (h_x4[lane * 4 + m] != exp) ++bad_x4;
            const uint32_t expt = (uint32_t) h_in[m * 64 + c * 8 + r] |
                                  ((uint32_t) h_in[m * 64 + (c + 1) * 8 + r] << 16);
            if (h_x4t[lane * 4 + m] != expt) ++bad_x4t;
        }
    }
    report("ldmatrix.sync.aligned.m8n8.x2.b16", bad_x2, 64);
    report("ldmatrix.sync.aligned.m8n8.x4.b16", bad_x4, 128);
    report("ldmatrix.sync.aligned.m8n8.x4.trans.b16", bad_x4t, 128);
    cudaFree(d_in);
    cudaFree(d_x2);
    cudaFree(d_x4);
    cudaFree(d_x4t);
}

void run_movmatrix_test(std::mt19937& rng) {
    std::vector<uint16_t> M(64);
    for (auto& v : M) v = (uint16_t) (rng() & 0xffffu);
    std::vector<uint32_t> h_in(32), h_out(32);
    for (int lane = 0; lane < 32; ++lane) {
        const int r = lane / 4, c = 2 * (lane % 4);
        h_in[lane] = (uint32_t) M[r * 8 + c] | ((uint32_t) M[r * 8 + c + 1] << 16);
    }
    uint32_t *d_in = nullptr, *d_out = nullptr;
    check_cuda(cudaMalloc(&d_in, 32 * sizeof(uint32_t)), "malloc mov in");
    check_cuda(cudaMalloc(&d_out, 32 * sizeof(uint32_t)), "malloc mov out");
    check_cuda(cudaMemcpy(d_in, h_in.data(), 32 * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D mov");
    test_movmatrix_kernel<<<1, 32>>>(d_in, d_out);
    check_cuda(cudaDeviceSynchronize(), "sync mov");
    check_cuda(cudaMemcpy(h_out.data(), d_out, 32 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H mov");

    int bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int r = lane / 4, c = 2 * (lane % 4);
        const uint32_t exp = (uint32_t) M[c * 8 + r] | ((uint32_t) M[(c + 1) * 8 + r] << 16);
        if (h_out[lane] != exp) ++bad;
    }
    report("movmatrix.sync.aligned.m8n8.trans.b16", bad, 32);
    cudaFree(d_in);
    cudaFree(d_out);
}

void run_mma_s8_test(std::mt19937& rng) {
    constexpr int kTrials = 16;
    std::uniform_int_distribution<int> s8_dist(-128, 127);
    std::uniform_int_distribution<int> c_dist(-100000, 100000);

    // m16n8k16
    int8_t *dA16 = nullptr, *dB16 = nullptr;
    int *dC = nullptr, *dD1 = nullptr, *dD2 = nullptr;
    check_cuda(cudaMalloc(&dA16, 16 * 16), "dA16");
    check_cuda(cudaMalloc(&dB16, 16 * 8), "dB16");
    check_cuda(cudaMalloc(&dC, 16 * 8 * sizeof(int)), "dC");
    check_cuda(cudaMalloc(&dD1, 16 * 8 * sizeof(int)), "dD1");
    check_cuda(cudaMalloc(&dD2, 16 * 8 * sizeof(int)), "dD2");
    int bad16 = 0;
    for (int tr = 0; tr < kTrials; ++tr) {
        std::vector<int8_t> A(16 * 16), B(16 * 8);
        std::vector<int> C(16 * 8), D1(16 * 8), D2(16 * 8);
        for (auto& v : A) v = (int8_t) s8_dist(rng);
        for (auto& v : B) v = (int8_t) s8_dist(rng);
        for (auto& v : C) v = c_dist(rng);
        check_cuda(cudaMemcpy(dA16, A.data(), A.size(), cudaMemcpyHostToDevice), "H2D A16");
        check_cuda(cudaMemcpy(dB16, B.data(), B.size(), cudaMemcpyHostToDevice), "H2D B16");
        check_cuda(cudaMemcpy(dC, C.data(), C.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D C");
        test_mma_s8_16816_kernel<<<1, 32>>>(dA16, dB16, dC, dD1, dD2);
        check_cuda(cudaDeviceSynchronize(), "sync mma s8 16816");
        check_cuda(cudaMemcpy(D1.data(), dD1, D1.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H D1");
        check_cuda(cudaMemcpy(D2.data(), dD2, D2.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H D2");
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) {
                int acc = C[i * 8 + j];
                for (int k = 0; k < 16; ++k) acc += (int) A[i * 16 + k] * (int) B[j * 16 + k];
                if (D1[i * 8 + j] != acc || D2[i * 8 + j] != acc) ++bad16;
            }
        }
    }
    report("mma_16816_s32_s8 (2x m8n8k16)", bad16, kTrials * 128);
    cudaFree(dA16);
    cudaFree(dB16);

    // m16n8k32
    int8_t *dA32 = nullptr, *dB32 = nullptr;
    check_cuda(cudaMalloc(&dA32, 16 * 32), "dA32");
    check_cuda(cudaMalloc(&dB32, 32 * 8), "dB32");
    int bad32 = 0;
    for (int tr = 0; tr < kTrials; ++tr) {
        std::vector<int8_t> A(16 * 32), B(32 * 8);
        std::vector<int> C(16 * 8), D1(16 * 8), D2(16 * 8);
        for (auto& v : A) v = (int8_t) s8_dist(rng);
        for (auto& v : B) v = (int8_t) s8_dist(rng);
        for (auto& v : C) v = c_dist(rng);
        check_cuda(cudaMemcpy(dA32, A.data(), A.size(), cudaMemcpyHostToDevice), "H2D A32");
        check_cuda(cudaMemcpy(dB32, B.data(), B.size(), cudaMemcpyHostToDevice), "H2D B32");
        check_cuda(cudaMemcpy(dC, C.data(), C.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D C");
        test_mma_s8_16832_kernel<<<1, 32>>>(dA32, dB32, dC, dD1, dD2);
        check_cuda(cudaDeviceSynchronize(), "sync mma s8 16832");
        check_cuda(cudaMemcpy(D1.data(), dD1, D1.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H D1");
        check_cuda(cudaMemcpy(D2.data(), dD2, D2.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H D2");
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) {
                int acc = C[i * 8 + j];
                for (int k = 0; k < 32; ++k) acc += (int) A[i * 32 + k] * (int) B[j * 32 + k];
                if (D1[i * 8 + j] != acc || D2[i * 8 + j] != acc) ++bad32;
            }
        }
    }
    report("mma_16832_s32_s8 (4x m8n8k16)", bad32, kTrials * 128);
    cudaFree(dA32);
    cudaFree(dB32);
    cudaFree(dC);
    cudaFree(dD1);
    cudaFree(dD2);
}

void run_mma_f16_bf16_test(std::mt19937& rng) {
    constexpr int kTrials = 16;
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    uint16_t *dA = nullptr, *dB = nullptr;
    float *dC = nullptr, *dD1 = nullptr, *dD2 = nullptr;
    check_cuda(cudaMalloc(&dA, 16 * 16 * sizeof(uint16_t)), "dA f16");
    check_cuda(cudaMalloc(&dB, 16 * 8 * sizeof(uint16_t)), "dB f16");
    check_cuda(cudaMalloc(&dC, 16 * 8 * sizeof(float)), "dC f32");
    check_cuda(cudaMalloc(&dD1, 16 * 8 * sizeof(float)), "dD1 f32");
    check_cuda(cudaMalloc(&dD2, 16 * 8 * sizeof(float)), "dD2 f32");

    int bad_f16 = 0;
    float max_err_f16 = 0.0f;
    for (int tr = 0; tr < kTrials; ++tr) {
        std::vector<uint16_t> A(16 * 16), B(16 * 8);
        std::vector<float> C(16 * 8), D1(16 * 8), D2(16 * 8);
        for (auto& v : A) v = f32_to_half_bits_rn(dist(rng));
        for (auto& v : B) v = f32_to_half_bits_rn(dist(rng));
        for (auto& v : C) v = dist(rng);
        check_cuda(cudaMemcpy(dA, A.data(), A.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D A f16");
        check_cuda(cudaMemcpy(dB, B.data(), B.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D B f16");
        check_cuda(cudaMemcpy(dC, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C f32");
        test_mma_f16_16816_kernel<<<1, 32>>>(dA, dB, dC, dD1, dD2);
        check_cuda(cudaDeviceSynchronize(), "sync mma f16");
        check_cuda(cudaMemcpy(D1.data(), dD1, D1.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H D1");
        check_cuda(cudaMemcpy(D2.data(), dD2, D2.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H D2");
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) {
                double acc = C[i * 8 + j];
                for (int k = 0; k < 16; ++k)
                    acc += (double) half_bits_to_f32(A[i * 16 + k]) * (double) half_bits_to_f32(B[j * 16 + k]);
                const float e1 = std::fabs(D1[i * 8 + j] - (float) acc);
                const float e2 = std::fabs(D2[i * 8 + j] - (float) acc);
                max_err_f16 = std::fmax(max_err_f16, std::fmax(e1, e2));
                if (e1 > 1e-4f || e2 > 1e-4f || D1[i * 8 + j] != D2[i * 8 + j]) ++bad_f16;
            }
        }
    }
    report("mma_16816_f32_f16 + mma16816h", bad_f16, kTrials * 128);
    std::printf("       max abs error = %.3e\n", max_err_f16);

    int bad_bf16 = 0;
    float max_err_bf16 = 0.0f;
    for (int tr = 0; tr < kTrials; ++tr) {
        std::vector<uint16_t> A(16 * 16), B(16 * 8);
        std::vector<float> C(16 * 8), D(16 * 8);
        for (auto& v : A) v = f32_to_bf16_bits_rn(dist(rng));
        for (auto& v : B) v = f32_to_bf16_bits_rn(dist(rng));
        for (auto& v : C) v = dist(rng);
        check_cuda(cudaMemcpy(dA, A.data(), A.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D A bf16");
        check_cuda(cudaMemcpy(dB, B.data(), B.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D B bf16");
        check_cuda(cudaMemcpy(dC, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C f32");
        test_mma_bf16_16816_kernel<<<1, 32>>>(dA, dB, dC, dD1);
        check_cuda(cudaDeviceSynchronize(), "sync mma bf16");
        check_cuda(cudaMemcpy(D.data(), dD1, D.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H D bf16");
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) {
                double acc = C[i * 8 + j];
                for (int k = 0; k < 16; ++k)
                    acc += (double) bf16_bits_to_f32(A[i * 16 + k]) * (double) bf16_bits_to_f32(B[j * 16 + k]);
                const float err = std::fabs(D[i * 8 + j] - (float) acc);
                max_err_bf16 = std::fmax(max_err_bf16, err);
                if (err > 1e-2f) ++bad_bf16;
            }
        }
    }
    report("mma_16816_f32_bf16 (clamped f16 path)", bad_bf16, kTrials * 128);
    std::printf("       max abs error = %.3e\n", max_err_bf16);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaFree(dD1);
    cudaFree(dD2);
}

void run_cp_async_test(std::mt19937& rng) {
    std::vector<uint8_t> h_src(480), h_out(480, 0xaa);
    for (auto& b : h_src) b = (uint8_t) (rng() & 0xffu);
    uint8_t *d_src = nullptr, *d_out = nullptr;
    check_cuda(cudaMalloc(&d_src, 480), "d_src cp");
    check_cuda(cudaMalloc(&d_out, 480), "d_out cp");
    check_cuda(cudaMemcpy(d_src, h_src.data(), 480, cudaMemcpyHostToDevice), "H2D cp");
    test_cp_async_kernel<<<1, 32>>>(d_src, d_out);
    check_cuda(cudaDeviceSynchronize(), "sync cp");
    check_cuda(cudaMemcpy(h_out.data(), d_out, 480, cudaMemcpyDeviceToHost), "D2H cp");

    int bad = 0;
    for (int i = 0; i < 288; ++i) {
        if (h_out[i] != h_src[i]) ++bad;
    }
    static constexpr int kSb[12] = {0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 15, 16};
    for (int t = 0; t < 12; ++t) {
        for (int b = 0; b < 16; ++b) {
            const uint8_t exp = (b < kSb[t]) ? h_src[288 + t * 16 + b] : 0u;
            if (h_out[288 + t * 16 + b] != exp) ++bad;
        }
    }
    report("cp_async_{4,8,16,16_z} sync copies", bad, 480);
    cudaFree(d_src);
    cudaFree(d_out);
}

void run_conversions_test() {
    // 1. Exhaustive E2M1x2 -> f16x2 (all 256 byte values)
    uint32_t* d_e2 = nullptr;
    std::vector<uint32_t> h_e2(256);
    check_cuda(cudaMalloc(&d_e2, 256 * sizeof(uint32_t)), "d_e2");
    test_cvt_e2m1_kernel<<<1, 256>>>(d_e2);
    check_cuda(cudaDeviceSynchronize(), "sync e2m1");
    check_cuda(cudaMemcpy(h_e2.data(), d_e2, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H e2m1");
    int bad_e2 = 0;
    for (uint32_t i = 0; i < 256; ++i) {
        const uint16_t exp_lo = f32_to_half_bits_rn(e2m1_ref(i & 0xfu));
        const uint16_t exp_hi = f32_to_half_bits_rn(e2m1_ref((i >> 4) & 0xfu));
        const uint32_t exp = (uint32_t) exp_lo | ((uint32_t) exp_hi << 16);
        if (h_e2[i] != exp) ++bad_e2;
    }
    report("cvt_rn_f16x2_e2m1x2 (exhaustive)", bad_e2, 256);
    cudaFree(d_e2);

    // 2. Exhaustive E4M3x2 -> f16x2 (all 65536 uint16_t values)
    uint32_t* d_e4 = nullptr;
    std::vector<uint32_t> h_e4(65536);
    check_cuda(cudaMalloc(&d_e4, 65536 * sizeof(uint32_t)), "d_e4");
    test_cvt_e4m3_kernel<<<256, 256>>>(d_e4);
    check_cuda(cudaDeviceSynchronize(), "sync e4m3");
    check_cuda(cudaMemcpy(h_e4.data(), d_e4, 65536 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H e4m3");
    int bad_e4 = 0;
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint32_t blo = i & 0xffu, bhi = (i >> 8) & 0xffu;
        const uint16_t glo = (uint16_t) (h_e4[i] & 0xffffu);
        const uint16_t ghi = (uint16_t) (h_e4[i] >> 16);
        const bool lo_ok = e4m3_is_nan(blo) ? std::isnan(half_bits_to_f32(glo))
                                            : (glo == f32_to_half_bits_rn(e4m3_ref(blo)));
        const bool hi_ok = e4m3_is_nan(bhi) ? std::isnan(half_bits_to_f32(ghi))
                                            : (ghi == f32_to_half_bits_rn(e4m3_ref(bhi)));
        if (!lo_ok || !hi_ok) ++bad_e4;
    }
    report("cvt_rn_f16x2_e4m3x2 (exhaustive 65536)", bad_e4, 65536);
    cudaFree(d_e4);

    // 3. Exhaustive i8x2_to_h2 (all 65536 pairs)
    uint32_t* d_i8 = nullptr;
    std::vector<uint32_t> h_i8(65536);
    check_cuda(cudaMalloc(&d_i8, 65536 * sizeof(uint32_t)), "d_i8");
    test_cvt_i8_kernel<<<256, 256>>>(d_i8);
    check_cuda(cudaDeviceSynchronize(), "sync i8");
    check_cuda(cudaMemcpy(h_i8.data(), d_i8, 65536 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H i8");
    int bad_i8 = 0;
    for (uint32_t i = 0; i < 65536; ++i) {
        const float vlo = (float) (int8_t) (i & 0xffu);
        const float vhi = (float) (int8_t) ((i >> 8) & 0xffu);
        const uint32_t exp = (uint32_t) f32_to_half_bits_rn(vlo) |
                             ((uint32_t) f32_to_half_bits_rn(vhi) << 16);
        if (h_i8[i] != exp) ++bad_i8;
    }
    report("i8x2_to_h2 (exhaustive 65536)", bad_i8, 65536);
    cudaFree(d_i8);

    // 4. Misc: BF16 <-> f32, RNA TF32, mma_f16 e4m3x2 helpers
    auto f32_from_bits = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    const std::vector<float> vals = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.14159265f, -123.456f, 65504.0f, -65504.0f,
        100000.0f, -100000.0f, 1e-6f, 1e-38f, 1e-40f,
        f32_from_bits(0x3f808000u),  // BF16 exact tie (even)
        f32_from_bits(0x3f818000u),  // BF16 exact tie (odd)
        f32_from_bits(0x3f801000u),  // TF32 exact tie (even)
        f32_from_bits(0x3f803000u),  // TF32 exact tie (odd)
        f32_from_bits(0xbf801000u),  // negative TF32 exact tie
        f32_from_bits(0x7f800000u),  // +Inf
        f32_from_bits(0xff800000u),  // -Inf
        f32_from_bits(0x7fc00000u),  // NaN
        f32_from_bits(0x7f7fffffu),  // FLT_MAX
        f32_from_bits(0x00800000u),  // FLT_MIN
    };
    const int n = (int) vals.size();
    std::vector<float> f_hi(n), f_lo(n), e4_scales(n);
    std::vector<uint32_t> bf_pairs(n), e4_codes(n);
    for (int i = 0; i < n; ++i) {
        f_lo[i] = vals[i];
        f_hi[i] = vals[(i * 7 + 3) % n];
        bf_pairs[i] = (uint32_t) f32_to_bf16_bits_rn(f_lo[i]) |
                      ((uint32_t) f32_to_bf16_bits_rn(f_hi[i]) << 16);
        e4_codes[i] = (uint32_t) ((i * 11) & 0x7eu) | ((uint32_t) (((i * 13 + 5) & 0x7eu) | 0x80u) << 8);
        e4_scales[i] = (i % 4 == 0) ? 0.5f : (i % 4 == 1) ? 1.0f / 32768.0f : (i % 4 == 2) ? 256.0f : 2.0f;
    }

    float *dfh = nullptr, *dfl = nullptr, *dsc = nullptr;
    uint32_t *dbp = nullptr, *dec = nullptr;
    uint32_t *dobf = nullptr, *dobfb = nullptr, *dobh = nullptr, *dombh = nullptr, *dotf = nullptr;
    uint32_t *doeh = nullptr, *doef = nullptr;
    check_cuda(cudaMalloc(&dfh, n * 4), "dfh");
    check_cuda(cudaMalloc(&dfl, n * 4), "dfl");
    check_cuda(cudaMalloc(&dsc, n * 4), "dsc");
    check_cuda(cudaMalloc(&dbp, n * 4), "dbp");
    check_cuda(cudaMalloc(&dec, n * 4), "dec");
    check_cuda(cudaMalloc(&dobf, n * 4), "dobf");
    check_cuda(cudaMalloc(&dobfb, n * 4), "dobfb");
    check_cuda(cudaMalloc(&dobh, n * 4), "dobh");
    check_cuda(cudaMalloc(&dombh, n * 4), "dombh");
    check_cuda(cudaMalloc(&dotf, n * 4), "dotf");
    check_cuda(cudaMalloc(&doeh, n * 4), "doeh");
    check_cuda(cudaMalloc(&doef, n * 4), "doef");

    check_cuda(cudaMemcpy(dfh, f_hi.data(), n * 4, cudaMemcpyHostToDevice), "H2D fh");
    check_cuda(cudaMemcpy(dfl, f_lo.data(), n * 4, cudaMemcpyHostToDevice), "H2D fl");
    check_cuda(cudaMemcpy(dsc, e4_scales.data(), n * 4, cudaMemcpyHostToDevice), "H2D sc");
    check_cuda(cudaMemcpy(dbp, bf_pairs.data(), n * 4, cudaMemcpyHostToDevice), "H2D bp");
    check_cuda(cudaMemcpy(dec, e4_codes.data(), n * 4, cudaMemcpyHostToDevice), "H2D ec");

    test_cvt_misc_kernel<<<1, 64>>>(dfh, dfl, dbp, dec, dsc, n, dobf, dobfb, dobh, dombh, dotf, doeh, doef);
    check_cuda(cudaDeviceSynchronize(), "sync misc");

    std::vector<uint32_t> hbf(n), hbfb(n), hbh(n), hmbh(n), htf(n), heh(n), hef(n);
    check_cuda(cudaMemcpy(hbf.data(), dobf, n * 4, cudaMemcpyDeviceToHost), "D2H bf");
    check_cuda(cudaMemcpy(hbfb.data(), dobfb, n * 4, cudaMemcpyDeviceToHost), "D2H bfb");
    check_cuda(cudaMemcpy(hbh.data(), dobh, n * 4, cudaMemcpyDeviceToHost), "D2H bh");
    check_cuda(cudaMemcpy(hmbh.data(), dombh, n * 4, cudaMemcpyDeviceToHost), "D2H mbh");
    check_cuda(cudaMemcpy(htf.data(), dotf, n * 4, cudaMemcpyDeviceToHost), "D2H tf");
    check_cuda(cudaMemcpy(heh.data(), doeh, n * 4, cudaMemcpyDeviceToHost), "D2H eh");
    check_cuda(cudaMemcpy(hef.data(), doef, n * 4, cudaMemcpyDeviceToHost), "D2H ef");

    int bad_bf = 0, bad_bh = 0, bad_tf = 0, bad_e4s = 0;
    for (int i = 0; i < n; ++i) {
        const uint16_t exp_lo = f32_to_bf16_bits_rn(f_lo[i]);
        const uint16_t exp_hi = f32_to_bf16_bits_rn(f_hi[i]);
        const bool lo_nan = std::isnan(f_lo[i]), hi_nan = std::isnan(f_hi[i]);
        auto bf_ok = [](uint16_t got, uint16_t exp, bool is_nan) {
            return is_nan ? ((got & 0x7fffu) > 0x7f80u) : (got == exp);
        };
        if (!bf_ok(hbf[i] & 0xffffu, exp_lo, lo_nan) || !bf_ok(hbf[i] >> 16, exp_hi, hi_nan) || hbf[i] != hbfb[i])
            ++bad_bf;

        const float cl_lo = std::fmin(std::fmax(bf16_bits_to_f32(bf_pairs[i] & 0xffffu), -65504.f), 65504.f);
        const float cl_hi = std::fmin(std::fmax(bf16_bits_to_f32(bf_pairs[i] >> 16), -65504.f), 65504.f);
        const uint32_t exp_bh = (uint32_t) f32_to_half_bits_rn(cl_lo) | ((uint32_t) f32_to_half_bits_rn(cl_hi) << 16);
        if (hbh[i] != exp_bh || hmbh[i] != exp_bh) ++bad_bh;

        if (htf[i] != rna_tf32_ref(f_lo[i])) ++bad_tf;

        const float e0 = e4m3_ref(e4_codes[i] & 0xffu);
        const float e1 = e4m3_ref((e4_codes[i] >> 8) & 0xffu);
        const float sc = e4_scales[i];
        const float sf0 = std::fmin(std::fmax(e0 * sc, -65504.f), 65504.f);
        const float sf1 = std::fmin(std::fmax(e1 * sc, -65504.f), 65504.f);
        const uint32_t exp_ef = (uint32_t) f32_to_half_bits_rn(sf0) | ((uint32_t) f32_to_half_bits_rn(sf1) << 16);
        if (hef[i] != exp_ef) ++bad_e4s;
        const float hsc = half_bits_to_f32(f32_to_half_bits_rn(sc));
        const uint32_t exp_eh = (uint32_t) f32_to_half_bits_rn(e0 * hsc) |
                                ((uint32_t) f32_to_half_bits_rn(e1 * hsc) << 16);
        if (heh[i] != exp_eh) ++bad_e4s;
    }
    report("cvt_rn_bf16x2_f32 (float + uint32)", bad_bf, n);
    report("bf16x2_to_f16x2_clamped + mma_f16", bad_bh, n);
    report("cvt_rna_tf32_f32", bad_tf, n);
    report("mma_f16::e4m3x2_to_h2{,_f32scale}", bad_e4s, n * 2);

    cudaFree(dfh); cudaFree(dfl); cudaFree(dsc); cudaFree(dbp); cudaFree(dec);
    cudaFree(dobf); cudaFree(dobfb); cudaFree(dobh); cudaFree(dombh); cudaFree(dotf);
    cudaFree(doeh); cudaFree(doef);
}

void run_reduce_test(std::mt19937& rng) {
    std::vector<int> h_s(32);
    std::vector<unsigned> h_u(32);
    for (int i = 0; i < 32; ++i) {
        h_s[i] = (int) (rng() % 2001) - 1000;
        h_u[i] = rng() & 0x00ffffffu;
    }
    const std::vector<unsigned> masks = {
        0xffffffffu, 0x0000ffffu, 0xffff0000u, 0x55555555u, 0x00010811u, 0x00000004u,
    };
    const int nm = (int) masks.size();
    int *d_s = nullptr, *d_os = nullptr;
    unsigned *d_u = nullptr, *d_m = nullptr, *d_ou = nullptr;
    check_cuda(cudaMalloc(&d_s, 32 * sizeof(int)), "d_s");
    check_cuda(cudaMalloc(&d_u, 32 * sizeof(unsigned)), "d_u");
    check_cuda(cudaMalloc(&d_m, nm * sizeof(unsigned)), "d_m");
    check_cuda(cudaMalloc(&d_os, nm * 32 * 5 * sizeof(int)), "d_os");
    check_cuda(cudaMalloc(&d_ou, nm * 32 * 5 * sizeof(unsigned)), "d_ou");
    check_cuda(cudaMemcpy(d_s, h_s.data(), 32 * sizeof(int), cudaMemcpyHostToDevice), "H2D s");
    check_cuda(cudaMemcpy(d_u, h_u.data(), 32 * sizeof(unsigned), cudaMemcpyHostToDevice), "H2D u");
    check_cuda(cudaMemcpy(d_m, masks.data(), nm * sizeof(unsigned), cudaMemcpyHostToDevice), "H2D m");

    test_reduce_kernel<<<1, 32>>>(d_s, d_u, d_m, nm, d_os, d_ou);
    check_cuda(cudaDeviceSynchronize(), "sync reduce");

    std::vector<int> h_os(nm * 32 * 5);
    std::vector<unsigned> h_ou(nm * 32 * 5);
    check_cuda(cudaMemcpy(h_os.data(), d_os, h_os.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H os");
    check_cuda(cudaMemcpy(h_ou.data(), d_ou, h_ou.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "D2H ou");

    int bad = 0, total = 0;
    for (int m = 0; m < nm; ++m) {
        const unsigned mask = masks[m];
        bool first = true;
        int es_add = 0, es_max = 0, es_min = 0, es_or = 0, es_and = 0;
        unsigned eu_add = 0, eu_max = 0, eu_min = 0, eu_or = 0, eu_and = 0;
        for (int l = 0; l < 32; ++l) {
            if (!((mask >> l) & 1u)) continue;
            if (first) {
                es_add = es_max = es_min = es_or = es_and = h_s[l];
                eu_add = eu_max = eu_min = eu_or = eu_and = h_u[l];
                first = false;
            } else {
                es_add += h_s[l];
                es_max = h_s[l] > es_max ? h_s[l] : es_max;
                es_min = h_s[l] < es_min ? h_s[l] : es_min;
                es_or |= h_s[l];
                es_and &= h_s[l];
                eu_add += h_u[l];
                eu_max = h_u[l] > eu_max ? h_u[l] : eu_max;
                eu_min = h_u[l] < eu_min ? h_u[l] : eu_min;
                eu_or |= h_u[l];
                eu_and &= h_u[l];
            }
        }
        for (int l = 0; l < 32; ++l) {
            if (!((mask >> l) & 1u)) continue;
            const int b = (m * 32 + l) * 5;
            if (h_os[b + 0] != es_add || h_os[b + 1] != es_max || h_os[b + 2] != es_min ||
                h_os[b + 3] != es_or || h_os[b + 4] != es_and)
                ++bad;
            if (h_ou[b + 0] != eu_add || h_ou[b + 1] != eu_max || h_ou[b + 2] != eu_min ||
                h_ou[b + 3] != eu_or || h_ou[b + 4] != eu_and)
                ++bad;
            total += 2;
        }
    }
    report("__reduce_{add,max,min,or,and}_sync", bad, total);
    cudaFree(d_s); cudaFree(d_u); cudaFree(d_m); cudaFree(d_os); cudaFree(d_ou);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("turing_compat_test SKIPPED: no CUDA device\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
    int smpbo = 0, reserved_smem = 0;
    check_cuda(cudaDeviceGetAttribute(&smpbo, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), "smpbo");
    check_cuda(cudaDeviceGetAttribute(&reserved_smem, cudaDevAttrReservedSharedMemoryPerBlock, 0), "reserved_smem");
    std::printf("Device: %s (sm_%d%d, %d SMs, smpbo=%d B, reserved_smem=%d B, build=%s)\n",
                p.name, p.major, p.minor, p.multiProcessorCount, smpbo, reserved_smem,
                basalt::core::cuda_cc_name().c_str());

    if (!basalt::core::cuda_cc_is_ours(p.major, p.minor)) {
        std::fprintf(stderr, "Device sm_%d%d does not match build %s\n", p.major, p.minor,
                     basalt::core::cuda_cc_name().c_str());
        return 1;
    }

    std::mt19937 rng(0x75c0de20u);
    run_ldmatrix_test(rng);
    run_movmatrix_test(rng);
    run_mma_s8_test(rng);
    run_mma_f16_bf16_test(rng);
    run_cp_async_test(rng);
    run_conversions_test();
    run_reduce_test(rng);

    if (g_failures != 0) {
        std::fprintf(stderr, "turing_compat_test FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("turing_compat_test PASSED (all checks)\n");
    return 0;
}
