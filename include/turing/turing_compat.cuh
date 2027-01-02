// include/turing/turing_compat.cuh - Turing (sm_75) compatibility primitives for Basalt.
//
// Provides drop-in helpers for sm_80+ instructions missing on sm_75:
//   - synchronous cp.async replacements (16/8/4 bytes, commit, wait)
//   - mma_16816_s32_s8  (2x native m8n8k16.row.col.s32.s8.s8.s32, zero shuffles)
//   - mma_16832_s32_s8  (4x native m8n8k16.row.col.s32.s8.s8.s32, zero shuffles)
//   - mma_16816_f32_f16 (2x native m16n8k8.row.col.f32.f16.f16.f32, zero shuffles)
//   - mma_16816_f32_bf16 (clamped bf16x2->f16x2 + 2x native m16n8k8)
//   - exact bit-trick conversions: E2M1->f16x2, E4M3->f16x2, BF16<->f32, RNA TF32, i8x2->h2
//   - warp __reduce_{add,max,min,or,and}_sync butterfly reductions
//
// ldmatrix and movmatrix are NATIVE on sm_75 and are NOT emulated here.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::turing {

constexpr float kFp16Max = 65504.0f;

#if defined(__CUDACC__)

// ---- shared memory address helper ---------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---- synchronous cp.async replacements (sm_75 has no hardware cp.async) -------------------------------------------
__device__ __forceinline__ void cp_async_4(uint32_t dst_smem, const void* src) {
    const uint32_t v = *reinterpret_cast<const uint32_t*>(src);
    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(dst_smem), "r"(v) : "memory");
}

__device__ __forceinline__ void cp_async_4(void* dst, const void* src) {
    cp_async_4(smem_u32(dst), src);
}

__device__ __forceinline__ void cp_async_8(uint32_t dst_smem, const void* src) {
    const uint2 v = *reinterpret_cast<const uint2*>(src);
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(dst_smem), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void cp_async_8(void* dst, const void* src) {
    cp_async_8(smem_u32(dst), src);
}

__device__ __forceinline__ void cp_async_16(uint32_t dst_smem, const void* src) {
    const uint4 v = *reinterpret_cast<const uint4*>(src);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst_smem), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    cp_async_16(smem_u32(dst), src);
}

__device__ __forceinline__ void cp_async_16_z(uint32_t dst_smem, const void* src, int src_bytes) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (src_bytes >= 16) {
        v = *reinterpret_cast<const uint4*>(src);
    } else if (src_bytes > 0) {
        const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
        alignas(16) uint8_t buf[16] = {};
        for (int i = 0; i < src_bytes; ++i) buf[i] = s[i];
        v = *reinterpret_cast<const uint4*>(buf);
    }
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst_smem), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void cp_async_16_z(void* dst, const void* src, int src_bytes) {
    cp_async_16_z(smem_u32(dst), src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {}

__device__ __forceinline__ void cp_async_wait_all() { __threadfence_block(); }

template <int N = 0>
__device__ __forceinline__ void cp_async_wait_group() {
    (void) N;
    __threadfence_block();
}

// ---- native Turing tensor-core MMA decompositions (zero shuffles) -------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750

// m16n8k16 s8 x s8 -> s32 as 2x native m8n8k16 (exact fragment match with ik_llama.cpp mma_new.cuh)
__device__ __forceinline__ void mma_16816_s32_s8(int (&d)[4], const int (&a)[2], int b0, const int (&c)[4]) {
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a[1]), "r"(b0));
}

__device__ __forceinline__ void mma_16816_s32_s8(int (&d)[4], const int (&a)[2], int b0) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a[1]), "r"(b0));
}

// m16n8k32 s8 x s8 -> s32 as 4x native m8n8k16 (exact fragment match with ik_llama.cpp mma_new.cuh)
__device__ __forceinline__ void mma_16832_s32_s8(int (&d)[4], const int (&a)[4], const int (&b)[2], const int (&c)[4]) {
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(b[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[2]), "r"(b[1]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a[3]), "r"(b[1]));
}

__device__ __forceinline__ void mma_16832_s32_s8(int (&d)[4], const int (&a)[4], const int (&b)[2]) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(b[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[2]), "r"(b[1]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a[3]), "r"(b[1]));
}

// m16n8k32 u8 x s8 -> s32 as 4x native m8n8k16 (same fragment layout as s8 x s8)
__device__ __forceinline__ void mma_16832_s32_u8s8(int (&d)[4], const int (&a)[4], const int (&b)[2]) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[2]), "r"(b[1]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a[3]), "r"(b[1]));
}

// m16n8k16 f16 x f16 -> f32 as 2x native m16n8k8 (exact fragment match with Strata qsa_prompt_attn.cu:94-99)
__device__ __forceinline__ void mma_16816_f32_f16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
}

// m16n8k16 f16 x f16 -> f16 as 2x native m16n8k8
__device__ __forceinline__ void mma_16816_f16_f16(
    uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
}

__device__ __forceinline__ void mma_16816_f32_f16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    mma_16816_f32_f16(d, a, b0, b1);
}

#endif  // !__CUDA_ARCH__ || __CUDA_ARCH__ >= 750

// ---- fast branchless conversions ----------------------------------------------------------------------------------

// Two BF16 (one uint32_t, low half first) -> packed FP16, saturated to +-65504 (finite FP16 range).
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t v) {
    const float lo = __uint_as_float(v << 16);
    const float hi = __uint_as_float(v & 0xffff0000u);
    const float lo_c = isnan(lo) ? lo : fminf(fmaxf(lo, -kFp16Max), kFp16Max);
    const float hi_c = isnan(hi) ? hi : fminf(fmaxf(hi, -kFp16Max), kFp16Max);
    const __half2 h = __float22half2_rn(make_float2(lo_c, hi_c));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// cvt.rn.bf16x2.f32 d, hi, lo (low half = lo, high half = hi).
__device__ __forceinline__ uint32_t cvt_rn_bf16x2_f32(float hi, float lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t cvt_rn_bf16x2_f32(uint32_t hi, uint32_t lo) {
    return cvt_rn_bf16x2_f32(__uint_as_float(hi), __uint_as_float(lo));
}

// E2M1x2 (low nibble -> low half) -> f16x2 using exact Marlin bit-trick (parallel 2-half SWAR):
// E2M1 sign/exp/mant bits placed in f16 yield value / 2^14 (including subnormal 0.5); multiply by 16384.0f.
__device__ __forceinline__ uint32_t e2m1_f16bits(uint32_t n) {
    return ((n & 7u) << 9) | ((n & 8u) << 12);
}

__device__ __forceinline__ uint32_t cvt_rn_f16x2_e2m1x2(uint32_t b) {
    const uint32_t nibs = (b & 0x0fu) | ((b & 0xf0u) << 12);
    const uint32_t bits = ((nibs & 0x00070007u) << 9) | ((nibs & 0x00080008u) << 12);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(16384.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact software replacement for cvt.rn.satfinite.e2m1x2.f32 (low nibble = lo, high nibble = hi).
__device__ __forceinline__ uint8_t cvt_rn_satfinite_e2m1_f32(float x) {
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    if (!(a == a)) return 0u;  // NaN -> +0 (satfinite)
    uint32_t c;
    if (a <= 0.25f) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return static_cast<uint8_t>(sign | c);
}

__device__ __forceinline__ unsigned short cvt_rn_satfinite_e2m1x2_f32(float hi, float lo) {
    return static_cast<unsigned short>(cvt_rn_satfinite_e2m1_f32(lo) | (cvt_rn_satfinite_e2m1_f32(hi) << 4));
}

// OCP E4M3 (NaN 0x7f/0xff) -> f16 bits holding value / 256 (normals, subnormals, +-0, NaN).
__device__ __forceinline__ uint16_t e4m3_f16bits(uint32_t b) {
    const uint32_t u = (b & 0xffu) << 8;
    const uint32_t m = (u >> 1) & 0x3f80u;
    const uint32_t nan = (m + 0x0080u) & 0x4000u;
    return static_cast<uint16_t>((u & 0x8000u) | m | nan);
}

// Single OCP E4M3 byte -> exact __half (normals, subnormals, +-0, NaN).
__device__ __forceinline__ __half cvt_rn_f16_e4m3(uint32_t b) {
    const uint16_t bits = e4m3_f16bits(b);
    return __hmul(*reinterpret_cast<const __half*>(&bits), __float2half_rn(256.0f));
}

// E4M3x2 (low byte -> low half) -> f16x2 using 5-instruction branchless 2-half SWAR bit-trick (exact for all 256 codes).
__device__ __forceinline__ uint32_t cvt_rn_f16x2_e4m3x2(uint32_t b) {
    const uint32_t u = __byte_perm(b, 0u, 0x1404u);
    const uint32_t m = (u >> 1) & 0x3f803f80u;
    const uint32_t nan = (m + 0x00800080u) & 0x40004000u;
    const uint32_t bits = (u & 0x80008000u) | m | nan;
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(256.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// cvt.rna.tf32.f32 d, a: round to nearest, ties away from zero; NaN -> canonical NaN (0x7fffffff).
__device__ __forceinline__ uint32_t cvt_rna_tf32_f32(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;
    return (u + 0x1000u) & 0xffffe000u;
}

// Exact FP32 warp-shuffle replacement for mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32.
__device__ __forceinline__ void mma_1688_tf32(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int g = threadIdx.x & 28;
    const int t = threadIdx.x & 3;
    const float fa0 = __uint_as_float(a0), fa1 = __uint_as_float(a1);
    const float fa2 = __uint_as_float(a2), fa3 = __uint_as_float(a3);
    const float fb0 = __uint_as_float(b0), fb1 = __uint_as_float(b1);
    float s0 = c[0], s1 = c[1], s2 = c[2], s3 = c[3];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const float A0 = __shfl_sync(0xffffffffu, fa0, g | kk);
        const float A1 = __shfl_sync(0xffffffffu, fa1, g | kk);
        const float A2 = __shfl_sync(0xffffffffu, fa2, g | kk);
        const float A3 = __shfl_sync(0xffffffffu, fa3, g | kk);
        const float B0e = __shfl_sync(0xffffffffu, fb0, ((t * 2) << 2) | kk);
        const float B0o = __shfl_sync(0xffffffffu, fb0, ((t * 2 + 1) << 2) | kk);
        const float B1e = __shfl_sync(0xffffffffu, fb1, ((t * 2) << 2) | kk);
        const float B1o = __shfl_sync(0xffffffffu, fb1, ((t * 2 + 1) << 2) | kk);
        s0 = fmaf(A0, B0e, s0); s1 = fmaf(A0, B0o, s1);
        s2 = fmaf(A1, B0e, s2); s3 = fmaf(A1, B0o, s3);
        s0 = fmaf(A2, B1e, s0); s1 = fmaf(A2, B1o, s1);
        s2 = fmaf(A3, B1e, s2); s3 = fmaf(A3, B1o, s3);
    }
    c[0] = s0; c[1] = s1; c[2] = s2; c[3] = s3;
}

// Two signed int8 codes (low byte first) -> exact half2 using Strata mantissa trick:
// 1024 + (c + 128) - 1152 == c, exact for all c in [-128, 127].
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
// m16n8k16 bf16 x bf16 -> f32: clamped bf16x2 -> f16x2 + 2x native m16n8k8 f16 MMA.
__device__ __forceinline__ void mma_16816_f32_bf16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const uint32_t ah[4] = {
        bf16x2_to_f16x2_clamped(a[0]),
        bf16x2_to_f16x2_clamped(a[1]),
        bf16x2_to_f16x2_clamped(a[2]),
        bf16x2_to_f16x2_clamped(a[3]),
    };
    mma_16816_f32_f16(c, ah, bf16x2_to_f16x2_clamped(b0), bf16x2_to_f16x2_clamped(b1));
}

__device__ __forceinline__ void mma_16816_f32_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    mma_16816_f32_bf16(d, a, b0, b1);
}
#endif  // !__CUDA_ARCH__ || __CUDA_ARCH__ >= 750

// ---- warp __reduce_*_sync replacements (sm_80 hardware redux.sync) ------------------------------------------------
template <typename T, typename Op>
__device__ __forceinline__ T reduce_op_sync(unsigned mask, T v, Op op) {
    if (mask == 0xffffffffu) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
        }
        return v;
    }
    const int first = __ffs(mask) - 1;
    T acc = __shfl_sync(mask, v, first);
    unsigned rem = mask & ~(1u << first);
    while (rem != 0u) {
        const int src = __ffs(rem) - 1;
        acc = op(acc, __shfl_sync(mask, v, src));
        rem &= rem - 1u;
    }
    return acc;
}

__device__ __forceinline__ unsigned reduce_add_sync(unsigned mask, unsigned v) {
    return reduce_op_sync(mask, v, [](unsigned a, unsigned b) { return a + b; });
}
__device__ __forceinline__ int reduce_add_sync(unsigned mask, int v) {
    return reduce_op_sync(mask, v, [](int a, int b) { return a + b; });
}
__device__ __forceinline__ unsigned reduce_max_sync(unsigned mask, unsigned v) {
    return reduce_op_sync(mask, v, [](unsigned a, unsigned b) { return a > b ? a : b; });
}
__device__ __forceinline__ int reduce_max_sync(unsigned mask, int v) {
    return reduce_op_sync(mask, v, [](int a, int b) { return a > b ? a : b; });
}
__device__ __forceinline__ unsigned reduce_min_sync(unsigned mask, unsigned v) {
    return reduce_op_sync(mask, v, [](unsigned a, unsigned b) { return a < b ? a : b; });
}
__device__ __forceinline__ int reduce_min_sync(unsigned mask, int v) {
    return reduce_op_sync(mask, v, [](int a, int b) { return a < b ? a : b; });
}
__device__ __forceinline__ unsigned reduce_or_sync(unsigned mask, unsigned v) {
    return reduce_op_sync(mask, v, [](unsigned a, unsigned b) { return a | b; });
}
__device__ __forceinline__ int reduce_or_sync(unsigned mask, int v) {
    return reduce_op_sync(mask, v, [](int a, int b) { return a | b; });
}
__device__ __forceinline__ unsigned reduce_and_sync(unsigned mask, unsigned v) {
    return reduce_op_sync(mask, v, [](unsigned a, unsigned b) { return a & b; });
}
__device__ __forceinline__ int reduce_and_sync(unsigned mask, int v) {
    return reduce_op_sync(mask, v, [](int a, int b) { return a & b; });
}

#endif  // __CUDACC__

}  // namespace basalt::turing

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define __reduce_add_sync(m, v) ::basalt::turing::reduce_add_sync((m), (v))
#define __reduce_max_sync(m, v) ::basalt::turing::reduce_max_sync((m), (v))
#define __reduce_min_sync(m, v) ::basalt::turing::reduce_min_sync((m), (v))
#define __reduce_or_sync(m, v)  ::basalt::turing::reduce_or_sync((m), (v))
#define __reduce_and_sync(m, v) ::basalt::turing::reduce_and_sync((m), (v))
#endif
