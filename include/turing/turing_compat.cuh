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
    const __half2 h = __float22half2_rn(
        make_float2(fminf(fmaxf(lo, -kFp16Max), kFp16Max), fminf(fmaxf(hi, -kFp16Max), kFp16Max)));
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

// E2M1x2 (low nibble -> low half) -> f16x2 using exact Marlin bit-trick:
// E2M1 sign/exp/mant bits placed in f16 yield value / 2^14 (including subnormal 0.5); multiply by 16384.0f.
__device__ __forceinline__ uint32_t e2m1_f16bits(uint32_t n) {
    return ((n & 7u) << 9) | ((n & 8u) << 12);
}

__device__ __forceinline__ uint32_t cvt_rn_f16x2_e2m1x2(uint32_t b) {
    const uint32_t bits = e2m1_f16bits(b & 0xfu) | (e2m1_f16bits((b >> 4) & 0xfu) << 16);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(16384.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// OCP E4M3 (NaN 0x7f/0xff) -> f16 bits holding value / 256 (normals, subnormals, +-0, NaN).
__device__ __forceinline__ uint16_t e4m3_f16bits(uint32_t b) {
    const uint32_t u = (b & 0xffu) << 8;
    const uint32_t m = (u >> 1) & 0x3f80u;
    const uint32_t nan = (m + 0x0080u) & 0x4000u;
    return static_cast<uint16_t>((u & 0x8000u) | m | nan);
}

// E4M3x2 (low byte -> low half) -> f16x2 using exact bit-trick (multiply packed halves by 256.0f).
__device__ __forceinline__ uint32_t cvt_rn_f16x2_e4m3x2(uint32_t b) {
    const uint32_t lo = e4m3_f16bits(b & 0xffu);
    const uint32_t hi = e4m3_f16bits((b >> 8) & 0xffu);
    const uint32_t bits = lo | (hi << 16);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(256.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// cvt.rna.tf32.f32 d, a: round to nearest, ties away from zero; NaN -> canonical NaN (0x7fffffff).
__device__ __forceinline__ uint32_t cvt_rna_tf32_f32(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;
    return (u + 0x1000u) & 0xffffe000u;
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
