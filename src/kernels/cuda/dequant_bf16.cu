// src/kernels/cuda/dequant_bf16.cu - see include/basalt/kernels/dequant_bf16.hpp.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "dequant_blocks.cuh"

namespace basalt::kernels {

namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __uint_as_float((uint32_t) src[i] << 16);
    dst[i] = isnan(v) ? __float2half_rn(v) : __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}
}  // namespace

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return ggml_type == 30 || geometry(ggml_type, a, b);
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (ggml_type == 30) {
        const int64_t n = rows * cols;
        if (n > 0) {
            const uint16_t* src = static_cast<const uint16_t*>(blocks) + row0 * cols;
            bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
                src, reinterpret_cast<__half*>(out), n);
        }
        return;
    }
    if (iq_only(ggml_type)) {
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

}  // namespace basalt::kernels
