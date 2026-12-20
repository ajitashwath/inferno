#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void expandWeights(const int8_t* weights, const float* scales,
                              half* output, int count, int cols, int bits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int value = weights[bits == 8 ? i : i / 2];
    if (bits == 4) {
        int nibble = (value >> (4 * (i % 2))) & 15;
        value = (nibble ^ 8) - 8;
    }
    output[i] = __float2half(value * scales[i / cols]);
}

extern "C" int unpackCuda(const int8_t* weights, const float* scales, half* output,
                          int rows, int cols, int bits, cudaStream_t stream) {
    int count = rows * cols;
    expandWeights<<<(count + 255) / 256, 256, 0, stream>>>(
        weights, scales, output, count, cols, bits);
    return cudaGetLastError();
}
