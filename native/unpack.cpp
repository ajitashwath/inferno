#include <cstdint>
#ifdef __AVX2__
#include <immintrin.h>
#include <cstring>
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT void unpack(const int8_t* weights, const float* scales,
                               float* output, int rows, int cols, int bits) {
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            int i = row * cols + col;
            int value = weights[bits == 8 ? i : i / 2];
            if (bits == 4) {
                int nibble = (value >> (4 * (i % 2))) & 15;
                value = (nibble ^ 8) - 8;
            }
            output[i] = value * scales[row];
        }
    }
}

#ifdef __AVX2__
template<int Bits>
inline __m256 decode(const int8_t* p) {
    if constexpr (Bits == 8) {
        auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
    }
    int packed;
    std::memcpy(&packed, p, sizeof(packed));
    auto bytes = _mm_cvtsi32_si128(packed);
    auto pairs = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    auto low = _mm_and_si128(pairs, _mm_set1_epi8(15));
    auto sign = _mm_set1_epi8(8);
    auto values = _mm_sub_epi8(_mm_xor_si128(low, sign), sign);
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
}

template<int Bits, int Batch>
void project(const int8_t* w, const float* scales, const float* x, float* y,
             int rows, int cols, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int row = 0; row < rows; ++row) {
        __m256 sums[Batch] = {};
        const auto* weights = w + row * (cols / (8 / Bits));
        for (int i = 0; i < cols; i += 8) {
            auto values = decode<Bits>(weights + i / (8 / Bits));
            for (int b = 0; b < Batch; ++b) {
                auto input = _mm256_loadu_ps(x + b * cols + i);
                sums[b] = _mm256_fmadd_ps(input, values, sums[b]);
            }
        }
        for (int b = 0; b < Batch; ++b) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(sums[b]), _mm256_extractf128_ps(sums[b], 1));
            sum = _mm_hadd_ps(sum, sum);
            y[b * rows + row] = scales[row] * _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
        }
    }
}

extern "C" EXPORT void fused(const int8_t* w, const float* scales, const float* x,
                             float* y, int rows, int cols, int batch, int bits, int threads) {
    if (batch < 1 || batch > 4 || cols % 8) return;
    using Kernel = decltype(&project<4, 1>);
    static const Kernel kernels[][4] = {
        {project<4, 1>, project<4, 2>, project<4, 3>, project<4, 4>},
        {project<8, 1>, project<8, 2>, project<8, 3>, project<8, 4>}
    };
    kernels[bits == 8][batch - 1](w, scales, x, y, rows, cols, threads);
}
#endif
