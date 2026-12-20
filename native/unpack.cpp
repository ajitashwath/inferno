#include <cstdint>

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
