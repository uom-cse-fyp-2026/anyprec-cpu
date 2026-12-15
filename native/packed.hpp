#pragma once

#include <cstddef>
#include <cstdint>

namespace anyprec {
enum Layout : int { snu = 0, sequential = 1 };
float from_half(std::uint16_t half) noexcept;
}

// Buffers are borrowed for a single synchronous call. All tensors are contiguous.
// x[tokens, width], codes[bits * rows * width / 8], lut[rows, 2^bits], y[tokens, rows].
extern "C" int anyprec_linear(const float* x, const std::uint8_t* codes,
                              const std::uint16_t* lut, float* y, std::size_t tokens,
                              std::size_t rows, std::size_t width, int bits,
                              int layout, int threads) noexcept;
