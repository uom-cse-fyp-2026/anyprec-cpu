#include "packed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace anyprec {
float from_half(std::uint16_t h) noexcept {
    const auto sign = std::uint32_t(h & 0x8000u) << 16;
    const unsigned exponent = (h >> 10) & 31u;
    const unsigned fraction = h & 1023u;
    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(fraction), -24);
        return sign ? -magnitude : magnitude;
    }
    const unsigned e = exponent == 31 ? 255 : exponent + 112;
    const std::uint32_t bits = sign | (e << 23) | (fraction << 13);
    static_assert(sizeof(float) == sizeof(bits) && std::numeric_limits<float>::is_iec559);
    // GCC 9's libstdc++ lacks bit_cast. Copy the IEEE representation without aliasing.
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

namespace {
// Transpose one MSB-first plane byte into eight independent byte lanes.
constexpr auto make_spread() {
    std::array<std::uint64_t, 256> table{};
    for (unsigned byte = 0; byte < 256; ++byte)
        for (unsigned lane = 0; lane < 8; ++lane)
            table[byte] |= std::uint64_t((byte >> (7 - lane)) & 1u) << (8 * lane);
    return table;
}
constexpr auto spread = make_spread();

template<bool Sequential>
std::uint64_t indices(const std::uint8_t* data, std::size_t group,
                      std::size_t stride, int bits) noexcept {
    std::uint64_t result = 0;
    if constexpr (Sequential) {
        // Eight adjacent codes occupy exactly 'bits' bytes, including odd widths.
        std::uint64_t word = 0;
        for (int i = 0; i < bits; ++i)
            word |= std::uint64_t(data[group * bits + i]) << (8 * i);
        for (int i = 0; i < 8; ++i)
            result |= ((word >> (bits * i)) & ((1u << bits) - 1)) << (8 * i);
    } else {
        for (int plane = 0; plane < bits; ++plane)
            result = (result << 1) | spread[data[group + plane * stride]];
    }
    return result;
}

template<bool Sequential, std::size_t Tile>
void project(const float* x, const std::uint8_t* codes, const std::uint16_t* lut,
             float* y, std::size_t tokens, std::size_t rows, std::size_t width,
             int bits, int threads) noexcept {
    const auto row_bytes = width / 8;
    const auto stride = rows * row_bytes;
    // A worker exclusively owns an output row. No floating-point reduction across threads.
    #pragma omp parallel for schedule(static) num_threads(threads) if(rows >= 64 && threads > 1)
    for (std::size_t r = 0; r < rows; ++r) {
        const auto* data = codes + r * row_bytes * (Sequential ? bits : 1);
        float table[256];
        for (unsigned i = 0; i < (1u << bits); ++i)
            table[i] = from_half(lut[(r << bits) + i]);
        for (std::size_t start = 0; start < tokens; start += Tile) {
            const auto count = std::min(Tile, tokens - start);
            float sums[Tile]{};
            // Undo the SNU warp stripe and within-word byte reversal on demand.
            for (std::size_t base = 0; base < row_bytes; base += 128) {
                const auto lanes = std::min<std::size_t>(32, (row_bytes - base) / 4);
                for (unsigned part = 0; part < 4; ++part) {
                    for (std::size_t lane = 0; lane < lanes; ++lane) {
                        const auto logical = base + part * lanes + lane;
                        const auto offset = Sequential ? logical : base + 4 * lane + (3 - part);
                        auto ids = indices<Sequential>(data, offset, stride, bits);
                        for (unsigned j = 0; j < 8; ++j, ids >>= 8) {
                            const float w = table[ids & 255];
                            const auto col = 8 * logical + j;
                            if constexpr (Tile == 1) {
                                sums[0] += x[col] * w;
                            } else {
                                for (std::size_t t = 0; t < count; ++t)
                                    sums[t] += x[(start + t) * width + col] * w;
                            }
                        }
                    }
                }
            }
            for (std::size_t t = 0; t < count; ++t)
                y[(start + t) * rows + r] = sums[t];
        }
    }
}
} // namespace
} // namespace anyprec

extern "C" int anyprec_linear(const float* x, const std::uint8_t* codes,
                              const std::uint16_t* lut, float* y, std::size_t tokens,
                              std::size_t rows, std::size_t width, int bits,
                              int layout, int threads) noexcept {
    using namespace anyprec;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (!x || !codes || !lut || !y || !tokens || !rows || !width || width % 32 ||
        bits < 3 || bits > 8 || threads < 1 || (layout != snu && layout != sequential) ||
        rows > limit / width || rows > limit / 512 ||
        tokens > limit / sizeof(float) / std::max(width, rows))
        return 1;
    // Separate batch-one GEMV and token-tiled GEMM instantiations.
    const auto fn = layout == snu
        ? (tokens == 1 ? project<false, 1> : project<false, 8>)
        : (tokens == 1 ? project<true, 1> : project<true, 8>);
    fn(x, codes, lut, y, tokens, rows, width, bits, threads);
    return 0;
}
