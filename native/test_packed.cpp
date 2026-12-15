#include "packed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "failed: %s\n", what);
        std::exit(EXIT_FAILURE);
    }
}

void check_half() {
    for (unsigned h = 0; h < 65536; ++h) {
        const float value = anyprec::from_half(h);
        const int exp = (h >> 10) & 31;
        const unsigned f = h & 1023;
        if (exp == 31) {
            require(f ? std::isnan(value) : std::isinf(value), "special half");
        } else {
            const float expected = exp ? std::ldexp(1024.f + f, exp - 25)
                                       : std::ldexp(float(f), -24);
            require(std::abs(value) == expected, "finite half");
            require(std::signbit(value) == ((h & 32768) != 0), "half sign");
        }
    }
}

void check_codes(std::size_t width, int bits) {
    // Allocate exactly the requested prefix. One-hot vectors expose every index.
    std::vector<std::uint8_t> codes(bits * width / 8);
    std::vector<std::uint16_t> lut(1u << bits);
    for (unsigned i = 0; i < lut.size(); ++i)
        lut[i] = 0x3c00 + i; // 1 + i/1024, exactly representable
    for (std::size_t k = 0; k < width; ++k) {
        const auto base = k / 1024 * 1024;
        const auto lanes = std::min<std::size_t>(1024, width - base) / 32;
        const auto byte = (k - base) / 8;
        const auto word = base / 32 + byte % lanes;
        const auto shift = 31 - 8 * (byte / lanes) - k % 8;
        for (int b = 0; b < bits; ++b) {
            const auto bit = ((k * 73 + 19) >> (7 - b)) & 1;
            codes[b * width / 8 + word * 4 + shift / 8] |= bit << (shift % 8);
        }
    }
    std::vector<float> x(width * 11);
    std::array<float, 11> y{};
    auto run = [&](int n) {
        return anyprec_linear(x.data(), codes.data(), lut.data(), y.data(),
                              n, 1, width, bits, anyprec::snu, 1);
    };
    for (std::size_t k = 0; k < width;) {
        const auto count = std::min<std::size_t>(11, width - k);
        std::fill(x.begin(), x.end(), 0.f);
        for (unsigned t = 0; t < count; ++t)
            x[t * width + k + t] = 1;
        require(run(count) == 0, "prefill");
        for (unsigned t = 0; t < count; ++t) {
            const auto index = (((k + t) * 73 + 19) & 255) >> (8 - bits);
            require(y[t] == 1.f + float(index) / 1024, "exact prefix");
        }
        const auto first = y[0];
        require(run(1) == 0 && y[0] == first, "decode");
        k += count;
    }
}
} // namespace

int main() {
    check_half();
    for (int bits = 3; bits <= 8; ++bits)
        for (auto width : {32, 160, 1024, 1056, 1536})
            check_codes(width, bits);
    require(anyprec_linear(nullptr, nullptr, nullptr, nullptr, 1, 1, 32, 4, 0, 1) != 0,
            "null input");
}
