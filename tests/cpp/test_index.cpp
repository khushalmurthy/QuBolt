// Host test of the bit helper that the CUDA kernels use to enumerate amplitude
// pairs. It needs no GPU, so it runs in every build.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>

#include <gtest/gtest.h>

#include "qubolt/detail/index.hpp"

namespace {

constexpr int kBits = std::numeric_limits<std::size_t>::digits;
static_assert(kBits == 64);

// Moves the bits one at a time: bit b stays at b below `pos`, else goes to b+1.
// A bit pushed past the top is dropped.
std::size_t brute_insert_zero_bit(std::size_t value, int pos) {
  std::size_t out = 0;
  for (int b = 0; b < kBits; ++b) {
    const int dst = b < pos ? b : b + 1;
    if (dst < kBits && ((value >> b) & 1u)) out |= std::size_t{1} << dst;
  }
  return out;
}

// Usable in constant expressions, including above bit 31.
static_assert(qubolt::detail::insert_zero_bit(0b111, 1) == 0b1101);
static_assert(qubolt::detail::insert_zero_bit(std::size_t{3} << 39, 40) ==
              ((std::size_t{1} << 39) | (std::size_t{1} << 41)));

TEST(InsertZeroBit, AllSmallValuesAtEveryPosition) {
  for (int pos = 0; pos < kBits; ++pos)
    for (std::size_t value = 0; value < 4096; ++value)
      ASSERT_EQ(qubolt::detail::insert_zero_bit(value, pos), brute_insert_zero_bit(value, pos))
          << "value " << value << ", pos " << pos;
}

TEST(InsertZeroBit, RandomWideValuesAtEveryPosition) {
  constexpr std::uint64_t kSeed = 20261228;
  std::mt19937_64 rng(kSeed);
  for (int trial = 0; trial < 2000; ++trial) {
    // Shifting by a random amount covers short values as well as full-width ones.
    const std::uint64_t raw = rng();
    const std::size_t value = raw >> (rng() % 64);
    for (int pos = 0; pos < kBits; ++pos)
      ASSERT_EQ(qubolt::detail::insert_zero_bit(value, pos), brute_insert_zero_bit(value, pos))
          << "seed " << kSeed << ", value " << value << ", pos " << pos;
  }
}

TEST(InsertZeroBit, BoundaryValuesAroundBit31And32) {
  const std::size_t one = 1;
  for (const int shift : {30, 31, 32, 33, 62, 63}) {
    for (const std::size_t value :
         {(one << shift) - 1, one << shift, (one << shift) + 1, ~std::size_t{0}}) {
      for (int pos = 0; pos < kBits; ++pos)
        ASSERT_EQ(qubolt::detail::insert_zero_bit(value, pos), brute_insert_zero_bit(value, pos))
            << "value " << value << ", pos " << pos;
    }
  }
}

}  // namespace
