#pragma once

// Bit helpers shared by host and device code. No CUDA headers: nvcc defines
// __host__ and __device__ itself.

#include <cstddef>

#ifdef __CUDACC__
#define QUBOLT_HOST_DEVICE __host__ __device__
#else
#define QUBOLT_HOST_DEVICE
#endif

namespace qubolt::detail {

/// Shifts the bits of `value` at positions >= `pos` up by one, leaving a 0 at
/// `pos`. Requires 0 <= pos < 64.
QUBOLT_HOST_DEVICE constexpr std::size_t insert_zero_bit(std::size_t value, int pos) {
  const std::size_t low = value & ((std::size_t{1} << pos) - 1);
  return ((value - low) << 1) | low;
}

}  // namespace qubolt::detail
