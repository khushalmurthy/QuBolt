#pragma once

// CUDA statevector backend. This header is plain C++ (no CUDA headers), so any
// translation unit can use it; the implementation is in src/cuda/.

#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "qubolt/gates.hpp"

namespace qubolt::cuda {

/// Any GPU failure: a failed runtime call, not enough memory, or no device.
/// Also thrown when a moved-from StateVector is used.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Frees device memory. Never throws.
struct DeviceDeleter {
  void operator()(void* ptr) const noexcept;
};

/// Dense statevector held in GPU memory, with the same qubit ordering and
/// argument errors as qubolt::StateVector. Real is float or double.
template <class Real>
class StateVector {
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                "Real must be float or double");

 public:
  /// Allocates 2^num_qubits device amplitudes initialised to |0...0>.
  explicit StateVector(int num_qubits);

  // Move-only. A moved-from object may only be destroyed or assigned to; using
  // its state throws Error.
  StateVector(const StateVector&) = delete;
  StateVector& operator=(const StateVector&) = delete;
  StateVector(StateVector&&) noexcept = default;
  StateVector& operator=(StateVector&&) noexcept = default;
  ~StateVector() = default;

  int num_qubits() const;

  /// Returns a host copy of the amplitudes.
  std::vector<std::complex<Real>> amplitudes() const;

  /// Applies the 2x2 unitary `u` to qubit `k`.
  void apply_1q(int k, const Mat2& u);

  /// Applies `u` to `target` on the subspace where `control` is |1>.
  void apply_controlled_1q(int control, int target, const Mat2& u);

  /// Applies the 2^k x 2^k row-major unitary `matrix` to k = 1..5 distinct
  /// qubits, in any order. qubits[j] is bit j of the matrix index.
  void apply_matrix(const std::vector<int>& qubits, const std::vector<cplx>& matrix);

  /// Returns |amplitude|^2 for every basis state, computed in double.
  std::vector<double> probabilities() const;

  /// Draws `shots` basis-state indices from the measurement distribution.
  std::vector<std::uint64_t> sample(int shots, std::uint64_t seed) const;

 private:
  void require_state() const;

  int num_qubits_ = 0;
  std::unique_ptr<void, DeviceDeleter> amps_;  // device pointer
};

}  // namespace qubolt::cuda
