#pragma once

// Argument checks shared by the backends, so that they throw the same errors.

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace qubolt::detail {

inline void check_qubit(int qubit, int num_qubits) {
  if (qubit < 0 || qubit >= num_qubits)
    throw std::invalid_argument("qubit " + std::to_string(qubit) + " out of range for " +
                                std::to_string(num_qubits) + "-qubit state");
}

/// Checks the qubits of a gate on `target`; `control` is -1 if uncontrolled.
inline void check_gate(int control, int target, int num_qubits) {
  check_qubit(target, num_qubits);
  if (control == -1) return;
  check_qubit(control, num_qubits);
  if (control == target) throw std::invalid_argument("control and target must differ");
}

/// Largest number of qubits a dense matrix gate may act on.
inline constexpr int kMaxMatrixQubits = 5;

/// Checks the arguments of a k-qubit matrix gate: 1 <= k <= kMaxMatrixQubits,
/// distinct valid qubits, and a 2^k x 2^k matrix.
inline void check_matrix(const std::vector<int>& qubits, std::size_t matrix_size, int num_qubits) {
  const std::size_t k = qubits.size();
  if (k < 1 || k > static_cast<std::size_t>(kMaxMatrixQubits))
    throw std::invalid_argument("matrix gate must act on 1 to " +
                                std::to_string(kMaxMatrixQubits) + " qubits, not " +
                                std::to_string(k));
  for (std::size_t i = 0; i < k; ++i) {
    check_qubit(qubits[i], num_qubits);
    for (std::size_t j = 0; j < i; ++j)
      if (qubits[i] == qubits[j]) throw std::invalid_argument("matrix gate qubits must differ");
  }
  if (matrix_size != std::size_t{1} << (2 * k))
    throw std::invalid_argument("matrix for " + std::to_string(k) + " qubits must have " +
                                std::to_string(std::size_t{1} << (2 * k)) + " entries, not " +
                                std::to_string(matrix_size));
}

/// Throws if `shots` is negative. Returns false if there is nothing to draw, so
/// that callers can skip computing the probabilities.
inline bool check_shots(int shots) {
  if (shots < 0) throw std::invalid_argument("shots must be non-negative");
  return shots > 0;
}

}  // namespace qubolt::detail
