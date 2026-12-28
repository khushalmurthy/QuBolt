#pragma once

// Argument checks shared by the backends, so that they throw the same errors.

#include <stdexcept>
#include <string>

namespace qcsim::detail {

inline void check_qubit(int qubit, int num_qubits) {
  if (qubit < 0 || qubit >= num_qubits)
    throw std::invalid_argument("qubit " + std::to_string(qubit) + " out of range for " +
                                std::to_string(num_qubits) + "-qubit state");
}

/// Throws if `shots` is negative. Returns false if there is nothing to draw, so
/// that callers can skip computing the probabilities.
inline bool check_shots(int shots) {
  if (shots < 0) throw std::invalid_argument("shots must be non-negative");
  return shots > 0;
}

}  // namespace qcsim::detail
