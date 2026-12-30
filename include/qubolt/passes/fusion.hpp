#pragma once

#include "qubolt/circuit.hpp"

namespace qubolt {

/// Returns an equivalent circuit in which neighbouring gates are merged into
/// blocks of at most `max_qubits` (1..5) qubits. A gate wider than that, and an
/// input MatrixGate, pass through unchanged. Throws std::invalid_argument for a
/// bad `max_qubits` or a bad operation.
Circuit fuse(const Circuit& circuit, int max_qubits);

}  // namespace qubolt
