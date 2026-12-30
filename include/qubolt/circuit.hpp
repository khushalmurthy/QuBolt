#pragma once

#include <stdexcept>
#include <variant>
#include <vector>

#include "qubolt/gates.hpp"

namespace qubolt {

/// A 2x2 unitary on `target`, optionally controlled.
struct Gate {
  int control = -1;  // -1 = uncontrolled
  int target = 0;
  Mat2 u{};
};

/// A dense unitary on several qubits.
struct MatrixGate {
  std::vector<int> qubits;   // qubits[j] is bit j of the matrix index, any order
  std::vector<cplx> matrix;  // row-major 2^k x 2^k
};

using Operation = std::variant<Gate, MatrixGate>;

struct Circuit {
  int num_qubits = 0;
  std::vector<Operation> ops;
};

/// Applies all operations of `circuit` to `state`, a CPU or CUDA StateVector.
template <class State>
void run(State& state, const Circuit& circuit) {
  if (state.num_qubits() != circuit.num_qubits)
    throw std::invalid_argument("state and circuit have different numbers of qubits");
  for (const Operation& op : circuit.ops) {
    if (const Gate* gate = std::get_if<Gate>(&op)) {
      if (gate->control == -1)
        state.apply_1q(gate->target, gate->u);
      else
        state.apply_controlled_1q(gate->control, gate->target, gate->u);
    } else {
      const MatrixGate& matrix_gate = std::get<MatrixGate>(op);
      state.apply_matrix(matrix_gate.qubits, matrix_gate.matrix);
    }
  }
}

}  // namespace qubolt
