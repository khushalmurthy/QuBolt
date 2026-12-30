#include "qubolt/passes/fusion.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qubolt/detail/checks.hpp"

namespace qubolt {

namespace {

struct Block {
  std::vector<int> qubits;
  std::vector<std::size_t> ops;  // indices into the input circuit, in order
  bool closed = false;           // no further gate may join
};

bool contains(const std::vector<int>& qubits, int qubit) {
  return std::find(qubits.begin(), qubits.end(), qubit) != qubits.end();
}

// Greedy grouping. A gate may join block b only if no later block touches any of
// its qubits. Joining b then moves the gate earlier past blocks that share no
// qubit with it, and operators on disjoint qubits commute. So gates that share a
// qubit keep their order, and the product of the blocks equals the circuit.
std::vector<Block> group(const Circuit& circuit, int max_qubits) {
  std::vector<Block> blocks;
  // last[q] is the latest block touching qubit q (0 if none, which also permits
  // every block).
  std::vector<std::size_t> last(static_cast<std::size_t>(std::max(circuit.num_qubits, 0)), 0);
  const std::size_t width = static_cast<std::size_t>(max_qubits);

  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    std::vector<int> qubits;
    bool closed = false;
    if (const Gate* gate = std::get_if<Gate>(&circuit.ops[i])) {
      detail::check_gate(gate->control, gate->target, circuit.num_qubits);
      qubits = {gate->target};
      if (gate->control != -1) qubits.push_back(gate->control);
      closed = qubits.size() > width;
    } else {
      const MatrixGate& matrix_gate = std::get<MatrixGate>(circuit.ops[i]);
      detail::check_matrix(matrix_gate.qubits, matrix_gate.matrix.size(), circuit.num_qubits);
      qubits = matrix_gate.qubits;
      closed = true;
    }

    std::size_t best = blocks.size();  // blocks.size() means a new block
    if (!closed) {
      std::size_t first = 0;
      for (int q : qubits) first = std::max(first, last[static_cast<std::size_t>(q)]);
      std::size_t best_added = width + 1;
      // Scans every candidate, so the pass is quadratic in circuit size at worst.
      for (std::size_t b = first; b < blocks.size(); ++b) {
        if (blocks[b].closed) continue;
        std::size_t added = 0;
        for (int q : qubits)
          if (!contains(blocks[b].qubits, q)) ++added;
        // Strict comparison: ties go to the earliest block.
        if (blocks[b].qubits.size() + added <= width && added < best_added) {
          best = b;
          best_added = added;
        }
      }
    }

    if (best == blocks.size()) blocks.push_back({{}, {}, closed});
    Block& block = blocks[best];
    block.ops.push_back(i);
    for (int q : qubits) {
      if (!contains(block.qubits, q)) block.qubits.push_back(q);
      last[static_cast<std::size_t>(q)] = best;
    }
  }
  return blocks;
}

// The product of the block's gates, on `qubits` (ascending).
std::vector<cplx> block_matrix(const Circuit& circuit, const Block& block,
                               const std::vector<int>& qubits) {
  const std::size_t dim = std::size_t{1} << qubits.size();
  std::vector<cplx> m(dim * dim, 0.0);
  for (std::size_t i = 0; i < dim; ++i) m[i * dim + i] = 1.0;

  const auto bit_of = [&qubits](int qubit) {
    const auto it = std::find(qubits.begin(), qubits.end(), qubit);
    return std::size_t{1} << static_cast<std::size_t>(it - qubits.begin());
  };

  for (std::size_t op : block.ops) {
    const Gate& gate = std::get<Gate>(circuit.ops[op]);  // only Gates are merged
    const std::size_t target_bit = bit_of(gate.target);
    const std::size_t control_bit = gate.control == -1 ? 0 : bit_of(gate.control);
    // Left-multiplying by the gate acts on the rows of m: it combines each pair
    // of rows differing in the target bit, like a state update per column.
    for (std::size_t r0 = 0; r0 < dim; ++r0) {
      if ((r0 & target_bit) || (r0 & control_bit) != control_bit) continue;
      const std::size_t r1 = r0 | target_bit;
      for (std::size_t c = 0; c < dim; ++c) {
        const cplx a0 = m[r0 * dim + c];
        const cplx a1 = m[r1 * dim + c];
        m[r0 * dim + c] = gate.u[0] * a0 + gate.u[1] * a1;
        m[r1 * dim + c] = gate.u[2] * a0 + gate.u[3] * a1;
      }
    }
  }
  return m;
}

}  // namespace

Circuit fuse(const Circuit& circuit, int max_qubits) {
  if (max_qubits < 1 || max_qubits > detail::kMaxMatrixQubits)
    throw std::invalid_argument("max_qubits must be 1 to " +
                                std::to_string(detail::kMaxMatrixQubits) + ", not " +
                                std::to_string(max_qubits));

  Circuit fused{circuit.num_qubits, {}};
  for (const Block& block : group(circuit, max_qubits)) {
    // A lone gate stays as it is: the controlled kernel touches only half the
    // state.
    if (block.ops.size() == 1) {
      fused.ops.push_back(circuit.ops[block.ops.front()]);
      continue;
    }
    std::vector<int> qubits = block.qubits;
    std::sort(qubits.begin(), qubits.end());
    std::vector<cplx> m = block_matrix(circuit, block, qubits);
    if (qubits.size() == 1)
      fused.ops.push_back(Gate{-1, qubits[0], {m[0], m[1], m[2], m[3]}});
    else
      fused.ops.push_back(MatrixGate{std::move(qubits), std::move(m)});
  }
  return fused;
}

}  // namespace qubolt
