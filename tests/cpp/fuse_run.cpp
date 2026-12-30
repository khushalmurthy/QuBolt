// Test driver for tests/py/test_fusion.py: fuses a circuit and runs it on the CPU.
//
// Usage: qubolt_fuse_run MAX_QUBITS < circuit
//
// Input: "qubits N", then one operation per line, matrices as "re im" pairs:
//   g CONTROL TARGET <4 pairs>       (CONTROL = -1 if uncontrolled)
//   m K Q_0 .. Q_{K-1} <4^K pairs>
// Output: "ops <number of fused operations>", then one "re im" line per amplitude.

#include <cstddef>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qubolt/circuit.hpp"
#include "qubolt/passes/fusion.hpp"
#include "qubolt/statevector.hpp"

namespace {

qubolt::cplx read_entry() {
  double re = 0.0;
  double im = 0.0;
  if (!(std::cin >> re >> im)) throw std::runtime_error("missing matrix entry");
  return {re, im};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: qubolt_fuse_run MAX_QUBITS");
    std::string word;
    qubolt::Circuit circuit;
    if (!(std::cin >> word >> circuit.num_qubits) || word != "qubits")
      throw std::runtime_error("expected 'qubits N'");
    while (std::cin >> word) {
      if (word == "g") {
        qubolt::Gate gate;
        std::cin >> gate.control >> gate.target;
        for (auto& z : gate.u) z = read_entry();
        circuit.ops.push_back(gate);
      } else if (word == "m") {
        int k = 0;
        if (!(std::cin >> k) || k < 1 || k > 5) throw std::runtime_error("bad matrix width");
        qubolt::MatrixGate gate;
        gate.qubits.resize(static_cast<std::size_t>(k));
        for (int& q : gate.qubits) std::cin >> q;
        gate.matrix.resize(std::size_t{1} << (2 * k));
        for (auto& z : gate.matrix) z = read_entry();
        circuit.ops.push_back(gate);
      } else {
        throw std::runtime_error("unknown operation: " + word);
      }
    }

    const qubolt::Circuit fused = qubolt::fuse(circuit, std::stoi(argv[1]));
    qubolt::StateVector sv(fused.num_qubits);
    qubolt::run(sv, fused);
    std::printf("ops %zu\n", fused.ops.size());
    for (const auto& a : sv.amplitudes()) std::printf("%.17g %.17g\n", a.real(), a.imag());
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "qubolt_fuse_run: " << e.what() << '\n';
    return 1;
  }
}
