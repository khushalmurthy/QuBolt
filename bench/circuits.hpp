#pragma once

// Circuits and matrix gates shared by the benchmarks.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "qubolt/circuit.hpp"
#include "qubolt/gates.hpp"

namespace qubolt::bench {

inline constexpr int kRandomLayers = 10;
inline constexpr std::uint64_t kSeed = 1;

struct NamedCircuit {
  const char* name;
  qubolt::Circuit circuit;
};

// A random u3 on every qubit. Numbers come straight from the engine because the
// standard distributions differ between libraries, and every machine must time
// the same circuit.
inline void add_random_u3_layer(qubolt::Circuit& c, std::mt19937_64& rng) {
  const auto angle = [&rng] {
    const double unit = static_cast<double>(rng() >> 11) * 0x1.0p-53;
    return (2 * unit - 1) * std::numbers::pi;
  };
  for (int q = 0; q < c.num_qubits; ++q) {
    const double theta = angle();
    const double phi = angle();
    const double lambda = angle();
    c.ops.push_back(qubolt::Gate{-1, q, qubolt::gates::u3(theta, phi, lambda)});
  }
}

// Each layer is a random u3 on every qubit, then CX on a random pairing.
inline qubolt::Circuit random_circuit(int qubits) {
  std::mt19937_64 rng(kSeed);
  std::vector<int> order(static_cast<std::size_t>(qubits));
  std::iota(order.begin(), order.end(), 0);

  qubolt::Circuit c;
  c.num_qubits = qubits;
  for (int layer = 0; layer < kRandomLayers; ++layer) {
    add_random_u3_layer(c, rng);
    for (std::size_t i = order.size() - 1; i > 0; --i)
      std::swap(order[i], order[static_cast<std::size_t>(rng() % (i + 1))]);
    for (std::size_t i = 0; i + 1 < order.size(); i += 2)
      c.ops.push_back(qubolt::Gate{order[i], order[i + 1], qubolt::gates::X});
  }
  return c;
}

// Textbook QFT in Qiskit order, including the final swaps (three CX each).
inline qubolt::Circuit qft_circuit(int qubits) {
  qubolt::Circuit c;
  c.num_qubits = qubits;
  for (int target = qubits - 1; target >= 0; --target) {
    c.ops.push_back(qubolt::Gate{-1, target, qubolt::gates::H});
    for (int control = target - 1; control >= 0; --control) {
      const double theta = std::ldexp(std::numbers::pi, control - target);
      c.ops.push_back(
          qubolt::Gate{control, target, qubolt::Mat2{1.0, 0.0, 0.0, std::polar(1.0, theta)}});
    }
  }
  for (int low = 0; low < qubits / 2; ++low) {
    const int high = qubits - 1 - low;
    c.ops.push_back(qubolt::Gate{low, high, qubolt::gates::X});
    c.ops.push_back(qubolt::Gate{high, low, qubolt::gates::X});
    c.ops.push_back(qubolt::Gate{low, high, qubolt::gates::X});
  }
  return c;
}

// A k-qubit unitary without zeros: the tensor product of k copies of one u3.
// Unitary, so that repeated application keeps the state finite.
inline std::vector<qubolt::cplx> dense_unitary(int k) {
  const qubolt::Mat2 u = qubolt::gates::u3(0.7, 1.1, 1.9);
  const std::size_t dim = std::size_t{1} << k;
  std::vector<qubolt::cplx> matrix(dim * dim, 1.0);
  for (std::size_t r = 0; r < dim; ++r)
    for (std::size_t c = 0; c < dim; ++c)
      for (int b = 0; b < k; ++b) matrix[r * dim + c] *= u[2 * ((r >> b) & 1) + ((c >> b) & 1)];
  return matrix;
}

// Target qubits for a k-qubit gate: the lowest, spread over the state, and the
// highest. They differ in how the gate's amplitudes fall into cache lines.
inline std::vector<std::vector<int>> target_sets(int num_qubits, int k) {
  std::vector<int> low, spread, high;
  for (int j = 0; j < k; ++j) {
    low.push_back(j);
    spread.push_back(k == 1 ? num_qubits / 2 : j * (num_qubits - 1) / (k - 1));
    high.push_back(num_qubits - k + j);
  }
  return {low, spread, high};
}

inline std::string join_qubits(const std::vector<int>& qubits, char separator) {
  std::string text;
  for (const int q : qubits) {
    if (!text.empty()) text += separator;
    text += std::to_string(q);
  }
  return text;
}

}  // namespace qubolt::bench
