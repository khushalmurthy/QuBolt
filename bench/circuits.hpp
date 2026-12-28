#pragma once

// Circuits shared by the whole-circuit benchmarks.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "qcsim/circuit.hpp"
#include "qcsim/gates.hpp"

namespace qcsim::bench {

inline constexpr int kRandomLayers = 10;
inline constexpr std::uint64_t kSeed = 1;

struct NamedCircuit {
  const char* name;
  qcsim::Circuit circuit;
};

// A random u3 on every qubit. Numbers come straight from the engine because the
// standard distributions differ between libraries, and every machine must time
// the same circuit.
inline void add_random_u3_layer(qcsim::Circuit& c, std::mt19937_64& rng) {
  const auto angle = [&rng] {
    const double unit = static_cast<double>(rng() >> 11) * 0x1.0p-53;
    return (2 * unit - 1) * std::numbers::pi;
  };
  for (int q = 0; q < c.num_qubits; ++q) {
    const double theta = angle();
    const double phi = angle();
    const double lambda = angle();
    c.ops.push_back(qcsim::Gate{-1, q, qcsim::gates::u3(theta, phi, lambda)});
  }
}

// Each layer is a random u3 on every qubit, then CX on a random pairing.
inline qcsim::Circuit random_circuit(int qubits) {
  std::mt19937_64 rng(kSeed);
  std::vector<int> order(static_cast<std::size_t>(qubits));
  std::iota(order.begin(), order.end(), 0);

  qcsim::Circuit c;
  c.num_qubits = qubits;
  for (int layer = 0; layer < kRandomLayers; ++layer) {
    add_random_u3_layer(c, rng);
    for (std::size_t i = order.size() - 1; i > 0; --i)
      std::swap(order[i], order[static_cast<std::size_t>(rng() % (i + 1))]);
    for (std::size_t i = 0; i + 1 < order.size(); i += 2)
      c.ops.push_back(qcsim::Gate{order[i], order[i + 1], qcsim::gates::X});
  }
  return c;
}

// Textbook QFT in Qiskit order, including the final swaps (three CX each).
inline qcsim::Circuit qft_circuit(int qubits) {
  qcsim::Circuit c;
  c.num_qubits = qubits;
  for (int target = qubits - 1; target >= 0; --target) {
    c.ops.push_back(qcsim::Gate{-1, target, qcsim::gates::H});
    for (int control = target - 1; control >= 0; --control) {
      const double theta = std::ldexp(std::numbers::pi, control - target);
      c.ops.push_back(
          qcsim::Gate{control, target, qcsim::Mat2{1.0, 0.0, 0.0, std::polar(1.0, theta)}});
    }
  }
  for (int low = 0; low < qubits / 2; ++low) {
    const int high = qubits - 1 - low;
    c.ops.push_back(qcsim::Gate{low, high, qcsim::gates::X});
    c.ops.push_back(qcsim::Gate{high, low, qcsim::gates::X});
    c.ops.push_back(qcsim::Gate{low, high, qcsim::gates::X});
  }
  return c;
}

}  // namespace qcsim::bench
