#pragma once

// Seeded circuit generators and comparisons shared by the CPU and CUDA tests.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "qubolt/circuit.hpp"
#include "qubolt/gates.hpp"

namespace qubolt_test {

namespace g = qubolt::gates;

// One gate, with a printable form so a failure shows the circuit.
struct Op {
  int control;  // -1 for an uncontrolled gate
  int target;
  qubolt::Mat2 u;
  std::string label;
};

using Circuit = std::vector<Op>;

inline std::string describe(const Circuit& circuit) {
  std::ostringstream out;
  for (const Op& op : circuit) {
    out << "  " << op.label;
    if (op.control >= 0) out << " control=" << op.control;
    out << " target=" << op.target << '\n';
  }
  return out.str();
}

// The same gates as a library circuit.
inline qubolt::Circuit to_ir(int n, const Circuit& circuit) {
  qubolt::Circuit ir{n, {}};
  for (const Op& op : circuit) ir.ops.push_back(qubolt::Gate{op.control, op.target, op.u});
  return ir;
}

inline Op random_u3(std::mt19937_64& rng, int control, int target) {
  std::uniform_real_distribution<double> angle(-std::numbers::pi, std::numbers::pi);
  const double theta = angle(rng);
  const double phi = angle(rng);
  const double lambda = angle(rng);
  std::ostringstream label;
  label.precision(17);
  label << "u3(" << theta << ", " << phi << ", " << lambda << ")";
  return {control, target, g::u3(theta, phi, lambda), label.str()};
}

// An entangled state with complex, unequal amplitudes: a rotation on every
// qubit, a chain of controlled rotations up and back down, then rotations again.
inline Circuit entangled_circuit(int n, std::mt19937_64& rng) {
  Circuit c;
  for (int q = 0; q < n; ++q) c.push_back(random_u3(rng, -1, q));
  for (int q = 0; q + 1 < n; ++q) c.push_back(random_u3(rng, q, q + 1));
  for (int q = n - 1; q > 0; --q) c.push_back(random_u3(rng, q, q - 1));
  for (int q = 0; q < n; ++q) c.push_back(random_u3(rng, -1, q));
  return c;
}

inline Circuit random_circuit(int n, int depth, std::mt19937_64& rng) {
  const std::vector<std::pair<const char*, qubolt::Mat2>> fixed = {
      {"h", g::H},     {"x", g::X}, {"y", g::Y},     {"z", g::Z},
      {"s", g::S},     {"sdg", g::Sdg}, {"t", g::T}, {"tdg", g::Tdg}};
  std::uniform_int_distribution<int> qubit(0, n - 1);
  std::uniform_int_distribution<std::size_t> which(0, fixed.size() - 1);
  std::uniform_int_distribution<int> kind(0, n >= 2 ? 3 : 1);

  Circuit c;
  for (int step = 0; step < depth; ++step) {
    const int k = kind(rng);
    const int target = qubit(rng);
    int control = -1;
    if (k >= 2) {
      control = qubit(rng);
      if (control == target) control = (target + 1) % n;
    }
    if (k % 2 == 0) {
      const auto& gate = fixed[which(rng)];
      c.push_back({control, target, gate.second, gate.first});
    } else {
      c.push_back(random_u3(rng, control, target));
    }
  }
  return c;
}

// A dense k-qubit unitary: Gram-Schmidt on the rows of a Gaussian matrix.
inline std::vector<qubolt::cplx> random_unitary(int k, std::mt19937_64& rng) {
  const std::size_t dim = std::size_t{1} << k;
  std::normal_distribution<double> normal;
  std::vector<qubolt::cplx> m(dim * dim);
  for (auto& z : m) {
    const double re = normal(rng);
    const double im = normal(rng);
    z = {re, im};
  }
  for (std::size_t r = 0; r < dim; ++r) {
    for (std::size_t p = 0; p < r; ++p) {
      qubolt::cplx dot = 0.0;
      for (std::size_t c = 0; c < dim; ++c) dot += std::conj(m[p * dim + c]) * m[r * dim + c];
      for (std::size_t c = 0; c < dim; ++c) m[r * dim + c] -= dot * m[p * dim + c];
    }
    double norm = 0.0;
    for (std::size_t c = 0; c < dim; ++c) norm += std::norm(m[r * dim + c]);
    for (std::size_t c = 0; c < dim; ++c) m[r * dim + c] /= std::sqrt(norm);
  }
  return m;
}

// Qubit lists for a k-qubit gate on n >= k qubits: the lowest qubits, the highest,
// a scattered set including both ends, each also reversed, and random picks in
// random order.
inline std::vector<std::vector<int>> qubit_choices(int n, int k, std::mt19937_64& rng) {
  std::vector<int> low(static_cast<std::size_t>(k));
  std::vector<int> high(low.size());
  std::vector<int> spread(low.size());
  for (int j = 0; j < k; ++j) {
    const auto i = static_cast<std::size_t>(j);
    low[i] = j;
    high[i] = n - k + j;
    spread[i] = k == 1 ? n / 2 : j * (n - 1) / (k - 1);
  }
  std::vector<std::vector<int>> out;
  for (const auto& qubits : {low, high, spread}) {
    out.push_back(qubits);
    out.emplace_back(qubits.rbegin(), qubits.rend());
  }
  std::vector<int> all(static_cast<std::size_t>(n));
  std::iota(all.begin(), all.end(), 0);
  for (int i = 0; i < 3; ++i) {
    std::shuffle(all.begin(), all.end(), rng);
    out.emplace_back(all.begin(), all.begin() + k);
  }
  return out;
}

inline std::string describe_qubits(const std::vector<int>& qubits) {
  std::ostringstream out;
  out << "qubits {";
  for (const int q : qubits) out << ' ' << q;
  out << " }";
  return out.str();
}

// A random circuit with dense matrix gates of 1..min(n, 5) qubits mixed in.
// `description` receives a printable form (matrices follow from the seed).
inline qubolt::Circuit mixed_circuit(int n, int depth, std::mt19937_64& rng,
                                     std::string& description) {
  qubolt::Circuit ir{n, {}};
  std::uniform_int_distribution<int> one_in_eight(0, 7);
  std::uniform_int_distribution<int> width(1, std::min(n, 5));
  std::vector<int> all(static_cast<std::size_t>(n));
  std::iota(all.begin(), all.end(), 0);
  for (int i = 0; i < depth; ++i) {
    if (one_in_eight(rng) == 0) {
      const int k = width(rng);
      std::shuffle(all.begin(), all.end(), rng);
      const std::vector<int> qubits(all.begin(), all.begin() + k);
      description += "  matrix " + describe_qubits(qubits) + '\n';
      ir.ops.push_back(qubolt::MatrixGate{qubits, random_unitary(k, rng)});
    } else {
      const Circuit one = random_circuit(n, 1, rng);
      description += describe(one);
      ir.ops.push_back(to_ir(n, one).ops.front());
    }
  }
  return ir;
}

// Elementwise, so a global phase fails too. Reports only the first bad index, to
// keep large states from printing millions of failures. NaN counts as bad.
template <class Got, class Want>
::testing::AssertionResult vectors_match(const std::vector<std::complex<Got>>& got,
                                         const std::vector<std::complex<Want>>& want, double tol) {
  if (got.size() != want.size())
    return ::testing::AssertionFailure() << "size " << got.size() << " vs " << want.size();
  for (std::size_t i = 0; i < want.size(); ++i) {
    const std::complex<double> a(got[i].real(), got[i].imag());
    const std::complex<double> b(want[i].real(), want[i].imag());
    if (!(std::abs(a - b) <= tol))
      return ::testing::AssertionFailure() << "first mismatch at index " << i << ": got " << a
                                           << ", want " << b << ", difference " << std::abs(a - b);
  }
  return ::testing::AssertionSuccess();
}

}  // namespace qubolt_test
