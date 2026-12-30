#include "qubolt/statevector.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "qubolt/detail/checks.hpp"
#include "qubolt/detail/sampling.hpp"

namespace qubolt {

namespace {

// Applies `u` to the amplitude pair (amps[i0], amps[i1]) in place. Both outputs
// depend on both inputs, so the old values are saved before writing.
void apply_to_pair(std::vector<std::complex<double>>& amps, std::size_t i0, std::size_t i1,
                   const Mat2& u) {
  const std::complex<double> a0 = amps[i0];
  const std::complex<double> a1 = amps[i1];
  amps[i0] = u[0] * a0 + u[1] * a1;
  amps[i1] = u[2] * a0 + u[3] * a1;
}

}  // namespace

StateVector::StateVector(int num_qubits) {
  // The range test must come first: shifting by >= the bit width is undefined.
  if (num_qubits < 0 || num_qubits >= std::numeric_limits<std::size_t>::digits ||
      (std::size_t{1} << num_qubits) > amps_.max_size())
    throw std::invalid_argument("unsupported number of qubits: " + std::to_string(num_qubits));
  num_qubits_ = num_qubits;
  amps_.assign(std::size_t{1} << num_qubits, 0.0);
  amps_[0] = 1.0;
}

int StateVector::num_qubits() const { return num_qubits_; }

const std::vector<std::complex<double>>& StateVector::amplitudes() const { return amps_; }

void StateVector::apply_1q(int k, const Mat2& u) {
  detail::check_qubit(k, num_qubits_);
  const std::size_t stride = std::size_t{1} << k;
  // Indices with bit k clear form runs of length `stride`, one run per block of
  // 2 * stride. Each such i0 pairs with i0 + stride (bit k set), so every pair
  // is visited exactly once.
  for (std::size_t block = 0; block < amps_.size(); block += 2 * stride)
    for (std::size_t i0 = block; i0 < block + stride; ++i0)
      apply_to_pair(amps_, i0, i0 + stride, u);
}

void StateVector::apply_controlled_1q(int control, int target, const Mat2& u) {
  detail::check_qubit(control, num_qubits_);
  detail::check_qubit(target, num_qubits_);
  if (control == target) throw std::invalid_argument("control and target must differ");
  const std::size_t control_bit = std::size_t{1} << control;
  const std::size_t stride = std::size_t{1} << target;
  // Same pairing as apply_1q. Both indices of a pair share the control bit
  // (control != target), so testing i0 is enough.
  for (std::size_t block = 0; block < amps_.size(); block += 2 * stride)
    for (std::size_t i0 = block; i0 < block + stride; ++i0)
      if (i0 & control_bit) apply_to_pair(amps_, i0, i0 + stride, u);
}

void StateVector::apply_matrix(const std::vector<int>& qubits, const std::vector<cplx>& matrix) {
  detail::check_matrix(qubits, matrix.size(), num_qubits_);
  const std::size_t dim = std::size_t{1} << qubits.size();
  // offsets[j] sets the state bit qubits[b] for every bit b set in j.
  std::vector<std::size_t> offsets(dim, 0);
  for (std::size_t j = 0; j < dim; ++j)
    for (std::size_t b = 0; b < qubits.size(); ++b)
      if (j & (std::size_t{1} << b)) offsets[j] |= std::size_t{1} << qubits[b];
  const std::size_t mask = offsets[dim - 1];  // all target bits

  // Each index with the target bits clear is the base of an independent group of
  // 2^k amplitudes. All are read before any is written.
  std::vector<cplx> in(dim);
  for (std::size_t base = 0; base < amps_.size(); ++base) {
    if (base & mask) continue;
    for (std::size_t j = 0; j < dim; ++j) in[j] = amps_[base | offsets[j]];
    for (std::size_t r = 0; r < dim; ++r) {
      cplx sum = 0.0;
      for (std::size_t c = 0; c < dim; ++c) sum += matrix[r * dim + c] * in[c];
      amps_[base | offsets[r]] = sum;
    }
  }
}

std::vector<double> StateVector::probabilities() const {
  std::vector<double> probs(amps_.size());
  for (std::size_t i = 0; i < amps_.size(); ++i) probs[i] = std::norm(amps_[i]);
  return probs;
}

std::vector<std::uint64_t> StateVector::sample(int shots, std::uint64_t seed) const {
  if (!detail::check_shots(shots)) return {};
  return detail::sample_from_probabilities(probabilities(), shots, seed);
}

}  // namespace qubolt
