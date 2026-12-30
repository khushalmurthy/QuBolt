// Gate fusion and the CPU apply_matrix kernel.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "circuits.hpp"
#include "qubolt/circuit.hpp"
#include "qubolt/gates.hpp"
#include "qubolt/passes/fusion.hpp"
#include "qubolt/statevector.hpp"

namespace {

namespace g = qubolt::gates;
using qubolt::cplx;
using qubolt::Gate;
using qubolt::MatrixGate;
using qubolt::StateVector;
using qubolt_test::describe;
using qubolt_test::describe_qubits;
using qubolt_test::entangled_circuit;
using qubolt_test::mixed_circuit;
using qubolt_test::qubit_choices;
using qubolt_test::random_unitary;
using qubolt_test::vectors_match;

constexpr double kTol = 1e-12;

StateVector prepared(int n, const qubolt_test::Circuit& circuit) {
  StateVector sv(n);
  qubolt::run(sv, qubolt_test::to_ir(n, circuit));
  return sv;
}

// Written independently of the backends: each output amplitude is one matrix row
// (read from the index's bits at `qubits`) times the amplitudes that differ from
// it only in those bits.
std::vector<cplx> reference_apply(const std::vector<cplx>& state, const std::vector<int>& qubits,
                                  const std::vector<cplx>& matrix) {
  const std::size_t dim = std::size_t{1} << qubits.size();
  std::vector<cplx> out(state.size(), 0.0);
  for (std::size_t i = 0; i < state.size(); ++i) {
    std::size_t row = 0;
    for (std::size_t j = 0; j < qubits.size(); ++j) row |= ((i >> qubits[j]) & 1) << j;
    for (std::size_t col = 0; col < dim; ++col) {
      std::size_t source = i;
      for (std::size_t j = 0; j < qubits.size(); ++j) {
        const std::size_t bit = std::size_t{1} << qubits[j];
        source = ((col >> j) & 1) ? (source | bit) : (source & ~bit);
      }
      out[i] += matrix[row * dim + col] * state[source];
    }
  }
  return out;
}

TEST(ApplyMatrix, MatchesReference) {
  for (int k = 1; k <= 5; ++k) {
    for (int n = k; n <= 8; ++n) {  // includes k == n
      const std::uint64_t seed =
          100 * static_cast<std::uint64_t>(k) + static_cast<std::uint64_t>(n);
      std::mt19937_64 rng(seed);
      const auto prep = entangled_circuit(n, rng);
      for (const std::vector<int>& qubits : qubit_choices(n, k, rng)) {
        const std::vector<cplx> matrix = random_unitary(k, rng);
        StateVector sv = prepared(n, prep);
        const auto want = reference_apply(sv.amplitudes(), qubits, matrix);
        sv.apply_matrix(qubits, matrix);
        ASSERT_TRUE(vectors_match(sv.amplitudes(), want, kTol))
            << "seed " << seed << ", n " << n << ", " << describe_qubits(qubits) << "\n"
            << describe(prep);
      }
    }
  }
}

// CX written by hand with bit 0 of the matrix index as control and bit 1 as
// target: it exchanges indices 1 and 3. qubits[j] is bit j of that index, so
// the order of the list picks which qubit is the control.
TEST(ApplyMatrix, BitConvention) {
  const std::vector<cplx> cx = {1, 0, 0, 0,  //
                                0, 0, 0, 1,  //
                                0, 0, 1, 0,  //
                                0, 1, 0, 0};
  {
    StateVector sv(3);
    sv.apply_1q(0, g::X);  // index 1: qubit 0 set
    sv.apply_matrix({0, 2}, cx);
    EXPECT_EQ(sv.amplitudes()[5], cplx(1.0));  // control 0 flips qubit 2
  }
  {
    StateVector sv(3);
    sv.apply_1q(0, g::X);
    sv.apply_matrix({2, 0}, cx);  // control is now qubit 2, which is 0
    EXPECT_EQ(sv.amplitudes()[1], cplx(1.0));
  }
  constexpr std::uint64_t kSeed = 12;
  std::mt19937_64 rng(kSeed);
  const auto prep = entangled_circuit(4, rng);
  for (int control = 0; control < 4; ++control) {
    for (int target = 0; target < 4; ++target) {
      if (control == target) continue;
      StateVector got = prepared(4, prep);
      StateVector want = prepared(4, prep);
      got.apply_matrix({control, target}, cx);
      want.apply_controlled_1q(control, target, g::X);
      EXPECT_TRUE(vectors_match(got.amplitudes(), want.amplitudes(), kTol))
          << "seed " << kSeed << ", control " << control << ", target " << target;
    }
  }
}

TEST(ApplyMatrix, InvalidArgumentsLeaveStateUntouched) {
  constexpr int n = 7;
  constexpr std::uint64_t kSeed = 13;
  std::mt19937_64 rng(kSeed);
  StateVector sv = prepared(n, entangled_circuit(n, rng));
  const auto before = sv.amplitudes();
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed);

  const auto rejects = [&sv](const std::vector<int>& qubits, std::size_t size) {
    EXPECT_THROW(sv.apply_matrix(qubits, std::vector<cplx>(size, 1.0)), std::invalid_argument)
        << describe_qubits(qubits) << ", matrix size " << size;
  };
  rejects({}, 0);
  rejects({}, 1);
  rejects({0, 1, 2, 3, 4, 5}, 4096);
  rejects({0, 0}, 16);
  rejects({2, 4, 2}, 64);
  rejects({-1}, 4);
  rejects({n}, 4);
  rejects({0, n}, 16);
  rejects({std::numeric_limits<int>::min()}, 4);
  rejects({std::numeric_limits<int>::max()}, 4);
  for (const std::size_t size : {std::size_t{0}, std::size_t{4}, std::size_t{15}, std::size_t{17},
                                 std::size_t{64}})
    rejects({0, 1}, size);
  EXPECT_EQ(sv.amplitudes(), before);
}

// Checks the shape of a fused circuit: no new matrix gate wider than the limit,
// narrower than 2, unsorted or of the wrong size.
void expect_well_formed(const qubolt::Circuit& input, const qubolt::Circuit& fused,
                        int max_qubits) {
  EXPECT_EQ(fused.num_qubits, input.num_qubits);
  EXPECT_LE(fused.ops.size(), input.ops.size());
  for (const auto& op : fused.ops) {
    const auto* gate = std::get_if<MatrixGate>(&op);
    if (!gate) continue;
    // Input matrix gates pass through, in any order and width.
    const bool from_input = std::any_of(input.ops.begin(), input.ops.end(), [&](const auto& in) {
      const auto* other = std::get_if<MatrixGate>(&in);
      return other && other->qubits == gate->qubits && other->matrix == gate->matrix;
    });
    if (from_input) continue;
    EXPECT_GE(gate->qubits.size(), 2u);
    EXPECT_LE(gate->qubits.size(), static_cast<std::size_t>(max_qubits));
    EXPECT_TRUE(std::adjacent_find(gate->qubits.begin(), gate->qubits.end(),
                                   std::greater_equal<int>()) == gate->qubits.end())
        << describe_qubits(gate->qubits) << " not strictly ascending";
    EXPECT_EQ(gate->matrix.size(), std::size_t{1} << (2 * gate->qubits.size()));
  }
}

void check_fused_against_unfused(const qubolt::Circuit& circuit, const std::string& context) {
  StateVector want(circuit.num_qubits);
  qubolt::run(want, circuit);
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE(::testing::Message() << context << ", max_qubits " << k);
    const qubolt::Circuit fused = qubolt::fuse(circuit, k);
    expect_well_formed(circuit, fused, k);
    StateVector got(circuit.num_qubits);
    qubolt::run(got, fused);
    ASSERT_TRUE(vectors_match(got.amplitudes(), want.amplitudes(), kTol));
  }
}

TEST(Fusion, RandomCircuitsMatchUnfused) {
  for (std::uint64_t seed = 0; seed < 500; ++seed) {
    std::mt19937_64 rng(seed);
    const int n = 1 + static_cast<int>(seed % 10);
    const auto ops = qubolt_test::random_circuit(n, 1 + static_cast<int>(seed % 97), rng);
    check_fused_against_unfused(
        qubolt_test::to_ir(n, ops),
        "seed " + std::to_string(seed) + ", n " + std::to_string(n) + "\n" + describe(ops));
    if (HasFatalFailure()) return;
  }
}

TEST(Fusion, RandomCircuitsWithInputMatrixGatesMatchUnfused) {
  for (std::uint64_t seed = 10000; seed < 10200; ++seed) {
    std::mt19937_64 rng(seed);
    const int n = 1 + static_cast<int>(seed % 10);
    std::string description;
    const qubolt::Circuit circuit = mixed_circuit(n, 60, rng, description);
    check_fused_against_unfused(
        circuit, "seed " + std::to_string(seed) + ", n " + std::to_string(n) + "\n" + description);
    if (HasFatalFailure()) return;
  }
}

void expect_same_gate(const qubolt::Operation& got, const Gate& want) {
  const auto* gate = std::get_if<Gate>(&got);
  ASSERT_NE(gate, nullptr) << "expected a Gate, got a MatrixGate";
  EXPECT_EQ(gate->control, want.control);
  EXPECT_EQ(gate->target, want.target);
  EXPECT_EQ(gate->u, want.u);
}

void expect_matrix_on(const qubolt::Operation& got, const std::vector<int>& qubits) {
  const auto* gate = std::get_if<MatrixGate>(&got);
  ASSERT_NE(gate, nullptr) << "expected a MatrixGate on " << describe_qubits(qubits);
  EXPECT_EQ(gate->qubits, qubits);
}

// T * H = [[1, 1], [w, -w]] / sqrt(2) with w = e^{i pi/4}; H * T differs.
TEST(Fusion, OneQubitBlockMultipliesInCircuitOrder) {
  const qubolt::Circuit fused = qubolt::fuse({1, {Gate{-1, 0, g::H}, Gate{-1, 0, g::T}}}, 1);
  ASSERT_EQ(fused.ops.size(), 1u);
  const auto* gate = std::get_if<Gate>(&fused.ops[0]);
  ASSERT_NE(gate, nullptr);
  EXPECT_EQ(gate->control, -1);
  EXPECT_EQ(gate->target, 0);
  const double r = std::sqrt(0.5);
  const cplx w(r, r);
  const qubolt::Mat2 want = {r, r, w * r, -w * r};
  for (std::size_t i = 0; i < 4; ++i) EXPECT_LE(std::abs(gate->u[i] - want[i]), kTol) << i;
}

// X on qubit 0, then CX(0, 1) sends |00> to |11>. In the other order it ends at
// |01>. Checked on the whole 4x4 product: (CX)(I x X) is, by column c, the basis
// state 3, 0, 1, 2.
TEST(Fusion, TwoQubitBlockMultipliesInCircuitOrder) {
  const qubolt::Circuit fused = qubolt::fuse({2, {Gate{-1, 0, g::X}, Gate{0, 1, g::X}}}, 2);
  ASSERT_EQ(fused.ops.size(), 1u);
  expect_matrix_on(fused.ops[0], {0, 1});
  std::vector<cplx> want(16, 0.0);
  const std::size_t row_of_column[4] = {3, 0, 1, 2};
  for (std::size_t c = 0; c < 4; ++c) want[row_of_column[c] * 4 + c] = 1.0;
  EXPECT_EQ(std::get<MatrixGate>(fused.ops[0]).matrix, want);
}

TEST(Fusion, GateMovesPastDisjointBlockToJoinEarlierOne) {
  const Gate a{0, 1, g::X};
  const Gate b{2, 3, g::X};
  const Gate c{-1, 0, g::H};
  const qubolt::Circuit fused = qubolt::fuse({4, {a, b, c}}, 2);
  ASSERT_EQ(fused.ops.size(), 2u);
  expect_matrix_on(fused.ops[0], {0, 1});
  expect_same_gate(fused.ops[1], b);
}

// The last gate fits the first block's qubits, but the second block touches
// qubit 1 and is full, so the gate must start a new block after it.
TEST(Fusion, GateNeverMovesPastBlockSharingAQubit) {
  const Gate a{0, 1, g::X};
  const Gate b{1, 2, g::H};
  const Gate c{0, 1, g::Y};
  const qubolt::Circuit fused = qubolt::fuse({3, {a, b, c}}, 2);
  ASSERT_EQ(fused.ops.size(), 3u);
  expect_same_gate(fused.ops[0], a);
  expect_same_gate(fused.ops[1], b);
  expect_same_gate(fused.ops[2], c);

  // A gate on qubit 1 alone joins the second block, not the first.
  const qubolt::Circuit joined = qubolt::fuse({3, {a, b, Gate{-1, 1, g::T}}}, 2);
  ASSERT_EQ(joined.ops.size(), 2u);
  expect_same_gate(joined.ops[0], a);
  expect_matrix_on(joined.ops[1], {1, 2});
}

TEST(Fusion, LoneControlledGateStaysAGate) {
  const Gate cx{2, 0, g::X};
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE(::testing::Message() << "max_qubits " << k);
    const qubolt::Circuit fused = qubolt::fuse({3, {cx}}, k);
    ASSERT_EQ(fused.ops.size(), 1u);
    expect_same_gate(fused.ops[0], cx);
  }
}

TEST(Fusion, ControlledGatesPassThroughAtOneQubit) {
  const Gate h{-1, 0, g::H};
  const Gate cx{0, 1, g::X};
  const Gate t{-1, 0, g::T};
  // Nothing crosses the controlled gate on a shared qubit.
  const qubolt::Circuit fused = qubolt::fuse({3, {h, cx, t}}, 1);
  ASSERT_EQ(fused.ops.size(), 3u);
  expect_same_gate(fused.ops[0], h);
  expect_same_gate(fused.ops[1], cx);
  expect_same_gate(fused.ops[2], t);

  // A disjoint controlled gate can be crossed.
  const Gate far{1, 2, g::X};
  const qubolt::Circuit crossed = qubolt::fuse({3, {h, far, t}}, 1);
  ASSERT_EQ(crossed.ops.size(), 2u);
  EXPECT_EQ(std::get<Gate>(crossed.ops[0]).target, 0);
  expect_same_gate(crossed.ops[1], far);
}

TEST(Fusion, InputMatrixGatePassesThroughAndBlocksItsQubits) {
  constexpr std::uint64_t kSeed = 14;
  std::mt19937_64 rng(kSeed);
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed);
  const MatrixGate m{{1, 0}, random_unitary(2, rng)};  // deliberately unsorted
  const Gate h{-1, 0, g::H};
  const Gate t{-1, 0, g::T};
  const Gate h2{-1, 2, g::H};
  const Gate t2{-1, 2, g::T};
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE(::testing::Message() << "max_qubits " << k);
    const auto expect_unchanged = [&m](const qubolt::Operation& op) {
      const auto* gate = std::get_if<MatrixGate>(&op);
      ASSERT_NE(gate, nullptr);
      EXPECT_EQ(gate->qubits, m.qubits);
      EXPECT_EQ(gate->matrix, m.matrix);
    };
    const qubolt::Circuit shared = qubolt::fuse({3, {h, m, t}}, k);
    ASSERT_EQ(shared.ops.size(), 3u);
    expect_same_gate(shared.ops[0], h);
    expect_unchanged(shared.ops[1]);
    expect_same_gate(shared.ops[2], t);

    // Gates on qubit 2 merge across it.
    const qubolt::Circuit disjoint = qubolt::fuse({3, {h2, m, t2}}, k);
    ASSERT_EQ(disjoint.ops.size(), 2u);
    EXPECT_EQ(std::get<Gate>(disjoint.ops[0]).target, 2);
    expect_unchanged(disjoint.ops[1]);
  }
}

TEST(Fusion, EmptyCircuit) {
  for (const int n : {0, 1, 5}) {
    for (int k = 1; k <= 5; ++k) {
      const qubolt::Circuit fused = qubolt::fuse({n, {}}, k);
      EXPECT_EQ(fused.num_qubits, n);
      EXPECT_TRUE(fused.ops.empty());
    }
  }
}

TEST(Fusion, InvalidMaxQubits) {
  const qubolt::Circuit circuit{2, {Gate{-1, 0, g::H}}};
  for (const int k : {0, 6, -1, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
    EXPECT_THROW(qubolt::fuse(circuit, k), std::invalid_argument) << k;
    EXPECT_THROW(qubolt::fuse({2, {}}, k), std::invalid_argument) << k;
  }
}

TEST(Fusion, InvalidOperations) {
  const std::vector<qubolt::Operation> bad = {
      Gate{-1, -1, g::X},
      Gate{-1, 3, g::X},
      Gate{3, 0, g::X},
      Gate{-2, 0, g::X},
      Gate{1, 1, g::X},
      MatrixGate{{}, {1.0}},
      MatrixGate{{3}, std::vector<cplx>(4)},
      MatrixGate{{-1}, std::vector<cplx>(4)},
      MatrixGate{{0, 0}, std::vector<cplx>(16)},
      MatrixGate{{0, 1}, std::vector<cplx>(4)},
      MatrixGate{{0, 1, 2, 3, 4, 5}, std::vector<cplx>(4096)},
  };
  for (std::size_t i = 0; i < bad.size(); ++i) {
    for (int k = 1; k <= 5; ++k) {
      // After a valid gate, so that the check is not only on the first one.
      EXPECT_THROW(qubolt::fuse({3, {Gate{-1, 0, g::H}, bad[i]}}, k), std::invalid_argument)
          << "operation " << i << ", max_qubits " << k;
    }
  }
}

TEST(Run, QubitCountMismatchThrows) {
  const qubolt::Circuit circuit{3, {Gate{-1, 0, g::X}}};
  for (const int n : {0, 2, 4}) {
    StateVector sv(n);
    const auto before = sv.amplitudes();
    EXPECT_THROW(qubolt::run(sv, circuit), std::invalid_argument) << n;
    EXPECT_EQ(sv.amplitudes(), before) << n;
  }
}

}  // namespace
