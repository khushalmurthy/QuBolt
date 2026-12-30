// CUDA backend vs the CPU backend on the same seeded circuits. Built only with
// QUBOLT_ENABLE_CUDA=ON. Without a usable GPU every test here fails; none skips.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "circuits.hpp"
#include "qubolt/circuit.hpp"
#include "qubolt/cuda/statevector.hpp"
#include "qubolt/gates.hpp"
#include "qubolt/passes/fusion.hpp"
#include "qubolt/statevector.hpp"

namespace {

namespace g = qubolt::gates;
using qubolt_test::Circuit;
using qubolt_test::describe;
using qubolt_test::describe_qubits;
using qubolt_test::entangled_circuit;
using qubolt_test::mixed_circuit;
using qubolt_test::Op;
using qubolt_test::qubit_choices;
using qubolt_test::random_circuit;
using qubolt_test::random_u3;
using qubolt_test::random_unitary;
using qubolt_test::to_ir;
using qubolt_test::vectors_match;

template <class State>
void run_ops(State& sv, const Circuit& circuit) {
  for (const Op& op : circuit) {
    if (op.control < 0)
      sv.apply_1q(op.target, op.u);
    else
      sv.apply_controlled_1q(op.control, op.target, op.u);
  }
}

template <class Real>
constexpr double tolerance() {
  return std::is_same_v<Real, float> ? 1e-5 : 1e-12;
}

template <class Real>
::testing::AssertionResult amplitudes_match(const qubolt::cuda::StateVector<Real>& got_sv,
                                            const qubolt::StateVector& want_sv) {
  return vectors_match(got_sv.amplitudes(), want_sv.amplitudes(), tolerance<Real>());
}

::testing::AssertionResult probabilities_match(const std::vector<double>& got,
                                               const std::vector<double>& want, double tol) {
  if (got.size() != want.size())
    return ::testing::AssertionFailure() << "size " << got.size() << " vs " << want.size();
  for (std::size_t i = 0; i < want.size(); ++i)
    if (!(std::abs(got[i] - want[i]) <= tol))
      return ::testing::AssertionFailure() << "first mismatch at index " << i << ": " << got[i]
                                           << " vs " << want[i];
  return ::testing::AssertionSuccess();
}

// Counts of each index must be within 5 sigma of shots * p, and an index with
// p == 0 must never be drawn. `want` sums to 1.
void expect_distribution(const std::vector<std::uint64_t>& shots, const std::vector<double>& want) {
  std::vector<std::uint64_t> counts(want.size(), 0);
  for (const std::uint64_t index : shots) {
    ASSERT_LT(index, counts.size());
    ++counts[index];
  }
  const double total = static_cast<double>(shots.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (want[i] == 0.0) {
      EXPECT_EQ(counts[i], 0u) << "index " << i;
    } else {
      const double sigma = std::sqrt(total * want[i] * (1.0 - want[i]));
      EXPECT_NEAR(static_cast<double>(counts[i]), total * want[i], 5.0 * sigma) << "index " << i;
    }
  }
}

// u3 angle that gives P(1) = p on a qubit starting in |0>.
double angle_for(double p) { return 2.0 * std::asin(std::sqrt(p)); }

// Product state with P(q0=1) = 0.2 and P(q2=1) = 0.4. Qubit 1 is definitely 0
// (or 1 if `flip_q1`), so half the basis states have probability 0.
template <class State>
void prepare_sampling_state(State& sv, bool flip_q1) {
  sv.apply_1q(0, g::u3(angle_for(0.2), 0.7, 0.0));
  if (flip_q1) sv.apply_1q(1, g::X);
  sv.apply_1q(2, g::u3(angle_for(0.4), -1.9, 0.0));
}

double sum(const std::vector<double>& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s;
}

// The fixture allocates on the device first, so that tests which only expect
// exceptions cannot pass on a machine without a GPU.
template <class Real>
class CudaStateVectorTest : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_NO_THROW(qubolt::cuda::StateVector<Real>{1}); }
};

using Reals = ::testing::Types<float, double>;
TYPED_TEST_SUITE(CudaStateVectorTest, Reals);

TYPED_TEST(CudaStateVectorTest, InitialState) {
  for (int n = 0; n <= 10; ++n) {
    const qubolt::cuda::StateVector<TypeParam> got(n);
    EXPECT_EQ(got.num_qubits(), n);
    EXPECT_TRUE(amplitudes_match(got, qubolt::StateVector(n))) << "n = " << n;
  }
}

TYPED_TEST(CudaStateVectorTest, EveryTargetOnEntangledState) {
  for (int n = 1; n <= 10; ++n) {
    for (int k = 0; k < n; ++k) {
      const std::uint64_t seed =
          1000 * static_cast<std::uint64_t>(n) + static_cast<std::uint64_t>(k);
      std::mt19937_64 rng(seed);
      Circuit circuit = entangled_circuit(n, rng);
      circuit.push_back(random_u3(rng, -1, k));

      qubolt::cuda::StateVector<TypeParam> got(n);
      qubolt::StateVector want(n);
      run_ops(got, circuit);
      run_ops(want, circuit);
      ASSERT_TRUE(amplitudes_match(got, want))
          << "seed " << seed << ", n " << n << "\n" << describe(circuit);
    }
  }
}

TYPED_TEST(CudaStateVectorTest, EveryControlTargetPairOnEntangledState) {
  for (int n = 2; n <= 10; ++n) {
    for (int control = 0; control < n; ++control) {
      for (int target = 0; target < n; ++target) {
        if (control == target) continue;
        const std::uint64_t seed = 100000 * static_cast<std::uint64_t>(n) +
                                   100 * static_cast<std::uint64_t>(control) +
                                   static_cast<std::uint64_t>(target);
        std::mt19937_64 rng(seed);
        Circuit circuit = entangled_circuit(n, rng);
        circuit.push_back(random_u3(rng, control, target));

        qubolt::cuda::StateVector<TypeParam> got(n);
        qubolt::StateVector want(n);
        run_ops(got, circuit);
        run_ops(want, circuit);
        ASSERT_TRUE(amplitudes_match(got, want))
            << "seed " << seed << ", n " << n << "\n" << describe(circuit);
      }
    }
  }
}

TYPED_TEST(CudaStateVectorTest, RandomCircuits) {
  for (std::uint64_t seed = 0; seed < 100; ++seed) {
    std::mt19937_64 rng(seed);
    const int n = 1 + static_cast<int>(seed % 10);
    const Circuit circuit = random_circuit(n, 60, rng);

    qubolt::cuda::StateVector<TypeParam> got(n);
    qubolt::StateVector want(n);
    run_ops(got, circuit);
    run_ops(want, circuit);
    ASSERT_TRUE(amplitudes_match(got, want))
        << "seed " << seed << ", n " << n << "\n" << describe(circuit);
    ASSERT_TRUE(
        probabilities_match(got.probabilities(), want.probabilities(), tolerance<TypeParam>()))
        << "seed " << seed << ", n " << n << "\n" << describe(circuit);
  }
}

// At n = 23 every kernel has more work items than one launch covers (2^20), so
// each grid-stride loop must wrap: 2^22 pairs for apply_1q, 2^21 for
// apply_controlled_1q and 2^22 amplitudes per probability chunk. There are two
// such chunks, selected by qubit 22.
TYPED_TEST(CudaStateVectorTest, TwentyThreeQubitsWrapGridAndCrossProbabilityChunks) {
  constexpr int n = 23;
  constexpr std::uint64_t kSeed = 2323;
  std::mt19937_64 rng(kSeed);
  // Rotations near pi/2 on every qubit make all amplitudes non-negligible, so a
  // skipped work item anywhere shows up.
  std::uniform_real_distribution<double> theta(1.3, 1.8);
  std::uniform_real_distribution<double> phase(-std::numbers::pi, std::numbers::pi);
  Circuit circuit;
  for (int q = 0; q < n; ++q) {
    const double t = theta(rng);
    const double phi = phase(rng);
    const double lambda = phase(rng);
    std::ostringstream label;
    label.precision(17);
    label << "u3(" << t << ", " << phi << ", " << lambda << ")";
    circuit.push_back({-1, q, g::u3(t, phi, lambda), label.str()});
  }
  for (const auto& [control, target] : {std::pair{22, 0}, std::pair{0, 22}, std::pair{21, 22}})
    circuit.push_back(random_u3(rng, control, target));
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed << "\n" << describe(circuit));

  qubolt::cuda::StateVector<TypeParam> got(n);
  qubolt::StateVector want(n);
  run_ops(got, circuit);
  run_ops(want, circuit);
  ASSERT_TRUE(amplitudes_match(got, want));

  const std::vector<double> want_probs = want.probabilities();
  const std::vector<double> got_probs = got.probabilities();
  ASSERT_TRUE(probabilities_match(got_probs, want_probs, tolerance<TypeParam>()));

  // Probabilities here are around 1e-7, below the float tolerance above. Check
  // them tightly against the device's own amplitudes, squared in double.
  std::vector<double> squared;
  squared.reserve(want_probs.size());
  for (const auto& a : got.amplitudes()) {
    const double re = a.real();
    const double im = a.imag();
    squared.push_back(re * re + im * im);
  }
  ASSERT_TRUE(probabilities_match(got_probs, squared, 1e-12));

  // Both chunks must be drawn from, and only where the CPU state has weight.
  const auto shots = got.sample(10000, kSeed);
  ASSERT_EQ(shots.size(), 10000u);
  bool low_half = false;
  bool high_half = false;
  for (const std::uint64_t index : shots) {
    ASSERT_LT(index, want_probs.size());
    ASSERT_GT(want_probs[index], 0.0) << "drew zero-probability index " << index;
    ((index >> 22) ? high_half : low_half) = true;
  }
  EXPECT_TRUE(low_half);
  EXPECT_TRUE(high_half);
}

TYPED_TEST(CudaStateVectorTest, SampleDistribution) {
  constexpr int kShots = 1'000'000;
  constexpr std::uint64_t kSeed = 20260101;
  for (const bool flip_q1 : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "seed " << kSeed << ", flip_q1 " << flip_q1);
    qubolt::cuda::StateVector<TypeParam> sv(3);
    prepare_sampling_state(sv, flip_q1);
    const std::vector<double> want =
        flip_q1 ? std::vector<double>{0.0, 0.0, 0.48, 0.12, 0.0, 0.0, 0.32, 0.08}
                : std::vector<double>{0.48, 0.12, 0.0, 0.0, 0.32, 0.08, 0.0, 0.0};
    const auto shots = sv.sample(kShots, kSeed);
    ASSERT_EQ(shots.size(), static_cast<std::size_t>(kShots));
    expect_distribution(shots, want);
  }
}

TYPED_TEST(CudaStateVectorTest, SampleSeeds) {
  constexpr int kShots = 1000;
  qubolt::cuda::StateVector<TypeParam> sv(3);
  prepare_sampling_state(sv, false);
  qubolt::cuda::StateVector<TypeParam> twin(3);
  prepare_sampling_state(twin, false);

  const auto first = sv.sample(kShots, 7);
  EXPECT_EQ(sv.sample(kShots, 7), first) << "seed 7";
  EXPECT_EQ(twin.sample(kShots, 7), first) << "seed 7";
  EXPECT_NE(sv.sample(kShots, 8), first) << "seeds 7 and 8";
}

TYPED_TEST(CudaStateVectorTest, ShotCounts) {
  const qubolt::cuda::StateVector<TypeParam> sv(2);
  EXPECT_TRUE(sv.sample(0, 7).empty());
  EXPECT_THROW(sv.sample(-1, 7), std::invalid_argument);
  EXPECT_THROW(sv.sample(std::numeric_limits<int>::min(), 7), std::invalid_argument);
}

TYPED_TEST(CudaStateVectorTest, NormAfterDeepCircuit) {
  constexpr int n = 8;
  for (std::uint64_t seed = 500; seed < 505; ++seed) {
    std::mt19937_64 rng(seed);
    const Circuit circuit = random_circuit(n, 200, rng);
    qubolt::cuda::StateVector<TypeParam> sv(n);
    run_ops(sv, circuit);
    EXPECT_NEAR(sum(sv.probabilities()), 1.0, 1e-5) << "seed " << seed << "\n" << describe(circuit);
  }
}

// apply_1q does not check unitarity, so scaled gates give a norm far from 1 (a
// large version of float drift). Sampling must scale by the actual total, or the
// difference lands on one index.
TYPED_TEST(CudaStateVectorTest, SampleIsUnbiasedWhenNormIsNotOne) {
  constexpr int kShots = 1'000'000;
  constexpr std::uint64_t kSeed = 99;
  for (const double scale : {0.9, 1.1}) {
    SCOPED_TRACE(::testing::Message() << "seed " << kSeed << ", scale " << scale);
    qubolt::cuda::StateVector<TypeParam> sv(3);
    prepare_sampling_state(sv, false);
    sv.apply_1q(1, qubolt::Mat2{scale, 0.0, 0.0, scale});
    EXPECT_NEAR(sum(sv.probabilities()), scale * scale, 1e-5);
    expect_distribution(sv.sample(kShots, kSeed),
                        {0.48, 0.12, 0.0, 0.0, 0.32, 0.08, 0.0, 0.0});
  }
}

// Smoke test: sampling still works after many repeats of one gate, which
// accumulate rounding error in the same direction. The drift is far too small to
// show in the counts, so this cannot detect missing scaling by the total; the
// non-unit-norm test above does that.
TYPED_TEST(CudaStateVectorTest, SampleAfterAccumulatedDrift) {
  constexpr int kShots = 1'000'000;
  constexpr std::uint64_t kSeed = 4242;
  std::mt19937_64 rng(kSeed);
  qubolt::cuda::StateVector<TypeParam> sv(3);
  prepare_sampling_state(sv, false);
  for (int i = 0; i < 20000; ++i) sv.apply_1q(1, g::H);  // even count: identity
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed);
  const auto shots = sv.sample(kShots, kSeed);
  ASSERT_EQ(shots.size(), static_cast<std::size_t>(kShots));
  // H applied an even number of times returns qubit 1 to |0> up to rounding.
  // The residue is far too small to be drawn.
  expect_distribution(shots, {0.48, 0.12, 0.0, 0.0, 0.32, 0.08, 0.0, 0.0});
}

TYPED_TEST(CudaStateVectorTest, InvalidQubitCount) {
  using Sv = qubolt::cuda::StateVector<TypeParam>;
  EXPECT_THROW(Sv{-1}, std::invalid_argument);
  EXPECT_THROW(Sv{std::numeric_limits<int>::min()}, std::invalid_argument);
  EXPECT_THROW(Sv{64}, std::invalid_argument);
  EXPECT_THROW(Sv{63}, std::invalid_argument);
  EXPECT_THROW(Sv{std::numeric_limits<int>::max()}, std::invalid_argument);
}

TYPED_TEST(CudaStateVectorTest, TooLargeForGpuMemoryThrowsError) {
  // 2^45 amplitudes pass the range check but need at least 256 TiB.
  try {
    const qubolt::cuda::StateVector<TypeParam> sv(45);
    FAIL() << "allocation of 45 qubits succeeded";
  } catch (const qubolt::cuda::Error& e) {
    EXPECT_NE(std::string(e.what()).find("not enough GPU memory"), std::string::npos) << e.what();
  }
  // The failure must not poison later calls.
  qubolt::cuda::StateVector<TypeParam> sv(2);
  EXPECT_NO_THROW(sv.apply_1q(0, g::H));
}

TYPED_TEST(CudaStateVectorTest, InvalidGateQubits) {
  for (const int n : {0, 1, 3}) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    qubolt::cuda::StateVector<TypeParam> sv(n);
    EXPECT_THROW(sv.apply_1q(-1, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_1q(n, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(-1, 0, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(n, 0, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(0, -1, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(0, n, g::X), std::invalid_argument);
    for (int q = 0; q < n; ++q)
      EXPECT_THROW(sv.apply_controlled_1q(q, q, g::X), std::invalid_argument) << "qubit " << q;
    // Rejected calls leave the state untouched.
    EXPECT_TRUE(amplitudes_match(sv, qubolt::StateVector(n)));
  }
}

TYPED_TEST(CudaStateVectorTest, ApplyMatrixMatchesCpu) {
  for (int k = 1; k <= 5; ++k) {
    for (const int n : {k, k + 1, 9, 12}) {
      const std::uint64_t seed =
          7000 + 100 * static_cast<std::uint64_t>(k) + static_cast<std::uint64_t>(n);
      std::mt19937_64 rng(seed);
      const Circuit prep = entangled_circuit(n, rng);
      for (const std::vector<int>& qubits : qubit_choices(n, k, rng)) {
        const std::vector<qubolt::cplx> matrix = random_unitary(k, rng);
        qubolt::cuda::StateVector<TypeParam> got(n);
        qubolt::StateVector want(n);
        run_ops(got, prep);
        run_ops(want, prep);
        got.apply_matrix(qubits, matrix);
        want.apply_matrix(qubits, matrix);
        ASSERT_TRUE(amplitudes_match(got, want))
            << "seed " << seed << ", n " << n << ", " << describe_qubits(qubits) << "\n"
            << describe(prep);
      }
    }
  }
}

TYPED_TEST(CudaStateVectorTest, FusedMatchesUnfusedAndCpu) {
  for (std::uint64_t seed = 0; seed < 100; ++seed) {
    std::mt19937_64 rng(seed);
    const int n = 1 + static_cast<int>(seed % 10);
    std::string description;
    const qubolt::Circuit circuit = mixed_circuit(n, 60, rng, description);

    qubolt::StateVector cpu(n);
    qubolt::run(cpu, circuit);
    qubolt::cuda::StateVector<TypeParam> unfused(n);
    qubolt::run(unfused, circuit);
    ASSERT_TRUE(amplitudes_match(unfused, cpu))
        << "unfused, seed " << seed << ", n " << n << "\n" << description;

    for (int k = 1; k <= 5; ++k) {
      qubolt::cuda::StateVector<TypeParam> fused(n);
      qubolt::run(fused, qubolt::fuse(circuit, k));
      ASSERT_TRUE(amplitudes_match(fused, cpu))
          << "vs cpu, seed " << seed << ", n " << n << ", max_qubits " << k << "\n"
          << description;
      ASSERT_TRUE(
          vectors_match(fused.amplitudes(), unfused.amplitudes(), tolerance<TypeParam>()))
          << "vs unfused gpu, seed " << seed << ", n " << n << ", max_qubits " << k << "\n"
          << description;
    }
  }
}

// At n = 26 every k has at least 2^21 work items (2^(26-k)), more than the 2^20
// one launch covers, so each apply_matrix grid-stride loop wraps. There is no CPU
// run (too slow): the reference is the same gates run unfused on the GPU.
//
// Tolerance. The state is prepared with every |amplitude| = 2^-13 (about
// 1.2e-4), so an absolute 1e-5 would hide an error of 8% of an amplitude. The
// bound is instead relative to that magnitude: 1e-4 of it for float (rounding of
// these few gates is a few 1e-6 of it at most) and 1e-10 for double. A skipped
// work item leaves 2^k amplitudes without the gate, wrong by the order of 2^-13.
//
// Memory: one device state at a time and two host copies (1 GiB each in double).
TYPED_TEST(CudaStateVectorTest, TwentySixQubitFusedMatchesUnfused) {
  constexpr int n = 26;
  constexpr std::uint64_t kSeed = 262626;
  const double rms = std::ldexp(1.0, -n / 2);
  const double tol = (std::is_same_v<TypeParam, float> ? 1e-4 : 1e-10) * rms;

  const std::vector<std::vector<int>> cases = {
      {0}, {25}, {0, 25}, {0, 12, 25}, {0, 1, 24, 25}, {0, 7, 13, 19, 25}};
  std::mt19937_64 rng(kSeed);
  std::uniform_real_distribution<double> angle(-std::numbers::pi, std::numbers::pi);

  for (const std::vector<int>& qubits : cases) {
    const int k = static_cast<int>(qubits.size());

    // u3(pi/2) on every qubit, then controlled phases: all magnitudes stay equal.
    Circuit prep;
    for (int q = 0; q < n; ++q) {
      const double phi = angle(rng);
      const double lambda = angle(rng);
      std::ostringstream label;
      label.precision(17);
      label << "u3(pi/2, " << phi << ", " << lambda << ")";
      prep.push_back({-1, q, g::u3(std::numbers::pi / 2, phi, lambda), label.str()});
    }
    for (const auto& [control, target] : {std::pair{3, 0}, std::pair{25, 5}, std::pair{7, 19}}) {
      const double lambda = angle(rng);
      std::ostringstream label;
      label.precision(17);
      label << "u3(0, 0, " << lambda << ")";
      prep.push_back({control, target, g::u3(0.0, 0.0, lambda), label.str()});
    }

    // Gates on `qubits` only, so they fuse into one gate of exactly k qubits.
    Circuit block;
    for (const int q : qubits) block.push_back(random_u3(rng, -1, q));
    for (std::size_t j = 0; j + 1 < qubits.size(); ++j) {
      block.push_back(random_u3(rng, qubits[j], qubits[j + 1]));
      block.push_back(random_u3(rng, qubits[j + 1], qubits[j]));
    }
    block.push_back(random_u3(rng, -1, qubits.front()));

    SCOPED_TRACE(::testing::Message() << "seed " << kSeed << ", " << describe_qubits(qubits)
                                      << "\nprep:\n" << describe(prep) << "block:\n"
                                      << describe(block));
    const qubolt::Circuit fused = qubolt::fuse(to_ir(n, block), k);
    ASSERT_EQ(fused.ops.size(), 1u);
    if (k > 1) {
      const auto* gate = std::get_if<qubolt::MatrixGate>(&fused.ops.front());
      ASSERT_NE(gate, nullptr);
      ASSERT_EQ(gate->qubits.size(), qubits.size());
    }

    std::vector<std::complex<TypeParam>> want;
    {
      qubolt::cuda::StateVector<TypeParam> sv(n);
      run_ops(sv, prep);
      run_ops(sv, block);
      want = sv.amplitudes();
    }
    std::vector<std::complex<TypeParam>> got;
    {
      qubolt::cuda::StateVector<TypeParam> sv(n);
      run_ops(sv, prep);
      if (k == 1) {
        // fuse() emits a Gate for one qubit, so call apply_matrix directly.
        const auto& u = std::get<qubolt::Gate>(fused.ops.front()).u;
        sv.apply_matrix(qubits, {u.begin(), u.end()});
      } else {
        qubolt::run(sv, fused);
      }
      got = sv.amplitudes();
    }

    // No amplitude may be so small that the comparison says nothing about it.
    double smallest = 1.0;
    for (const auto& a : want)
      smallest = std::min(smallest, static_cast<double>(std::abs(a)));
    ASSERT_GT(smallest, 10.0 * tol);
    ASSERT_TRUE(vectors_match(got, want, tol));
  }
}

TYPED_TEST(CudaStateVectorTest, ApplyMatrixInvalidArguments) {
  constexpr int n = 7;
  constexpr std::uint64_t kSeed = 77;
  std::mt19937_64 rng(kSeed);
  const Circuit prep = entangled_circuit(n, rng);
  qubolt::cuda::StateVector<TypeParam> sv(n);
  run_ops(sv, prep);
  const auto before = sv.amplitudes();
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed);

  const auto rejects = [&sv](const std::vector<int>& qubits, std::size_t size) {
    EXPECT_THROW(sv.apply_matrix(qubits, std::vector<qubolt::cplx>(size, 1.0)),
                 std::invalid_argument)
        << describe_qubits(qubits) << ", matrix size " << size;
  };
  rejects({}, 1);
  rejects({0, 1, 2, 3, 4, 5}, 4096);
  rejects({0, 0}, 16);
  rejects({2, 4, 2}, 64);
  rejects({-1}, 4);
  rejects({n}, 4);
  rejects({0, n}, 16);
  for (const std::size_t size : {std::size_t{0}, std::size_t{4}, std::size_t{15}, std::size_t{17},
                                 std::size_t{64}})
    rejects({0, 1}, size);
  EXPECT_TRUE(vectors_match(sv.amplitudes(), before, 0.0));
}

TYPED_TEST(CudaStateVectorTest, MoveTransfersStateAndSourceThrows) {
  using Sv = qubolt::cuda::StateVector<TypeParam>;
  static_assert(!std::is_copy_constructible_v<Sv> && !std::is_copy_assignable_v<Sv>);
  static_assert(std::is_nothrow_move_constructible_v<Sv> && std::is_nothrow_move_assignable_v<Sv>);

  constexpr std::uint64_t kSeed = 31;
  std::mt19937_64 rng(kSeed);
  const Circuit circuit = entangled_circuit(4, rng);
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed << "\n" << describe(circuit));
  qubolt::StateVector want(4);
  run_ops(want, circuit);

  const auto expect_moved_from = [](Sv& sv) {
    EXPECT_THROW(sv.amplitudes(), qubolt::cuda::Error);
    EXPECT_THROW(sv.apply_1q(0, g::X), qubolt::cuda::Error);
    EXPECT_THROW(sv.apply_controlled_1q(0, 1, g::X), qubolt::cuda::Error);
    EXPECT_THROW(sv.apply_matrix({0}, {1.0, 0.0, 0.0, 1.0}), qubolt::cuda::Error);
    EXPECT_THROW(sv.probabilities(), qubolt::cuda::Error);
    EXPECT_THROW(sv.sample(1, 7), qubolt::cuda::Error);
  };

  Sv source(4);
  run_ops(source, circuit);
  Sv constructed(std::move(source));
  expect_moved_from(source);
  EXPECT_EQ(constructed.num_qubits(), 4);
  EXPECT_TRUE(amplitudes_match(constructed, want));

  Sv assigned(2);
  assigned = std::move(constructed);
  expect_moved_from(constructed);
  EXPECT_EQ(assigned.num_qubits(), 4);
  EXPECT_TRUE(amplitudes_match(assigned, want));

  // A moved-from object may be assigned to and used again.
  source = std::move(assigned);
  EXPECT_TRUE(amplitudes_match(source, want));
}

}  // namespace
