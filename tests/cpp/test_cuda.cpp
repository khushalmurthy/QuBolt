// CUDA backend vs the CPU backend on the same seeded circuits. Built only with
// QCSIM_ENABLE_CUDA=ON. Without a usable GPU every test here fails; none skips.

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

#include "qcsim/cuda/statevector.hpp"
#include "qcsim/gates.hpp"
#include "qcsim/statevector.hpp"

namespace {

namespace g = qcsim::gates;

// One gate, with a printable form so a failure shows the circuit.
struct Op {
  int control;  // -1 for an uncontrolled gate
  int target;
  qcsim::Mat2 u;
  std::string label;
};

using Circuit = std::vector<Op>;

std::string describe(const Circuit& circuit) {
  std::ostringstream out;
  for (const Op& op : circuit) {
    out << "  " << op.label;
    if (op.control >= 0) out << " control=" << op.control;
    out << " target=" << op.target << '\n';
  }
  return out.str();
}

Op random_u3(std::mt19937_64& rng, int control, int target) {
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
Circuit entangled_circuit(int n, std::mt19937_64& rng) {
  Circuit c;
  for (int q = 0; q < n; ++q) c.push_back(random_u3(rng, -1, q));
  for (int q = 0; q + 1 < n; ++q) c.push_back(random_u3(rng, q, q + 1));
  for (int q = n - 1; q > 0; --q) c.push_back(random_u3(rng, q, q - 1));
  for (int q = 0; q < n; ++q) c.push_back(random_u3(rng, -1, q));
  return c;
}

Circuit random_circuit(int n, int depth, std::mt19937_64& rng) {
  const std::vector<std::pair<const char*, qcsim::Mat2>> fixed = {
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

template <class State>
void run(State& sv, const Circuit& circuit) {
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

// Elementwise, so a global phase fails too. Reports only the first bad index, to
// keep large states from printing millions of failures. NaN counts as bad.
template <class Real>
::testing::AssertionResult amplitudes_match(const qcsim::cuda::StateVector<Real>& got_sv,
                                            const qcsim::StateVector& want_sv) {
  const auto got = got_sv.amplitudes();
  const auto& want = want_sv.amplitudes();
  if (got.size() != want.size())
    return ::testing::AssertionFailure() << "size " << got.size() << " vs " << want.size();
  for (std::size_t i = 0; i < want.size(); ++i) {
    const std::complex<double> a(got[i].real(), got[i].imag());
    if (!(std::abs(a - want[i]) <= tolerance<Real>()))
      return ::testing::AssertionFailure()
             << "first mismatch at index " << i << ": cuda " << a << ", cpu " << want[i]
             << ", difference " << std::abs(a - want[i]);
  }
  return ::testing::AssertionSuccess();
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
  void SetUp() override { ASSERT_NO_THROW(qcsim::cuda::StateVector<Real>{1}); }
};

using Reals = ::testing::Types<float, double>;
TYPED_TEST_SUITE(CudaStateVectorTest, Reals);

TYPED_TEST(CudaStateVectorTest, InitialState) {
  for (int n = 0; n <= 10; ++n) {
    const qcsim::cuda::StateVector<TypeParam> got(n);
    EXPECT_EQ(got.num_qubits(), n);
    EXPECT_TRUE(amplitudes_match(got, qcsim::StateVector(n))) << "n = " << n;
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

      qcsim::cuda::StateVector<TypeParam> got(n);
      qcsim::StateVector want(n);
      run(got, circuit);
      run(want, circuit);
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

        qcsim::cuda::StateVector<TypeParam> got(n);
        qcsim::StateVector want(n);
        run(got, circuit);
        run(want, circuit);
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

    qcsim::cuda::StateVector<TypeParam> got(n);
    qcsim::StateVector want(n);
    run(got, circuit);
    run(want, circuit);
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

  qcsim::cuda::StateVector<TypeParam> got(n);
  qcsim::StateVector want(n);
  run(got, circuit);
  run(want, circuit);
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
    qcsim::cuda::StateVector<TypeParam> sv(3);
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
  qcsim::cuda::StateVector<TypeParam> sv(3);
  prepare_sampling_state(sv, false);
  qcsim::cuda::StateVector<TypeParam> twin(3);
  prepare_sampling_state(twin, false);

  const auto first = sv.sample(kShots, 7);
  EXPECT_EQ(sv.sample(kShots, 7), first) << "seed 7";
  EXPECT_EQ(twin.sample(kShots, 7), first) << "seed 7";
  EXPECT_NE(sv.sample(kShots, 8), first) << "seeds 7 and 8";
}

TYPED_TEST(CudaStateVectorTest, ShotCounts) {
  const qcsim::cuda::StateVector<TypeParam> sv(2);
  EXPECT_TRUE(sv.sample(0, 7).empty());
  EXPECT_THROW(sv.sample(-1, 7), std::invalid_argument);
  EXPECT_THROW(sv.sample(std::numeric_limits<int>::min(), 7), std::invalid_argument);
}

TYPED_TEST(CudaStateVectorTest, NormAfterDeepCircuit) {
  constexpr int n = 8;
  for (std::uint64_t seed = 500; seed < 505; ++seed) {
    std::mt19937_64 rng(seed);
    const Circuit circuit = random_circuit(n, 200, rng);
    qcsim::cuda::StateVector<TypeParam> sv(n);
    run(sv, circuit);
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
    qcsim::cuda::StateVector<TypeParam> sv(3);
    prepare_sampling_state(sv, false);
    sv.apply_1q(1, qcsim::Mat2{scale, 0.0, 0.0, scale});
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
  qcsim::cuda::StateVector<TypeParam> sv(3);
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
  using Sv = qcsim::cuda::StateVector<TypeParam>;
  EXPECT_THROW(Sv{-1}, std::invalid_argument);
  EXPECT_THROW(Sv{std::numeric_limits<int>::min()}, std::invalid_argument);
  EXPECT_THROW(Sv{64}, std::invalid_argument);
  EXPECT_THROW(Sv{63}, std::invalid_argument);
  EXPECT_THROW(Sv{std::numeric_limits<int>::max()}, std::invalid_argument);
}

TYPED_TEST(CudaStateVectorTest, TooLargeForGpuMemoryThrowsError) {
  // 2^45 amplitudes pass the range check but need at least 256 TiB.
  try {
    const qcsim::cuda::StateVector<TypeParam> sv(45);
    FAIL() << "allocation of 45 qubits succeeded";
  } catch (const qcsim::cuda::Error& e) {
    EXPECT_NE(std::string(e.what()).find("not enough GPU memory"), std::string::npos) << e.what();
  }
  // The failure must not poison later calls.
  qcsim::cuda::StateVector<TypeParam> sv(2);
  EXPECT_NO_THROW(sv.apply_1q(0, g::H));
}

TYPED_TEST(CudaStateVectorTest, InvalidGateQubits) {
  for (const int n : {0, 1, 3}) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    qcsim::cuda::StateVector<TypeParam> sv(n);
    EXPECT_THROW(sv.apply_1q(-1, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_1q(n, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(-1, 0, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(n, 0, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(0, -1, g::X), std::invalid_argument);
    EXPECT_THROW(sv.apply_controlled_1q(0, n, g::X), std::invalid_argument);
    for (int q = 0; q < n; ++q)
      EXPECT_THROW(sv.apply_controlled_1q(q, q, g::X), std::invalid_argument) << "qubit " << q;
    // Rejected calls leave the state untouched.
    EXPECT_TRUE(amplitudes_match(sv, qcsim::StateVector(n)));
  }
}

TYPED_TEST(CudaStateVectorTest, MoveTransfersStateAndSourceThrows) {
  using Sv = qcsim::cuda::StateVector<TypeParam>;
  static_assert(!std::is_copy_constructible_v<Sv> && !std::is_copy_assignable_v<Sv>);
  static_assert(std::is_nothrow_move_constructible_v<Sv> && std::is_nothrow_move_assignable_v<Sv>);

  constexpr std::uint64_t kSeed = 31;
  std::mt19937_64 rng(kSeed);
  const Circuit circuit = entangled_circuit(4, rng);
  SCOPED_TRACE(::testing::Message() << "seed " << kSeed << "\n" << describe(circuit));
  qcsim::StateVector want(4);
  run(want, circuit);

  const auto expect_moved_from = [](Sv& sv) {
    EXPECT_THROW(sv.amplitudes(), qcsim::cuda::Error);
    EXPECT_THROW(sv.apply_1q(0, g::X), qcsim::cuda::Error);
    EXPECT_THROW(sv.apply_controlled_1q(0, 1, g::X), qcsim::cuda::Error);
    EXPECT_THROW(sv.probabilities(), qcsim::cuda::Error);
    EXPECT_THROW(sv.sample(1, 7), qcsim::cuda::Error);
  };

  Sv source(4);
  run(source, circuit);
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
