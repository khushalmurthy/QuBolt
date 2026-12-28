// Times whole circuits on the CUDA backend, unfused and fused into blocks of up
// to k = 1..5 qubits. Usage: bench_fusion [out.csv].
//
// Fusion trades passes over the state for arithmetic, and the arithmetic doubles
// with each extra qubit. The best k therefore depends on the GPU, the precision
// and the circuit, so each circuit is reported separately.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "qcsim/circuit.hpp"
#include "qcsim/cuda/statevector.hpp"
#include "qcsim/gates.hpp"
#include "qcsim/passes/fusion.hpp"

namespace {

using namespace qcsim::bench;

constexpr int kQubits = 28;
constexpr int kMaxFusedQubits = 5;
constexpr int kRandomLayers = 10;
constexpr std::uint64_t kSeed = 1;
// A run takes seconds, so launch latency is negligible and few runs are enough.
constexpr int kWarmupRuns = 1;
constexpr int kTimedRuns = 5;

struct NamedCircuit {
  const char* name;
  qcsim::Circuit circuit;
};

// Each layer is a random u3 on every qubit, then CX on a random pairing. Numbers
// come straight from the engine because the standard distributions differ between
// libraries, and every machine must time the same circuit.
qcsim::Circuit random_circuit() {
  std::mt19937_64 rng(kSeed);
  const auto angle = [&rng] {
    const double unit = static_cast<double>(rng() >> 11) * 0x1.0p-53;
    return (2 * unit - 1) * std::numbers::pi;
  };
  std::vector<int> order(kQubits);
  std::iota(order.begin(), order.end(), 0);

  qcsim::Circuit c;
  c.num_qubits = kQubits;
  for (int layer = 0; layer < kRandomLayers; ++layer) {
    for (int q = 0; q < kQubits; ++q) {
      const double theta = angle();
      const double phi = angle();
      const double lambda = angle();
      c.ops.push_back(qcsim::Gate{-1, q, qcsim::gates::u3(theta, phi, lambda)});
    }
    for (std::size_t i = order.size() - 1; i > 0; --i)
      std::swap(order[i], order[static_cast<std::size_t>(rng() % (i + 1))]);
    for (std::size_t i = 0; i + 1 < order.size(); i += 2)
      c.ops.push_back(qcsim::Gate{order[i], order[i + 1], qcsim::gates::X});
  }
  return c;
}

// Textbook QFT in Qiskit order, including the final swaps (three CX each).
qcsim::Circuit qft_circuit() {
  qcsim::Circuit c;
  c.num_qubits = kQubits;
  for (int target = kQubits - 1; target >= 0; --target) {
    c.ops.push_back(qcsim::Gate{-1, target, qcsim::gates::H});
    for (int control = target - 1; control >= 0; --control) {
      const double theta = std::ldexp(std::numbers::pi, control - target);
      c.ops.push_back(
          qcsim::Gate{control, target, qcsim::Mat2{1.0, 0.0, 0.0, std::polar(1.0, theta)}});
    }
  }
  for (int low = 0; low < kQubits / 2; ++low) {
    const int high = kQubits - 1 - low;
    c.ops.push_back(qcsim::Gate{low, high, qcsim::gates::X});
    c.ops.push_back(qcsim::Gate{high, low, qcsim::gates::X});
    c.ops.push_back(qcsim::Gate{low, high, qcsim::gates::X});
  }
  return c;
}

template <class Real>
double median_circuit_ms(qcsim::cuda::StateVector<Real>& state, const qcsim::Circuit& circuit) {
  // Gate cost does not depend on the amplitudes, so runs continue from the
  // previous state instead of resetting it.
  const auto launch = [&] { qcsim::run(state, circuit); };
  for (int i = 0; i < kWarmupRuns; ++i) run_ns(launch, 1);
  std::vector<double> times(kTimedRuns);
  for (double& t : times) t = run_ns(launch, 1) / 1e6;
  static_assert(kTimedRuns % 2 == 1, "the median is the middle element");
  std::nth_element(times.begin(), times.begin() + kTimedRuns / 2, times.end());
  return times[kTimedRuns / 2];
}

// max_fused_qubits 0 means unfused.
template <class Real>
void bench_circuit(std::ofstream& csv, const GpuInfo& info, const char* precision,
                   qcsim::cuda::StateVector<Real>& state, const NamedCircuit& input) {
  double unfused_ms = 0;
  for (int k = 0; k <= kMaxFusedQubits; ++k) {
    double fusion_ms = 0;
    qcsim::Circuit fused;
    if (k > 0) {
      const auto start = std::chrono::steady_clock::now();
      fused = qcsim::fuse(input.circuit, k);
      const auto stop = std::chrono::steady_clock::now();
      fusion_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    }
    const qcsim::Circuit& circuit = k > 0 ? fused : input.circuit;
    const double ms = median_circuit_ms(state, circuit);
    if (k == 0) unfused_ms = ms;

    const std::string label = k > 0 ? std::to_string(k) : "unfused";
    std::printf("%-8s %-10s %8s %6zu %6zu %11.3f %12.1f %8.2fx\n", input.name, precision,
                label.c_str(), input.circuit.ops.size(), circuit.ops.size(), fusion_ms, ms,
                unfused_ms / ms);
    std::fflush(stdout);
    csv << csv_quoted(info.gpu) << ',' << info.driver_version << ',' << info.cuda_driver_version
        << ',' << info.cuda_runtime_version << ',' << info.cuda_toolkit_version << ','
        << input.name << ',' << precision << ',' << kQubits << ',' << k << ','
        << input.circuit.ops.size() << ',' << circuit.ops.size() << ',' << fusion_ms << ','
        << kTimedRuns << ',' << ms << ',' << unfused_ms / ms << '\n';
    if (!csv.flush()) throw std::runtime_error("writing the CSV failed");
  }
}

// Returns false if the precision was skipped for lack of GPU memory.
template <class Real>
bool bench(std::ofstream& csv, const GpuInfo& info, const char* precision,
           const std::vector<NamedCircuit>& circuits) {
  try {
    qcsim::cuda::StateVector<Real> state = make_state<Real>(kQubits);
    for (const NamedCircuit& c : circuits) bench_circuit(csv, info, precision, state, c);
    return true;
  } catch (const OutOfMemory& e) {
    std::fprintf(stderr, "skipping %s: %s\n", precision, e.what());
    return false;
  }
}

int run_all(const char* path) {
  const GpuInfo info = query_gpu();
  // Opened before measuring, so a bad path fails at once.
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error(std::string("cannot open ") + path);
  csv << std::setprecision(10)
      << "gpu,driver_version,cuda_driver_version,cuda_runtime_version,cuda_toolkit_version,"
         "circuit,precision,qubits,max_fused_qubits,gates,operations,fusion_ms,timed_runs,"
         "median_ms_per_circuit,speedup_vs_unfused\n";

  std::printf("GPU: %s\nDriver: %s\nCUDA: driver supports %s, runtime %s, toolkit %s\n\n",
              info.gpu.c_str(), info.driver_version.c_str(), info.cuda_driver_version.c_str(),
              info.cuda_runtime_version.c_str(), info.cuda_toolkit_version.c_str());
  std::printf("%-8s %-10s %8s %6s %6s %11s %12s %9s\n", "circuit", "precision", "k", "gates",
              "ops", "fusion ms", "circuit ms", "speedup");

  const std::vector<NamedCircuit> circuits = {{"random", random_circuit()},
                                              {"qft", qft_circuit()}};
  bool complete = bench<float>(csv, info, "complex64", circuits);
  complete &= bench<double>(csv, info, "complex128", circuits);

  csv.close();
  if (!csv) throw std::runtime_error("writing the CSV failed");
  if (!complete) std::fprintf(stderr, "incomplete: some configurations were skipped\n");
  return complete ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run_all(argc > 1 ? argv[1] : "bench_fusion.csv");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
