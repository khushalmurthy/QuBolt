// Times whole circuits on the CUDA backend, unfused and fused into blocks of up
// to k = 1..5 qubits. Usage: bench_fusion [out.csv].
//
// Fusion trades passes over the state for arithmetic, and the arithmetic doubles
// with each extra qubit. The best k therefore depends on the GPU, the precision
// and the circuit, so each circuit is reported separately.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

#include "circuits.hpp"
#include "common.hpp"
#include "qubolt/circuit.hpp"
#include "qubolt/cuda/statevector.hpp"
#include "qubolt/passes/fusion.hpp"

namespace {

using namespace qubolt::bench;

constexpr int kQubits = 28;
constexpr int kMaxFusedQubits = 5;
// A run takes seconds, so launch latency is negligible and few runs are enough.
constexpr int kWarmupRuns = 1;
constexpr int kTimedRuns = 5;

template <class Real>
double median_circuit_ms(qubolt::cuda::StateVector<Real>& state, const qubolt::Circuit& circuit,
                         const GpuSampler& sampler, Telemetry& telemetry) {
  // Gate cost does not depend on the amplitudes, so runs continue from the
  // previous state instead of resetting it.
  const auto launch = [&] { qubolt::run(state, circuit); };
  for (int i = 0; i < kWarmupRuns; ++i) run_ns(launch, 1);
  std::vector<double> times(kTimedRuns);
  {
    const GpuSampler::Window window(sampler, telemetry);
    for (double& t : times) t = run_ns(launch, 1) / 1e6;
  }
  static_assert(kTimedRuns % 2 == 1, "the median is the middle element");
  std::nth_element(times.begin(), times.begin() + kTimedRuns / 2, times.end());
  return times[kTimedRuns / 2];
}

// max_fused_qubits 0 means unfused.
template <class Real>
void bench_circuit(std::ofstream& csv, const GpuInfo& info, const GpuSampler& sampler,
                   const char* precision, qubolt::cuda::StateVector<Real>& state,
                   const NamedCircuit& input) {
  double unfused_ms = 0;
  for (int k = 0; k <= kMaxFusedQubits; ++k) {
    double fusion_ms = 0;
    qubolt::Circuit fused;
    if (k > 0) {
      const auto start = std::chrono::steady_clock::now();
      fused = qubolt::fuse(input.circuit, k);
      const auto stop = std::chrono::steady_clock::now();
      fusion_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    }
    const qubolt::Circuit& circuit = k > 0 ? fused : input.circuit;
    Telemetry telemetry;
    const double ms = median_circuit_ms(state, circuit, sampler, telemetry);
    if (k == 0) unfused_ms = ms;

    const std::string label = k > 0 ? std::to_string(k) : "unfused";
    std::printf("%-8s %-10s %8s %6zu %6zu %11.3f %12.1f %8.2fx  %s\n", input.name, precision,
                label.c_str(), input.circuit.ops.size(), circuit.ops.size(), fusion_ms, ms,
                unfused_ms / ms, telemetry_text(telemetry).c_str());
    std::fflush(stdout);
    csv << csv_quoted(info.gpu) << ',' << info.driver_version << ',' << info.cuda_driver_version
        << ',' << info.cuda_runtime_version << ',' << info.cuda_toolkit_version << ',' << input.name
        << ',' << precision << ',' << kQubits << ',' << k << ',' << input.circuit.ops.size() << ','
        << circuit.ops.size() << ',' << fusion_ms << ',' << kTimedRuns << ',' << ms << ','
        << unfused_ms / ms << ',';
    write_telemetry(csv, telemetry);
    csv << '\n';
    if (!csv.flush()) throw std::runtime_error("writing the CSV failed");
  }
}

// Returns false if the precision was skipped for lack of GPU memory.
template <class Real>
bool bench(std::ofstream& csv, const GpuInfo& info, const GpuSampler& sampler,
           const char* precision, const std::vector<NamedCircuit>& circuits) {
  try {
    qubolt::cuda::StateVector<Real> state = make_state<Real>(kQubits);
    for (const NamedCircuit& c : circuits) bench_circuit(csv, info, sampler, precision, state, c);
    return true;
  } catch (const OutOfMemory& e) {
    std::fprintf(stderr, "skipping %s: %s\n", precision, e.what());
    return false;
  }
}

int run_all(const char* path) {
  const GpuInfo info = query_gpu();
  const GpuSampler sampler;
  // Opened before measuring, so a bad path fails at once.
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error(std::string("cannot open ") + path);
  csv << std::setprecision(10)
      << "gpu,driver_version,cuda_driver_version,cuda_runtime_version,cuda_toolkit_version,"
         "circuit,precision,qubits,max_fused_qubits,gates,operations,fusion_ms,timed_runs,"
         "median_ms_per_circuit,speedup_vs_unfused,"
      << kTelemetryHeader << '\n';

  std::printf("GPU: %s\nDriver: %s\nCUDA: driver supports %s, runtime %s, toolkit %s\n\n",
              info.gpu.c_str(), info.driver_version.c_str(), info.cuda_driver_version.c_str(),
              info.cuda_runtime_version.c_str(), info.cuda_toolkit_version.c_str());
  std::printf("%-8s %-10s %8s %6s %6s %11s %12s %9s  %s\n", "circuit", "precision", "k", "gates",
              "ops", "fusion ms", "circuit ms", "speedup", "SM MHz min/median, throttle");

  const std::vector<NamedCircuit> circuits = {{"random", random_circuit(kQubits)},
                                              {"qft", qft_circuit(kQubits)}};
  bool complete = bench<float>(csv, info, sampler, "complex64", circuits);
  complete &= bench<double>(csv, info, sampler, "complex128", circuits);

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
