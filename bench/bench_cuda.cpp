// Measures how close the CUDA backend's gates get to the GPU's practical memory
// bandwidth. Compiled as CUDA (see CMakeLists.txt).
//
// Usage: bench_cuda [out.csv]
//        bench_cuda --check-sampler   tests whether polling the clocks during the
//                                     timed runs changes the times
//
// The reference is measured at each size. At 20 qubits the state can fit in the
// L2 cache of a large GPU, and those rows then show cache, not DRAM, bandwidth.

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "circuits.hpp"
#include "common.hpp"
#include "qubolt/cuda/statevector.hpp"
#include "qubolt/gates.hpp"

namespace {

using namespace qubolt::bench;

// The same launch geometry and grid-stride loop as the library kernels
// (src/cuda/statevector.cu), so that the reference differs from a gate only in
// its access pattern and arithmetic.
constexpr int kBlockSize = 256;
constexpr std::size_t kMaxBlocks = std::size_t{1} << 12;

constexpr int kQubitCounts[] = {20, 24, 28};
constexpr int kMaxMatrixQubits = 5;
constexpr int kTimedRuns = 15;
constexpr int kMinWarmupRuns = 5;
constexpr double kMinWarmupNs = 100e6;
// A run must be long enough that launch and synchronize latency do not matter.
constexpr double kMinRunNs = 2e6;
constexpr std::size_t kMaxBatch = std::size_t{1} << 20;

int grid_blocks(std::size_t items) {
  return static_cast<int>(std::min((items + kBlockSize - 1) / kBlockSize, kMaxBlocks));
}

// Reads and writes every element once, in order. `s` is a runtime argument, so
// the multiplication cannot be optimized away.
template <class Real>
__global__ void scale_kernel(thrust::complex<Real>* a, std::size_t count, Real s) {
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += step) {
    a[i] = a[i] * s;
  }
}

struct DeviceFree {
  void operator()(void* ptr) const noexcept {
    if (cudaFree(ptr) != cudaSuccess) cudaGetLastError();
  }
};
using DeviceBuffer = std::unique_ptr<void, DeviceFree>;

DeviceBuffer allocate_zeroed(std::size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, bytes);
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    throw OutOfMemory("cannot allocate " + std::to_string(bytes) + " bytes");
  }
  check(status, "cudaMalloc");
  DeviceBuffer buffer(ptr);
  check(cudaMemset(ptr, 0, bytes), "cudaMemset");
  return buffer;
}

struct Timing {
  std::size_t batch;
  double median_ns;  // per call, as are the next two
  double min_ns;
  double max_ns;
  Telemetry telemetry;
};

// Warms up and returns how many launches make one run long enough.
template <class Launch>
std::size_t warm_up(const Launch& launch) {
  // Warm up until GPU clocks have ramped, and only then size the batch.
  double warmup_ns = 0;
  for (int runs = 0; runs < kMinWarmupRuns || warmup_ns < kMinWarmupNs; ++runs)
    warmup_ns += run_ns(launch, 1);

  std::size_t batch = 1;
  while (batch < kMaxBatch && run_ns(launch, batch) < kMinRunNs) batch *= 2;
  for (int runs = 0; runs < kMinWarmupRuns; ++runs) run_ns(launch, batch);
  return batch;
}

template <class Launch>
Timing time_runs(const Launch& launch, std::size_t batch, const GpuSampler* sampler) {
  Timing timing{batch, 0, 0, 0, {}};
  std::vector<double> times(kTimedRuns);
  {
    // One window over all runs: a single run can be shorter than the interval.
    std::optional<GpuSampler::Window> window;
    if (sampler) window.emplace(*sampler, timing.telemetry);
    for (double& t : times) t = run_ns(launch, batch) / static_cast<double>(batch);
  }
  static_assert(kTimedRuns % 2 == 1, "the median is the middle element");
  std::sort(times.begin(), times.end());
  timing.median_ns = times[kTimedRuns / 2];
  timing.min_ns = times.front();
  timing.max_ns = times.back();
  return timing;
}

// The one timing procedure, shared by the reference kernel and the gates.
template <class Launch>
Timing measure(const Launch& launch, const GpuSampler& sampler) {
  const std::size_t batch = warm_up(launch);
  return time_runs(launch, batch, &sampler);
}

struct Row {
  const char* operation;
  int control;  // -1 where it does not apply
  int target;   // -1 where it does not apply
  Timing timing;
  std::size_t bytes;               // read plus written per call
  std::vector<int> matrix_qubits;  // apply_matrix only
};

// Bytes per nanosecond is GB/s with GB = 1e9 bytes.
double gb_per_s(const Row& row) {
  return static_cast<double>(row.bytes) / row.timing.median_ns;
}

void print_row(const Row& row, const char* precision, int qubits, double reference_gb_per_s) {
  const std::string control = row.control < 0 ? "-" : std::to_string(row.control);
  const std::string target = !row.matrix_qubits.empty() ? join_qubits(row.matrix_qubits, ',')
                             : row.target < 0           ? "-"
                                                        : std::to_string(row.target);
  std::printf("%-10s %6d  %-19s %7s %14s %7zu %14.1f %9.2f %7.1f%%  %s\n", precision, qubits,
              row.operation, control.c_str(), target.c_str(), row.timing.batch,
              row.timing.median_ns, gb_per_s(row), 100 * gb_per_s(row) / reference_gb_per_s,
              telemetry_text(row.timing.telemetry).c_str());
  std::fflush(stdout);
}

// Measures one (precision, qubit count) configuration. The reference row is first.
template <class Real>
std::vector<Row> run_config(const char* precision, int qubits, const GpuSampler& sampler) {
  using Complex = thrust::complex<Real>;
  const std::size_t size = std::size_t{1} << qubits;
  const std::size_t state_bytes = size * sizeof(Complex);
  std::vector<Row> rows;
  double reference = 0;

  const auto add = [&](const char* operation, int control, int target, std::size_t bytes,
                       const auto& launch, const std::vector<int>& matrix_qubits = {}) {
    rows.push_back({operation, control, target, measure(launch, sampler), bytes, matrix_qubits});
    if (rows.size() == 1) reference = gb_per_s(rows.front());
    print_row(rows.back(), precision, qubits, reference);
  };

  {
    // Scoped, so the buffer is freed before the state is allocated.
    const DeviceBuffer buffer = allocate_zeroed(state_bytes);
    auto* a = static_cast<Complex*>(buffer.get());
    add("reference", -1, -1, 2 * state_bytes, [&] {
      scale_kernel<Real><<<grid_blocks(size), kBlockSize>>>(a, size, Real{-1});
      check(cudaGetLastError(), "scale kernel launch");
    });
  }

  qubolt::cuda::StateVector<Real> state = make_state<Real>(qubits);
  // Dense and complex, so no term of the 2x2 product is trivially zero or real.
  const qubolt::Mat2 u = qubolt::gates::u3(0.7, 1.1, 1.9);

  // Every amplitude is read and written.
  for (int target = 0; target < qubits; ++target)
    add("apply_1q", -1, target, 2 * state_bytes, [&] { state.apply_1q(target, u); });

  // Only the control = 1 half is read and written. These are the bytes the gate
  // needs, not the cache lines moved: with a low control qubit the untouched
  // amplitudes share lines with the touched ones and are transferred anyway, so
  // such a gate scores low.
  const int mid = qubits / 2;
  const std::pair<int, int> pairs[] = {{0, 1},
                                       {1, 0},
                                       {mid - 1, mid},
                                       {mid, mid - 1},
                                       {qubits - 2, qubits - 1},
                                       {qubits - 1, qubits - 2}};
  for (const auto& [control, target] : pairs) {
    add("apply_controlled_1q", control, target, state_bytes,
        [&, c = control, t = target] { state.apply_controlled_1q(c, t, u); });
  }

  // One gate per matrix size, so that a slow size shows without a whole circuit.
  for (int k = 1; k <= kMaxMatrixQubits; ++k) {
    const std::vector<qubolt::cplx> matrix = dense_unitary(k);
    for (const std::vector<int>& targets : target_sets(qubits, k))
      add(
          "apply_matrix", -1, -1, 2 * state_bytes, [&] { state.apply_matrix(targets, matrix); },
          targets);
  }
  return rows;
}

void write_rows(std::ofstream& csv, const GpuInfo& info, const char* precision, int qubits,
                const std::vector<Row>& rows) {
  const double reference = gb_per_s(rows.front());
  for (const Row& row : rows) {
    csv << csv_quoted(info.gpu) << ',' << info.driver_version << ',' << info.cuda_driver_version
        << ',' << info.cuda_runtime_version << ',' << info.cuda_toolkit_version << ',' << precision
        << ',' << qubits << ',' << row.operation << ',';
    if (row.control >= 0) csv << row.control;
    csv << ',';
    if (row.target >= 0) csv << row.target;
    csv << ',' << row.timing.batch << ',' << kTimedRuns << ',' << row.timing.median_ns << ','
        << row.bytes << ',' << gb_per_s(row) << ',' << 100 * gb_per_s(row) / reference << ','
        << row.timing.min_ns << ',' << row.timing.max_ns << ','
        << join_qubits(row.matrix_qubits, ' ') << ',';
    write_telemetry(csv, row.timing.telemetry);
    csv << '\n';
  }
  if (!csv.flush()) throw std::runtime_error("writing the CSV failed");
}

// Returns false if the configuration was skipped for lack of GPU memory.
template <class Real>
bool bench(std::ofstream& csv, const GpuInfo& info, const GpuSampler& sampler,
           const char* precision, int qubits) {
  try {
    write_rows(csv, info, precision, qubits, run_config<Real>(precision, qubits, sampler));
    return true;
  } catch (const OutOfMemory& e) {
    std::fprintf(stderr, "skipping %s at %d qubits: %s\n", precision, qubits, e.what());
    return false;
  }
}

// Alternates blocks of timed runs with and without polling, so that clock drift
// hits both alike. Polling is harmless if it moves the median by less than the
// medians of the blocks without it differ among themselves. That allowance is kept
// between 1% and 3%, so that one noisy block cannot excuse a real change.
template <class Launch>
bool sampler_is_harmless(const char* name, const GpuSampler& sampler, const Launch& launch) {
  constexpr int kBlocks = 5;
  const std::size_t batch = warm_up(launch);
  std::vector<double> off, on;
  std::size_t samples = 0;
  for (int block = 0; block < kBlocks; ++block) {
    // Which of the two goes first alternates as well.
    for (const bool polled : {block % 2 != 0, block % 2 == 0}) {
      const Timing timing = time_runs(launch, batch, polled ? &sampler : nullptr);
      (polled ? on : off).push_back(timing.median_ns);
      samples += timing.telemetry.samples;
    }
  }
  std::sort(off.begin(), off.end());
  std::sort(on.begin(), on.end());
  const double off_median = off[kBlocks / 2];
  const double change = on[kBlocks / 2] / off_median - 1;
  const double spread = (off.back() - off.front()) / off_median;
  const bool ok = samples > 0 && std::abs(change) <= std::clamp(spread, 0.01, 0.03);
  std::printf(
      "%-28s off %.1f ns, on %.1f ns, change %+.2f%%, spread without %.2f%%, "
      "%zu samples: %s\n",
      name, off_median, on[kBlocks / 2], 100 * change, 100 * spread, samples,
      ok        ? "ok"
      : samples ? "POLLING CHANGES THE TIMES"
                : "NO SAMPLES");
  std::fflush(stdout);
  return ok;
}

int check_sampler() {
  const GpuInfo info = query_gpu();
  const GpuSampler sampler;
  std::printf("GPU: %s, driver %s\n", info.gpu.c_str(), info.driver_version.c_str());
  bool ok = true;
  // Short launches, where a delay would show most, then long ones.
  for (const auto& [qubits, k] : {std::pair{20, 1}, std::pair{24, 1}, std::pair{28, 5}}) {
    qubolt::cuda::StateVector<float> state = make_state<float>(qubits);
    const std::vector<int> targets = target_sets(qubits, k)[1];
    const std::vector<qubolt::cplx> matrix = dense_unitary(k);
    const std::string name =
        std::to_string(qubits) + " qubits, k=" + std::to_string(k) + " complex64:";
    ok &= sampler_is_harmless(name.c_str(), sampler, [&] { state.apply_matrix(targets, matrix); });
  }
  return ok ? 0 : 1;
}

int run(const char* path) {
  const GpuInfo info = query_gpu();
  const GpuSampler sampler;
  // Opened before measuring, so a bad path fails at once.
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error(std::string("cannot open ") + path);
  csv << std::setprecision(10)
      << "gpu,driver_version,cuda_driver_version,cuda_runtime_version,cuda_toolkit_version,"
         "precision,qubits,operation,control,target,batch,timed_runs,median_ns_per_gate,"
         "bytes_per_gate,gb_per_s,percent_of_reference,min_ns_per_gate,max_ns_per_gate,"
         "matrix_qubits,"
      << kTelemetryHeader << '\n';

  std::printf("GPU: %s\nDriver: %s\nCUDA: driver supports %s, runtime %s, toolkit %s\n\n",
              info.gpu.c_str(), info.driver_version.c_str(), info.cuda_driver_version.c_str(),
              info.cuda_runtime_version.c_str(), info.cuda_toolkit_version.c_str());
  std::printf("%-10s %6s  %-19s %7s %14s %7s %14s %9s %8s  %s\n", "precision", "qubits",
              "operation", "control", "target", "batch", "ns/gate", "GB/s", "% ref",
              "SM MHz min/median, throttle");

  bool complete = true;
  for (const int qubits : kQubitCounts) {
    complete &= bench<float>(csv, info, sampler, "complex64", qubits);
    complete &= bench<double>(csv, info, sampler, "complex128", qubits);
  }

  csv.close();
  if (!csv) throw std::runtime_error("writing the CSV failed");
  if (!complete) std::fprintf(stderr, "incomplete: some configurations were skipped\n");
  return complete ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string_view(argv[1]) == "--check-sampler") return check_sampler();
    return run(argc > 1 ? argv[1] : "bench_cuda.csv");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
