// Measures how close the CUDA backend's gates get to the GPU's practical memory
// bandwidth. Usage: bench_cuda [out.csv]. Compiled as CUDA (see CMakeLists.txt).
//
// The reference is measured at each size. At 20 qubits the state can fit in the
// L2 cache of a large GPU, and those rows then show cache, not DRAM, bandwidth.

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "qcsim/cuda/statevector.hpp"
#include "qcsim/gates.hpp"

namespace {

using namespace qcsim::bench;

// The same launch geometry and grid-stride loop as the library kernels
// (src/cuda/statevector.cu), so that the reference differs from a gate only in
// its access pattern and arithmetic.
constexpr int kBlockSize = 256;
constexpr std::size_t kMaxBlocks = std::size_t{1} << 12;

constexpr int kQubitCounts[] = {20, 24, 28};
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
  double median_ns;  // per call
};

// The one timing procedure, shared by the reference kernel and the gates.
template <class Launch>
Timing measure(const Launch& launch) {
  // Warm up until GPU clocks have ramped, and only then size the batch.
  double warmup_ns = 0;
  for (int runs = 0; runs < kMinWarmupRuns || warmup_ns < kMinWarmupNs; ++runs)
    warmup_ns += run_ns(launch, 1);

  std::size_t batch = 1;
  while (batch < kMaxBatch && run_ns(launch, batch) < kMinRunNs) batch *= 2;
  for (int runs = 0; runs < kMinWarmupRuns; ++runs) run_ns(launch, batch);

  std::vector<double> times(kTimedRuns);
  for (double& t : times) t = run_ns(launch, batch) / static_cast<double>(batch);
  static_assert(kTimedRuns % 2 == 1, "the median is the middle element");
  std::nth_element(times.begin(), times.begin() + kTimedRuns / 2, times.end());
  return {batch, times[kTimedRuns / 2]};
}

struct Row {
  const char* operation;
  int control;  // -1 where it does not apply
  int target;   // -1 where it does not apply
  Timing timing;
  std::size_t bytes;  // read plus written per call
};

// Bytes per nanosecond is GB/s with GB = 1e9 bytes.
double gb_per_s(const Row& row) {
  return static_cast<double>(row.bytes) / row.timing.median_ns;
}

void print_row(const Row& row, const char* precision, int qubits, double reference_gb_per_s) {
  const std::string control = row.control < 0 ? "-" : std::to_string(row.control);
  const std::string target = row.target < 0 ? "-" : std::to_string(row.target);
  std::printf("%-10s %6d  %-19s %7s %6s %7zu %14.1f %9.2f %7.1f%%\n", precision, qubits,
              row.operation, control.c_str(), target.c_str(), row.timing.batch,
              row.timing.median_ns, gb_per_s(row), 100 * gb_per_s(row) / reference_gb_per_s);
  std::fflush(stdout);
}

// Measures one (precision, qubit count) configuration. The reference row is first.
template <class Real>
std::vector<Row> run_config(const char* precision, int qubits) {
  using Complex = thrust::complex<Real>;
  const std::size_t size = std::size_t{1} << qubits;
  const std::size_t state_bytes = size * sizeof(Complex);
  std::vector<Row> rows;
  double reference = 0;

  const auto add = [&](const char* operation, int control, int target, std::size_t bytes,
                       const auto& launch) {
    rows.push_back({operation, control, target, measure(launch), bytes});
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

  qcsim::cuda::StateVector<Real> state = make_state<Real>(qubits);
  // Dense and complex, so no term of the 2x2 product is trivially zero or real.
  const qcsim::Mat2 u = qcsim::gates::u3(0.7, 1.1, 1.9);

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
        << row.bytes << ',' << gb_per_s(row) << ',' << 100 * gb_per_s(row) / reference << '\n';
  }
  if (!csv.flush()) throw std::runtime_error("writing the CSV failed");
}

// Returns false if the configuration was skipped for lack of GPU memory.
template <class Real>
bool bench(std::ofstream& csv, const GpuInfo& info, const char* precision, int qubits) {
  try {
    write_rows(csv, info, precision, qubits, run_config<Real>(precision, qubits));
    return true;
  } catch (const OutOfMemory& e) {
    std::fprintf(stderr, "skipping %s at %d qubits: %s\n", precision, qubits, e.what());
    return false;
  }
}

int run(const char* path) {
  const GpuInfo info = query_gpu();
  // Opened before measuring, so a bad path fails at once.
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error(std::string("cannot open ") + path);
  csv << std::setprecision(10)
      << "gpu,driver_version,cuda_driver_version,cuda_runtime_version,cuda_toolkit_version,"
         "precision,qubits,operation,control,target,batch,timed_runs,median_ns_per_gate,"
         "bytes_per_gate,gb_per_s,percent_of_reference\n";

  std::printf("GPU: %s\nDriver: %s\nCUDA: driver supports %s, runtime %s, toolkit %s\n\n",
              info.gpu.c_str(), info.driver_version.c_str(), info.cuda_driver_version.c_str(),
              info.cuda_runtime_version.c_str(), info.cuda_toolkit_version.c_str());
  std::printf("%-10s %6s  %-19s %7s %6s %7s %14s %9s %8s\n", "precision", "qubits", "operation",
              "control", "target", "batch", "ns/gate", "GB/s", "% ref");

  bool complete = true;
  for (const int qubits : kQubitCounts) {
    complete &= bench<float>(csv, info, "complex64", qubits);
    complete &= bench<double>(csv, info, "complex128", qubits);
  }

  csv.close();
  if (!csv) throw std::runtime_error("writing the CSV failed");
  if (!complete) std::fprintf(stderr, "incomplete: some configurations were skipped\n");
  return complete ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc > 1 ? argv[1] : "bench_cuda.csv");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
