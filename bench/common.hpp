#pragma once

// Helpers shared by the CUDA benchmarks. Include only from files compiled as CUDA.

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "qcsim/cuda/statevector.hpp"

namespace qcsim::bench {

// A configuration that does not fit in GPU memory: skipped, not fatal.
class OutOfMemory : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline void check(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  cudaGetLastError();  // reset, so it is not reported again
  throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(status));
}

// The library has one error type, so running out of memory is recognised from
// its message: either its own up-front test or a failed cudaMalloc.
template <class Real>
qcsim::cuda::StateVector<Real> make_state(int qubits) {
  try {
    return qcsim::cuda::StateVector<Real>(qubits);
  } catch (const qcsim::cuda::Error& e) {
    const std::string message = e.what();
    if (message.find("not enough GPU memory") != std::string::npos ||
        message.find(cudaGetErrorString(cudaErrorMemoryAllocation)) != std::string::npos)
      throw OutOfMemory(message);
    throw;
  }
}

// Wall time of `batch` back-to-back launches. Launches are asynchronous, so the
// device is synchronized before the clock starts and before it stops; the second
// synchronize also reports errors from running the kernels.
template <class Launch>
double run_ns(const Launch& launch, std::size_t batch) {
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < batch; ++i) launch();
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  const auto stop = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(stop - start).count();
}

struct GpuInfo {
  std::string gpu;
  std::string driver_version;
  std::string cuda_driver_version;  // newest CUDA version the driver supports
  std::string cuda_runtime_version;
  std::string cuda_toolkit_version;
};

// CUDA encodes versions as 1000 * major + 10 * minor.
inline std::string major_minor(int version) {
  return std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
}

// The runtime API does not expose the driver version, so ask nvidia-smi.
inline std::string driver_version() {
  std::string version;
  if (FILE* pipe = popen("nvidia-smi --query-gpu=driver_version --format=csv,noheader", "r")) {
    char line[128];
    if (std::fgets(line, sizeof(line), pipe)) version = line;
    // Drain the other GPUs' lines, so nvidia-smi is not cut off mid-write.
    while (std::fgets(line, sizeof(line), pipe)) {
    }
    if (pclose(pipe) != 0) version.clear();
  }
  const char* const space = " \t\r\n";
  version.erase(version.find_last_not_of(space) + 1);
  version.erase(0, version.find_first_not_of(space));
  if (version.empty()) {
    std::fprintf(stderr, "warning: could not get the driver version from nvidia-smi\n");
    return "unknown";
  }
  return version;
}

inline GpuInfo query_gpu() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess || count == 0)
    throw std::runtime_error(std::string("no usable CUDA GPU: ") + cudaGetErrorString(status));

  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp properties;
  check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
  int cuda_driver = 0;
  check(cudaDriverGetVersion(&cuda_driver), "cudaDriverGetVersion");
  int runtime = 0;
  check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
  return {properties.name, driver_version(), major_minor(cuda_driver), major_minor(runtime),
          major_minor(CUDART_VERSION)};
}

// A quoted CSV field: embedded quotes are doubled.
inline std::string csv_quoted(const std::string& field) {
  std::string out = "\"";
  for (const char c : field) {
    if (c == '"') out += '"';
    out += c;
  }
  return out + "\"";
}

}  // namespace qcsim::bench
