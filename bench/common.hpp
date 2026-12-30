#pragma once

// Helpers shared by the CUDA benchmarks. Include only from files compiled as CUDA.

#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qubolt/cuda/statevector.hpp"

namespace qubolt::bench {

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
qubolt::cuda::StateVector<Real> make_state(int qubits) {
  try {
    return qubolt::cuda::StateVector<Real>(qubits);
  } catch (const qubolt::cuda::Error& e) {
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

// What the GPU reported while one benchmark row was being timed.
struct Telemetry {
  std::vector<unsigned> sm_mhz;
  std::vector<unsigned> memory_mhz;
  // Every reason seen in any sample (nvmlClocksThrottleReason* bits). Empty if
  // no query succeeded, which is not the same as 0, "not throttled".
  std::optional<unsigned long long> throttle_reasons;
  std::size_t samples = 0;
};

inline constexpr const char* kTelemetryHeader =
    "sm_clock_min_mhz,sm_clock_median_mhz,memory_clock_median_mhz,throttle_reasons,"
    "telemetry_samples";

// Empty without samples. The upper middle element for an even count.
inline std::string median_mhz(std::vector<unsigned> mhz) {
  if (mhz.empty()) return "";
  const auto middle = mhz.begin() + static_cast<std::ptrdiff_t>(mhz.size() / 2);
  std::nth_element(mhz.begin(), middle, mhz.end());
  return std::to_string(*middle);
}

inline std::string min_mhz(const std::vector<unsigned>& mhz) {
  return mhz.empty() ? "" : std::to_string(*std::min_element(mhz.begin(), mhz.end()));
}

inline std::string throttle_hex(const Telemetry& t) {
  if (!t.throttle_reasons) return "";
  char text[24];
  std::snprintf(text, sizeof(text), "0x%llx", *t.throttle_reasons);
  return text;
}

// The fields of kTelemetryHeader. What was not measured is left empty, not 0.
inline void write_telemetry(std::ostream& csv, const Telemetry& t) {
  csv << min_mhz(t.sm_mhz) << ',' << median_mhz(t.sm_mhz) << ',' << median_mhz(t.memory_mhz) << ','
      << throttle_hex(t) << ',' << t.samples;
}

// For the console: "min/median MHz reasons", or "-" without samples.
inline std::string telemetry_text(const Telemetry& t) {
  if (t.sm_mhz.empty()) return "-";
  const std::string reasons = throttle_hex(t);
  return min_mhz(t.sm_mhz) + "/" + median_mhz(t.sm_mhz) + " " + (reasons.empty() ? "-" : reasons);
}

// Polls NVML from a second thread while a Window is open, because the timing
// thread is blocked in cudaDeviceSynchronize for most of a run. If NVML does not
// work, this warns once and every Telemetry stays empty.
class GpuSampler {
 public:
  GpuSampler() {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    // NVML ignores CUDA_VISIBLE_DEVICES, so the two number GPUs differently.
    char bus_id[32];
    check(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "cudaDeviceGetPCIBusId");
    nvmlReturn_t status = nvmlInit();
    if (status == NVML_SUCCESS) {
      initialized_ = true;
      status = nvmlDeviceGetHandleByPciBusId(bus_id, &device_);
    }
    available_ = status == NVML_SUCCESS;
    if (!available_)
      std::fprintf(stderr, "warning: no clock or throttle data: NVML: %s\n",
                   nvmlErrorString(status));
  }
  ~GpuSampler() {
    if (initialized_) nvmlShutdown();
  }
  GpuSampler(const GpuSampler&) = delete;
  GpuSampler& operator=(const GpuSampler&) = delete;

  bool available() const { return available_; }

  // Adds samples to `out` for as long as it lives. Open one around timed work
  // only, and read `out` only after it has closed.
  class Window {
   public:
    Window(const GpuSampler& sampler, Telemetry& out) : sampler_(sampler), out_(out) {
      if (sampler_.available_) thread_ = std::thread([this] { poll(); });
    }
    ~Window() {
      if (!thread_.joinable()) return;
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
      }
      wake_.notify_one();
      thread_.join();
    }
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

   private:
    // Waits before the first sample too: the GPU is idle when a window opens, and
    // sampling then would record the "GPU idle" reason.
    void poll() {
      std::unique_lock<std::mutex> lock(mutex_);
      while (!wake_.wait_for(lock, kInterval, [this] { return closed_; })) {
        // Unlocked, so that closing never waits for the lock during a query.
        lock.unlock();
        sampler_.sample(out_);
        lock.lock();
      }
    }

    static constexpr std::chrono::milliseconds kInterval{5};
    const GpuSampler& sampler_;
    Telemetry& out_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool closed_ = false;
    std::thread thread_;
  };

 private:
  void sample(Telemetry& out) const {
    bool any = false;
    unsigned mhz = 0;
    if (nvmlDeviceGetClockInfo(device_, NVML_CLOCK_SM, &mhz) == NVML_SUCCESS) {
      out.sm_mhz.push_back(mhz);
      any = true;
    }
    if (nvmlDeviceGetClockInfo(device_, NVML_CLOCK_MEM, &mhz) == NVML_SUCCESS) {
      out.memory_mhz.push_back(mhz);
      any = true;
    }
    // The older name of nvmlDeviceGetCurrentClocksEventReasons, which the headers
    // of CUDA 12.1 do not have yet.
    unsigned long long reasons = 0;
    if (nvmlDeviceGetCurrentClocksThrottleReasons(device_, &reasons) == NVML_SUCCESS) {
      out.throttle_reasons = out.throttle_reasons.value_or(0) | reasons;
      any = true;
    }
    if (any) ++out.samples;
  }

  bool initialized_ = false;
  bool available_ = false;
  nvmlDevice_t device_{};
};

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

}  // namespace qubolt::bench
