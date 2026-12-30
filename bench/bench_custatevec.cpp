// Times whole circuits on QuBolt's CUDA backend and on NVIDIA cuStateVec, unfused
// and fused by QuBolt into blocks of up to k = 2..5 qubits.
//
// Usage: bench_custatevec [--qubits N] [--circuit random|qft]
//                         [--precision complex64|complex128] [--self-test] [out.csv]
//
// Both libraries run the very same Circuit through qubolt::run(), in the same
// precision. cuStateVec is only asked for custatevecApplyMatrix, so this compares
// gate kernels and not cuStateVec's own fusion or special-case calls. An existing
// out.csv is overwritten, so give each part of a split run its own file.

#include <custatevec.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "circuits.hpp"
#include "common.hpp"
#include "qubolt/circuit.hpp"
#include "qubolt/cuda/statevector.hpp"
#include "qubolt/passes/fusion.hpp"

namespace {

using namespace qubolt::bench;

constexpr int kDefaultQubits = 28;
// Fusion goes up to 5 qubits. 32 is far more than one GPU holds today.
constexpr int kMinQubits = 5;
constexpr int kMaxQubits = 32;
constexpr int kMaxFusedQubits = 5;
constexpr int kTimedRuns = 5;
constexpr double kMinFidelity = 1 - 1e-10;
// Far above complex64 rounding, far below any real mistake.
constexpr double kMaxRelativeError = 1e-4;
constexpr std::uint64_t kCheckSeed = 2;
constexpr std::size_t kChunkAmplitudes = std::size_t{1} << 22;

const char* const kUsage =
    "usage: bench_custatevec [--qubits N] [--circuit random|qft]\n"
    "                        [--precision complex64|complex128] [--self-test] [out.csv]\n"
    "N is 5..32. --self-test takes neither --circuit qft nor an output path.\n";

// ---------------------------------------------------------------------------
// cuStateVec adapter
// ---------------------------------------------------------------------------

void check_custatevec(custatevecStatus_t status, const char* what) {
  if (status == CUSTATEVEC_STATUS_SUCCESS) return;
  const std::string message = std::string(what) + " failed: " + custatevecGetErrorString(status);
  if (status == CUSTATEVEC_STATUS_ALLOC_FAILED) throw OutOfMemory(message);
  throw std::runtime_error(message);
}

struct HandleDeleter {
  void operator()(custatevecHandle_t handle) const noexcept { custatevecDestroy(handle); }
};
using Handle = std::unique_ptr<std::remove_pointer_t<custatevecHandle_t>, HandleDeleter>;
using DeviceBuffer = std::unique_ptr<void, qubolt::cuda::DeviceDeleter>;

DeviceBuffer device_alloc(std::size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, bytes);
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();  // reset, so it is not reported again
    throw OutOfMemory("not enough GPU memory for " + std::to_string(bytes) + " bytes");
  }
  check(status, "cudaMalloc");
  return DeviceBuffer(ptr);
}

// A cuStateVec state with the methods qubolt::run() needs. Every member owns its
// resource, so a constructor that throws partway releases what it already has.
template <class Real>
class CuStateVec {
  static constexpr cudaDataType_t kType = std::is_same_v<Real, float> ? CUDA_C_32F : CUDA_C_64F;
  static constexpr custatevecComputeType_t kCompute =
      std::is_same_v<Real, float> ? CUSTATEVEC_COMPUTE_32F : CUSTATEVEC_COMPUTE_64F;

 public:
  explicit CuStateVec(int num_qubits) : num_qubits_(num_qubits) {
    custatevecHandle_t handle = nullptr;
    check_custatevec(custatevecCreate(&handle), "custatevecCreate");
    handle_.reset(handle);
    amps_ = device_alloc((std::size_t{1} << num_qubits) * sizeof(std::complex<Real>));

    std::size_t default_bytes = 0;
    check_custatevec(custatevecGetDefaultWorkspaceSize(handle, &default_bytes),
                     "custatevecGetDefaultWorkspaceSize");
    default_workspace_ = device_alloc(default_bytes);
    check_custatevec(custatevecSetWorkspace(handle, default_workspace_.get(), default_bytes),
                     "custatevecSetWorkspace");

    // Size the extra workspace for every shape of gate now, so that nothing is
    // allocated while timing.
    for (std::uint32_t k = 1; k <= kMaxFusedQubits; ++k) reserve_workspace(k, 0);
    reserve_workspace(1, 1);
    workspace_ = device_alloc(workspace_bytes_);
  }

  CuStateVec(const CuStateVec&) = delete;
  CuStateVec& operator=(const CuStateVec&) = delete;

  int num_qubits() const { return num_qubits_; }

  // The state starts uninitialised: call this before applying gates.
  void reset() {
    check_custatevec(
        custatevecInitializeStateVector(handle_.get(), amps_.get(), kType, index_bits(),
                                        CUSTATEVEC_STATE_VECTOR_TYPE_ZERO),
        "custatevecInitializeStateVector");
  }

  void apply_1q(int k, const qubolt::Mat2& u) {
    const auto matrix = to_precision(u);
    const std::int32_t target = k;
    apply(matrix.data(), &target, 1, nullptr, 0);
  }

  void apply_controlled_1q(int control, int target, const qubolt::Mat2& u) {
    const auto matrix = to_precision(u);
    const std::int32_t targets = target;
    const std::int32_t controls = control;
    apply(matrix.data(), &targets, 1, &controls, 1);
  }

  // As in QuBolt, qubits[j] is bit j of the row-major matrix index.
  void apply_matrix(const std::vector<int>& qubits, const std::vector<qubolt::cplx>& matrix) {
    const std::vector<std::complex<Real>> converted(matrix.begin(), matrix.end());
    apply(converted.data(), qubits.data(), static_cast<std::uint32_t>(qubits.size()), nullptr, 0);
  }

  // Copies `count` amplitudes starting at `first` to the host.
  void read(std::size_t first, std::size_t count, std::complex<Real>* out) const {
    const auto* amps = static_cast<const std::complex<Real>*>(amps_.get());
    check(cudaMemcpy(out, amps + first, count * sizeof(*out), cudaMemcpyDeviceToHost),
          "cudaMemcpy");
  }

 private:
  static std::array<std::complex<Real>, 4> to_precision(const qubolt::Mat2& u) {
    return {std::complex<Real>(u[0]), std::complex<Real>(u[1]), std::complex<Real>(u[2]),
            std::complex<Real>(u[3])};
  }

  std::uint32_t index_bits() const { return static_cast<std::uint32_t>(num_qubits_); }

  void reserve_workspace(std::uint32_t targets, std::uint32_t controls) {
    const std::size_t side = std::size_t{1} << targets;
    // Dense, in case the size depends on the contents.
    const std::vector<std::complex<Real>> matrix(side * side, std::complex<Real>(1, 1));
    std::size_t bytes = 0;
    check_custatevec(custatevecApplyMatrixGetWorkspaceSize(
                         handle_.get(), kType, index_bits(), matrix.data(), kType,
                         CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, targets, controls, kCompute, &bytes),
                     "custatevecApplyMatrixGetWorkspaceSize");
    workspace_bytes_ = std::max(workspace_bytes_, bytes);
  }

  // Null control values mean that every control must be 1.
  void apply(const std::complex<Real>* matrix, const std::int32_t* targets,
             std::uint32_t num_targets, const std::int32_t* controls, std::uint32_t num_controls) {
    check_custatevec(
        custatevecApplyMatrix(handle_.get(), amps_.get(), kType, index_bits(), matrix, kType,
                              CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, targets, num_targets, controls,
                              nullptr, num_controls, kCompute, workspace_.get(), workspace_bytes_),
        "custatevecApplyMatrix");
  }

  int num_qubits_;
  std::size_t workspace_bytes_ = 0;
  // handle_ is last, so it is destroyed before the memory it points to.
  DeviceBuffer amps_;
  DeviceBuffer default_workspace_;
  DeviceBuffer workspace_;
  Handle handle_;
};

// ---------------------------------------------------------------------------
// State check
// ---------------------------------------------------------------------------

// Fidelity is the project's accuracy measure, but it ignores the norm and a global
// phase. The relative error sees both, so together they mean "the same state".
struct Difference {
  double fidelity;
  double relative_error;  // |a - b| / |a|, over the whole state
  double max_amplitude;   // largest |a_i - b_i|, only reported
  bool passed() const {   // false for NaN
    return fidelity > kMinFidelity && relative_error < kMaxRelativeError;
  }
};

// Only `ours` is held whole on the host; the other state is read in chunks.
// Summing each chunk separately limits the rounding error of the long sums.
template <class Real>
Difference compare(const std::vector<std::complex<Real>>& ours, const CuStateVec<Real>& theirs) {
  std::vector<std::complex<Real>> chunk(std::min(kChunkAmplitudes, ours.size()));
  std::complex<double> overlap = 0;
  double norm_a = 0;
  double norm_b = 0;
  double error = 0;
  double max_difference = 0;
  for (std::size_t first = 0; first < ours.size(); first += chunk.size()) {
    const std::size_t count = std::min(chunk.size(), ours.size() - first);
    theirs.read(first, count, chunk.data());
    std::complex<double> chunk_overlap = 0;
    double chunk_a = 0;
    double chunk_b = 0;
    double chunk_error = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const std::complex<double> a(ours[first + i]);
      const std::complex<double> b(chunk[i]);
      chunk_overlap += std::conj(a) * b;
      chunk_a += std::norm(a);
      chunk_b += std::norm(b);
      chunk_error += std::norm(a - b);
      const double difference = std::abs(a - b);
      // std::max would drop a NaN.
      if (difference > max_difference || std::isnan(difference)) max_difference = difference;
    }
    overlap += chunk_overlap;
    norm_a += chunk_a;
    norm_b += chunk_b;
    error += chunk_error;
  }
  return {std::norm(overlap) / (norm_a * norm_b), std::sqrt(error / norm_a), max_difference};
}

// Runs `prepare` and then a circuit on each library, both from |0...0>. `ours`
// must be freshly made. The two circuits differ only in the self-test.
template <class Real>
Difference run_and_compare(qubolt::cuda::StateVector<Real>& ours, CuStateVec<Real>& theirs,
                           const qubolt::Circuit& prepare, const qubolt::Circuit& our_circuit,
                           const qubolt::Circuit& their_circuit) {
  theirs.reset();
  qubolt::run(ours, prepare);
  qubolt::run(theirs, prepare);
  qubolt::run(ours, our_circuit);
  qubolt::run(theirs, their_circuit);
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  return compare(ours.amplitudes(), theirs);
}

// Without this layer the QFT check would be nearly empty: its controlled phases
// do nothing on |0...0>.
qubolt::Circuit preparation(int qubits) {
  std::mt19937_64 rng(kCheckSeed);
  qubolt::Circuit c;
  c.num_qubits = qubits;
  add_random_u3_layer(c, rng);
  return c;
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

struct Options {
  int qubits = kDefaultQubits;
  bool random = true;
  bool qft = true;
  bool complex64 = true;
  bool complex128 = true;
  bool self_test = false;
  std::string path;  // empty = the default
};

struct Configuration {
  const char* name;
  int k;  // 0 = unfused
  std::size_t gates;
  qubolt::Circuit circuit;
};

struct Timing {
  double median_ms;
  double min_ms;
  double max_ms;
};

Timing summarize(std::array<double, kTimedRuns> ms) {
  static_assert(kTimedRuns % 2 == 1, "the median is the middle element");
  std::sort(ms.begin(), ms.end());
  return {ms[kTimedRuns / 2], ms.front(), ms.back()};
}

struct Report {
  std::ofstream csv;
  GpuInfo info;
  std::string custatevec_version;
  const GpuSampler& sampler;
};

void write_row(Report& report, const char* library, const char* precision, int qubits,
               const Configuration& config, const Timing& timing, const Difference& difference,
               const Telemetry& telemetry) {
  const GpuInfo& info = report.info;
  report.csv << csv_quoted(info.gpu) << ',' << info.driver_version << ','
             << info.cuda_driver_version << ',' << info.cuda_runtime_version << ','
             << info.cuda_toolkit_version << ',' << report.custatevec_version << ',' << library
             << ',' << config.name << ',' << precision << ',' << qubits << ',' << config.k << ','
             << config.gates << ',' << config.circuit.ops.size() << ',' << kTimedRuns << ','
             << timing.median_ms << ',' << timing.min_ms << ',' << timing.max_ms << ','
             << 1 - difference.fidelity << ',' << difference.relative_error << ','
             << difference.max_amplitude << ',';
  write_telemetry(report.csv, telemetry);
  report.csv << '\n';
  if (!report.csv.flush()) throw std::runtime_error("writing the CSV failed");
}

// Returns false if the two states differ, in which case nothing is timed.
template <class Real>
bool bench_configuration(Report& report, const char* precision, CuStateVec<Real>& theirs,
                         const Configuration& config) {
  const int qubits = theirs.num_qubits();
  const std::string label = config.k > 0 ? std::to_string(config.k) : "unfused";
  qubolt::cuda::StateVector<Real> ours = make_state<Real>(qubits);
  const Difference difference =
      run_and_compare(ours, theirs, preparation(qubits), config.circuit, config.circuit);
  if (!difference.passed()) {
    std::fprintf(stderr,
                 "STATE CHECK FAILED: %s %s k=%s at %d qubits: infidelity %.3g, "
                 "relative error %.3g, max amplitude difference %.3g\n",
                 config.name, precision, label.c_str(), qubits, 1 - difference.fidelity,
                 difference.relative_error, difference.max_amplitude);
    return false;
  }

  // Gate cost does not depend on the amplitudes, so runs continue from the
  // previous state. The warm-up lets the GPU clocks recover from the slow host
  // comparison, and alternating the libraries spreads any drift over both.
  const auto run_ours = [&] { qubolt::run(ours, config.circuit); };
  const auto run_theirs = [&] { qubolt::run(theirs, config.circuit); };
  run_ns(run_ours, 1);
  run_ns(run_theirs, 1);
  std::array<double, kTimedRuns> our_ms{};
  std::array<double, kTimedRuns> their_ms{};
  // Separate windows, so each library's row describes only its own runs.
  Telemetry our_telemetry;
  Telemetry their_telemetry;
  const auto timed_ms = [&](const auto& launch, Telemetry& telemetry) {
    const GpuSampler::Window window(report.sampler, telemetry);
    return run_ns(launch, 1) / 1e6;
  };
  for (std::size_t i = 0; i < our_ms.size(); ++i) {
    our_ms[i] = timed_ms(run_ours, our_telemetry);
    their_ms[i] = timed_ms(run_theirs, their_telemetry);
  }
  const Timing our_timing = summarize(our_ms);
  const Timing their_timing = summarize(their_ms);

  write_row(report, "qubolt", precision, qubits, config, our_timing, difference, our_telemetry);
  write_row(report, "custatevec", precision, qubits, config, their_timing, difference,
            their_telemetry);
  std::printf("%-8s %-10s %8s %6zu %6zu %11.1f %15.1f %8.2fx %11.2g %11.2g  %s | %s\n", config.name,
              precision, label.c_str(), config.gates, config.circuit.ops.size(),
              our_timing.median_ms, their_timing.median_ms,
              their_timing.median_ms / our_timing.median_ms, 1 - difference.fidelity,
              difference.max_amplitude, telemetry_text(our_telemetry).c_str(),
              telemetry_text(their_telemetry).c_str());
  std::fflush(stdout);
  return true;
}

// Returns false if a state check failed or the precision did not fit in memory.
template <class Real>
bool bench(Report& report, const char* precision, int qubits,
           const std::vector<Configuration>& configurations) {
  try {
    CuStateVec<Real> theirs(qubits);
    bool complete = true;
    for (const Configuration& config : configurations)
      complete &= bench_configuration(report, precision, theirs, config);
    return complete;
  } catch (const OutOfMemory& e) {
    std::fprintf(stderr, "skipping %s: %s\n", precision, e.what());
    return false;
  }
}

std::string custatevec_version() {
  const std::size_t version = custatevecGetVersion();  // major*10000 + minor*100 + patch
  return std::to_string(version / 10000) + "." + std::to_string(version / 100 % 100) + "." +
         std::to_string(version % 100);
}

void print_environment(const GpuInfo& info) {
  std::printf("GPU: %s\nDriver: %s\nCUDA: driver supports %s, runtime %s, toolkit %s\n",
              info.gpu.c_str(), info.driver_version.c_str(), info.cuda_driver_version.c_str(),
              info.cuda_runtime_version.c_str(), info.cuda_toolkit_version.c_str());
  std::printf("cuStateVec: %s\n\n", custatevec_version().c_str());
}

int run_benchmark(const Options& options) {
  const GpuInfo info = query_gpu();
  const GpuSampler sampler;
  Report report{{}, info, custatevec_version(), sampler};
  // Opened before measuring, so a bad path fails at once.
  const std::string path = options.path.empty() ? "bench_custatevec.csv" : options.path;
  report.csv.open(path);
  if (!report.csv) throw std::runtime_error("cannot open " + path);
  report.csv << std::setprecision(10)
             << "gpu,driver_version,cuda_driver_version,cuda_runtime_version,"
                "cuda_toolkit_version,custatevec_version,library,circuit,precision,qubits,"
                "max_fused_qubits,gates,operations,timed_runs,median_ms,min_ms,max_ms,"
                "infidelity,relative_error,max_amplitude_difference,"
             << kTelemetryHeader << '\n';
  if (!report.csv.flush()) throw std::runtime_error("writing the CSV failed");

  std::vector<NamedCircuit> circuits;
  if (options.random) circuits.push_back({"random", random_circuit(options.qubits)});
  if (options.qft) circuits.push_back({"qft", qft_circuit(options.qubits)});
  // Built once, so both libraries and both precisions run the same objects.
  // k = 1 is left out: it merges nothing in these circuits.
  std::vector<Configuration> configurations;
  for (const NamedCircuit& input : circuits) {
    const std::size_t gates = input.circuit.ops.size();
    configurations.push_back({input.name, 0, gates, input.circuit});
    for (int k = 2; k <= kMaxFusedQubits; ++k)
      configurations.push_back({input.name, k, gates, qubolt::fuse(input.circuit, k)});
  }

  print_environment(report.info);
  std::printf("%-8s %-10s %8s %6s %6s %11s %15s %9s %11s %11s  %s\n", "circuit", "precision", "k",
              "gates", "ops", "QuBolt ms", "cuStateVec ms", "ratio", "infidelity", "max diff",
              "SM MHz min/median, throttle: QuBolt | cuStateVec");
  std::fflush(stdout);

  bool complete = true;
  if (options.complex64)
    complete &= bench<float>(report, "complex64", options.qubits, configurations);
  if (options.complex128)
    complete &= bench<double>(report, "complex128", options.qubits, configurations);

  report.csv.close();
  if (!report.csv) throw std::runtime_error("writing the CSV failed");
  if (!complete) std::fprintf(stderr, "incomplete: some configurations failed or were skipped\n");
  return complete ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Self-test
// ---------------------------------------------------------------------------

// The deliberate mistake: control and target exchanged in every controlled gate.
qubolt::Circuit swap_controls(qubolt::Circuit circuit) {
  for (qubolt::Operation& op : circuit.ops) {
    qubolt::Gate* gate = std::get_if<qubolt::Gate>(&op);
    if (gate && gate->control != -1) std::swap(gate->control, gate->target);
  }
  return circuit;
}

// True if the state check accepts the correct circuit and rejects the mistake.
template <class Real>
bool self_test(const char* precision, int qubits) {
  try {
    CuStateVec<Real> theirs(qubits);
    const qubolt::Circuit prepare = preparation(qubits);
    const qubolt::Circuit circuit = random_circuit(qubits);
    const auto difference_with = [&](const qubolt::Circuit& their_circuit) {
      qubolt::cuda::StateVector<Real> ours = make_state<Real>(qubits);
      return run_and_compare(ours, theirs, prepare, circuit, their_circuit);
    };

    const Difference correct = difference_with(circuit);
    std::printf("%s correct circuit: infidelity %.3g, %s\n", precision, 1 - correct.fidelity,
                correct.passed() ? "passes (expected)" : "FAILS (setup is broken)");
    const Difference swapped = difference_with(swap_controls(circuit));
    // A NaN fails the check too, but does not show that the mistake was seen.
    const bool caught = std::isfinite(swapped.fidelity) && !swapped.passed();
    std::printf("%s swapped control/target: infidelity %.3g, %s\n", precision, 1 - swapped.fidelity,
                caught ? "caught (expected)" : "NOT CAUGHT");
    std::fflush(stdout);
    return correct.passed() && caught;
  } catch (const OutOfMemory& e) {
    std::fprintf(stderr, "skipping %s: %s\n", precision, e.what());
    return false;
  }
}

int run_self_test(const Options& options) {
  print_environment(query_gpu());
  bool ok = true;
  if (options.complex64) ok &= self_test<float>("complex64", options.qubits);
  if (options.complex128) ok &= self_test<double>("complex128", options.qubits);
  std::printf("self-test %s\n", ok ? "passed" : "FAILED");
  return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

Options parse(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto value = [&]() -> std::string_view {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(arg) + " needs a value");
      return argv[++i];
    };
    const auto bad_value = [&](std::string_view got) {
      return std::invalid_argument("bad value for " + std::string(arg) + ": '" + std::string(got) +
                                   "'");
    };
    if (arg == "--qubits") {
      const std::string_view text = value();
      const char* const end = text.data() + text.size();
      const auto [stop, error] = std::from_chars(text.data(), end, options.qubits);
      if (error != std::errc() || stop != end || options.qubits < kMinQubits ||
          options.qubits > kMaxQubits)
        throw bad_value(text);
    } else if (arg == "--circuit") {
      const std::string_view name = value();
      if (name != "random" && name != "qft") throw bad_value(name);
      options.random = name == "random";
      options.qft = name == "qft";
    } else if (arg == "--precision") {
      const std::string_view name = value();
      if (name != "complex64" && name != "complex128") throw bad_value(name);
      options.complex64 = name == "complex64";
      options.complex128 = name == "complex128";
    } else if (arg == "--self-test") {
      options.self_test = true;
    } else if (arg.empty() || arg.front() == '-') {
      throw std::invalid_argument("unknown argument: '" + std::string(arg) + "'");
    } else if (options.path.empty()) {
      options.path = arg;
    } else {
      throw std::invalid_argument("more than one output path");
    }
  }
  if (options.self_test) {
    // --circuit qft is the only way to leave the random circuit out.
    if (!options.random) throw std::invalid_argument("--self-test uses the random circuit only");
    if (!options.path.empty()) throw std::invalid_argument("--self-test writes no CSV");
  }
  return options;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options options;
    try {
      options = parse(argc, argv);
    } catch (const std::invalid_argument& e) {
      std::fprintf(stderr, "error: %s\n%s", e.what(), kUsage);
      return 2;
    }
    return options.self_test ? run_self_test(options) : run_benchmark(options);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
