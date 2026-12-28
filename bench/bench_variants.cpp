// Times experimental versions of the apply_matrix kernel against the library's.
// Built only with QCSIM_BENCH_VARIANTS=ON. The library kernel itself is not changed.
//
// Usage: bench_variants [--qubits N] [out.csv]
//
// Two questions, each answered by changing one thing at a time:
//  1. Why is k = 5 slow in complex64? Its 8 KB by-value matrix may overflow the
//     constant cache, or its fully unrolled code may overflow the instruction cache.
//     So: matrix by value or in device memory, times rows unrolled or in a loop.
//  2. Is complex128 slow because thrust::complex needs 6 double operations per
//     multiply-add? So: the same kernel with explicit fma, which needs 4.
//
// "copy" is the library kernel repeated here. It must be as fast as "library", or
// the other variants cannot be compared with the library either.

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "circuits.hpp"
#include "common.hpp"
#include "qcsim/cuda/statevector.hpp"
#include "qcsim/detail/index.hpp"
#include "qcsim/statevector.hpp"

namespace {

using namespace qcsim::bench;

// As in src/cuda/statevector.cu.
constexpr int kBlockSize = 256;
constexpr std::size_t kMaxBlocks = std::size_t{1} << 12;

constexpr int kDefaultQubits = 28;
constexpr int kMinQubits = 5;
constexpr int kMaxQubits = 32;
// Odd for the median, and a multiple of 3 and 5, the numbers of variants compared, so
// that each variant starts equally many rounds.
constexpr int kRounds = 15;

int grid_blocks(std::size_t items) {
  return static_cast<int>(std::min((items + kBlockSize - 1) / kBlockSize, kMaxBlocks));
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

template <class Real>
struct Entry {
  Real re, im;
};

// The library's kernel argument.
template <class Real, int K>
struct FusedGate {
  static constexpr std::size_t kDim = std::size_t{1} << K;
  Entry<Real> matrix[kDim][kDim];
  std::size_t offsets[kDim];
  int qubits[K];
};

// The same without the matrix, which is then in device memory.
template <class Real, int K>
struct GateShape {
  static constexpr std::size_t kDim = std::size_t{1} << K;
  std::size_t offsets[kDim];
  int qubits[K];
};

// Aligned to its size, so that an entry is one load and not two.
template <class Real>
struct alignas(2 * sizeof(Real)) DeviceEntry {
  Real re, im;
};

// sum += m * a. The thrust version is what the library does: two multiplies, two
// fused multiply-adds and two adds. The other is four fused multiply-adds.
template <bool Fma, class Real>
__device__ void add_product(thrust::complex<Real>& sum, Real re, Real im,
                            const thrust::complex<Real>& a) {
  if constexpr (Fma) {
    const Real sum_re = fma(-im, a.imag(), fma(re, a.real(), sum.real()));
    const Real sum_im = fma(im, a.real(), fma(re, a.imag(), sum.imag()));
    sum = thrust::complex<Real>(sum_re, sum_im);
  } else {
    sum += thrust::complex<Real>(re, im) * a;
  }
}

// Two kernels and not one with a matrix accessor: taking the address of a by-value
// argument can make the compiler copy it to local memory, which is a different test.
// The device matrix is deliberately not __restrict__: the compiler then loaded all of it
// ahead of the item loop, spilled it to local memory and doubled the code size.
// `#pragma unroll 1` keeps the row loop; the column loop is always unrolled, so that
// `in` stays in registers.

template <class Real, int K, bool LoopRows, bool Fma>
__global__ void variant_value_kernel(thrust::complex<Real>* amps, std::size_t items,
                                     FusedGate<Real, K> gate) {
  constexpr std::size_t kDim = FusedGate<Real, K>::kDim;
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < items;
       i += step) {
    std::size_t base = i;
#pragma unroll
    for (int b = 0; b < K; ++b) base = qcsim::detail::insert_zero_bit(base, gate.qubits[b]);

    thrust::complex<Real> in[kDim];
#pragma unroll
    for (std::size_t j = 0; j < kDim; ++j) in[j] = amps[base | gate.offsets[j]];

#pragma unroll(LoopRows ? 1 : static_cast<int>(kDim))
    for (std::size_t r = 0; r < kDim; ++r) {
      thrust::complex<Real> sum(Real{0}, Real{0});
#pragma unroll
      for (std::size_t c = 0; c < kDim; ++c) {
        const Entry<Real> m = gate.matrix[r][c];
        add_product<Fma>(sum, m.re, m.im, in[c]);
      }
      amps[base | gate.offsets[r]] = sum;
    }
  }
}

template <class Real, int K, bool LoopRows, bool Fma>
__global__ void variant_device_kernel(thrust::complex<Real>* amps, std::size_t items,
                                      GateShape<Real, K> gate, const DeviceEntry<Real>* matrix) {
  constexpr std::size_t kDim = GateShape<Real, K>::kDim;
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < items;
       i += step) {
    std::size_t base = i;
#pragma unroll
    for (int b = 0; b < K; ++b) base = qcsim::detail::insert_zero_bit(base, gate.qubits[b]);

    thrust::complex<Real> in[kDim];
#pragma unroll
    for (std::size_t j = 0; j < kDim; ++j) in[j] = amps[base | gate.offsets[j]];

#pragma unroll(LoopRows ? 1 : static_cast<int>(kDim))
    for (std::size_t r = 0; r < kDim; ++r) {
      thrust::complex<Real> sum(Real{0}, Real{0});
#pragma unroll
      for (std::size_t c = 0; c < kDim; ++c) {
        const DeviceEntry<Real> m = matrix[r * kDim + c];
        add_product<Fma>(sum, m.re, m.im, in[c]);
      }
      amps[base | gate.offsets[r]] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// Launching
// ---------------------------------------------------------------------------

using DeviceBuffer = std::unique_ptr<void, qcsim::cuda::DeviceDeleter>;

DeviceBuffer device_alloc(std::size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, bytes);
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();  // reset, so it is not reported again
    throw OutOfMemory("cannot allocate " + std::to_string(bytes) + " bytes");
  }
  check(status, "cudaMalloc");
  return DeviceBuffer(ptr);
}

// Offsets and sorted qubits, as launch_apply_matrix in the library builds them.
template <int K, class Gate>
void set_targets(Gate& gate, const std::vector<int>& qubits) {
  for (std::size_t j = 0; j < Gate::kDim; ++j)
    for (int b = 0; b < K; ++b)
      if (j & (std::size_t{1} << b)) gate.offsets[j] |= std::size_t{1} << qubits[b];
  std::copy(qubits.begin(), qubits.end(), gate.qubits);
  std::sort(gate.qubits, gate.qubits + K);
}

// A state the variants work on; the library's own state hides its pointer.
template <class Real>
struct RawState {
  using Complex = thrust::complex<Real>;
  explicit RawState(int n)
      : num_qubits(n), amps(device_alloc((std::size_t{1} << n) * sizeof(Complex))) {}
  Complex* data() const { return static_cast<Complex*>(amps.get()); }

  int num_qubits;
  DeviceBuffer amps;
};

struct Variant {
  std::string name;
  std::function<void()> launch;
};

template <class Real, int K, bool LoopRows, bool Fma>
Variant by_value(const char* name, const RawState<Real>& state, const std::vector<int>& qubits,
                 const std::vector<qcsim::cplx>& matrix) {
  using Gate = FusedGate<Real, K>;
  // On the heap: 16 KB is large for a closure.
  const auto gate = std::make_shared<Gate>();
  for (std::size_t r = 0; r < Gate::kDim; ++r)
    for (std::size_t c = 0; c < Gate::kDim; ++c) {
      const qcsim::cplx& z = matrix[r * Gate::kDim + c];
      gate->matrix[r][c] = {static_cast<Real>(z.real()), static_cast<Real>(z.imag())};
    }
  set_targets<K>(*gate, qubits);
  const std::size_t items = std::size_t{1} << (state.num_qubits - K);
  return {name, [amps = state.data(), items, gate] {
            const int blocks = grid_blocks(items);
            variant_value_kernel<Real, K, LoopRows, Fma>
                <<<blocks, kBlockSize>>>(amps, items, *gate);
            check(cudaGetLastError(), "variant kernel launch");
          }};
}

// The matrix is uploaded once, before timing. A library version would upload it for
// every gate, so if this wins, that cost is still to be measured.
template <class Real, int K, bool LoopRows, bool Fma>
Variant in_device(const char* name, const RawState<Real>& state, const std::vector<int>& qubits,
                  const std::vector<qcsim::cplx>& matrix) {
  using Entry = DeviceEntry<Real>;
  std::vector<Entry> entries;
  for (const qcsim::cplx& z : matrix)
    entries.push_back({static_cast<Real>(z.real()), static_cast<Real>(z.imag())});
  const std::size_t bytes = entries.size() * sizeof(Entry);
  const std::shared_ptr<void> buffer = device_alloc(bytes);
  check(cudaMemcpy(buffer.get(), entries.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");

  GateShape<Real, K> gate{};
  set_targets<K>(gate, qubits);
  const std::size_t items = std::size_t{1} << (state.num_qubits - K);
  return {name, [amps = state.data(), items, gate, buffer] {
            const int blocks = grid_blocks(items);
            const Entry* const entries_ptr = static_cast<const Entry*>(buffer.get());
            variant_device_kernel<Real, K, LoopRows, Fma>
                <<<blocks, kBlockSize>>>(amps, items, gate, entries_ptr);
            check(cudaGetLastError(), "variant kernel launch");
          }};
}

// The variants under test for one gate: the 2x2 for k = 5 in complex64, and fma for
// every k in complex128.
template <class Real, int K>
std::vector<Variant> make_variants(const RawState<Real>& state, const std::vector<int>& qubits,
                                   const std::vector<qcsim::cplx>& matrix) {
  std::vector<Variant> variants;
  variants.push_back(by_value<Real, K, false, false>("copy", state, qubits, matrix));
  if constexpr (std::is_same_v<Real, double>) {
    variants.push_back(by_value<Real, K, false, true>("fma", state, qubits, matrix));
  } else {
    variants.push_back(by_value<Real, K, true, false>("value+loop", state, qubits, matrix));
    variants.push_back(in_device<Real, K, false, false>("device+unrolled", state, qubits, matrix));
    variants.push_back(in_device<Real, K, true, false>("device+loop", state, qubits, matrix));
  }
  return variants;
}

// ---------------------------------------------------------------------------
// Correctness
// ---------------------------------------------------------------------------

// Names a variant across gates, for the set of those that gave a wrong result.
template <class Real>
std::string variant_key(int k, const std::string& name) {
  return (std::is_same_v<Real, float> ? "complex64 k=" : "complex128 k=") + std::to_string(k) +
         " " + name;
}

template <class Real>
bool matches(const char* what, const Variant& variant, int k, const RawState<Real>& state,
             const std::vector<std::complex<Real>>& before,
             const std::vector<std::complex<double>>& want, double tolerance,
             std::set<std::string>& wrong) {
  std::vector<std::complex<Real>> got(before.size());
  const std::size_t bytes = before.size() * sizeof(std::complex<Real>);
  check(cudaMemcpy(state.data(), before.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
  variant.launch();
  check(cudaMemcpy(got.data(), state.data(), bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
  double worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double difference = std::abs(std::complex<double>(got[i]) - want[i]);
    if (!(difference <= worst)) worst = difference;  // keeps a NaN
    if (std::isnan(difference)) break;
  }
  const bool ok = worst <= tolerance;
  if (!ok) {
    wrong.insert(variant_key<Real>(k, variant.name));
    std::printf("WRONG RESULT: %s, k=%d, %s: max difference %.3g, allowed %.3g\n",
                variant.name.c_str(), k, what, worst, tolerance);
  }
  return ok;
}

// Two checks per variant, with the tolerances of tests/cpp/test_cuda.cpp:
//  - 12 qubits against the CPU backend, for each target set and a shuffled one.
//  - 2^21 work items against the library kernel. One launch covers 2^20, so the
//    grid-stride loop must wrap. All amplitudes start near 2^(-n/2), and the bound
//    is relative to that, or a skipped work item would go unnoticed.
template <class Real, int K>
bool check_variants(bool wrap, std::set<std::string>& wrong) {
  constexpr bool kFloat = std::is_same_v<Real, float>;
  const std::vector<qcsim::cplx> matrix = [] {
    // A different u3 per qubit: with equal ones, mixing up two targets would not show.
    std::vector<qcsim::cplx> m(std::size_t{1} << (2 * K), 1.0);
    const std::size_t dim = std::size_t{1} << K;
    for (int b = 0; b < K; ++b) {
      const qcsim::Mat2 u = qcsim::gates::u3(0.7 + 0.3 * b, 1.1 - 0.4 * b, 1.9 + 0.2 * b);
      for (std::size_t r = 0; r < dim; ++r)
        for (std::size_t c = 0; c < dim; ++c)
          m[r * dim + c] *= u[2 * ((r >> b) & 1) + ((c >> b) & 1)];
    }
    return m;
  }();
  const auto prepare = [](auto& sv, int n) {
    for (int q = 0; q < n; ++q)
      sv.apply_1q(q, qcsim::gates::u3(std::numbers::pi / 2, 0.3 * q, 0.7 * q));
    for (int q = 0; q + 1 < n; ++q)
      sv.apply_controlled_1q(q, q + 1, qcsim::gates::u3(0.0, 0.0, 0.5 + 0.1 * q));
  };
  std::printf("checking %s k=%d\n", kFloat ? "complex64" : "complex128", K);
  std::fflush(stdout);
  bool ok = true;
  {
    constexpr int n = 12;
    qcsim::StateVector prepared(n);
    prepare(prepared, n);
    const auto start = prepared.amplitudes();
    const std::vector<std::complex<Real>> before(start.begin(), start.end());
    const RawState<Real> state(n);
    std::vector<std::vector<int>> sets = target_sets(n, K);
    std::vector<int> shuffled = sets[1];
    std::rotate(shuffled.begin(), shuffled.begin() + shuffled.size() / 2, shuffled.end());
    std::reverse(shuffled.begin(), shuffled.end());
    sets.push_back(shuffled);
    for (const std::vector<int>& targets : sets) {
      qcsim::StateVector cpu(n);
      prepare(cpu, n);
      cpu.apply_matrix(targets, matrix);
      const auto after = cpu.amplitudes();
      const std::vector<std::complex<double>> want(after.begin(), after.end());
      for (const Variant& v : make_variants<Real, K>(state, targets, matrix))
        ok &= matches("against the CPU", v, K, state, before, want, kFloat ? 1e-5 : 1e-12, wrong);
    }
  }
  if (wrap) {
    constexpr int n = 21 + K;
    std::vector<std::complex<Real>> before;
    std::vector<std::complex<double>> want;
    const std::vector<int> targets = target_sets(n, K)[1];
    {
      qcsim::cuda::StateVector<Real> library = make_state<Real>(n);
      prepare(library, n);
      before = library.amplitudes();
      library.apply_matrix(targets, matrix);
      const auto after = library.amplitudes();
      want.assign(after.begin(), after.end());
    }
    const RawState<Real> state(n);
    const double tolerance = (kFloat ? 1e-4 : 1e-10) * std::pow(2.0, -n / 2.0);
    for (const Variant& v : make_variants<Real, K>(state, targets, matrix))
      ok &=
          matches("against the library, wrapped grid", v, K, state, before, want, tolerance, wrong);
  }
  return ok;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

double median(std::vector<double> values) {
  static_assert(kRounds % 2 == 1, "the median is the middle element");
  std::nth_element(values.begin(), values.begin() + kRounds / 2, values.end());
  return values[kRounds / 2];
}

// Puts both states in the same dense state. The library's starts at |0...0>, where a
// few gates would leave nearly all amplitudes zero, and the power a GPU draws, and so
// its clock, depends on the data.
template <class Real>
void prepare_dense(qcsim::cuda::StateVector<Real>& library, const RawState<Real>& state) {
  const std::size_t bytes = (std::size_t{1} << state.num_qubits) * sizeof(*state.data());
  const thrust::complex<Real> one(Real{1}, Real{0});
  check(cudaMemset(state.data(), 0, bytes), "cudaMemset");
  check(cudaMemcpy(state.data(), &one, sizeof(one), cudaMemcpyHostToDevice), "cudaMemcpy");
  for (int q = 0; q < state.num_qubits; ++q) {
    const qcsim::Mat2 u = qcsim::gates::u3(std::numbers::pi / 2, 0.3 * q, 0.7 * q);
    library.apply_1q(q, u);
    by_value<Real, 1, false, false>("prepare", state, {q}, {u.begin(), u.end()}).launch();
  }
}

// Every round runs each variant once. The starting variant rotates and every other
// round runs backwards, so clock drift reaches all variants alike and none always
// follows the same neighbor. The speedup is the median over rounds of
// library time / variant time within the same round.
template <class Real, int K>
void time_variants(std::ofstream& csv, const GpuInfo& info, const GpuSampler& sampler,
                   const char* precision, qcsim::cuda::StateVector<Real>& library,
                   const RawState<Real>& state, const std::set<std::string>& wrong) {
  const int n = state.num_qubits;
  const std::vector<qcsim::cplx> matrix = dense_unitary(K);
  const char* const set_names[] = {"low", "spread", "high"};
  const auto sets = target_sets(n, K);
  for (std::size_t s = 0; s < sets.size(); ++s) {
    const std::vector<int>& targets = sets[s];
    std::vector<Variant> variants = make_variants<Real, K>(state, targets, matrix);
    std::erase_if(variants,
                  [&](const Variant& v) { return wrong.count(variant_key<Real>(K, v.name)) != 0; });
    variants.insert(variants.begin(),
                    Variant{"library", [&] { library.apply_matrix(targets, matrix); }});

    std::vector<std::vector<double>> ms(variants.size(), std::vector<double>(kRounds));
    std::vector<Telemetry> telemetry(variants.size());
    for (const Variant& v : variants) run_ns(v.launch, 1);  // warm-up
    for (std::size_t round = 0; round < kRounds; ++round)
      for (std::size_t i = 0; i < variants.size(); ++i) {
        const std::size_t position = round % 2 == 0 ? i : variants.size() - 1 - i;
        const std::size_t v = (round + position) % variants.size();
        const GpuSampler::Window window(sampler, telemetry[v]);
        ms[v][round] = run_ns(variants[v].launch, 1) / 1e6;
      }

    for (std::size_t v = 0; v < variants.size(); ++v) {
      std::vector<double> ratios(kRounds);
      for (std::size_t r = 0; r < kRounds; ++r) ratios[r] = ms[0][r] / ms[v][r];
      const double speedup = median(ratios);
      const double middle = median(ms[v]);
      const auto [min, max] = std::minmax_element(ms[v].begin(), ms[v].end());
      std::printf("%-10s k=%d %-6s %-15s %9.2f %9.2f %9.2f %8.3fx  %s\n", precision, K,
                  set_names[s], variants[v].name.c_str(), middle, *min, *max, speedup,
                  telemetry_text(telemetry[v]).c_str());
      csv << csv_quoted(info.gpu) << ',' << info.driver_version << ',' << info.cuda_driver_version
          << ',' << info.cuda_runtime_version << ',' << info.cuda_toolkit_version << ','
          << precision << ',' << n << ',' << K << ',' << set_names[s] << ','
          << join_qubits(targets, ' ') << ',' << variants[v].name << ',' << kRounds << ',' << middle
          << ',' << *min << ',' << *max << ',' << speedup << ',';
      write_telemetry(csv, telemetry[v]);
      csv << '\n';
    }
    std::fflush(stdout);
    if (!csv.flush()) throw std::runtime_error("writing the CSV failed");
  }
}

int run(int qubits, const std::string& path) {
  const GpuInfo info = query_gpu();
  const GpuSampler sampler;
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error("cannot open " + path);
  csv << std::setprecision(10)
      << "gpu,driver_version,cuda_driver_version,cuda_runtime_version,cuda_toolkit_version,"
         "precision,qubits,k,targets,matrix_qubits,variant,rounds,median_ms,min_ms,max_ms,"
         "speedup_vs_library,"
      << kTelemetryHeader << '\n';

  // First, so that a wrong variant is never timed; the others still are. The wrapped check is slow
  // on the host, so it runs for the sizes with the most and the fewest amplitudes per item.
  std::set<std::string> wrong;
  bool ok = check_variants<float, 5>(true, wrong);
  ok &= check_variants<double, 1>(true, wrong);
  ok &= check_variants<double, 2>(false, wrong);
  ok &= check_variants<double, 3>(false, wrong);
  ok &= check_variants<double, 4>(false, wrong);
  ok &= check_variants<double, 5>(true, wrong);
  std::printf("results check: %s\n\n",
              ok ? "all variants match" : "FAILED, wrong variants are not timed");
  std::fflush(stdout);

  std::printf("%-10s %-3s %-6s %-15s %9s %9s %9s %9s  %s\n", "precision", "k", "target", "variant",
              "median ms", "min ms", "max ms", "speedup", "SM MHz min/median, throttle");
  bool complete = ok;
  const auto skipping = [&](const char* precision, const auto& body) {
    try {
      body();
    } catch (const OutOfMemory& e) {
      std::fprintf(stderr, "skipping %s: %s\n", precision, e.what());
      complete = false;
    }
  };
  skipping("complex64", [&] {
    auto library = make_state<float>(qubits);
    const RawState<float> state(qubits);
    prepare_dense(library, state);
    time_variants<float, 5>(csv, info, sampler, "complex64", library, state, wrong);
  });
  skipping("complex128", [&] {
    auto library = make_state<double>(qubits);
    const RawState<double> state(qubits);
    prepare_dense(library, state);
    time_variants<double, 1>(csv, info, sampler, "complex128", library, state, wrong);
    time_variants<double, 2>(csv, info, sampler, "complex128", library, state, wrong);
    time_variants<double, 3>(csv, info, sampler, "complex128", library, state, wrong);
    time_variants<double, 4>(csv, info, sampler, "complex128", library, state, wrong);
    time_variants<double, 5>(csv, info, sampler, "complex128", library, state, wrong);
  });
  return complete ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int qubits = kDefaultQubits;
    std::string path = "bench_variants.csv";
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg = argv[i];
      if (arg == "--qubits" && i + 1 < argc) {
        const std::string_view text = argv[++i];
        const char* const end = text.data() + text.size();
        const auto [stop, error] = std::from_chars(text.data(), end, qubits);
        if (error != std::errc() || stop != end || qubits < kMinQubits || qubits > kMaxQubits)
          throw std::invalid_argument("--qubits must be 5..32");
      } else if (arg.empty() || arg.front() == '-') {
        throw std::invalid_argument("usage: bench_variants [--qubits N] [out.csv]");
      } else {
        path = arg;
      }
    }
    return run(qubits, path);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
