#include "qubolt/cuda/statevector.hpp"

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "qubolt/detail/checks.hpp"
#include "qubolt/detail/index.hpp"
#include "qubolt/detail/sampling.hpp"

namespace qubolt::cuda {

namespace {

constexpr int kBlockSize = 256;
// The kernels use grid-stride loops, so capping the grid keeps it within int for
// any state size without skipping work items. The cap is low (2^20 work items)
// so that the 23-qubit tests make those loops take more than one step.
constexpr std::size_t kMaxBlocks = std::size_t{1} << 12;
// Probabilities are copied to the host through a device buffer of this many
// doubles (32 MiB), so they never need a second full-size device array.
constexpr std::size_t kChunkSize = std::size_t{1} << 22;
// Device memory left free for the driver and kernel launches.
constexpr std::size_t kMemoryMargin = std::size_t{64} << 20;

void check(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  // Reset the runtime's "last error", or the check after a later launch would
  // report this failure again.
  cudaGetLastError();
  throw Error(std::string(what) + " failed: " + cudaGetErrorString(status));
}

std::unique_ptr<void, DeviceDeleter> allocate(std::size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, bytes);
  if (status != cudaSuccess)
    check(status, ("cudaMalloc of " + std::to_string(bytes) + " bytes").c_str());
  return std::unique_ptr<void, DeviceDeleter>(ptr);
}

int grid_blocks(std::size_t items) {
  return static_cast<int>(std::min((items + kBlockSize - 1) / kBlockSize, kMaxBlocks));
}

// A Mat2 cast to the state's precision, passed to kernels by value.
template <class Real>
struct Gate {
  thrust::complex<Real> m00, m01, m10, m11;
};

template <class Real>
Gate<Real> to_gate(const Mat2& u) {
  const auto cast = [](const cplx& z) {
    return thrust::complex<Real>(static_cast<Real>(z.real()), static_cast<Real>(z.imag()));
  };
  return {cast(u[0]), cast(u[1]), cast(u[2]), cast(u[3])};
}

// Applies `u` to the amplitude pair (amps[i0], amps[i1]) in place. Both outputs
// depend on both inputs, so the old values are saved before writing.
template <class Real>
__device__ void apply_to_pair(thrust::complex<Real>* amps, std::size_t i0, std::size_t i1,
                              const Gate<Real>& u) {
  const thrust::complex<Real> a0 = amps[i0];
  const thrust::complex<Real> a1 = amps[i1];
  amps[i0] = u.m00 * a0 + u.m01 * a1;
  amps[i1] = u.m10 * a0 + u.m11 * a1;
}

// One work item per amplitude pair. The pairs differ only in bit `target`, so
// the item number i is the index with that bit removed: re-inserting a 0 gives
// i0, and setting the bit gives i1. Distinct items touch distinct pairs.
template <class Real>
__global__ void apply_1q_kernel(thrust::complex<Real>* amps, std::size_t pairs, int target,
                                Gate<Real> u) {
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs;
       i += step) {
    const std::size_t i0 = detail::insert_zero_bit(i, target);
    apply_to_pair(amps, i0, i0 | (std::size_t{1} << target), u);
  }
}

// As above with two bits removed from the item number: control and target.
// Inserting at the lower position first means the higher position already refers
// to the final index. The control bit is then set in both halves of the pair.
template <class Real>
__global__ void apply_controlled_1q_kernel(thrust::complex<Real>* amps, std::size_t pairs,
                                           int control, int target, Gate<Real> u) {
  const int low = control < target ? control : target;
  const int high = control < target ? target : control;
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs;
       i += step) {
    const std::size_t base = detail::insert_zero_bit(detail::insert_zero_bit(i, low), high);
    const std::size_t i0 = base | (std::size_t{1} << control);
    apply_to_pair(amps, i0, i0 | (std::size_t{1} << target), u);
  }
}

// Matrix entry as a plain struct, so that the kernel argument below is certainly
// trivially copyable.
template <class Real>
struct Entry {
  Real re, im;
};

// A K-qubit matrix gate, passed to the kernel by value.
template <class Real, int K>
struct FusedGate {
  static constexpr std::size_t kDim = std::size_t{1} << K;
  Entry<Real> matrix[kDim][kDim];
  std::size_t offsets[kDim];  // state-index bits of each matrix index
  int qubits[K];              // ascending
};

// sum += m * a. Written with thrust::complex this takes six operations: two
// multiplies, two fused multiply-adds and two adds. Explicit fma takes four.
template <bool Fma, class Real>
__device__ void add_product(thrust::complex<Real>& sum, const Entry<Real>& m,
                            const thrust::complex<Real>& a) {
  if constexpr (Fma) {
    const Real re = fma(-m.im, a.imag(), fma(m.re, a.real(), sum.real()));
    const Real im = fma(m.im, a.real(), fma(m.re, a.imag(), sum.imag()));
    sum = thrust::complex<Real>(re, im);
  } else {
    sum += thrust::complex<Real>(m.re, m.im) * a;
  }
}

// One work item per group of 2^K amplitudes that differ only in the target bits.
// Inserting a 0 at each target position (lowest first, so that higher positions
// already refer to the final index) turns the item number into the group's base.
//
// Every loop that indexes `in` is fully unrolled, so that those indices are
// constants and the compiler can keep it in registers instead of local memory.
//
// Two choices depend on the precision and K, both measured on a T4 (see
// bench/results/t4-tuning-log.txt):
//  - complex64, K = 5 keeps the loop over matrix rows. Unrolling it makes 100 KiB
//    of code instead of 8 and is 1.5 to 3.1 times slower, probably because the
//    code no longer fits in the instruction cache.
//  - complex128, K >= 2 uses explicit fma, which is 1.4 to 1.6 times faster. At
//    K = 1 memory bandwidth is the limit and fma gains nothing.
template <class Real, int K>
__global__ void apply_matrix_kernel(thrust::complex<Real>* amps, std::size_t items,
                                    FusedGate<Real, K> gate) {
  constexpr std::size_t kDim = FusedGate<Real, K>::kDim;
  constexpr bool kLoopRows = std::is_same_v<Real, float> && K == 5;
  constexpr bool kFma = std::is_same_v<Real, double> && K >= 2;
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < items;
       i += step) {
    std::size_t base = i;
#pragma unroll
    for (int b = 0; b < K; ++b) base = detail::insert_zero_bit(base, gate.qubits[b]);

    thrust::complex<Real> in[kDim];
#pragma unroll
    for (std::size_t j = 0; j < kDim; ++j) in[j] = amps[base | gate.offsets[j]];

#pragma unroll(kLoopRows ? 1 : static_cast<int>(kDim))
    for (std::size_t r = 0; r < kDim; ++r) {
      thrust::complex<Real> sum(Real{0}, Real{0});
#pragma unroll
      for (std::size_t c = 0; c < kDim; ++c) {
        const Entry<Real> m = gate.matrix[r][c];
        add_product<kFma>(sum, m, in[c]);
      }
      amps[base | gate.offsets[r]] = sum;
    }
  }
}

// Builds the kernel argument for already validated inputs and launches.
template <class Real, int K>
void launch_apply_matrix(thrust::complex<Real>* amps, int num_qubits,
                         const std::vector<int>& qubits, const std::vector<cplx>& matrix) {
  using Fused = FusedGate<Real, K>;
  static_assert(std::is_trivially_copyable_v<Fused>);
  // The limit on kernel parameters since CUDA 12.1, on Volta or newer GPUs.
  static_assert(sizeof(thrust::complex<Real>*) + sizeof(std::size_t) + sizeof(Fused) <= 32764);

  Fused gate{};
  for (std::size_t r = 0; r < Fused::kDim; ++r)
    for (std::size_t c = 0; c < Fused::kDim; ++c) {
      const cplx& z = matrix[r * Fused::kDim + c];
      gate.matrix[r][c] = {static_cast<Real>(z.real()), static_cast<Real>(z.imag())};
    }
  // offsets[j] sets the state bit qubits[b] for every bit b set in j, so the
  // caller's qubit order is encoded here and the kernel may sort the qubits.
  for (std::size_t j = 0; j < Fused::kDim; ++j)
    for (int b = 0; b < K; ++b)
      if (j & (std::size_t{1} << b)) gate.offsets[j] |= std::size_t{1} << qubits[b];
  std::copy(qubits.begin(), qubits.end(), gate.qubits);
  std::sort(gate.qubits, gate.qubits + K);

  const std::size_t items = std::size_t{1} << (num_qubits - K);
  apply_matrix_kernel<Real, K><<<grid_blocks(items), kBlockSize>>>(amps, items, gate);
  check(cudaGetLastError(), "apply_matrix kernel launch");
}

template <class Real>
__global__ void probabilities_kernel(const thrust::complex<Real>* amps, double* probs,
                                     std::size_t count) {
  const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += step) {
    // Widen before squaring, so float states lose no precision here.
    const double re = static_cast<double>(amps[i].real());
    const double im = static_cast<double>(amps[i].imag());
    probs[i] = re * re + im * im;
  }
}

}  // namespace

void DeviceDeleter::operator()(void* ptr) const noexcept {
  // Nothing useful can be done on failure; just do not leave the error behind.
  if (cudaFree(ptr) != cudaSuccess) cudaGetLastError();
}

template <class Real>
StateVector<Real>::StateVector(int num_qubits) {
  using Complex = thrust::complex<Real>;
  static_assert(sizeof(Complex) == sizeof(std::complex<Real>));
  constexpr std::size_t max_size =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(Complex);

  // The range test must come first: shifting by >= the bit width is undefined.
  if (num_qubits < 0 || num_qubits >= std::numeric_limits<std::size_t>::digits ||
      (std::size_t{1} << num_qubits) > max_size)
    throw std::invalid_argument("unsupported number of qubits: " + std::to_string(num_qubits));
  num_qubits_ = num_qubits;

  const std::size_t size = std::size_t{1} << num_qubits;
  const std::size_t state_bytes = size * sizeof(Complex);
  // Cannot overflow: state_bytes < 2^63 and the other terms are small.
  const std::size_t required =
      state_bytes + std::min(size, kChunkSize) * sizeof(double) + kMemoryMargin;
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  if (required > free_bytes)
    throw Error("not enough GPU memory for " + std::to_string(num_qubits) + " qubits: " +
                std::to_string(required) + " bytes required, " + std::to_string(free_bytes) +
                " bytes free");

  // amps_ owns the memory from here on, so a throw below does not leak it.
  amps_ = allocate(state_bytes);
  check(cudaMemset(amps_.get(), 0, state_bytes), "cudaMemset");
  const Complex one(Real{1}, Real{0});
  check(cudaMemcpy(amps_.get(), &one, sizeof(one), cudaMemcpyHostToDevice), "cudaMemcpy");
}

template <class Real>
void StateVector<Real>::require_state() const {
  if (!amps_) throw Error("StateVector used after being moved from");
}

template <class Real>
int StateVector<Real>::num_qubits() const {
  return num_qubits_;
}

template <class Real>
std::vector<std::complex<Real>> StateVector<Real>::amplitudes() const {
  require_state();
  std::vector<std::complex<Real>> host(std::size_t{1} << num_qubits_);
  check(cudaMemcpy(host.data(), amps_.get(), host.size() * sizeof(std::complex<Real>),
                   cudaMemcpyDeviceToHost),
        "cudaMemcpy");
  return host;
}

template <class Real>
void StateVector<Real>::apply_1q(int k, const Mat2& u) {
  require_state();
  detail::check_qubit(k, num_qubits_);
  const std::size_t pairs = std::size_t{1} << (num_qubits_ - 1);
  apply_1q_kernel<Real><<<grid_blocks(pairs), kBlockSize>>>(
      static_cast<thrust::complex<Real>*>(amps_.get()), pairs, k, to_gate<Real>(u));
  check(cudaGetLastError(), "apply_1q kernel launch");
}

template <class Real>
void StateVector<Real>::apply_controlled_1q(int control, int target, const Mat2& u) {
  require_state();
  detail::check_qubit(control, num_qubits_);
  detail::check_qubit(target, num_qubits_);
  if (control == target) throw std::invalid_argument("control and target must differ");
  // Two distinct valid qubits imply num_qubits_ >= 2.
  const std::size_t pairs = std::size_t{1} << (num_qubits_ - 2);
  apply_controlled_1q_kernel<Real><<<grid_blocks(pairs), kBlockSize>>>(
      static_cast<thrust::complex<Real>*>(amps_.get()), pairs, control, target, to_gate<Real>(u));
  check(cudaGetLastError(), "apply_controlled_1q kernel launch");
}

template <class Real>
void StateVector<Real>::apply_matrix(const std::vector<int>& qubits,
                                     const std::vector<cplx>& matrix) {
  require_state();
  detail::check_matrix(qubits, matrix.size(), num_qubits_);
  auto* amps = static_cast<thrust::complex<Real>*>(amps_.get());
  // The qubit count becomes a template argument, so the kernel can unroll.
  static_assert(detail::kMaxMatrixQubits == 5);
  switch (qubits.size()) {
    case 1:
      return launch_apply_matrix<Real, 1>(amps, num_qubits_, qubits, matrix);
    case 2:
      return launch_apply_matrix<Real, 2>(amps, num_qubits_, qubits, matrix);
    case 3:
      return launch_apply_matrix<Real, 3>(amps, num_qubits_, qubits, matrix);
    case 4:
      return launch_apply_matrix<Real, 4>(amps, num_qubits_, qubits, matrix);
    case 5:
      return launch_apply_matrix<Real, 5>(amps, num_qubits_, qubits, matrix);
  }
}

template <class Real>
std::vector<double> StateVector<Real>::probabilities() const {
  require_state();
  const std::size_t size = std::size_t{1} << num_qubits_;
  // Both are powers of two, so the chunk size divides the state size.
  const std::size_t chunk = std::min(size, kChunkSize);
  std::vector<double> probs(size);
  const auto buffer = allocate(chunk * sizeof(double));
  const auto* amps = static_cast<const thrust::complex<Real>*>(amps_.get());
  auto* device_probs = static_cast<double*>(buffer.get());

  for (std::size_t begin = 0; begin < size; begin += chunk) {
    probabilities_kernel<Real><<<grid_blocks(chunk), kBlockSize>>>(amps + begin, device_probs,
                                                                   chunk);
    check(cudaGetLastError(), "probabilities kernel launch");
    // Waits for the kernel, and reports any error from running it.
    check(cudaMemcpy(probs.data() + begin, device_probs, chunk * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy");
  }
  return probs;
}

template <class Real>
std::vector<std::uint64_t> StateVector<Real>::sample(int shots, std::uint64_t seed) const {
  if (!detail::check_shots(shots)) return {};
  return detail::sample_from_probabilities(probabilities(), shots, seed);
}

template class StateVector<float>;
template class StateVector<double>;

}  // namespace qubolt::cuda
