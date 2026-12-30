// Temporary circuit runner. Replaced by the OpenQASM front end later.
//
// Usage: qubolt_run [--backend cpu|cuda64|cuda128]   (default cpu; the cuda
// backends need a build with QUBOLT_ENABLE_CUDA=ON)
//
// Reads a circuit from stdin:
//   qubits N
//   h 0
//   cx 0 1
//   rz 0.785 2
//   u3 0.1 0.2 0.3 1
// Parameters come before qubit indices. Blank lines and lines starting with
// '#' are ignored. Prints one "re im" line per amplitude, index 0 first.

#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qubolt/gates.hpp"
#include "qubolt/statevector.hpp"
#ifdef QUBOLT_HAVE_CUDA
#include "qubolt/cuda/statevector.hpp"
#endif

namespace {

struct GateSpec {
  int num_params;
  int num_qubits;
};

GateSpec spec_for(const std::string& name) {
  if (name == "h" || name == "x" || name == "y" || name == "z" || name == "s" || name == "sdg" ||
      name == "t" || name == "tdg")
    return {0, 1};
  if (name == "rx" || name == "ry" || name == "rz") return {1, 1};
  if (name == "u3") return {3, 1};
  if (name == "cx" || name == "cy" || name == "cz") return {0, 2};
  throw std::runtime_error("unknown gate: " + name);
}

qubolt::Mat2 matrix_for(const std::string& name, const std::vector<double>& p) {
  using namespace qubolt::gates;
  if (name == "h") return H;
  if (name == "x" || name == "cx") return X;
  if (name == "y" || name == "cy") return Y;
  if (name == "z" || name == "cz") return Z;
  if (name == "s") return S;
  if (name == "sdg") return Sdg;
  if (name == "t") return T;
  if (name == "tdg") return Tdg;
  if (name == "rx") return rx(p[0]);
  if (name == "ry") return ry(p[0]);
  if (name == "rz") return rz(p[0]);
  if (name == "u3") return u3(p[0], p[1], p[2]);
  throw std::runtime_error("unknown gate: " + name);
}

// Applies the gate lines remaining on stdin and prints the final amplitudes.
template <class StateVector>
void run_circuit(int n, int line_no) {
  std::string line;
  StateVector sv(n);

  while (std::getline(std::cin, line)) {
    ++line_no;
    std::istringstream ss(line);
    std::string name;
    if (!(ss >> name) || name[0] == '#') continue;

    const GateSpec spec = spec_for(name);
    std::vector<double> params(spec.num_params);
    std::vector<int> qubits(spec.num_qubits);
    for (auto& p : params)
      if (!(ss >> p))
        throw std::runtime_error("line " + std::to_string(line_no) + ": missing parameter");
    for (auto& q : qubits)
      if (!(ss >> q) || q < 0 || q >= n)
        throw std::runtime_error("line " + std::to_string(line_no) + ": bad qubit index");

    const qubolt::Mat2 u = matrix_for(name, params);
    if (spec.num_qubits == 1)
      sv.apply_1q(qubits[0], u);
    else
      sv.apply_controlled_1q(qubits[0], qubits[1], u);
  }

  for (const auto& a : sv.amplitudes())
    std::printf("%.17g %.17g\n", static_cast<double>(a.real()), static_cast<double>(a.imag()));
}

std::string parse_backend(int argc, char** argv) {
  if (argc == 1) return "cpu";
  if (argc != 3 || std::string(argv[1]) != "--backend")
    throw std::runtime_error("usage: qubolt_run [--backend cpu|cuda64|cuda128]");
  const std::string backend = argv[2];
  if (backend == "cpu") return backend;
  if (backend != "cuda64" && backend != "cuda128")
    throw std::runtime_error("unknown backend: " + backend);
#ifndef QUBOLT_HAVE_CUDA
  throw std::runtime_error("backend " + backend + " needs a build with QUBOLT_ENABLE_CUDA=ON");
#endif
  return backend;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string backend = parse_backend(argc, argv);
    std::string line;
    int line_no = 0;
    int n = -1;

    while (std::getline(std::cin, line)) {
      ++line_no;
      std::istringstream ss(line);
      std::string word;
      if (!(ss >> word) || word[0] == '#') continue;
      if (word != "qubits" || !(ss >> n) || n < 1)
        throw std::runtime_error("line " + std::to_string(line_no) + ": expected 'qubits N'");
      break;
    }
    if (n < 1) throw std::runtime_error("empty input: expected 'qubits N'");

    if (backend == "cpu")
      run_circuit<qubolt::StateVector>(n, line_no);
#ifdef QUBOLT_HAVE_CUDA
    else if (backend == "cuda64")
      run_circuit<qubolt::cuda::StateVector<float>>(n, line_no);
    else
      run_circuit<qubolt::cuda::StateVector<double>>(n, line_no);
#endif
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "qubolt_run: " << e.what() << '\n';
    return 1;
  }
}
