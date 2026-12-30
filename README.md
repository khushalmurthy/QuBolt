<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <img src="docs/images/logo-light.svg" alt="QuBolt logo: a qubit drawn as an arrow inside a Bloch sphere" width="190">
</picture>

# QuBolt

**Quantum circuits on a GPU, checked against Qiskit and raced against NVIDIA.**

A quantum circuit simulator written from scratch in C++20 and CUDA. It simulates 28 qubits on a free Colab GPU at about the speed of NVIDIA's own gate kernels, and it includes a fuzzer that hunts for bugs in Qiskit's compiler.

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1%2B-76B900?logo=nvidia&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.25%2B-064F8C?logo=cmake&logoColor=white)
![Qiskit](https://img.shields.io/badge/checked%20against-Qiskit-6929C4?logo=qiskit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

[Results](#results) · [How it works](#how-it-works) · [Getting started](#getting-started) · [Benchmarks](docs/benchmarks.md) · [Qiskit findings](docs/qiskit-findings.md) · [Design notes](DESIGN.md)

</div>

---

## Overview

A quantum computer with *n* qubits is described by 2ⁿ complex numbers. At 28 qubits that is 268 million numbers, or 2 GB, and **most gates read and rewrite all of them**. The math per number is tiny, so the real limit is how fast the GPU can move memory.

QuBolt is built around that fact. It applies gates close to the memory speed the GPU can actually reach, then merges neighboring gates so the state is read and written fewer times.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img src="docs/images/results-light.svg" alt="Bar chart of seconds per 28-qubit circuit for QuBolt and NVIDIA cuStateVec on a Tesla T4. The numbers are in the table below." width="100%">
</picture>

Here *k* is the largest number of qubits merged into one gate. Times are medians of 5 runs.

| 28 qubits, Tesla T4, single precision | Unfused | k=2 | k=3 | k=4 | k=5 |
| --- | --- | --- | --- | --- | --- |
| Random circuit: **QuBolt** | 6.84 s | 2.70 s | 1.58 s | 1.70 s | 1.80 s |
| Random circuit: cuStateVec | 6.36 s | 2.53 s | 1.88 s | 1.80 s | 1.74 s |
| QFT: **QuBolt** | 5.43 s | 4.93 s | 3.90 s | 2.97 s | 3.00 s |
| QFT: cuStateVec | 5.04 s | 4.58 s | 3.84 s | 3.01 s | 2.95 s |

- **Close to NVIDIA:** cuStateVec takes 6-7% less time unfused and at k=2. From k=3 up there is no clear winner.
- **Gate fusion:** 4.0x faster on the random circuit and 1.8x on the QFT at k=4. On the random circuit, 420 passes over the state become 69.
- **Near the memory limit:** single-qubit gates at 28 qubits reach at least 95% of the bandwidth of a plain read/write kernel on the same GPU.
- **Correct:** random circuits match Qiskit with fidelity above 1 - 10⁻¹⁰, on the CPU and in both GPU precisions.

> **Read this fairly.** This compares gate kernels: both libraries apply the same gates or the same fused matrices. cuStateVec's own gate fusion is not used, so it is not cuStateVec's best possible time. The k=3 random runs are too noisy to call, and every run hit the T4's 70 W power cap. Double precision has not been rerun at 28 qubits since the last tuning. Method, raw data and caveats: [docs/benchmarks.md](docs/benchmarks.md).

## Features

- **Two backends, one API:** a simple CPU version (OpenMP optional) that serves as the reference, and a CUDA version in single or double precision.
- **Gate fusion:** merges neighboring gates on up to 5 qubits into one matrix.
- **Hand-written CUDA kernels:** single-qubit, controlled, and dense 1 to 5 qubit gates.
- **Measurement:** exact probabilities and seeded, repeatable sampling.
- **Qiskit compiler fuzzer:** compiles random circuits with Qiskit, then checks that the answer did not change.

## How it works

### From circuit to answer

```mermaid
flowchart LR
    A["Circuit<br/>H, CX, RZ, U3 ..."] --> B["Gate fusion<br/>merge up to k qubits"]
    B --> C["CPU backend<br/>reference"]
    B --> D["CUDA backend<br/>complex64 / complex128"]
    C --> E["Amplitudes<br/>probabilities<br/>samples"]
    D --> E
    E -.->|"checked against"| F["Qiskit"]
```

### One gate only mixes pairs

A gate on qubit `k` never needs the full 2ⁿ × 2ⁿ matrix. It only mixes pairs of amplitudes whose index differs in bit `k`, so each pair is one small 2×2 multiply and the GPU can do them all in parallel. For 3 qubits:

```
index    0    1    2    3    4    5    6    7
        000  001  010  011  100  101  110  111

qubit 0  └────┘    └────┘    └────┘    └────┘      partners are 1 apart
qubit 1  └─────────┘         └─────────┘           partners are 2 apart
              └─────────┘         └─────────┘
qubit 2  └───────────────────┘                     partners are 4 apart
              └───────────────────┘
                   └───────────────────┘
                        └───────────────────┘
```

### Fusion means fewer trips through memory

```mermaid
flowchart LR
    subgraph U["Unfused: 4 passes over 2 GB"]
        direction LR
        U1["U3 on q0"] --> U2["U3 on q1"] --> U3["CX q0, q1"] --> U4["U3 on q0"]
    end
    subgraph F["Fused: 1 pass over 2 GB"]
        F1["one 4×4 matrix<br/>on q0 and q1"]
    end
    U ==>|"multiply the small<br/>matrices first"| F
```

Bigger matrices need more math per pass, so there is a best size. On a T4 in single precision, k=4 works well.

### Finding the slow kernel

At first, circuits fused with k=5 took 1.6 to 1.7 times as long as they do now. Two causes were suspected, so both were tested:

| Idea | Test | Outcome |
| --- | --- | --- |
| The 8 KB matrix overflows the constant cache | Move the matrix to GPU memory | Slower, so no |
| 100 KB of unrolled code overflows the instruction cache | Loop over the rows (7.5 KB of code) | **1.5 to 3.1x faster kernel** |

In double precision, explicit `fma` cut each matrix entry from 6 operations to 4, which made kernels with k ≥ 2 about 1.5x faster. The full story is in [docs/benchmarks.md](docs/benchmarks.md#kernel-tuning).

## Getting started

### Prerequisites

- CMake 3.25+ and Ninja
- A C++20 compiler (Clang 15+ or GCC 12+)
- [uv](https://docs.astral.sh/uv/) for the Qiskit tests
- Optional: OpenMP for a faster CPU backend
- Optional: an NVIDIA GPU (Volta or newer), driver R530+ and CUDA 12.1+

On a Mac: `brew install cmake ninja libomp uv`

### 1. Build

```bash
git clone https://github.com/khushalmurthy/qubolt.git
cd qubolt
cmake --preset debug
cmake --build --preset debug
```

### 2. Run your first circuit

This entangles three qubits (a GHZ state):

```bash
printf 'qubits 3\nh 0\ncx 0 1\ncx 1 2\n' | build/debug/tools/qubolt_run
```

It prints the real and imaginary part of all 8 amplitudes. Only `|000⟩` and `|111⟩` are possible, each with amplitude 1/√2:

```
0.70710678118654746 0
0 0
0 0
0 0
0 0
0 0
0 0
0.70710678118654746 0
```

Gates: `h x y z s sdg t tdg rx ry rz u3 cx cy cz`. The format is described in [DESIGN.md](DESIGN.md#temporary-circuit-format-toolsqubolt_run).

### 3. Test

```bash
ctest --preset debug                      # C++ unit tests
(cd tests/py && uv run pytest -q)         # random circuits against Qiskit
```

### 4. Run on a GPU

```bash
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release
build/cuda-release/bench/bench_fusion fusion.csv    # fused vs unfused at 28 qubits
```

<details>
<summary><b>No NVIDIA GPU? Use a free one on Google Colab</b></summary>

<br/>

Open a new notebook, choose **Runtime → Change runtime type → T4 GPU**, and run:

```bash
%%bash
export PATH=/usr/local/cuda/bin:$PATH
pip install -q "cmake>=3.25" ninja uv
git clone -q https://github.com/khushalmurthy/qubolt.git && cd qubolt
cmake --preset cuda-release && cmake --build --preset cuda-release
ctest --preset cuda-release
```

</details>

## Use it in your own C++ project

Put QuBolt inside your project folder:

```bash
git clone https://github.com/khushalmurthy/qubolt.git
```

**`main.cpp`**

```cpp
#include <iostream>

#include "qubolt/circuit.hpp"
#include "qubolt/gates.hpp"
#include "qubolt/passes/fusion.hpp"
#include "qubolt/statevector.hpp"

int main() {
  using namespace qubolt;

  Circuit circuit{3, {}};
  circuit.ops.push_back(Gate{-1, 0, gates::H});  // H on qubit 0
  circuit.ops.push_back(Gate{0, 1, gates::X});   // CX 0 -> 1
  circuit.ops.push_back(Gate{1, 2, gates::X});   // CX 1 -> 2

  StateVector state(3);
  run(state, fuse(circuit, 3));

  for (auto outcome : state.sample(10, /*seed=*/7)) std::cout << outcome << ' ';
}
```

**`CMakeLists.txt`**

```cmake
cmake_minimum_required(VERSION 3.25)
project(my_app CXX)

set(QUBOLT_BUILD_TESTS OFF)
add_subdirectory(qubolt)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE qubolt::qubolt)
```

**Build and run:**

```bash
cmake -B build -G Ninja          # for the GPU backend, add -DQUBOLT_ENABLE_CUDA=ON
cmake --build build
./build/my_app
```

It prints only 0 (`000`) and 7 (`111`), because the three qubits are entangled.

**On a GPU,** include `qubolt/cuda/statevector.hpp` and use `cuda::StateVector<float>` (or `<double>`) in place of `StateVector`. The rest stays the same.

## Hunting for Qiskit bugs

Qiskit rewrites every circuit before running it. If a rewrite is wrong, the answer changes with no error message. The fuzzer looks for that:

```mermaid
flowchart LR
    A["Random circuit"] --> B["Qiskit compiler<br/>levels 0 to 3"]
    A --> C["QuBolt"]
    B --> D["QuBolt"]
    C --> E{"Same state?"}
    D --> E
    E -->|yes| F["Next seed"]
    E -->|no| G["Save the circuit"]
```

```bash
uv run --project tests/py python tools/fuzz/fuzz_transpiler.py --seeds 1000
```

Across 1,000 random circuits at 4 optimization levels (4,000 checks, Qiskit 2.6.3) it found **no wrong answers**, only tiny precision losses. Tracing those, and output that changed between runs, led to three Qiskit issues that others had already reported:

| Issue | What happens |
| --- | --- |
| [#17315](https://github.com/Qiskit/qiskit/issues/17315) | Very small rotations are dropped |
| [#17218](https://github.com/Qiskit/qiskit/issues/17218) | Output varies between runs, even with a fixed seed |
| [#16864](https://github.com/Qiskit/qiskit/issues/16864) | Two-qubit gates close to a simpler gate are rounded to it |

**Does the fuzzer itself work?** `--plant-bug` swaps in a wrong gate on purpose. In one run it caught 391 of 400, and Qiskit's own simulator confirmed that the other 9 did not change the state.

Why each issue happens, and the blind spot that first hid 51 planted bugs: [docs/qiskit-findings.md](docs/qiskit-findings.md).

## Limitations

- **C++ only.** There is no Python package yet.
- **No OpenQASM.** The command line tool reads a small text format of its own.
- **Memory doubles with every qubit.** By size, a 16 GB T4 fits 30 qubits in single precision and 29 in double. The benchmarks go up to 28.
- **One GPU, no noise.** The state is not split across GPUs, and only ideal circuits are simulated.
- **The fusion size is your choice.** `fuse` does not pick the best `k`, and in double precision a large `k` can be slower than no fusion.

## Project structure

```
qubolt/
├── include/qubolt/       # Public headers: circuit, gates, state vector, fusion
├── src/
│   ├── cpu/              # Reference backend
│   ├── cuda/             # GPU kernels
│   └── passes/           # Gate fusion
├── tools/
│   ├── qubolt_run.cpp    # Run a circuit from the command line
│   └── fuzz/             # Qiskit compiler fuzzer
├── tests/
│   ├── cpp/              # GoogleTest, including GPU against CPU
│   └── py/               # Random circuits against Qiskit
├── bench/                # GPU benchmarks and saved T4 results
└── docs/                 # Full benchmarks and Qiskit findings
```

## License

MIT. See [LICENSE](LICENSE).
