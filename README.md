# qcsim

A C++20 quantum statevector simulator. Work in progress.

See [DESIGN.md](DESIGN.md) for conventions (qubit ordering, matrix layout).

## Requirements

- CMake 3.24+ and Ninja
- A C++20 compiler (Clang 15+ or GCC 12+)
- Optional: OpenMP (on macOS: `brew install libomp`)
- Optional: CUDA toolkit, with `-DQCSIM_ENABLE_CUDA=ON`
- For the Python differential tests: [uv](https://docs.astral.sh/uv/)

## Build

```sh
cmake --preset debug          # or: release, asan (ASan + UBSan)
cmake --build --preset debug
```

## Test

C++ unit tests (GoogleTest, through ctest):

```sh
ctest --preset debug
```

Differential tests against Qiskit (needs `build/debug/tools/qcsim_run`, or set `QCSIM_RUN`):

```sh
cd tests/py
uv run pytest -q
```

## CUDA backend

Needs an NVIDIA GPU, CUDA 12+, CMake 3.25+ and Ninja.

```sh
cmake --preset cuda-debug     # or: cuda-release
cmake --build --preset cuda-debug
ctest --preset cuda-debug
cd tests/py
for b in cpu cuda64 cuda128; do
  QCSIM_RUN="$PWD/../../build/cuda-debug/tools/qcsim_run" QCSIM_BACKEND=$b uv run pytest -q
done
```

## Run a circuit

```sh
printf 'qubits 2\nh 0\ncx 0 1\n' | build/debug/tools/qcsim_run
```

## License

MIT. See [LICENSE](LICENSE).
