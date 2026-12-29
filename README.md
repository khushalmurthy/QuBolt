# qcsim

A C++20 quantum statevector simulator. Work in progress.

See [DESIGN.md](DESIGN.md) for conventions (qubit ordering, matrix layout).

## Requirements

- CMake 3.25+ and Ninja
- A C++20 compiler (Clang 15+ or GCC 12+)
- Optional: OpenMP (on macOS: `brew install libomp`)
- Optional: CUDA toolkit 12.1+, with `-DQCSIM_ENABLE_CUDA=ON`
- Optional: NVIDIA cuStateVec, only for the [comparison benchmark](#custatevec-comparison)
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

Needs an NVIDIA GPU (Volta or newer), driver R530 or newer, CUDA 12.1+, CMake 3.25+ and Ninja.

```sh
cmake --preset cuda-debug     # or: cuda-release
cmake --build --preset cuda-debug
ctest --preset cuda-debug
cd tests/py
for b in cpu cuda64 cuda128; do
  QCSIM_RUN="$PWD/../../build/cuda-debug/tools/qcsim_run" QCSIM_BACKEND=$b uv run pytest -q
done
```

### Benchmark

Times `apply_1q`, `apply_controlled_1q` and `apply_matrix` (1 to 5 qubits) at 20, 24
and 28 qubits in both precisions, and compares their bandwidth with a simple in-place
read/write kernel. Use the release build. 28 qubits in complex128 needs about 4.4 GB
of free GPU memory.

```sh
cmake --preset cuda-release
cmake --build --preset cuda-release
build/cuda-release/bench/bench_cuda build/cuda-release/bench_cuda.csv
```

All three benchmarks also record the GPU's state during each row's timed runs, read
from NVML every 5 ms: the lowest and median SM clock, the median memory clock, and
`throttle_reasons`, every `nvmlClocksThrottleReason*` bit that was seen (for example
0x4 is the power cap, 0x20 and 0x40 are thermal). Compare two rows only if these
agree. Empty fields mean that NVML gave no data. `bench_cuda --check-sampler` tests
that the polling does not change the times. Of the CSV files in `bench/results`, only
`t4-custatevec-complex64-tuned.csv` has these columns; the others are older.

Reading the results:

- GB/s counts only the amplitudes a gate reads and writes, not the cache lines
  moved. A controlled gate with a low control qubit uses only half of each line,
  so about 50% of the reference is the expected ceiling there.
- At 20 qubits the state (8 or 16 MiB) can fit in the L2 cache of a large GPU, so
  those rows may show cache bandwidth instead of memory bandwidth.

[bench/results/t4-baseline.csv](bench/results/t4-baseline.csv) is a baseline from
a Tesla T4 (driver 580.82.07, CUDA 13.0). Its controlled gates at 20 qubits in
complex64 with a middle or high control qubit show about 175% of the reference.
That is L2 cache bandwidth, not memory bandwidth: they touch only 4 MiB, the size
of the T4's L2, while the reference touches the full 8 MiB state. With control
qubit 0 or 1 the same 4 MiB is spread over all the state's cache lines, so those
rows stay near 50%.

### Gate fusion benchmark

`qcsim::fuse(circuit, k)` multiplies neighboring gates into matrices on up to `k`
qubits, so the state is read and written fewer times. `bench_fusion` times two
28-qubit circuits, unfused and with `k` = 1 to 5, in both precisions:

- `random`: 10 layers of a random `u3` on every qubit, then CX on random pairs.
- `qft`: the quantum Fourier transform with its final swaps.

```sh
build/cuda-release/bench/bench_fusion build/cuda-release/bench_fusion.csv
```

Measured on a Tesla T4 (driver 580.82.07, CUDA 13.0), as speedup over the unfused
circuit:

| Circuit | Precision | Unfused | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|---|---|
| random | complex64 | 6.84 s | - | 2.53x | 4.32x (noisy) | 4.03x | 3.81x |
| random | complex128, before tuning | 13.41 s | 1.00x | 1.40x | **1.42x** | 0.80x | 0.58x |
| qft | complex64 | 5.43 s | - | 1.10x | 1.39x | 1.83x | 1.81x |
| qft | complex128, before tuning | 10.22 s | 1.00x | 0.95x | 0.44x | 0.34x | 0.24x |

- **complex64** is measured after the [kernel tuning](#kernel-tuning). It is the qcsim
  part of the [cuStateVec comparison](#custatevec-comparison), which does not run `k` = 1:
  [t4-custatevec-complex64-tuned.csv](bench/results/t4-custatevec-complex64-tuned.csv).
- **complex128** is from before the tuning, which made its kernels for `k` >= 2 faster:
  [t4-fusion.csv](bench/results/t4-fusion.csv). **28 qubits in complex128 has not been
  run yet after the tuning.** That file also has the old complex64 times.

Advice for a T4:

- **complex64:** use `k` = 4. `k` = 5 is about as fast. On `random`, `k` = 3 is too
  noisy to pick a winner: its runs took 1.58 s to 2.02 s, which spans all the `k` = 4
  and `k` = 5 runs.
- **complex128, dense circuits** (like `random`): `k` = 3 was best before the tuning,
  and `k` = 2 almost as fast.
- **complex128, QFT-like circuits** (mostly controlled gates): fusing did not help
  before the tuning.

Why the best `k` varies:

- Arithmetic per amplitude doubles with each extra qubit, and a T4 does
  double-precision math at 1/32 of its single-precision rate.
- A controlled gate alone already touches only half the state, so the QFT gains
  less from fusion.
- `k` = 1 merges nothing in these two circuits, so it matches unfused.

Before the tuning, `k` = 5 in complex64 was much slower than `k` = 4: 2.84 s against
1.70 s on `random` and 5.15 s against 2.94 s on `qft`. The cause was most likely the
kernel's code size. Now the two are close: 1.80 s against 1.70 s, and 3.00 s against
2.97 s.

### cuStateVec comparison

`bench_custatevec` times the two circuits above on qcsim and on
[NVIDIA cuStateVec](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/index.html),
unfused and fused with `k` = 2 to 5. cuStateVec is optional: only this benchmark
uses it, and only with `QCSIM_ENABLE_CUSTATEVEC=ON`. The package must match the
major version of your CUDA toolkit: `custatevec-cu12` or `custatevec-cu13`.

```sh
pip install custatevec-cu13==1.16.0
site="$(pip show custatevec-cu13 | sed -n 's/^Location: //p')"
cmake --preset cuda-release -DQCSIM_ENABLE_CUSTATEVEC=ON -DCUQUANTUM_ROOT="$site/cuquantum"
cmake --build --preset cuda-release
build/cuda-release/bench/bench_custatevec --self-test --qubits 20
build/cuda-release/bench/bench_custatevec build/cuda-release/bench_custatevec.csv
```

How the comparison is kept fair:

- Both libraries run the same gates or the same fused matrices, in the same
  precision. Timed runs alternate between them.
- Before timing, both must produce the same state: fidelity > 1 - 1e-10, and a
  relative error below 1e-4, which also catches a wrong norm or global phase.
  `--self-test` swaps control and target in cuStateVec's gates and exits 0 only if
  the check catches it.
- cuStateVec is called only through `custatevecApplyMatrix`. Its own gate fusion and
  its calls for diagonal and permutation gates are not used, so this compares gate
  kernels, not the best time cuStateVec can reach.

To split a long run, use `--circuit random|qft` and `--precision complex64|complex128`.
Rows are saved as they are measured. An existing output file is overwritten, so give
each part its own file. 28 qubits in complex128 needs about 8.7 GB of free GPU memory
for the two states, plus cuStateVec's workspace, and 4.3 GB of host RAM.

Measured on a Tesla T4 (driver 580.82.07, CUDA 13.0, cuStateVec 1.16.0) at 28 qubits
in complex64. Times are medians of 5 runs. The ratio is cuStateVec time / qcsim time,
so above 1 means qcsim is faster. The qcsim kernels are the [tuned](#kernel-tuning)
ones. The full data is in
[t4-custatevec-complex64-tuned.csv](bench/results/t4-custatevec-complex64-tuned.csv),
and the same run before the tuning is in
[t4-custatevec-complex64.csv](bench/results/t4-custatevec-complex64.csv).
**28 qubits in complex128 after the tuning has not been run yet.**

| Circuit | | Unfused | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|---|
| random | qcsim | 6.84 s | 2.70 s | 1.58 s | 1.70 s | 1.80 s |
| random | cuStateVec | 6.36 s | 2.53 s | 1.88 s | 1.80 s | 1.74 s |
| random | ratio | 0.93 | 0.94 | noisy | 1.06 | 0.97 |
| qft | qcsim | 5.43 s | 4.93 s | 3.90 s | 2.97 s | 3.00 s |
| qft | cuStateVec | 5.04 s | 4.58 s | 3.84 s | 3.01 s | 2.95 s |
| qft | ratio | 0.93 | 0.93 | 0.99 | 1.01 | 0.98 |

- **Unfused and `k` = 2:** cuStateVec takes 6-7% less time.
- **`k` = 3 on `random`:** too noisy to pick a winner. The runs spread by 27% of their
  median for qcsim and by 20% for cuStateVec.
- **`k` = 3 on `qft`, and `k` = 4 and 5:** no clear winner. The medians differ by 1% to
  6%, and the two libraries' run times overlap.
- **`k` = 5:** the tuning cut qcsim's time by 37% on `random` and by 42% on `qft`.
  Before it, the ratios were 0.61 and 0.56.
- Every row hit the T4's 70 W power cap (`throttle_reasons` 0x4).

### Kernel tuning

Experimental versions of the `apply_matrix` kernel were timed against the original one
on a Tesla T4 (driver 580.82.07, CUDA 13.0) at 28 qubits. The two winners are now the
library's kernels and the others are deleted. All versions gave correct results. The
full output is in
[bench/results/t4-tuning-log.txt](bench/results/t4-tuning-log.txt). It names commit
2fa8163, which still has every version and the benchmark that timed them.

Speedup over the original kernel, on the lowest, spread out and highest target qubits:

| Precision | k | Version | Low | Spread | High | Code size | Now used |
|---|---|---|---|---|---|---|---|
| complex64 | 5 | original: matrix by value, rows unrolled | 1.00x | 1.00x | 1.00x | 100 KiB | |
| complex64 | 5 | matrix by value, loop over rows | **1.51x** | **2.64x** | **3.10x** | 7.5 KiB | yes |
| complex64 | 5 | matrix in device memory, rows unrolled | 0.80x | 0.91x | 0.96x | 132 KiB | |
| complex64 | 5 | matrix in device memory, loop over rows | 1.16x | 1.57x | 1.75x | 7.5 KiB | |
| complex128 | 1 | explicit `fma` | 0.98x | 1.00x | 0.99x | 1.0 KiB | |
| complex128 | 2 | explicit `fma` | **1.52x** | **1.53x** | **1.54x** | 2.1 KiB | yes |
| complex128 | 3 | explicit `fma` | **1.47x** | **1.48x** | **1.49x** | 5.6 KiB | yes |
| complex128 | 4 | explicit `fma` | **1.44x** | **1.48x** | **1.48x** | 18.5 KiB | yes |
| complex128 | 5 | explicit `fma` | **1.53x** | **1.47x** | **1.56x** | 68.2 KiB | yes |

- **complex64, `k` = 5 points to code size.** Both versions with a loop over the matrix
  rows have 7.5 KiB of code and are faster than the original with 100 KiB. The largest
  one, 132 KiB, is the slowest. The likely reason is that the unrolled code does not fit
  in the instruction cache. That is inferred from the timings: no cache misses were
  counted.
- **The constant-cache idea failed.** A by-value matrix is read through the constant
  cache, and at `k` = 5 its 8 KiB might have been too much for it. But moving the matrix
  to device memory made the kernel slower, both with rows unrolled and with the loop.
- **complex128:** `thrust::complex` needs 6 double-precision operations per matrix
  entry, explicit `fma` needs 4. At `k` = 1 that gains nothing, so `k` = 1 is unchanged.
- **Power cap:** 322 of the 336 timed rows in the log hit the T4's 70 W power cap
  (`throttle_reasons` 0x4), including every row behind the table above. The GPU then
  lowers its clock, so these times depend on power draw too, and a T4 with a different
  limit or temperature can give different ones.
- **Noise:** a repeated copy of the original kernel measured 1.05x to 1.12x at complex64
  `k` = 5, so small differences there mean nothing. In complex128 it was within 6%.
- **Clock sampler:** turning it on changed the times by at most 0.17%.

The log's last section, a new `bench_cuda` baseline, still used the original kernels. With
the tuned kernels in the library (commit c34580a), the C++ tests, the Python tests in both
precisions and the cuStateVec self-test all pass on a T4.

On a T4, one command counts the library kernels' SASS instructions, tests the clock
sampler, records a new `bench_cuda` baseline and prints a summary. It needs about 4.4 GB
of free GPU memory.

```sh
bench/tune_t4.sh
```

## Run a circuit

```sh
printf 'qubits 2\nh 0\ncx 0 1\n' | build/debug/tools/qcsim_run
```

## License

MIT. See [LICENSE](LICENSE).
