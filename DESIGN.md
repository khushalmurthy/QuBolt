# QuBolt design notes

## Qubit ordering

Qubit `k` is bit `k` of the amplitude index. Qubit 0 is the least significant bit.
This is the same little-endian convention Qiskit uses.

For an n-qubit state, `amplitudes()[i]` is the amplitude of the basis state whose
qubit `k` has value `(i >> k) & 1`.

Example with 3 qubits: index `6 = 0b110` is the basis state with
qubit 0 = 0, qubit 1 = 1, qubit 2 = 1. In ket notation, written most significant
qubit first (as Qiskit prints it), this is `|110⟩`.

Consequences:

- Applying X to qubit 0 of `|000⟩` gives index 1.
- Applying X to qubit 2 of `|000⟩` gives index 4.
- Amplitudes compare directly with `qiskit.quantum_info.Statevector(qc).data`,
  with no reordering.

## Matrix layout

`Mat2` is `std::array<std::complex<double>, 4>`, row-major:
`{m00, m01, m10, m11}`, where `m_rc` maps input basis state `c` to output `r`.

`apply_controlled_1q(control, target, u)` applies `u` to `target` only on the
basis states where `control` is 1.

`MatrixGate` and `apply_matrix(qubits, matrix)` use a row-major 2^k x 2^k matrix
for 1 to 5 qubits. `qubits[j]` is bit `j` of the matrix index, so `qubits[0]` is
the least significant, as in Qiskit. The qubits may be in any order.

## Gate conventions

`rx`, `ry`, `rz` are `exp(-i θ P / 2)` for P in {X, Y, Z}. `u3(θ, φ, λ)` follows
Qiskit's `UGate`:

```
[[cos(θ/2),          -e^{iλ} sin(θ/2)      ],
 [e^{iφ} sin(θ/2),    e^{i(φ+λ)} cos(θ/2)  ]]
```

## Temporary circuit format (`tools/qubolt_run`)

One instruction per line. The first non-comment line is `qubits N`. After that,
each line is a gate name, then its parameters, then its qubit indices:

```
qubits 3
h 0
cx 0 1
rz 0.785 2
u3 0.1 0.2 0.3 1
```

Supported gates: `h x y z s sdg t tdg rx ry rz u3 cx cy cz`. Output is one
`re im` line per amplitude, index 0 first. This format will be replaced by an
OpenQASM front end.

## Gate fusion

`fuse(circuit, max_qubits)` is greedy. A gate may join any block that is not
earlier than the last block touching one of its qubits, as long as the block stays
within `max_qubits`. The gate then moves only past blocks that share no qubit with
it, and those commute with it. Three kinds of gate are left as they are:

- A gate alone in its block. The controlled kernel touches half the state, and a
  dense 4x4 matrix would touch all of it.
- A gate on more than `max_qubits` qubits.
- An input `MatrixGate`, whatever its width.

The pass has no cost model: in double precision a large `max_qubits` can be slower
than no fusion. `bench_fusion` measures this.

## Layout

- `include/qubolt/` public headers
- `src/passes/` circuit passes (gate fusion)
- `src/cpu/` CPU backend (OpenMP optional)
- `src/cuda/` CUDA backend (`qubolt::cuda::StateVector<float|double>`), built only
  with `QUBOLT_ENABLE_CUDA=ON`. `sample` copies the probabilities to the host, so
  it needs 8 * 2^n bytes of host RAM.
- `bench/` CUDA gate and fusion benchmarks, built only with `QUBOLT_ENABLE_CUDA=ON`.
  `bench_custatevec` compares with cuStateVec and also needs
  `QUBOLT_ENABLE_CUSTATEVEC=ON`. The library itself never links cuStateVec.
- `tests/cpp/` GoogleTest suite
- `tests/py/` differential tests against Qiskit
