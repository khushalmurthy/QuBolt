# Qiskit findings

What the fuzzer found in Qiskit's compiler, how each result was traced, and how the fuzzer
was tested. For the short version, see the [README](../README.md#hunting-for-qiskit-bugs).

**In short:** no wrong answers in 4,000 checks. The small differences and the unstable output
came from three Qiskit issues that others had already reported. Issue status is as of
December 2026.

## How a check works

1. Draw a random circuit from a seed.
2. Compile it with Qiskit's `transpile()` at optimization levels 0 to 3.
3. Undo any final reordering of the qubits that Qiskit reports.
4. Put the same random gate on every qubit in front of both circuits, after compiling, so
   Qiskit never sees it.
5. Simulate both with QuBolt and compare the states.

| Category | Infidelity (1 - fidelity) or norm error |
| --- | --- |
| Pass | up to 1e-10 |
| Precision loss | above 1e-10, up to 1e-6 |
| Wrong result | above 1e-6, or not a number |

Because QuBolt shares no code with Qiskit, it is an independent check.

## Results

1,000 random circuits at 4 levels:

| | Qiskit 2.6.3 | Qiskit main (941bd1a, 2026-12-24) |
| --- | --- | --- |
| Wrong results | 0 | 0 |
| Precision losses | 32 | 6 |
| Lowest fidelity | 0.99999999648 | 0.99999999925 |

All precision losses are at levels 2 and 3. The count can shift by a few between runs,
because Qiskit's output is not always repeatable (see #17218 below).

## The three issues

### Small rotations are dropped

[Qiskit #17315](https://github.com/Qiskit/qiskit/issues/17315): confirmed as a bug, fixed on
main by [#17321](https://github.com/Qiskit/qiskit/pull/17321), not in 2.6.3.

When `CommutativeCancellation` merges rotations, it drops the result if it is close to zero.
Its cutoff of 1e-5 is applied to `angle / 4π`, so the real cutoff is about 1.26e-4 radians.
Two `rz(5e-5)` gates vanish. That costs up to about 3.9e-9 in fidelity.

13 of the 16 seeds that failed on 2.6.3 pass on main. The fix is the likely reason, but it
was not tested on its own.

### Output changes between runs

[Qiskit #17218](https://github.com/Qiskit/qiskit/issues/17218): open.

With a fixed `seed_transpiler`, the same call can still give different circuits. The smallest
case found has one gate:

```python
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate

qc = QuantumCircuit(2)
qc.append(UnitaryGate(np.diag([1, 1, 1, -1])), [0, 1])  # a CZ matrix
for _ in range(20):
    print(dict(transpile(qc, basis_gates=["u", "cx", "cz"],
                         optimization_level=0, seed_transpiler=0).count_ops()))
```

About half the calls give one `cz`, and the other half one `cx` with four `u` gates. Both are
correct. When several two-qubit gates score the same, the first one wins, and the likely
cause is that they come from a hash set with a random order. Setting `PYTHONHASHSEED`, or
turning off parallelism, does not help. Using only one two-qubit gate in the basis does.

### Nearly simple two-qubit gates are rounded

[Qiskit #16864](https://github.com/Qiskit/qiskit/issues/16864): open. The maintainers
disagree on whether it is a bug.

The two-qubit decomposition always allows an infidelity of 1e-9, so a block that close to a
simpler gate is replaced by it. For example, `cx`, `rx(6e-5)`, `cx` becomes an empty circuit.
Setting `approximation_degree=1.0` does not prevent it.

This explains the 6 losses that remain on main (seeds 303, 769 and 976). Decomposing the
small versions of those circuits with a stricter limit of 1e-12 removed the error in all
three. Seed 976 reaches this code through `HighLevelSynthesis`, a route the issue did not
mention.

## Testing the fuzzer

A fuzzer that finds nothing proves nothing unless it can catch a real bug, so `--plant-bug`
replaces one compiled gate with a wrong one.

The first version caught 345 of 400. Of the 55 it missed, 4 were not bugs: the new gate was
the same as the old one up to global phase, like `rz(π/2)` and S. The other **51 were real,
but hidden**. Every circuit started in |0...0⟩, and some wrong gates do nothing to that state.

Step 4 above fixes this. With a random starting state, the fuzzer caught 396 of 400, and the
4 misses were the ones that are not bugs.

Later changes to the fuzzer plant different gates, so newer counts differ. A run on
2026-12-30 caught 391 of 400, and Qiskit's `Statevector` saw no change in the other 9.

## Limits

- Only small circuits of common gates, with no device layout, mid-circuit measurement or
  control flow.
- One starting state per circuit, so a bug that does not affect that state is missed.
- A real bug with a very small effect is reported as precision loss, not as a wrong result.

## Run it

Build the debug preset first, then run from the repo root:

```bash
uv run --project tests/py python tools/fuzz/fuzz_transpiler.py --seeds 1000
uv run --project tests/py python tools/fuzz/fuzz_transpiler.py --seeds 100 --plant-bug
```

Failures are saved as JSON under `tools/fuzz/failures/`. The exit code is 0 if there are no
wrong results or errors, 1 for a wrong result, and 2 for an error. Replay a failure from its
JSON, because rerunning the seed may give a different circuit.
