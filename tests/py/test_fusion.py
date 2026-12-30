"""Differential test: fused circuits on the CPU backend vs Qiskit Statevector.

qubolt_run cannot fuse, so this uses the test driver qubolt_fuse_run
(tests/cpp/fuse_run.cpp), found next to qubolt_run in the same build or set with
QUBOLT_FUSE_RUN. CPU only. Matrices come from Qiskit, including UnitaryGate, which
also checks the bit order of multi-qubit matrices against Qiskit.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, HGate, TGate, UGate, UnitaryGate, XGate
from qiskit.quantum_info import Statevector, random_unitary

NUM_CIRCUITS = 100
FIDELITY_TOL = 1e-10
NORM_TOL = 1e-10


@pytest.fixture(scope="module")
def fuse_run(qubolt_run) -> Path:
    default = qubolt_run.resolve().parents[1] / "tests" / "cpp" / "qubolt_fuse_run"
    path = Path(os.environ.get("QUBOLT_FUSE_RUN", default))
    if not path.is_file() or not os.access(path, os.X_OK):
        pytest.fail(f"qubolt_fuse_run not found at {path}; build it or set QUBOLT_FUSE_RUN")
    return path


def entries(matrix: np.ndarray) -> str:
    return " ".join(f"{float(z.real)!r} {float(z.imag)!r}" for z in matrix.ravel())


def random_circuit(seed: int) -> tuple[QuantumCircuit, str]:
    """Builds the same random circuit for Qiskit and for qubolt_fuse_run."""
    rng = np.random.default_rng(seed)
    n = 1 + seed % 8
    qc = QuantumCircuit(n)
    lines = [f"qubits {n}"]
    kinds = ["u", "fixed", "unitary"] + (["cx", "cu"] if n >= 2 else [])
    weights = np.array([4, 3, 1] + ([3, 3] if n >= 2 else []), dtype=float)

    for _ in range(int(rng.integers(1, 60))):
        kind = str(rng.choice(kinds, p=weights / weights.sum()))
        if kind == "unitary":
            k = int(rng.integers(1, min(n, 5) + 1))
            qubits = [int(q) for q in rng.choice(n, size=k, replace=False)]
            matrix = random_unitary(2**k, seed=int(rng.integers(2**31))).data
            qc.append(UnitaryGate(matrix), qubits)
            lines.append(f"m {k} {' '.join(map(str, qubits))} {entries(matrix)}")
            continue

        if kind in ("u", "cu"):
            base = UGate(*(float(x) for x in rng.uniform(-np.pi, np.pi, size=3)))
        elif kind == "cx":
            base = XGate()
        else:
            base = [HGate(), TGate(), XGate()][int(rng.integers(3))]

        if kind in ("u", "fixed"):
            target = int(rng.integers(n))
            control = -1
            qc.append(base, [target])
        else:
            control, target = (int(q) for q in rng.choice(n, size=2, replace=False))
            # CUGate takes a global-phase argument; control() keeps UGate's phase.
            qc.append(CXGate() if kind == "cx" else base.control(1), [control, target])
        lines.append(f"g {control} {target} {entries(base.to_matrix())}")

    return qc, "\n".join(lines) + "\n"


@pytest.mark.parametrize("seed", range(NUM_CIRCUITS))
def test_fused_matches_qiskit(fuse_run, seed):
    qc, text = random_circuit(seed)
    expected = Statevector(qc).data

    for max_qubits in range(1, 6):
        context = f"seed={seed} max_qubits={max_qubits}\ncircuit:\n{text}"
        proc = subprocess.run(
            [str(fuse_run), str(max_qubits)],
            input=text,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{proc.stderr}\n{context}"
        header, *rows = proc.stdout.splitlines()
        assert int(header.split()[1]) <= len(qc.data), context
        got = np.array([complex(*map(float, row.split())) for row in rows])

        assert got.shape == expected.shape, context
        norm = np.vdot(got, got).real
        assert abs(norm - 1) <= NORM_TOL, f"norm={norm!r} {context}"
        fidelity = abs(np.vdot(expected, got)) ** 2 / (np.vdot(expected, expected).real * norm)
        assert fidelity > 1 - FIDELITY_TOL, f"fidelity={fidelity!r} {context}"
