import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = REPO_ROOT / "build" / "debug" / "tools" / "qubolt_run"

# Allowed |norm^2 - 1| per backend: cuda64 is single precision.
NORM_TOL = {"cpu": 1e-10, "cuda64": 1e-5, "cuda128": 1e-10}


@pytest.fixture(scope="session")
def backend() -> str:
    """Backend under test, from QUBOLT_BACKEND (default cpu).

    Fails (does not skip) on an unknown value. A binary built without CUDA
    exits non-zero for a cuda backend, which fails the tests too.
    """
    name = os.environ.get("QUBOLT_BACKEND", "cpu")
    if name not in NORM_TOL:
        pytest.fail(f"unknown QUBOLT_BACKEND {name!r}; expected one of {sorted(NORM_TOL)}")
    return name


@pytest.fixture(scope="session")
def norm_tol(backend) -> float:
    return NORM_TOL[backend]


@pytest.fixture(scope="session")
def qubolt_run() -> Path:
    """Path to the qubolt_run binary. Override with QUBOLT_RUN.

    Fails (does not skip) when the binary is missing, so a missing build
    never passes silently.
    """
    path = Path(os.environ.get("QUBOLT_RUN", DEFAULT_BINARY))
    if not path.is_file() or not os.access(path, os.X_OK):
        pytest.fail(
            f"qubolt_run not found at {path}; build it "
            "(cmake --preset debug && cmake --build --preset debug) or set QUBOLT_RUN"
        )
    return path
