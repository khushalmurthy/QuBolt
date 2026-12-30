"""Fuzz Qiskit's transpiler, using qubolt_run as the simulator.

For each seed: build a random circuit, transpile it at optimization levels 0-3
(no coupling map), simulate original and transpiled with qubolt_run, undo the
final qubit permutation and require fidelity >= 1 - 1e-10.

Both circuits are simulated behind the same seeded layer of random u gates, one
per qubit, so the comparison is made on a random product state instead of
|0...0>. The layer is prepended after transpile() returns, so Qiskit never sees
it. Failure records hold it as "layer_ops"; "original"/"transpiled" (and their
_ops) include it. --plant-bug picks its gate before the layer is added, so
instruction k in "planted" is entry k + num_qubits of "transpiled_ops".

Anything flagged is saved in one of two categories, judged on the worse of
infidelity (1 - fidelity) and norm error:

    precision loss   above 1e-10, up to 1e-6
    wrong result     above 1e-6, or NaN, or a non-finite angle from Qiskit

"error" (an exception or a qubolt_run crash) is neither; it is saved too.

Exit codes:
    0  no wrong results and no errors (precision loss is allowed)
    1  at least one wrong result (also: --check-permutation failed)
    2  errors but no wrong results (also: bad usage or missing binary)

Run from the repo root (needs the debug build, or --binary / QUBOLT_RUN):

    uv run --project tests/py python tools/fuzz/fuzz_transpiler.py --seeds 1000

Each run saves to a new directory under tools/fuzz/failures (-planted and
-skip-permutation are added for those modes), named from the time, the Qiskit
version and the start seed. --out must be missing or an empty directory. Nothing
is ever overwritten or deleted, and no directory is made with nothing to save.

The seed fixes the input circuit, but not always Qiskit's output: with several
two-qubit gates in the basis it can vary between runs (Qiskit issue #17218), so
--start S --seeds 1 may not show a failure again. The saved JSON is the
reproducible record. Its "transpiled" text is qubolt_run input:

    python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["transpiled"])' \\
        RECORD.json | build/debug/tools/qubolt_run
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

REPO = Path(__file__).resolve().parents[2]
TOL = 1e-10  # anything worse is flagged
WRONG = 1e-6  # anything worse than this is not rounding or approximation
CATEGORIES = ("precision_loss", "wrong_result")
LEVELS = (0, 1, 2, 3)
# The circuit is drawn from the RNG seeded with seed. The layer and plant_bug use
# [seed, LAYER_STREAM] and [seed, PLANT_STREAM, level]: separate streams because
# the second word is nonzero ([seed, 0] would be the same stream as seed).
LAYER_STREAM = 100
PLANT_STREAM = 101
# Not failures of a seed. Anything else is, including Qiskit's Rust panics
# (pyo3_runtime.PanicException), which derive from BaseException only.
PASS_THROUGH = (KeyboardInterrupt, SystemExit, GeneratorExit)

ONE_QUBIT = ["h", "x", "y", "z", "s", "sdg", "t", "tdg"]
ROTATIONS = ["rx", "ry", "rz"]
TWO_QUBIT = ["cx", "cy", "cz", "swap"]

# Small universal sets force the transpiler to resynthesize; the full set does
# not. ([rz, ry, cx] is not here: Qiskit 2.6 cannot translate h, x, ... into it.)
BASES = [
    ["u", "cx"],
    ["rz", "ry", "rx", "cx"],
    ["rz", "rx", "cz"],
    ["h", "rz", "cx"],
    ONE_QUBIT + ROTATIONS + ["u", "cx", "cy", "cz"],
]


def random_angle(rng) -> float:
    """Mostly uniform, but often an angle where an optimizer takes a special path."""
    kind = int(rng.integers(4))
    if kind == 0:  # multiple of pi/4, includes 0, +-pi/2, +-pi
        return int(rng.integers(-8, 9)) * np.pi / 4
    if kind == 1:  # tiny, down to below double rounding of 1
        return float(rng.choice([-1, 1]) * 10.0 ** rng.uniform(-18, -3))
    return float(rng.uniform(-2 * np.pi, 2 * np.pi))


def random_circuit(rng) -> QuantumCircuit:
    n = int(rng.integers(1, 7))
    qc = QuantumCircuit(n)
    kinds = ["1q", "rot", "u3"] + (["2q"] if n >= 2 else [])
    for _ in range(int(rng.integers(1, 41))):
        kind = kinds[int(rng.integers(len(kinds)))]
        if kind == "1q":
            getattr(qc, str(rng.choice(ONE_QUBIT)))(int(rng.integers(n)))
        elif kind == "rot":
            name = str(rng.choice(ROTATIONS))
            getattr(qc, name)(random_angle(rng), int(rng.integers(n)))
        elif kind == "u3":
            angles = [random_angle(rng) for _ in range(3)]
            qc.u(*angles, int(rng.integers(n)))
        else:
            name = str(rng.choice(TWO_QUBIT))
            a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
            getattr(qc, name)(a, b)
    return qc


def random_layer(seed: int, n: int) -> QuantumCircuit:
    """One Haar-random u per qubit, from a stream of its own."""
    # From |0...0> many wrong gates are invisible (e.g. cz for cx with the
    # control in |0>). A random input state exposes them.
    rng = np.random.default_rng([seed, LAYER_STREAM])
    layer = QuantumCircuit(n)
    for q in range(n):
        x, phi, lam = rng.random(3)
        layer.u(float(np.arccos(1 - 2 * x)), float(2 * np.pi * phi), float(2 * np.pi * lam), q)
    return layer


def prepend_layer(qc: QuantumCircuit, layer: QuantumCircuit) -> QuantumCircuit:
    """Puts the layer at the input of qc (bare or transpiled)."""
    # Applied after transpiling, so Qiskit cannot optimize the layer together
    # with the circuit. At the input, original qubit i is the physical qubit
    # given by the initial layout (not the final one); require the identity.
    if qc.layout is not None:
        initial = list(qc.layout.initial_index_layout())
        if initial != list(range(layer.num_qubits)):
            raise ValueError(f"initial layout is not the identity: {initial}")
    return qc.compose(layer, front=True)


def ops(qc: QuantumCircuit) -> list:
    """[name, params, qubits] per instruction. JSON keeps the floats exact."""
    return [
        [
            inst.operation.name,
            [float(p) for p in inst.operation.params],
            [qc.find_bit(q).index for q in inst.qubits],
        ]
        for inst in qc.data
    ]


def serialize(qc: QuantumCircuit) -> str:
    """qubolt_run input text. Raises on anything it cannot express exactly."""
    lines = [f"qubits {qc.num_qubits}"]
    supported = set(ONE_QUBIT + ROTATIONS + ["u", "u3", "cx", "cy", "cz"])
    for name, params, qubits in ops(qc):
        if name in ("barrier", "id"):  # identity on the state
            continue
        if name == "swap":
            a, b = qubits
            lines += [f"cx {a} {b}", f"cx {b} {a}", f"cx {a} {b}"]
            continue
        if name not in supported:
            raise ValueError(f"unsupported instruction: {name}")
        name = "u3" if name == "u" else name
        lines.append(" ".join([name, *map(repr, params), *map(str, qubits)]))
    return "\n".join(lines) + "\n"


def simulate(binary: Path, text: str, n: int) -> np.ndarray:
    proc = subprocess.run(
        [str(binary)], input=text, capture_output=True, text=True, timeout=60
    )
    if proc.returncode != 0:
        raise RuntimeError(f"qubolt_run exited {proc.returncode}: {proc.stderr.strip()}")
    rows = [line.split() for line in proc.stdout.splitlines()]
    state = np.array([complex(float(re), float(im)) for re, im in rows])
    if state.shape != (2**n,):
        raise RuntimeError(f"qubolt_run printed {state.size} amplitudes, expected {2**n}")
    return state


def final_permutation(out: QuantumCircuit, n: int) -> list:
    """perm[i] = output qubit that holds original qubit i."""
    if out.num_qubits != n:
        raise ValueError(f"transpiled circuit has {out.num_qubits} qubits, expected {n}")
    if out.layout is None:
        return list(range(n))
    perm = list(out.layout.final_index_layout())
    if sorted(perm) != list(range(n)):
        raise ValueError(f"layout is not a permutation of {n} qubits: {perm}")
    return perm


def undo_permutation(state: np.ndarray, perm: list) -> np.ndarray:
    # Amplitude i of the original ordering sits at index j of the output, where
    # bit perm[q] of j equals bit q of i.
    i = np.arange(state.size)
    j = np.zeros_like(i)
    for q, p in enumerate(perm):
        j |= ((i >> q) & 1) << p
    return state[j]


def plant_bug(qc: QuantumCircuit, seed: int, level: int) -> tuple[QuantumCircuit, str]:
    """Replaces one gate by a different gate of the same arity."""
    rng = np.random.default_rng([seed, PLANT_STREAM, level])
    bad = qc.copy()
    if not bad.data:  # everything optimized away: add a wrong gate instead
        bad.x(0)
        return bad, "inserted x on qubit 0 into an empty circuit"
    k = int(rng.integers(len(bad.data)))
    inst = bad.data[k]
    pool = ["x", "y", "z", "h", "s", "t"] if len(inst.qubits) == 1 else ["cx", "cy", "cz"]
    name = str(rng.choice([g for g in pool if g != inst.operation.name]))
    wrong = QuantumCircuit(len(inst.qubits))
    getattr(wrong, name)(*range(len(inst.qubits)))
    bad.data[k] = inst.replace(operation=wrong.data[0].operation)
    qubits = [bad.find_bit(q).index for q in inst.qubits]
    return bad, f"instruction {k}: {inst.operation.name} -> {name} on {qubits}"


def classify(fidelity: float, norm_error: float) -> str | None:
    """None if the comparison passes, else one of CATEGORIES."""
    # Every test is "is it good enough", so NaN fails them all: wrong result.
    if fidelity >= 1 - TOL and norm_error <= TOL:
        return None
    if 1 - fidelity <= WRONG and norm_error <= WRONG:
        return "precision_loss"
    return "wrong_result"


def compare(expected: np.ndarray, got: np.ndarray) -> tuple[str | None, float, float]:
    """Returns (category or None, fidelity, worst norm error)."""
    fidelity = float(abs(np.vdot(expected, got)) ** 2)
    norm_error = float(
        np.max([abs(np.vdot(v, v).real - 1) for v in (expected, got)])
    )
    return classify(fidelity, norm_error), fidelity, norm_error


def output_dir(args) -> Path:
    """args.out, created the first time there is something to save."""
    if not args.out_created:
        path, n = args.out, 1
        while True:
            try:
                # A default directory must be new; an explicit, empty one may exist.
                path.mkdir(parents=True, exist_ok=not args.default_out)
                break
            except FileExistsError:
                if not args.default_out:
                    raise
                n += 1
                path = args.out.with_name(f"{args.out.name}_{n}")
        args.out, args.out_created = path, True
    return args.out


def save(out_dir: Path, record: dict) -> None:
    name = f"seed{record['seed']}_level{record['level']}_{record['category']}.json"
    (out_dir / name).write_text(json.dumps(record, indent=2) + "\n")


def run_seed(seed: int, args, stats: dict) -> None:
    record = {"seed": seed, "level": None, "qiskit_version": qiskit.__version__}

    def fail(category: str, **extra) -> None:
        stats["failures"][(category, record["level"])] += 1
        save(output_dir(args), {**record, "category": category, **extra})

    def error(e: BaseException) -> None:
        fail("error", error=f"{type(e).__name__}: {e}")

    try:
        rng = np.random.default_rng(seed)
        qc = random_circuit(rng)
        basis = BASES[int(rng.integers(len(BASES)))]
        layer = random_layer(seed, qc.num_qubits)
        original = prepend_layer(qc, layer)
        record.update(basis=basis, layer_ops=ops(layer), original_ops=ops(original))
        record["original"] = serialize(original)
        expected = simulate(args.binary, record["original"], qc.num_qubits)
    except PASS_THROUGH:
        raise
    except BaseException as e:
        error(e)
        return

    for level in LEVELS:
        record["level"] = level
        for key in ("transpiled", "transpiled_ops", "permutation", "planted"):
            record.pop(key, None)
        try:
            out = transpile(
                qc, basis_gates=basis, optimization_level=level, seed_transpiler=seed
            )
            perm = record["permutation"] = final_permutation(out, qc.num_qubits)
            clean = out
            if args.plant_bug:
                out, record["planted"] = plant_bug(out, seed, level)
            # Only now, so the planted gate is never one of the layer's.
            clean, out = prepend_layer(clean, layer), prepend_layer(out, layer)
            record["transpiled_ops"] = ops(out)
            record["transpiled"] = serialize(out)
            # qubolt_run cannot read nan or inf, which would look like an "error".
            angles = [p for _, params, _ in record["transpiled_ops"] for p in params]
            if not np.all(np.isfinite(angles)):
                stats["comparisons"] += 1
                stats["permuted"] += perm != list(range(qc.num_qubits))
                fail("wrong_result", message="non-finite angle in the transpiled circuit")
                continue
            got = simulate(args.binary, record["transpiled"], qc.num_qubits)
            if not args.skip_permutation:
                got = undo_permutation(got, perm)
            category, fidelity, norm_error = compare(expected, got)
        except PASS_THROUGH:
            raise
        except BaseException as e:
            error(e)
            continue

        stats["comparisons"] += 1
        stats["permuted"] += perm != list(range(qc.num_qubits))
        stats["min_fidelity"] = float(np.minimum(stats["min_fidelity"], fidelity))
        if category:
            fail(category, fidelity=fidelity, norm_error=norm_error)
        elif args.plant_bug:
            # Ask Qiskit whether the planted gate changes the state at all.
            same = abs(np.vdot(Statevector(clean).data, Statevector(out).data)) ** 2
            stats["misses"].append(
                {
                    "seed": seed,
                    "level": level,
                    "planted": record["planted"],
                    "qiskit_fidelity_clean_vs_planted": float(same),
                }
            )


def check_permutation(binary: Path) -> bool:
    """Two chained swaps give a 3-cycle, the smallest case where direction matters."""
    qc = QuantumCircuit(3)
    for q, theta in enumerate([0.3, 1.1, 2.0]):
        qc.ry(theta, q)  # a different state per qubit, so any mix-up shows
    qc.swap(0, 1)
    qc.swap(1, 2)
    expected = simulate(binary, serialize(qc), 3)

    ok = True
    for level in (2, 3):
        out = transpile(qc, basis_gates=["u", "cx"], optimization_level=level, seed_transpiler=0)
        perm = final_permutation(out, 3)
        inverse = [int(q) for q in np.argsort(perm)]
        got = simulate(binary, serialize(out), 3)
        right = compare(expected, undo_permutation(got, perm))[1]
        wrong = compare(expected, undo_permutation(got, inverse))[1]
        none = compare(expected, got)[1]
        print(f"level {level}: ops={dict(out.count_ops())} perm={perm} inverse={inverse}")
        print(f"  fidelity undo(perm)={right!r} undo(inverse)={wrong!r} no undo={none!r}")
        ok &= perm != inverse and right >= 1 - TOL and wrong < 1 - TOL and none < 1 - TOL
    print("permutation direction check:", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--out", type=Path, help="failure directory (missing or empty)")
    parser.add_argument(
        "--binary",
        type=Path,
        default=os.environ.get("QUBOLT_RUN") or REPO / "build/debug/tools/qubolt_run",
    )
    parser.add_argument("--plant-bug", action="store_true", help="corrupt one transpiled gate")
    parser.add_argument("--skip-permutation", action="store_true", help="do not undo the layout")
    parser.add_argument("--check-permutation", action="store_true", help="3-cycle direction test")
    args = parser.parse_args()

    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        parser.error(f"qubolt_run not found at {args.binary}; build it or pass --binary")
    if args.check_permutation:
        return 0 if check_permutation(args.binary) else 1
    args.default_out, args.out_created = args.out is None, False
    if args.default_out:
        # Deliberately broken modes never write next to real failures.
        suffix = ("-planted" if args.plant_bug else "") + (
            "-skip-permutation" if args.skip_permutation else ""
        )
        run = f"{datetime.now():%Y%m%d-%H%M%S}_qiskit{qiskit.__version__}_start{args.start}"
        args.out = REPO / "tools/fuzz" / f"failures{suffix}" / run
    elif args.out.exists() and not (args.out.is_dir() and not any(args.out.iterdir())):
        parser.error(f"--out must be missing or an empty directory: {args.out}")

    stats = {
        "comparisons": 0,
        "permuted": 0,
        "min_fidelity": float("inf"),
        "failures": Counter(),
        "misses": [],
    }
    for seed in range(args.start, args.start + args.seeds):
        run_seed(seed, args, stats)

    totals = Counter()
    for (category, _), count in stats["failures"].items():
        totals[category] += count
    print(f"qiskit {qiskit.__version__}")
    print(f"seeds: {args.seeds} (start {args.start})")
    print(f"comparisons: {stats['comparisons']}")
    print(f"non-trivial permutation: {stats['permuted']}")
    print(f"minimum fidelity: {stats['min_fidelity']!r}")
    for category in (*CATEGORIES, "error"):
        print(f"{category.replace('_', ' ')}: {totals[category]}")
        for (c, level), count in sorted(stats["failures"].items(), key=str):
            if c == category:
                print(f"  level {level}: {count}")
    if totals:
        print(f"saved to {args.out}")

    if args.plant_bug:
        misses = stats["misses"]
        visible = [m for m in misses if not (m["qiskit_fidelity_clean_vs_planted"] >= 1 - TOL)]
        print(f"planted bugs missed: {len(misses)} of {stats['comparisons']}")
        print(f"  missed although Qiskit Statevector sees a change: {len(visible)}")
        if misses:
            path = output_dir(args) / "misses.json"
            path.write_text(json.dumps(misses, indent=2) + "\n")
            print(f"  listed in {path}")
            for m in misses[:5]:
                print(f"  e.g. seed {m['seed']} level {m['level']}: {m['planted']}")

    if totals["wrong_result"]:
        return 1
    return 2 if totals["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
