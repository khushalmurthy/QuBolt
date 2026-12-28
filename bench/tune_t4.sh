#!/usr/bin/env bash
# Collects everything needed to tune the apply_matrix kernel in one run on a T4:
# the SASS instruction counts, the clock sampler check, the variant timings and a new
# baseline. It changes no source file and picks no winner.
#
# Usage: bench/tune_t4.sh [new-output-directory]   default: build/tune-t4-<date>-<time>
#        bench/tune_t4.sh --sass BINARY OUT.csv    only count SASS instructions (sm_75)
#        bench/tune_t4.sh --summary DIRECTORY      only print a finished run's summary
set -euo pipefail

# One row per apply_matrix kernel, for the library and for the variants. The full
# disassembly is kept next to the CSV.
count_sass() {
  local binary=$1 csv=$2
  cuobjdump -sass -arch sm_75 "$binary" >"$csv.sass.txt" || return 1
  python3 - "$csv.sass.txt" "$csv" <<'PY'
import collections, csv, re, sys

KERNEL = re.compile(r"(apply_matrix_kernel|variant_value_kernel|variant_device_kernel)"
                    r"I([fd])Li(\d)E(?:Lb([01])ELb([01])E)?")
LINE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)([^;]*);")

def name_of(match):
    kernel, real, k, loop, fma = match.groups()
    if kernel == "apply_matrix_kernel":
        variant = "library"
    elif fma == "1":
        variant = "fma"
    elif kernel == "variant_value_kernel":
        variant = "value+loop" if loop == "1" else "copy"
    else:
        variant = "device+loop" if loop == "1" else "device+unrolled"
    return ("complex64" if real == "f" else "complex128", int(k), variant)

rows, current = {}, None
for line in open(sys.argv[1], errors="replace"):
    if "Function :" in line:
        match = KERNEL.search(line)
        current = rows.setdefault(name_of(match), collections.Counter()) if match else None
    elif current is not None and (match := LINE.search(line)):
        address, op, operands = match.groups()
        kind = {"MUL": "mul", "FMA": "fma", "ADD": "add"}.get(op[1:]) if op[0] in "FD" else None
        if kind:
            current[op[0] + kind] += 1
            current["const_operands"] += "c[" in operands
        elif op in ("LDC", "ULDC"):
            current["ldc"] += 1
        elif op in ("LDG", "LD"):
            current["ldg"] += 1
        elif op in ("LDL", "STL"):
            current["local"] += 1
        current["bytes"] = max(current["bytes"], int(address, 16) + 16)
        for register in re.findall(r"\bR(\d+)", operands):
            current["registers"] = max(current["registers"], int(register) + 1)

if not rows:
    sys.exit("no apply_matrix kernels found in the SASS")
fields = ["precision", "k", "variant", "mul", "fma", "add", "ops_per_entry", "const_operands",
          "ldc", "ldg", "local_memory", "registers", "code_kib"]
order = ["library", "copy", "value+loop", "device+unrolled", "device+loop", "fma"]
with open(sys.argv[2], "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(fields)
    print("%-10s %1s %-15s %6s %6s %6s %9s %9s %5s %5s %7s %5s %8s" % (
        "precision", "k", "variant", "mul", "fma", "add", "ops/entry", "c[] args", "LDC", "LDG",
        "LDL+STL", "regs", "code KiB"))
    for key in sorted(rows, key=lambda r: (r[0] != "complex64", r[1], order.index(r[2]))):
        c = rows[key]
        p = "F" if key[0] == "complex64" else "D"
        ops = [c[p + "mul"], c[p + "fma"], c[p + "add"]]
        # Static counts: a row loop holds one row, so its code covers 2^k entries.
        entries = 2 ** key[1] if key[2].endswith("+loop") else 4 ** key[1]
        row = [*key, *ops, round(sum(ops) / entries, 2), c["const_operands"], c["ldc"], c["ldg"],
               c["local"], c["registers"], round(c["bytes"] / 1024, 1)]
        writer.writerow(row)
        print("%-10s %1d %-15s %6d %6d %6d %9.2f %9d %5d %5d %7d %5d %8.1f" % tuple(row))
PY
}

summarize() {
  python3 - "$1" <<'PY'
import collections, csv, os, sys

directory = sys.argv[1]
def read(name):
    path = os.path.join(directory, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

for name in ("steps.txt", "sampler.txt"):
    path = os.path.join(directory, name)
    if os.path.exists(path):
        print(open(path).read().rstrip())

sass = {(r["precision"], r["k"], r["variant"]): r for r in read("sass.csv")}
groups = collections.defaultdict(dict)
for r in read("variants.csv"):
    groups[r["precision"], r["k"], r["variant"]][r["targets"]] = r
if groups:
    print("\nVariants: speedup over the library kernel on low/spread/high qubits (above 1 is "
          "faster).\nspread = worst (max - min) / median. 'copy' should be close to 1.00.")
    print("%-10s %1s %-15s %17s %7s %14s %9s %9s %8s %7s" % (
        "precision", "k", "variant", "speedup", "spread", "SM MHz", "throttle", "ops/entry",
        "code KiB", "LDL+STL"))
sets = ("low", "spread", "high")
for key, by_set in groups.items():
    rows = [by_set[s] for s in sets if s in by_set]
    spread = max((float(r["max_ms"]) - float(r["min_ms"])) / float(r["median_ms"]) for r in rows)
    clocks = "/".join(r["sm_clock_median_mhz"] or "-" for r in rows)
    reasons = 0
    for r in rows:
        reasons |= int(r["throttle_reasons"] or "0x0", 16)
    known = any(r["throttle_reasons"] for r in rows)
    s = sass.get(key, {})
    print("%-10s %1s %-15s %17s %6.1f%% %14s %9s %9s %8s %7s" % (
        *key, "/".join("%.2f" % float(r["speedup_vs_library"]) for r in rows), 100 * spread, clocks,
        hex(reasons) if known else "-", s.get("ops_per_entry", "-"), s.get("code_kib", "-"),
        s.get("local_memory", "-")))

baseline = [r for r in read("baseline.csv") if r["operation"] == "apply_matrix"
            and r["qubits"] == "28"]
if baseline:
    print("\nBaseline apply_matrix at 28 qubits, ms on low/spread/high qubits:")
    table = collections.defaultdict(list)
    for r in baseline:
        table[r["precision"], len(r["matrix_qubits"].split())].append(
            "%.1f" % (float(r["median_ns_per_gate"]) / 1e6))
    for (precision, k), times in table.items():
        print("%-10s k=%d  %s" % (precision, k, " / ".join(times)))
PY
}

# Runs one step and records its result. A failure does not stop the later steps, so
# that one run brings back as much as it can.
failed=0
step() {
  local name=$1 start=$SECONDS result=ok
  shift
  printf '\n=== %s ===\n' "$name"
  "$@" || { result="FAILED (exit $?)"; failed=1; }
  printf '%-22s %s, %d s\n' "$name:" "$result" $((SECONDS - start)) | tee -a "$out/steps.txt"
}

check_sampler() {
  "$build/bench/bench_cuda" --check-sampler | tee "$out/sampler.txt"
}

build_benchmarks() {
  cmake --preset cuda-release -B "$build" -DQCSIM_BENCH_VARIANTS=ON -DQCSIM_BUILD_TESTS=OFF \
    -DQCSIM_BUILD_TOOLS=OFF >"$out/build.log" 2>&1 || return 1
  cmake --build "$build" --target bench_cuda bench_variants >>"$out/build.log" 2>&1
}

full_run() {
  local missing=0 tool
  for tool in nvidia-smi nvcc cuobjdump cmake python3; do
    command -v "$tool" >/dev/null || { echo "error: $tool not found" >&2; missing=1; }
  done
  [ "$missing" = 0 ] || return 1
  if ! command -v ninja >/dev/null; then
    echo "ninja not found, installing it with pip"
    python3 -m pip install -q ninja || return 1
  fi

  echo "commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo ' with local changes')"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,temperature.gpu \
    --format=csv,noheader || return 1
  nvcc --version | tail -n 2
  case "$(nvidia-smi --query-gpu=name --format=csv,noheader)" in
    *T4*) ;;
    *) echo "warning: not a T4, so the results do not compare with bench/results" ;;
  esac

  printf '\n=== build (a few minutes, output in build.log) ===\n'
  if ! build_benchmarks; then
    tail -n 40 "$out/build.log"
    echo "error: the build failed" >&2
    return 1
  fi
  echo "ok"
  # The toolkit's libnvidia-ml is a stub, so this must show the driver's library.
  local nvml
  nvml="$(ldd "$build/bench/bench_cuda" | grep nvidia-ml || true)"
  echo "NVML:$nvml"
  if [[ "$nvml" == *"not found"* ]]; then
    echo "error: add the directory of the driver's libnvidia-ml.so.1 to LD_LIBRARY_PATH" >&2
    return 1
  fi

  # One at a time, because anything running alongside would disturb the timings.
  # Shortest first, in case the session ends early.
  step "SASS counts" count_sass "$build/bench/bench_variants" "$out/sass.csv"
  step "sampler on/off" check_sampler
  step "kernel variants" "$build/bench/bench_variants" "$out/variants.csv"
  step "baseline" "$build/bench/bench_cuda" "$out/baseline.csv"

  printf '\n=== SUMMARY ===\n'
  summarize "$out"
  printf '\nFiles: %s\n' "$out"
  return "$failed"
}

if [ -d /usr/local/cuda/bin ]; then PATH="$PATH:/usr/local/cuda/bin"; fi
# Where Colab keeps the driver's libraries.
if [ -d /usr/lib64-nvidia ]; then
  export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
case "${1:-}" in
  --sass)
    [ $# -eq 3 ] || { echo "usage: $0 --sass BINARY OUT.csv" >&2; exit 2; }
    count_sass "$2" "$3"
    ;;
  --summary)
    [ $# -eq 2 ] || { echo "usage: $0 --summary DIRECTORY" >&2; exit 2; }
    summarize "$2"
    ;;
  -*)
    sed -n '6,8s/^# //p' "$0" >&2
    exit 2
    ;;
  *)
    root="$(cd "$(dirname "$0")/.." && pwd)"
    out="${1:-$root/build/tune-t4-$(date +%Y%m%d-%H%M%S)}"
    # Always a new directory, so that no earlier result can end up in the summary.
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    out="$(cd "$out" && pwd)"
    build="$root/build/tune-t4-build"
    cd "$root"
    full_run 2>&1 | tee "$out/log.txt"
    ;;
esac
