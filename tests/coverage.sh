#!/usr/bin/env bash
# Measures line coverage of the CPU build, without a threshold:
#
#     tests/coverage.sh .venv/bin/python [OUTPUT_DIR]
#
# Rust: cargo-llvm-cov instruments the workspace, then `cargo test` and every
# Python suite (through the instrumented extension) write profiles that one
# report merges, so Rust code reached only from Python counts as covered.
# Python: coverage.py measures the `quabla` package over the same suites.
#
# Needs cargo-llvm-cov and the llvm-tools-preview rustup component; PYTHON
# needs maturin, numpy and coverage installed. Writes rust.lcov,
# python.xml and summary.md to OUTPUT_DIR (default target/coverage). GPU
# backends are not measured: their tests need the hardware gates.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 PYTHON [OUTPUT_DIR]" >&2
    exit 2
fi
python=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
out=${2:-$root/target/coverage}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$root"

# Instrumentation flags and the profile location for every build below.
# eval, not `source <(...)`: macOS /bin/bash 3.2 sources nothing from a
# process substitution.
eval "$(cargo llvm-cov show-env --sh)"
cargo llvm-cov clean --workspace

cargo test --workspace
VIRTUAL_ENV=$(dirname "$(dirname "$python")") "$python" -m maturin develop

export COVERAGE_FILE=$out/.coverage
rm -f "$out"/.coverage*
failed=()
for suite in tests/python/test_*.py; do
    echo "=== $(basename "$suite") ==="
    "$python" -m coverage run --parallel-mode --source=quabla "$suite" \
        || failed+=("$(basename "$suite")")
done
"$python" -m coverage combine --quiet
"$python" -m coverage xml --quiet -o "$out/python.xml"

cargo llvm-cov report --lcov --output-path "$out/rust.lcov"
{
    echo "## Rust line coverage (cargo test and the Python suites)"
    echo '```'
    cargo llvm-cov report --summary-only | grep -E '^(Filename|TOTAL)'
    echo '```'
    echo "## Python line coverage (python/quabla)"
    echo '```'
    "$python" -m coverage report | grep -E '^(Name|TOTAL)'
    echo '```'
} > "$out/summary.md"
cat "$out/summary.md"

# A failing suite makes the numbers incomplete, so it fails the run.
if [ "${#failed[@]}" -ne 0 ]; then
    echo "failed suites: ${failed[*]}" >&2
    exit 1
fi
