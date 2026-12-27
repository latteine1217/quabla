#!/usr/bin/env bash
# Stop hook: runs the local development gates before Claude Code ends a turn.
#
# Reads the hook JSON on stdin (unused beyond draining it). When the working
# tree has no code change relative to HEAD, it exits 0 without running
# anything. Otherwise it runs, in order and stopping at the first failure:
#
#   lint       cargo fmt --check, ruff, cargo clippy (+ MLX features on macOS),
#              actionlint
#   typecheck  pyright
#   tests      cargo test --workspace, maturin develop --release, Python suites
#
# Only the gates relevant to the changed files run: a Rust change runs the Rust
# gates, rebuilds the extension and runs the Python suites; a Python-only change
# skips the Rust gates, and rebuilds only when .venv cannot import one. The
# commands are those of CONTRIBUTING.md "Development Gates"; the tool pins match
# .github/workflows/ci.yml. A failure prints the command and the relevant output
# to stderr and exits 2, which sends Claude back to fix it.
#
# Deliberately not run here, though CONTRIBUTING.md "Development Gates" lists
# them: GPU suites (QUABLA_*_TEST, need the hardware), the MLX Rust tests (cold
# MLX build, needs the Metal toolchain), the CUDA clippy check (Linux only), and
# cargo deny (network). Run those by hand when a change needs them.
#
# Run time sets the Stop hook timeout in .claude/settings.json (900 s; JSON has
# no comments, so the reason lives here). Measured 2026-12-27 on an Apple
# silicon Mac for a comment change in quabla-core, warm target dir: 489 s, of
# which maturin develop --release took 350 s, the Python suites 65 s, the two
# clippy runs 48 s and cargo test 21 s; the host was shared with other builds
# (load average about 270), so an idle machine is faster. The first run in a
# fresh clone compiles MLX from source (2672 s measured) and exceeds the
# timeout, so Claude Code cancels it: run the gates by hand once to warm
# target/.
#
# Needs a .venv with maturin (see the message below when it is missing); the
# tools come from PATH, uvx and cargo. Set "disableAllHooks": true in
# .claude/settings.local.json to turn the hooks off.
set -u

cat >/dev/null

root=${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null)}
if [ -z "$root" ] || ! cd "$root"; then
    echo "check.sh: cannot cd to project root '$root'" >&2
    exit 2
fi

# Hooks do not inherit the interactive shell's PATH additions.
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"

log=$(mktemp)
names=$(mktemp)
trap 'rm -f "$log" "$names"' EXIT

# Collects the changed paths NUL-separated: -z keeps git from quoting paths
# with non-ASCII bytes, which would then match no pattern below, and
# --no-renames lists both sides of a rename, so a file moved out of a suite
# still counts as a change of that suite. A failing git command stops the hook
# with its diagnostic instead of reading as "no change"; rev-parse runs first
# because outside a work tree git diff prints only its --no-index usage.
run_git() {
    local out=$1
    shift
    if ! "$@" >>"$out" 2>"$log"; then
        {
            echo "=== check.sh: FAILED: $* ==="
            cat "$log"
        } >&2
        exit 2
    fi
}
run_git /dev/null git rev-parse --is-inside-work-tree
run_git "$names" git diff --name-only --no-renames -z HEAD
run_git "$names" git ls-files --others --exclude-standard -z

# Data the Python suites read counts as Python: program_size_baseline.json is
# the performance gate's baseline and py.typed is checked by the packaging
# suite.
rust=0 python=0 workflow=0
while IFS= read -r -d '' f; do
    case "$f" in
        *.rs | Cargo.toml | Cargo.lock | */Cargo.toml) rust=1 ;;
        *.py | *.pyi | pyproject.toml | pyrightconfig.json | tests/python/*.sh | tests/python/*.json | python/quabla/py.typed) python=1 ;;
        .github/workflows/*) workflow=1 ;;
    esac
done <"$names"

if [ $((rust + python + workflow)) -eq 0 ]; then
    exit 0
fi

# Drops build progress and passing-test lines so the failure itself is visible,
# then keeps the head and tail when the rest is still long.
summarize() {
    grep -Ev '^[[:space:]]*(Compiling|Checking|Finished|Running|Doc-tests|Fresh|Blocking) |^PASS |^SKIP |^test .* \.\.\. (ok|ignored)|^running [0-9]+ tests?$|^test result: ok\.|^=== test_.*\.py ===$|^test_.*\.py: [0-9]+ passed, [0-9]+ skipped, 0 failed$|^$' "$1" >"$1.f"
    n=$(wc -l <"$1.f")
    if [ "$n" -le 80 ]; then
        cat "$1.f"
    else
        head -n 40 "$1.f"
        echo "... ($((n - 80)) lines omitted) ..."
        tail -n 40 "$1.f"
    fi
    rm -f "$1.f"
}

step() {
    local hint=$1
    shift
    if ! "$@" >"$log" 2>&1; then
        {
            echo "=== check.sh: FAILED: $* ==="
            summarize "$log"
            echo "=== fix: $hint ==="
            echo "Re-run the command above to reproduce; the Stop hook runs again when you finish."
        } >&2
        exit 2
    fi
}

ruff_cmd=(uvx --from 'ruff>=0.15,<0.16' ruff)
pyright_cmd=(uvx pyright==1.1.414)

# --- lint ---
if [ "$rust" -eq 1 ]; then
    step "run 'cargo fmt --all' to apply the formatting" cargo fmt --all --check
fi
if [ "$python" -eq 1 ]; then
    step "fix the reported ruff findings (do not run ruff format)" "${ruff_cmd[@]}" check tests examples python
fi
if [ "$rust" -eq 1 ]; then
    step "fix the clippy findings; warnings are errors" cargo clippy --workspace --all-targets -- -D warnings
    if [ "$(uname -s)" = Darwin ]; then
        step "fix the clippy findings in MLX-gated code" cargo clippy --workspace --all-targets --features quabla-core/mlx -- -D warnings
    fi
fi
if [ "$workflow" -eq 1 ]; then
    # Both extensions are workflows. nullglob drops a pattern that matches
    # nothing, and actionlint fails without a file, so a change that removed
    # the last workflow checks nothing.
    shopt -s nullglob
    workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
    shopt -u nullglob
    if [ "${#workflows[@]}" -gt 0 ]; then
        step "fix the workflow syntax reported by actionlint" actionlint "${workflows[@]}"
    fi
fi

# --- typecheck ---
if [ "$python" -eq 1 ]; then
    step "fix the type errors in python/quabla (stub: python/quabla/_quabla.pyi)" "${pyright_cmd[@]}"
fi

# --- tests ---
if [ "$rust" -eq 1 ]; then
    step "fix the failing Rust test shown above" cargo test --workspace
fi
if [ "$rust" -eq 1 ] || [ "$python" -eq 1 ]; then
    if [ ! -x .venv/bin/python ] || [ ! -x .venv/bin/maturin ]; then
        echo "=== check.sh: .venv with maturin is missing; create it (uv venv && uv pip install 'maturin>=1.14,<2' 'numpy>=2,<3') ===" >&2
        exit 2
    fi
    # A fresh .venv has no extension it can import yet, so a Python-only
    # change builds it once; after that only a Rust change rebuilds it.
    if [ "$rust" -eq 0 ] && ! .venv/bin/python -c 'import quabla._quabla' >/dev/null 2>&1; then
        rust_build=1
    else
        rust_build=$rust
    fi
    if [ "$rust_build" -eq 1 ]; then
        step "the extension failed to build" env VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release
    fi
    step "fix the FAIL lines above; run the named suite with .venv/bin/python tests/python/<suite>" tests/python/run_suites.sh .venv/bin/python
fi

exit 0
