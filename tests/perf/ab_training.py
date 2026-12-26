"""Release timing gate: resident PINN training, baseline against candidate.

A stored timing cannot be compared with a new one: on one machine the same
build measured 0.16 ms and 0.21 ms per step in two sessions of the same day.
This script therefore builds both revisions and runs them interleaved in one
session, so drift affects both alike, and gates the ratio of their medians.

    python tests/perf/ab_training.py --baseline v1.1.1 --candidate HEAD \\
        --device cpu --output ab.json

Each revision is checked out with `git worktree` and built with maturin into
its own uv environment under `--workdir` (reused for the same commit). Both
run this checkout's `examples/benchmark_frameworks.py --training`, so the
workload and protocol are the same. For every configuration the runs
alternate baseline, candidate, and the gate fails when the candidate's median
step time exceeds `--threshold` times the baseline's. A bootstrap 95%
interval of that ratio is reported to show how much of it is noise. CUDA
builds need the CUDA libraries on `LD_LIBRARY_PATH`, as for the benchmark.
"""

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "examples" / "benchmark_frameworks.py"

# The configurations of the framework comparison (docs/performance.md).
CONFIGS = {
    "cpu": [("float64", 16, 256)],
    "cuda": [("float32", 16, 32), ("float32", 16, 256), ("float32", 64, 1024)],
}


def git(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def build(revision, device, workdir):
    """The Python of an environment holding `revision` built for `device`."""
    commit = git("rev-parse", "--verify", f"{revision}^{{commit}}")
    tree = workdir / f"{commit[:12]}-{device}"
    python = tree / ".venv" / "bin" / "python"
    marker = tree / ".built"
    if marker.exists():
        return commit, python
    if not tree.exists():
        git("worktree", "add", "--detach", str(tree), commit)
    env = dict(os.environ, CARGO_TARGET_DIR=str(workdir / f"target-{device}"))

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=tree, env=env)

    run("uv", "venv", "--quiet", "--allow-existing", "-p", sys.executable, ".venv")
    run("uv", "pip", "install", "--quiet", "--python", str(python), "maturin", "numpy")
    features = ["--features", "cuda"] if device == "cuda" else []
    run(str(python), "-m", "maturin", "develop", "--release", "--quiet", *features)
    marker.write_text(commit + "\n")
    return commit, python


def step_time(python, device, dtype, width, points, output):
    subprocess.run(
        [
            str(python), str(BENCHMARK), "--engine", "quabla", "--training",
            "--device", device, "--dtype", dtype, "--width", str(width),
            "--points", str(points), "--output", str(output),
        ],
        check=True,
        capture_output=True,
        env=dict(os.environ, OMP_NUM_THREADS="1"),
    )
    result = json.loads(output.read_text())
    if result["status"] != "passed":
        raise RuntimeError(f"benchmark check failed: {output}")
    return result["median_ms"], result["final_loss"]


def ratio_interval(baseline, candidate, draws=2000, seed=20261227):
    """Bootstrap 95% interval of median(candidate) / median(baseline)."""
    rng = random.Random(seed)
    ratios = sorted(
        statistics.median(rng.choices(candidate, k=len(candidate)))
        / statistics.median(rng.choices(baseline, k=len(baseline)))
        for _ in range(draws)
    )
    return ratios[int(0.025 * draws)], ratios[int(0.975 * draws) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline", required=True, help="git revision, e.g. the last tag")
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--device", choices=sorted(CONFIGS), default="cpu")
    parser.add_argument("--runs", type=int, default=5, help="runs per revision and configuration")
    parser.add_argument("--threshold", type=float, default=1.10)
    parser.add_argument("--workdir", type=Path, default=Path.home() / ".cache" / "quabla-ab")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("--runs must be at least 3 for a median and an interval")

    args.workdir.mkdir(parents=True, exist_ok=True)
    revisions = {
        name: build(revision, args.device, args.workdir)
        for name, revision in (("baseline", args.baseline), ("candidate", args.candidate))
    }
    scratch = args.workdir / "runs"
    scratch.mkdir(exist_ok=True)

    results = []
    for dtype, width, points in CONFIGS[args.device]:
        times = {"baseline": [], "candidate": []}
        losses = {}
        for run in range(args.runs):
            for name, (_, python) in revisions.items():
                output = scratch / f"{name}-{width}-{points}-{run}.json"
                ms, loss = step_time(python, args.device, dtype, width, points, output)
                times[name].append(ms)
                losses[name] = loss
        base, cand = (statistics.median(times[n]) for n in ("baseline", "candidate"))
        low, high = ratio_interval(times["baseline"], times["candidate"])
        entry = {
            "dtype": dtype, "width": width, "points": points,
            "baseline_ms": times["baseline"], "candidate_ms": times["candidate"],
            "ratio": cand / base, "ratio_95": [low, high],
            "final_loss": losses, "passed": cand / base <= args.threshold,
        }
        results.append(entry)
        print(
            f"{args.device} {dtype} w{width} p{points}: baseline {base:.4f} ms, "
            f"candidate {cand:.4f} ms, ratio {cand / base:.3f} "
            f"(95% {low:.3f}-{high:.3f}) {'PASS' if entry['passed'] else 'FAIL'}"
        )

    passed = all(entry["passed"] for entry in results)
    args.output.write_text(
        json.dumps(
            {
                "baseline": revisions["baseline"][0],
                "candidate": revisions["candidate"][0],
                "device": args.device,
                "threshold": args.threshold,
                "runs": args.runs,
                "platform": platform.platform(),
                "python": platform.python_version(),
                "results": results,
                "passed": passed,
            },
            indent=2,
        )
        + "\n"
    )
    print("PASS" if passed else f"FAIL: a ratio exceeds {args.threshold}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
