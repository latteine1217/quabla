"""Program size gate: compiled programs must not grow without a decision.

Hosted CI runners time code too noisily to gate wall time, but the number of
nodes a program compiles to is exact and machine-independent. Each workload
below is a representative program; it is lowered with `jit(...).lower`, its
size is the node count of the compiled CPU plan (after DCE and CSE) plus the
node counts of the control-flow region bodies named in the lowered text.

Two checks run per workload:

- Size independence: the program is built at two data sizes and must have
  the same size at both. Past performance bugs had exactly this shape: the
  `gather` gradient and `norm` once expanded one node per element.
- Ratchet: the size must not exceed the recorded baseline in
  `program_size_baseline.json`. A smaller size passes and is reported so the
  baseline can be lowered. After an intended change, rewrite the baseline:

      QUABLA_UPDATE_PROGRAM_SIZE=1 python tests/python/test_program_size.py

Region bodies nested inside another region count as one node of the outer
body; the lowered text does not expose deeper bodies.
"""

import json
import os
import re
from pathlib import Path

import quabla as qb

from _support import run

BASELINE = Path(__file__).with_name("program_size_baseline.json")
UPDATE = os.environ.get("QUABLA_UPDATE_PROGRAM_SIZE") == "1"
REGION_NODES = re.compile(r"\b\w+_nodes=(\d+)")


def program_size(fun, args):
    lowered = qb.jit(fun).lower(*args)
    regions = sum(int(n) for n in REGION_NODES.findall(lowered.as_text()))
    return lowered.program.compile().node_count + regions


def linspace(n, start=0.01, stop=0.99):
    return qb.array([start + (stop - start) * i / (n - 1) for i in range(n)])


def pinn(n):
    # The Poisson PINN of examples/benchmark_frameworks.py: nested scalar grad
    # batched with vmap, then the gradient of the loss in every weight.
    def u(p, x):
        return qb.sum(qb.tanh(x * p["w1"] + p["b1"]) * p["w2"]) + p["b2"]

    u_xx = qb.vmap(qb.grad(qb.grad(u, argnums=1), argnums=1), in_axes=(None, 0))
    u_b = qb.vmap(u, in_axes=(None, 0))

    def loss(p, x, xb, f):
        return qb.mean((u_xx(p, x) + f) ** 2) + qb.mean(u_b(p, xb) ** 2)

    width = 16
    params = {k: linspace(width, -0.5, 0.5) for k in ("w1", "b1", "w2")}
    params["b2"] = qb.array(0.05)
    x = linspace(n)
    return qb.value_and_grad(loss), (params, x, qb.array([0.0, 1.0]), x * x)


def hessian(n):
    def rosenbrock(x):
        return qb.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)

    return qb.hessian(rosenbrock), (linspace(n, -1.0, 1.0),)


def fori_grad(n):
    def loss(w, x):
        def body(i, h, w):
            return qb.tanh(w * h + 0.1)

        return qb.sum(qb.fori_loop(0, 8, body, x, operands=(w,)) ** 2)

    return qb.grad(loss), (qb.array(0.7), linspace(n))


def scan_grad(n):
    def loss(w, h0):
        def step(h, i, w):
            h = qb.tanh(w * h + 0.1)
            return h, qb.sum(h * h)

        _, ys = qb.scan(step, h0, length=8, operands=(w,))
        return qb.sum(ys)

    return qb.grad(loss), (qb.array(0.7), linspace(n))


def gather_grad(n):
    indices = [(7 * i) % 16 for i in range(n)]

    def loss(x):
        return qb.sum(x.gather(indices, axis=0) ** 2)

    return qb.grad(loss), (linspace(16),)


def scatter_grad(n):
    indices = [(5 * i) % 16 for i in range(n)]

    def loss(v, base):
        return qb.sum(base.scatter_add(indices, v) ** 2)

    return qb.grad(loss), (linspace(n), qb.zeros((16,)))


def norm_grad(n):
    return qb.grad(lambda x: qb.linalg.norm(x)), (linspace(n),)


def max_grad(n):
    return qb.grad(lambda x: qb.max(x * x)), (linspace(n),)


def odeint_grad(n):
    def loss(k, y0):
        y1 = qb.ode.odeint(lambda y, t, k: -k * y, y0, (0.0, 1.0), steps=8, args=(k,))
        return qb.sum(y1**2)

    return qb.grad(loss), (qb.array(0.8), linspace(n))


def cg_grad(n):
    def loss(d, b):
        x = qb.linalg.cg(lambda v, d: d * v + 0.1 * qb.sum(v), b, args=(d,))
        return qb.sum(x * x)

    return qb.grad(loss, argnums=1), (linspace(n, 1.0, 2.0), linspace(n))


# Each workload with the two data sizes it is built at.
WORKLOADS = {
    "pinn_value_and_grad": (pinn, 32, 256),
    "hessian_rosenbrock": (hessian, 4, 32),
    "fori_grad": (fori_grad, 8, 256),
    "scan_grad": (scan_grad, 8, 256),
    "gather_grad": (gather_grad, 32, 1024),
    "scatter_add_grad": (scatter_grad, 32, 1024),
    "norm_grad": (norm_grad, 8, 1024),
    "max_grad": (max_grad, 8, 1024),
    "odeint_grad": (odeint_grad, 4, 64),
    "cg_grad": (cg_grad, 4, 64),
}


def measure():
    sizes = {}
    for name, (build, small, large) in WORKLOADS.items():
        sizes[name] = [program_size(*build(n)) for n in (small, large)]
    return sizes


def test_the_size_measure_sees_per_element_expansion():
    # Guards the measure itself: a program unrolled per element must grow,
    # or the independence check below could pass vacuously.
    def per_element(x):
        return sum(x[i] * x[i] for i in range(x.shape[0]))

    assert program_size(per_element, (linspace(4),)) < program_size(
        per_element, (linspace(32),)
    )


def test_program_size_is_independent_of_data_size():
    growing = {
        name: pair for name, pair in measure().items() if pair[0] != pair[1]
    }
    assert not growing, f"program size depends on data size (small, large): {growing}"


def test_program_size_does_not_exceed_the_baseline():
    current = {name: pair[1] for name, pair in measure().items()}
    if UPDATE:
        BASELINE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        print(f"wrote {BASELINE.name}")
        return
    baseline = json.loads(BASELINE.read_text())
    assert set(baseline) == set(current), (
        f"workloads differ from {BASELINE.name}: "
        f"missing {sorted(set(current) - set(baseline))}, "
        f"stale {sorted(set(baseline) - set(current))}"
    )
    grown = {n: (baseline[n], current[n]) for n in current if current[n] > baseline[n]}
    shrunk = {n: (baseline[n], current[n]) for n in current if current[n] < baseline[n]}
    if shrunk:
        print(f"smaller than the baseline (baseline, now); lower it: {shrunk}")
    assert not grown, (
        f"program size grew (baseline, now): {grown}. If intended, rewrite the "
        "baseline with QUABLA_UPDATE_PROGRAM_SIZE=1 and explain the growth in the commit"
    )


if __name__ == "__main__":
    run(globals())
