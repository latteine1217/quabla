# Framework Performance Comparison

This is the maintained reference for Quabla's measured framework comparisons.
Current results are scoped to the configurations below; historical evidence
is indexed under [Experiment History](#experiment-history).

## Current Comparison

| Field | Current reference |
| --- | --- |
| Experiment | `framework-pinn-20261106` |
| Measured on | 2026-11-06 |
| Evidence status | Completed and numerically checked; one timing session per configuration |
| CUDA scope | GTX 1660 SUPER on `home-gpu`, float32, three single-hidden-layer Poisson PINNs |
| CPU scope | Apple M3, float64, width 16 and 256 points |
| Core performance objective | Not demonstrated on the tested resident-training workloads |
| Raw evidence | [Results and environment](benchmarks/framework-pinn-20261106.json) |

For the tested Poisson PINNs, Quabla trains faster than PyTorch eager,
but slower than `torch.compile` and `jax.jit`. The observed CUDA training
step takes 4.5–6.9 times as long as compiled PyTorch and 7.9–8.7 times as
long as JAX. These results do not establish a general framework ranking.

## Workload and Validation

The model is a single hidden tanh layer, `1 → width → 1`, using the same
parameterization as `examples/pinn_mlp.py`. Here the forcing is the analytic
Poisson forcing `pi² sin(pi x)` and the boundary targets are zero. This is
a small nested-autodiff workload, not a large GEMM or deep-network test.

Every engine computes the second input derivative with nested scalar
`grad`, batches it with `vmap`, then differentiates the full residual and
boundary loss with respect to all weights. PyTorch uses `torch.func`
transforms; its compiled version uses `torch.compile(fullgraph=True)`.
JAX compiles the outer function. Quabla uses `jit` for gradient calls and
`optim.Trainer` with SGD for resident training.

- Same NumPy-generated weights (seed `20261106`), collocation points,
  forcing arrays, and boundary points for each matched configuration.
  Input SHA-256 hashes match across frameworks.
- Independent NumPy reference: analytic second input derivative and central
  finite differences of each weight (`1e-5 * max(1, abs(weight))`).
- Initial loss and gradients pass `atol=rtol=1e-4` on CUDA float32 and
  `1e-7` on CPU float64.
- Training uses SGD, learning rate `0.001`, with no momentum. Each engine
  completes the same 706 updates: one checked update, five warmup updates,
  and seven timed blocks of 100 updates.
- After 706 CUDA updates, final losses differ by less than `1e-6` and final
  parameter differences are below `5e-7` across all four engines.
  CPU final parameters differ from JAX by less than `2e-15`.

## CUDA Resident Training

Host: `home-gpu`, GTX 1660 SUPER (6 GB), WSL2, driver KMD 610.88,
Python 3.13.13, float32. Quabla reports 1.0.2; PyTorch is
2.15.0+cu132; JAX/jaxlib and the CUDA 12 plugin are 0.12.0.1.

Numbers are median milliseconds per SGD update; lower is faster. Parameters
remain on the GPU between updates. Each timed block includes a readback of
all parameters at its end, amortized over 100 updates. Compilation and
warmup are excluded from these times.

| Width | Points | Quabla | PyTorch eager | torch.compile | jax.jit |
| --- | --- | --- | --- | --- | --- |
| 16 | 32 | 0.787 | 3.276 | 0.114 | 0.091 |
| 16 | 256 | 0.797 | 3.179 | 0.176 | 0.101 |
| 64 | 1024 | 0.812 | 3.188 | 0.159 | 0.096 |

## CUDA Gradient Calls With Host Outputs

This contract returns the loss and every parameter gradient to host memory
on each call. JAX uses `device_get` on the result tree. Inputs for JAX and
PyTorch are placed on the GPU before timing; Quabla's public `jit` API takes
host arrays and returns host arrays, so its boundary transfers remain part
of its measured call. Numbers are median milliseconds per complete call.

| Width | Points | Quabla | PyTorch eager | torch.compile | jax.jit |
| --- | --- | --- | --- | --- | --- |
| 16 | 32 | 0.878 | 3.454 | 0.302 | 1.725 |
| 16 | 256 | 0.950 | 3.635 | 0.329 | 1.921 |
| 64 | 1024 | 1.027 | 4.154 | 0.360 | 2.073 |

Quabla is faster than JAX under this host-output contract in this session,
while JAX is substantially faster for resident training. This reversal is
why a gradient-call measurement cannot stand in for training throughput.
The experiment does not isolate the cause of the host-output difference.

## CPU Supplement

Apple M3, macOS 27.0.1, Python 3.13.11, float64; width 16 and 256 points.
PyTorch 2.15.0, JAX 0.12.0.1. The training protocol is the same.
Median milliseconds per update:

| Quabla | PyTorch eager | torch.compile | jax.jit |
| --- | --- | --- | --- |
| 0.165 | 0.480 | 0.059 | 0.028 |

## Reproduction and Evidence

Use [the benchmark script](../examples/benchmark_frameworks.py) from the
repository root. Install NumPy and the desired frameworks in the active
environment; build Quabla with `--release --features cuda` for CUDA runs.
Its dynamically loaded CUDA libraries must be on `LD_LIBRARY_PATH`.
The exact package versions and captured environment are in the
[raw result record](benchmarks/framework-pinn-20261106.json).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true

# Repeat for quabla, torch-eager, torch-compile, and jax.
uv run --no-sync python examples/benchmark_frameworks.py \
  --engine quabla --device cuda --dtype float32 --width 16 --points 256 \
  --training --output logs/framework-retest/quabla-training.json

# Omit --training for the host-output gradient-call contract.
# For CPU: use --device cpu --dtype float64.
```

The raw record includes all 24 current CUDA measurements, four CPU training
measurements, individual timing samples, gradients, final parameters, source
hashes, and extension hashes. The CUDA source snapshot is retained at
`logs/framework-20261106/home-gpu/source.tar.gz` locally and under
`~/qb-main/logs/framework-20261106/` on `home-gpu`; these local artifacts
are ignored by git. The tested checkout contained pending changes, so the
Quabla version string alone does not identify the tested implementation.

Initial exploratory CUDA measurements used PyTorch 2.8.0 and JAX 0.6.2.
They remain in the remote run directory, but are excluded from this report
and its raw result record. The tables use the subsequent current-version
runs only.

## Limits and Next Question

This is one session per configuration with seven within-session timing
samples, not seven independent runs. Frameworks run sequentially in a fixed
order. The GPU also serves a desktop and was not exclusively allocated.
PyTorch uses its cu132 distribution while JAX uses its CUDA 12 plugin;
the CUDA dependency versions were not normalized across frameworks.
CPU thread environment variables were set to one and PyTorch intra-op
threads to one; this does not prove every backend used exactly one thread.

First-call timings are retained separately, but can reuse disk caches and
include runtime initialization; they are not uncached compilation times.
These measurements cover neither peak memory nor time to a prescribed
solution error. They do not establish performance on other GPUs, float64
CUDA, larger/deeper models, or other PDEs.

The 2026-11-08 1.1.0 bug-fix candidate changes mean, variance and standard-deviation execution. Its [reduction audit](benchmarks/v110-audit-20261108-04/README.md)
retains host-returning microbenchmarks with observed overhead. Those checks
are not resident PINN training or compiled-framework comparisons and do not
replace the tables above. Training performance of that candidate has not
been remeasured; the 2026-11-06 comparison remains historical evidence for
its recorded source snapshot.

The next performance question is where Quabla's resident training time is
spent: kernel launches, intermediate buffers, synchronization, or numerical
work. A profiler trace is needed before attributing the gap or choosing an
optimization. The current evidence does not support a general claim that
Quabla is faster than compiled PyTorch or JAX.

## Experiment History

| Experiment | Measured on | Status | Evidence |
| --- | --- | --- | --- |
| `framework-pinn-20261106` | 2026-11-06 | Current reference; completed, single session | [Raw results, configuration, versions, and source hashes](benchmarks/framework-pinn-20261106.json) |
