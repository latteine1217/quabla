# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). From
1.0, a deprecated name keeps working until the next major release (see
[CONTRIBUTING.md](CONTRIBUTING.md)).

## [Unreleased]

Ambiguous behaviour now follows JAX (x64) and NumPy unless a recorded
reason says otherwise (CONTRIBUTING.md "Scope and Status"; the decisions
and their reasons are in the reference semantics section of
docs/jax_like_roadmap.md).

### Added

- `Tensor` supports `pickle`, `copy.copy`, and `copy.deepcopy`, as JAX and
  NumPy arrays do: a pickle holds the host data, shape, dtype, and weak type
  in the array layout of `quabla.save`, needs no NumPy, and unpickles as a
  CPU tensor. Pickling or copying a `TraceTensor` raises `TracerError`, as
  JAX raises for a tracer. These used to raise `TypeError` for both.

### Changed

- The derivative of `abs` at `0.0` and `-0.0` is `+1`, as in JAX, under
  `grad`, `jit`, `vmap`, and on every device; it was `-1`. At NaN it stays
  `-1`, as in JAX. `abs(-0.0)` is still `+0.0`, and the `sigmoid` and
  `softplus` derivatives at 0 are unchanged.
- `@` with a one-dimensional operand (`v @ v`, `v @ M`, `M @ v`) follows
  NumPy's vector rules exactly as `quabla.matmul` does, in value, gradient,
  and errors, eagerly and traced; it raised `ValueError`.
- `cholesky` of a matrix that is not positive definite returns JAX's
  result under `jit` and on devices, a NaN lower triangle with a zero upper
  triangle, instead of a partly finite factor such as `[[1, 0], [2, nan]]`,
  and the derivative of a failed matrix is NaN too; eager `cholesky` still
  raises `ValueError`, as NumPy raises `LinAlgError`.
- `lstsq` with a rank-deficient matrix returns the minimum-norm solution,
  as NumPy and JAX do (`[0.2, 0.4]` for `a = [[1, 2], [2, 4], [3, 6]]`,
  `b = [1, 2, 3]`, which gave `[0.106, 0.447]`).
- The `svd` JVP and VJP, and with them `pinv` and `lstsq` on rank-deficient
  input, treat an exactly zero singular value as JAX does: its `1/s` term
  is 0 instead of `x/0`. Derivatives of a matrix with an exactly zero
  singular value are therefore finite where they were NaN; values for
  nonzero singular values are bit-identical.

### Fixed

- An index with an empty slice and an out-of-range integer, such as
  `z[0:0, 10]` on a 3x3 tensor, raises `IndexError` as in NumPy; it raised
  the empty-slice `ValueError`. Every other part of the key is now checked
  before empty slices are rejected, so `z[0:0, "a"]` raises the `TypeError`
  of an unsupported key. Empty slices stay unsupported.

## [1.1.1] - 2026-12-26

A patch release that keeps the public API: eager tensors accept
`TensorView` operands, pytree leaves with colliding key paths get distinct
input names, the MLX backend frees loop carries after their last use, and
operand and distributed errors are classified at their source. The
`TypeError` texts for unsupported operands change; exception types do not.

### Changed

- Internal: the name, operands, remapping, CSE key, symbolic JVP and VJP,
  vmap batching, and sharding placement of every tensor op are answered in
  one module (`tensor_ir/op.rs` and `tensor_ir/op/`); program text, results,
  and public interfaces are unchanged.
- Internal: every Fori and Scan reverse pass on the CPU and MLX (VJP and
  VJP-JVP) records and replays its loop through one carry tape
  (`tensor_ir/carry_tape.rs`) instead of its own copy of the checkpoint
  walk; results are unchanged.
- Internal: two architecture decisions are recorded in `docs/adr/`. The
  CUDA host loop keeps its own device tape under the same checkpoint rule,
  because its states are pooled device buffers that it borrows per step
  (ADR 0002). The CPU, CUDA, and MLX backends each keep their own execution
  plan interpreter, because their value lifetimes differ, and share the
  last-use rules instead (ADR 0003).
- `Tensor` and `TraceTensor` methods parse their operands in one place and
  raise one `TypeError` text for an unsupported operand:
  "expected a Tensor, TraceTensor, or numeric scalar operand", or
  "{op} expects a Tensor or TraceTensor operand, got {type}" for an op
  without a scalar form (`matmul`, `solve`, the logical ops). The texts used
  to differ between eager and traced code and between ops (divisor,
  dividend, base, exponent); the exception types are unchanged.
- `distributed.value_and_grad` raises `UnsupportedOperationError` only when
  CUDA, NCCL, or the named GPUs are unavailable, as reported by the backend
  rather than read from the message text; an invalid program or an
  exception raised by the loss keeps its original type even when its message
  mentions CUDA or NCCL. Control-flow regions
  likewise add the `operands=` hint only to a real outer-tracer capture,
  never to a user exception whose message resembles one.
- Internal: the CUDA and MLX trainers share one scalar value-and-grad
  program builder, and `jit`, the other transforms, custom rules,
  `optim.Trainer`, and `distributed.value_and_grad` stage their arguments
  through one module (`quabla/_staging.py`).
- Internal: `cargo test` checks architecture rules over the sources
  (`crates/quabla-core/tests/architecture.rs`): the MLX and CUDA backends
  stay apart, front-end modules do not name a backend, `unsafe` stays in a
  reviewed set of files, and file lengths and `TensorOp` dispatch outside
  the op module may only shrink.
- `docs/performance.md` compares Quabla with PyTorch and JAX on PINN
  training (`examples/benchmark_frameworks.py`).

### Fixed

- Distinct pytree leaves whose key paths collide (a key containing `/`, for
  example) receive unique input names; they could map to the same name
  before. Names without collisions are unchanged.
- Eager `Tensor` arithmetic, comparisons, `**`, `maximum`/`minimum`,
  `atan2`, `fmod`, `@`, `&`, and `|` accept a `TensorView` operand on either
  side, as traced code already did; they used to raise `TypeError`.
- Traced `@`, `&`, and `|` return `NotImplemented` for an operand that is
  not an array, as eager tensors do, so Python raises its usual `TypeError`.
- The MLX backend releases each value and cached region result after its
  last use, as the CPU does. Before, a program kept every evaluated loop
  carry until it finished: a chain of twelve loops over 4 MiB carries peaked
  at 60 MiB forward and 196 MiB for its gradient, and now peaks at 16 MiB
  and 68 MiB. Results are unchanged.
- Internal: `cargo clippy -- -D warnings` passes on Rust 1.100, whose
  `needless_range_loop` lint rejected the register allocation of fused CPU
  programs; the allocation is unchanged.

## [1.1.0] - 2026-11-09

The bug-fix release of the v1.1.0 plan in `docs/jax_like_roadmap.md`:
numerical boundaries, input validation, serialization, control flow,
solvers, linear algebra, and the Python protocols of tensors are repaired
while public signatures stay compatible. A few results change where the
previous behaviour was wrong: `arange` with a fractional step can have a
different length, ties of `maximum`, `minimum`, and `clip` share the
derivative as in JAX, and constant values get zero gradients instead of an
error.

### Added

- `Tensor` and `TraceTensor` support `abs(x)`, `+x`, `x % y` (`qb.mod`),
  `x // y` (NumPy's `floor_divide`, so `1.0 // 0.1 == 9.0`), `round(x)` and
  `round(x, ndigits)`, `len(x)`, and `format(x, spec)` for a 0-d tensor,
  eagerly, under `jit` and `vmap`, and on every device.

### Fixed

- CPU, MLX and CUDA mean reductions retry finite-input overflow at a safe
  scale, preserving ordinary cancellation and existing NaN/infinity handling.
  CPU means also recover subnormal results lost by division before addition.
- Variance uses binary scaling and sample centering to preserve narrow spreads
  near large offsets and avoid overflowing intermediate sums of squares.
  Standard deviation uses a scaled norm, retaining finite values and gradients
  even when the variance itself overflows. Reordered arithmetic can change
  last-bit rounding and adds reduction overhead; measured costs and hardware
  limits are recorded in `docs/benchmarks/v110-audit-20261108-04/README.md`.
- Approximate GELU avoids cubic overflow for extreme finite inputs, keeping
  its first and second derivatives finite in float32 and float64. Its
  existing NaN/infinity behaviour is preserved.
- Saving to a binary stream completes partial writes and rejects stalled
  writers instead of silently returning a truncated file. Loading rejects
  malformed dtype/version metadata, duplicate dict keys, invalid bool bytes,
  overflowing float encodings and excessive nesting with `ValueError`.
- Python scalar `cond` predicates reject NaN and infinities like Tensor
  predicates. Eager `while_loop` predicates require a scalar bool, matching
  traced execution and preventing invalid float predicates from entering
  the body.
- `interp` preserves finite knot values and query gradients when an interval
  width overflows. `trapezoid` avoids intermediate endpoint-sum and spacing
  overflow when the integral and endpoint gradients remain representable;
  the reordered arithmetic can change last-bit rounding.
- Fixed-step Euler, Heun and RK4 construct finite step sizes and time grids
  for finite endpoints whose span overflows, including trajectories and
  `saveat` output. Saving exactly at an internal mesh knot preserves the
  query-time and endpoint derivatives instead of clipping them away.
- CG and GMRES normalize the right-hand side, initial guess, and absolute
  tolerance to avoid overflow and underflow from RHS or initial-guess
  magnitudes. A zero RHS uses the exact zero solution. Scaled
  residual norms and a final true-residual check prevent false convergence
  for extreme or non-finite inputs, including under `jit` and `vmap`.
- L-BFGS rescales its steepest-descent fallback when the directional slope
  underflows or overflows, avoiding division by zero for tiny gradients.
- Cosine and warmup schedules preserve finite endpoints without cancellation
  from large `alpha` or overflow from opposite-sign warmup endpoints,
  including zero or tiny peaks. Exponential schedules handle intermediate
  power overflow and underflow when the final scaled value is representable,
  with or without an endpoint bound.
- `arccosh` returns NaN for every argument below 1; the musl kernel returned
  finite values for large negative arguments.
- `arange` uses NumPy's count `ceil((stop - start) / step)` and values
  `start + i * step` instead of accumulating `step`, which drifted and could
  add or drop an element, so `arange(0.0, 1.0, 0.1)` has 10 elements rather
  than 11. The length changes for such fractional steps. `linspace` returns
  `stop` exactly as its final value, and both stay finite for finite arguments
  whose span or `i * step` overflows.
- `qr`, `eigh`, and `svd` on the CPU rescale a matrix whose largest magnitude
  lies outside `[2^-200, 2^200]` by a power of two, so subnormal and
  near-overflow matrices no longer give infinities or NaN. Other matrices
  keep their results bit for bit.
- `any` and `all` under `jit` keep a float32 program float32, as `TensorIr`
  already did: MLX rejected them as float64 programs.
- `clip_by_global_norm` and CPU, MLX and CUDA trainers with `clip_norm` scale
  finite gradients whose norm exceeds the float range, where they returned
  NaN. MLX also applies its clip in two stages, because Metal flushed a
  subnormal factor to zero and silently skipped the update.
- `interp` returns a knot's own value beside a non-finite `fp` neighbour,
  where `inf * 0` gave NaN.
- Adaptive `odeint` accepts `atol=0` with exactly zero state components. A
  zero error scale gave `0 / 0`, so the solve never advanced.
- `cond` reads a list, tuple, buffer, or NumPy array predicate by value, as it
  does a `Tensor`. The truthiness of the container took the true branch for
  `[0.0]`, and a 0-D NumPy NaN was not rejected.
- A Python `bool` raises `TypeError` as a `Tensor` index or reduction `axis`
  instead of acting as 0 or 1, which NumPy reads differently or rejects; this
  includes `quabla.sum(x, True)` written for `keepdims`.
- `int(tensor)` truncates a single-element tensor. It previously parsed the
  buffer export as text and raised a garbled `ValueError`.
- `concat` accepts negative axes like `stack`.
- Empty buffers and saved arrays with a zero extent raise the documented
  `ValueError` instead of `BufferError`. Initializers do so for an empty shape
  instead of `ZeroDivisionError`, and `quabla.random` samplers accept NumPy
  integers as a shape. `pinv` rejects a NaN `rtol`, which returned zeros.
- Iterating a 0-d tensor raises `TypeError`, as in NumPy. Python fell back
  to `__getitem__` and treated it as an empty sequence, so `sum(x)` silently
  returned 0. `value in x` compares elements, as in NumPy; the same fallback
  compared slices by identity and always returned `False`.
- `np.sum`, `np.mean`, `np.max`, `np.min`, `np.prod`, `np.any`, and `np.all`
  on a tensor delegate to its method instead of raising `TypeError` over the
  `dtype`/`out` keywords NumPy passes; values other than `None` are rejected.
- `grad`, `value_and_grad`, `hessian`, `vjp`, and CPU and device `Trainer`
  return zero gradients for a value that does not depend on the arguments,
  as `jvp` and `jacobian` already did, instead of raising `ValueError`.
- `maximum` and `minimum` follow JAX: a tie shares the derivative equally
  between the operands, where it went entirely to the right operand, and
  signed zeros follow IEEE 754-2019 in either operand order
  (`maximum(+0, -0)` was `-0`), as the `max`/`min` reductions already did.
  `clip` therefore shares the derivative with its bound at the bound, as
  `jnp.clip` does; `relu` keeps its zero derivative at 0 and `softplus` its
  `1/2`. `sqrt(-0.0)` returns `-0.0` as IEEE 754 requires.
- `svd`, and the `pinv` and `norm(a, 2)` built on it, converge on
  rank-deficient matrices on the CPU. A column of the one-sided Jacobi
  iteration that was rounding noise of another never became orthogonal and
  ended flipping sign at the smallest subnormal, so the sweeps ran out and
  about 3% of random rank-deficient matrices, such as one with two equal
  rows, gave NaN. Such a column is now zeroed, which perturbs the matrix by
  less than `2^-1022` of the other column; orthogonal graded columns keep
  their tiny singular values, and full-rank results are unchanged.
- `mod` keeps its derivative (1 in `x1`, `-floor(x1 / x2)` in `x2`) at exact
  multiples of `x2`, where the signed zero result dropped it to 0.

## [1.0.3] - 2026-11-07

### Added

- Bounded property tests with four fixed seeds and 480 generated cases for
  broadcasting, shape inference, indexing/gather, transposition, nested-list
  roundtrips, tracing and analytical gradients. They use standard-library
  oracles and run in the existing Python CI and wheel suites without NumPy.
  Isolated-process regressions detect native crashes and nontermination.
- Production core and Python bindings reject new direct `unwrap()` and
  `panic!()` calls through Clippy. Internal invariant assertions remain
  documented rather than hidden behind a blanket panic handler.

### Fixed

- Tensor display, nested-list construction and `tolist()` use iterative
  traversal, preventing native stack exhaustion on valid high-rank inputs.
  Nested traversal keeps only the active path, without another flat array
  of Python scalar objects.
- Cyclic nested sequences raise `ValueError`; list/tuple subclass iterators
  must agree with their reported shape instead of being consumed indefinitely.
- Unaddressable tensor sizes are rejected before F64 allocation, including
  factories, random keys and nested construction. Derived shapes are checked
  before entering the graph, including stacked Scan outputs, preventing
  overflow in shape inference.
- Python sequence arguments use checked, fallible extraction before PyO3 can
  reserve an overflowing length. Consistent sized sequences and finite
  `__getitem__` sequences without `__len__` remain accepted. Concatenation,
  stacking, nested input specifications and unrolled Scan use the same
  allocation checks.
- `arange` rejects a nonadvancing floating-point step and unaddressable
  cardinality. A short range is still accepted when only `stop - start`
  overflows. Successful range values retain their original evaluation order.
- Formatting an invalid Rust tensor slice no longer overflows while reporting
  its error. Missing trace bindings/frames propagate errors instead of panicking.

## [1.0.2] - 2026-10-25

The second patch of the v1.0.x plan in `docs/jax_like_roadmap.md`: the
package metadata and documentation describe a stable 1.0 release,
`quabla.distributed` is covered by the SemVer policy, two optimizer names
that cannot be used on their own are deprecated, and CI checks the minimum
supported Rust version, audits dependencies, and runs every Python suite on
Python 3.10 to 3.14 and against every wheel. Numerical results are
unchanged.

### Added

- A declared minimum supported Rust version, 1.88, checked in CI for the
  CPU, CUDA/NCCL, and MLX builds. A source build with an older `rustc` now
  stops with Cargo's MSRV message. The workspace uses Cargo's resolver 3, so
  dependency updates keep to versions that build with 1.88.
- A dependency audit in CI with `cargo-deny` (`deny.toml`): RustSec
  advisories, yanked versions, licenses, wildcard dependencies, and
  sources, for the Linux and macOS dependency trees with every feature. It
  runs on every push and pull request and weekly.
- CI runs every Python test suite on Python 3.10 to 3.14, the versions the
  package classifiers list, instead of 3.10 only. The wheel build installs
  each wheel it builds (every CPython on Linux x86_64 and aarch64 and on
  macOS, for `quabla` and `quabla-mlx`) and runs every suite against it,
  instead of two suites against the CPython 3.12 wheel.
  `tests/python/run_suites.sh` runs all suites with one interpreter.

### Deprecated

- `quabla.TensorCudaAdamOptimizer` and `quabla.TensorMlxAdamOptimizer`. They
  are the executors behind `qb.optim.Trainer(..., device="cuda")` and
  `device="mlx"` and cannot be constructed on their own; explicit use of the
  names now emits a `DeprecationWarning`, and they will be removed in 2.0.
  They stay in `quabla.__all__`, `from quabla import *` binds them without a
  warning, and `Trainer` is unaffected.

### Changed

- `quabla.distributed` is covered by the SemVer policy and is no longer
  described as experimental; its behaviour is unchanged.
- The package metadata declares `Development Status :: 5 -
  Production/Stable`, and `SECURITY.md` lists 1.0.x as the supported
  series. Documentation no longer calls Quabla a research-grade or 0.x
  library.

### Fixed

- `qb.distributed.value_and_grad` raises `UnsupportedOperationError`
  (`op="distributed.value_and_grad"`, `device="cuda"`) when the host has no
  CUDA driver, no NCCL library, or fewer GPUs than `devices` names, as it
  already did for a build without NCCL. These errors were a plain
  `ValueError`; `UnsupportedOperationError` subclasses `ValueError`, so
  existing handlers still catch them.

## [1.0.1] - 2026-10-22

The first patch of the v1.0.x plan in `docs/jax_like_roadmap.md`: devices no
longer change a program's precision, the public Python API is typed, and
Linux aarch64 gets wheels. The precision fix changes results: a `float64`
program now runs in double precision on CUDA and raises on MLX, where 1.0.0
ran it in single precision with a `UserWarning` (see Fixed). Programs built
from `float32` arrays behave as before.

### Added

- Linux `aarch64` wheels (manylinux_2_28) with the CPU and CUDA backends,
  built on a native Arm runner. The CUDA backend of these wheels is built
  but not yet validated on an Arm GPU host. Windows is not supported; use
  WSL.
- Type annotations for the public Python API, checked with pyright in CI:
  `quabla` ships `py.typed`, the extension stub declares the operand and
  result types of `Tensor` and `TraceTensor` (an operation with a traced
  operand returns a `TraceTensor`), the native names (`Tensor`, `float32`,
  `where`, ...) are static re-exports that type checkers see, and
  `linalg`'s result tuples are typed `NamedTuple`s.

### Fixed

- CUDA no longer converts `float64` programs to `float32`. `jit`, `Trainer`,
  and `Compiler().compile("cuda")` used to run a `float64` program in single
  precision with a `UserWarning` unless `precision="float64"` was given, so a
  default `float64` array silently lost precision on the GPU. Every program
  now runs in its own dtype: `float64` natively in double (the former
  `precision="float64"` path, now a no-op that states the request) and
  `float32` in single precision. A program that mixes the two raises
  `UnsupportedOperationError` (`.op == "float32"`) instead of being run in
  either dtype, and `distributed.value_and_grad`, whose NCCL replicas are
  `float32`, raises `UnsupportedOperationError` (`.op == "float64"`) for a
  `float64` loss. Python scalars and the constants that differentiation
  adds are weakly typed and take the program's dtype, and the basis that
  `jacobian` and `hessian` build for a `float32` input is `float32`, so a
  `float32` program stays `float32`. Code that relied on the conversion
  gets double-precision results, slower on consumer GPUs; create arrays
  with `dtype=qb.float32` to keep single precision. The owner classified
  the silent conversion as a defect on 2026-10-14, so the fix ships in
  1.0.x.
- MLX no longer converts `float64` programs to `float32`. Apple GPUs have no
  double-precision arithmetic, so `jit`, `Trainer`, and
  `Compiler().compile("mlx")` now raise `UnsupportedOperationError`
  (`.op == "float64"`) for a program with `float64` values, where they used
  to run it in single precision with a `UserWarning`. Create MLX inputs
  with `dtype=qb.float32`. The owner chose rejection on 2026-10-22.
- The extension stub declared `Tensor == Tensor` and `TraceTensor ==
  TraceTensor` as elementwise; both compare identity and return a Python
  `bool` (use `equal` for the elementwise comparison).

## [1.0.0] - 2026-10-14

The v1.0 plan in `docs/jax_like_roadmap.md`: the v0.1 surface that the 0.x
compatibility policy kept, and that v0.2 deprecated for removal at 1.0, is
gone, together with the native code and the derivative engines that only
it used. The core API (`grad`, `jit`, `vmap`, `optim`, `linalg`, `ode`, ...)
and the compiler facade are unchanged; from 1.0 the public API follows
Semantic Versioning (see `CONTRIBUTING.md`). Code that ran on 0.7.1 without
a `DeprecationWarning` runs unchanged, with three exceptions: the plan
classes `TensorCpuExecutionPlan`, `TensorCudaExecutionPlan`, and
`TensorMlxExecutionPlan` and the helper `tensor_while_loop_region` are gone
although they did not warn (only removed or internal code produced or used
them), and `optim.Adam.step` now rounds as `optim.Adam.update`.
`docs/guide/15-migration.md` maps every removed name to its replacement.

### Added

- `Program.stablehlo_text()` prints a single-output `Compiler.trace`
  program in the StableHLO inspection subset. It replaces
  `trace_tensor(...).graph.stablehlo_text(node_id)`, which went with the
  v0.1 helpers.

### Changed

- `optim.Adam.step` applies the same update as `optim.Adam.update`, bit
  for bit: it keeps the `init` state on the optimizer and calls `update`.
  It used to run the v0.1 native Adam, whose operation order and `powi`
  bias corrections differ in the last bits, and it now also accepts a
  learning-rate schedule and `clip_norm`. Parameters trained with `step`
  change at the ulp level; the README example still prints
  `w = 3.141593, loss = 1.5e-13`.

### Removed

- The v0.1 names that v0.2 deprecated, as the 0.x compatibility policy
  announced: the spec-based helpers `trace_tensor` and `tensor_*_fn` with
  their result types, the device optimizer helpers `mlx_adam_loss_optimizer`
  and `cuda_adam_*`, `sum_gradients`, and the aliases `quabla.Adam` (use
  `quabla.optim.Adam`) and `quabla.quabla` (the module path
  `quabla.quabla` no longer imports). Accessing one raises
  `AttributeError`. `docs/guide/15-migration.md` maps each to the core API.
- The legacy 2D API (`Matrix`, `TraceGraph`, `grad_fn`, `jvp_fn`, ...) and
  the `quabla.legacy` namespace, decided by the owner on 2026-10-07 instead
  of keeping `quabla.legacy` past 1.0.
- The plan classes `TensorCpuExecutionPlan`, `TensorCudaExecutionPlan`, and
  `TensorMlxExecutionPlan`, which the v0.2 design listed as advanced names
  but which only the removed helpers returned; `jit(device=...)`,
  `optim.Trainer`, `distributed.value_and_grad`, and
  `Compiler().compile()` cover them. `tensor_while_loop_region`, an internal
  helper of `while_loop`, is no longer exported either.
- The v0.1 call forms `grad(fn, input_specs, values, output_cotangent)`,
  `jit(input_specs)`, and `trace(fn, input_specs)`: `grad`, `jit`, and
  `trace` accept only their core-API forms.
- The native bindings behind the removed names (the 2D `Matrix` and
  `TraceGraph` engine in `trace.rs` and `matrix.rs`, about 5,000 lines, and
  the helper functions and classes of `tensor_trace.rs`, about 4,200).
  `Compiler().compile()` returns the same plans as before, so its results
  and errors are unchanged.
- The numeric derivative engines that only the removed helpers used: the
  runtime VJP and JVP evaluators of `quabla_core::tensor_ir` and the mixed
  second-order dual evaluator behind `hessian_scalar`/`hvp_scalar`, with
  their per-op numeric rules (about 3,200 lines). The Rust methods
  `TensorIr::vjp`, `value_and_vjp`, `value_and_vjp_many`, `jvp`,
  `hessian_scalar`, and `hvp_scalar` (and their `TensorExecutionPlan`
  forms) remain: they now build the symbolic transform, compile it, and run
  it on the CPU, so their results change in the last bits, a `float32`
  derivative rounds per operation, and nodes the outputs do not use are
  pruned instead of evaluated. Second derivatives at a non-finite or
  domain-edge input follow the IEEE arithmetic of the symbolic derivative
  instead of the dual evaluator's. The Python API never reached these
  engines, so its results are unchanged.
- The native `quabla._quabla.Adam`, the v0.1 Adam operation order
  (`AdamOrder` is gone, as only one order remains), and the v0.1 CUDA
  `quabla_sgd`/`quabla_adam` kernels with the per-plan device steps
  (`sgd_step_input_from_output`, `adam_step_input_from_output`,
  `adam_step_input_from_node`, `sync_retained_input_to` on
  `CudaExecutionPlan`), which only the removed `cuda_adam_*` helpers and
  plan methods used. Device training runs through `optimizer_step`, as
  `optim.Trainer` always has.
- The examples and benchmarks that exercised only the removed helpers. The
  PINN examples are now `examples/pinn_poisson.py` and
  `examples/pinn_mlp.py`, which take `--device`; the two NCCL validation
  scripts use `distributed.value_and_grad`.

## [0.7.1] - 2026-10-08

CUDA results are the same on every run: partial sums are added in a fixed
order instead of with floating-point atomics. The library is otherwise
unchanged.

### Fixed

- CUDA results that add partial sums across threads are the same on every
  run. A full `sum` or `mean` over more than 256 elements added one partial
  per block into the output with `atomicAdd`, and the gradient of a
  `fori_loop` or `scan` capture that broadcasts into the carry (a scalar or
  per-row weight used by every lane) added one value per lane the same way;
  floating-point addition rounds in whatever order the hardware finishes
  the blocks or lanes, so repeated runs of one program returned different
  last bits. Each block or lane now stores its value, and a second kernel
  adds them in a fixed order: fewer than 256 lanes of a capture element
  serially in increasing order, and the block partials of a sum or 256
  lanes or more of a capture element by one block that accumulates them in
  double with a fixed tree and rounds once. A
  sum or mean over at most 256 elements keeps the bits it had; the others
  differ from earlier runs within rounding, and a long `float32` capture
  gradient is more accurate. The extra kernel costs little: on a GTX 1660
  SUPER, sums and means take the same time, and a `float32` loop VJP with a
  broadcast capture over 262144 lanes takes 4 to 6% longer. CUDA kernels no
  longer use floating-point
  atomics, so the `float64` compare-and-swap fallback for devices below
  compute capability 6.0 is gone.

## [0.7.0] - 2026-10-07

The v0.7 plan in `docs/jax_like_roadmap.md`: two robustness fixes found
during v0.6. CUDA kernels launch within their compiled thread limit, and
every backend validates all the plans it runs when the function compiles.
The public API is unchanged, and every program that ran before gives the
same results.

### Fixed

- Device validation covers every plan a backend runs. A loop's derivative
  nodes run plans that the loop builds from its body (the body's VJP and
  JVP, the per-gradient tangent plans, and on CUDA the region programs of a
  host-driven loop); they hold nodes the body does not, such as the graphs
  of a `custom_vjp` or `custom_jvp` rule called in the body. MLX and the
  CUDA `precision="float64"` check used to validate only the body, so an
  unsupported derivative compiled and then failed in the middle of the run
  (MLX: a non-finite constant of a rule, or a missing forward-mode rule
  under `jvp` of a loop), or a `float32` node of a rule ran in double
  without the rounding the CPU applies (CUDA `float64`); CUDA reported a
  non-finite constant only while compiling the host-driven loop, as a
  generic `ValueError`. Each backend now walks one shared list of the plans
  a region node runs and raises `UnsupportedOperationError` when the
  function compiles, naming the derivative plan and node. MLX builds the
  loop derivative plans at compile time instead of at the first run; they
  are the same plans, so results are unchanged.
- CUDA kernels that need more than 64 registers per thread no longer fail
  with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`. Every one-thread-per-element
  launch (fused regions, per-node kernels, device loops, linear-algebra
  helpers, and optimizer updates) used 1024 threads per block, which a
  block's 64K registers hold only at up to 64 registers per thread; the
  fused second-derivative kernel of a long chain of math functions in
  `precision="float64"` (for example `jit(hessian(f), device="cuda",
  precision="float64")`) needs 72 on a CUDA host, so it could not launch.
  These launches now use at most the compiled kernel's own limit
  (`CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`). The block size of such a
  kernel does not affect its results, and a kernel that fits 1024 threads
  still gets 1024, so every program that ran before gives the same bits.
  Kernels whose block shape is fixed (reductions, tiled matmul, Cholesky,
  the global norm) keep it and, if a device cannot run that shape, fail
  with an error that names the limit and the kernel's register count.

## [0.6.1] - 2026-10-07

Packaging fixes for the first PyPI release; the library is unchanged.

### Fixed

- Installing `quabla` from the source distribution on macOS 27 built an
  extension module that failed to import (`mis-aligned LINKEDIT string
  pool`): Cargo's default release `strip` of debug info corrupts it with
  that toolchain. The release profile keeps the symbols (`strip = false`),
  about 150 KB more per module; the published wheels were not affected.
- The `Wheels` workflow can publish both distributions to an index for the
  first time: the PyPI upload skips files that already exist, so the job
  can be re-run after the pending publisher of `quabla-mlx` is registered
  (PyPI turns one pending publisher into a project per upload).

## [0.6.0] - 2026-10-07

The v0.6 plan in `docs/jax_like_roadmap.md` (custom derivative rules inside
control flow, a fused CPU evaluator, and one region node) together with
the refactors of the 2026-10-07 architecture review: eager `Tensor` ops
evaluate through the core so they equal CPU `jit` bit for bit, elementwise
ops keep their rules in one table, the Adam update rule is written once,
CPU loop derivatives use the same symbolic engine as the devices, and the
test suites share one gate rule and runner. All v0.5 call forms keep
working; the result changes are listed under Changed and Fixed.

### Added

- `custom_vjp`, `custom_jvp`, and `checkpoint` functions may be called
  inside `cond`, `fori_loop`, `scan`, and `while_loop` bodies, nested to any
  depth; this used to raise `ValueError` (`while_loop` bodies were accepted
  but their rules ignored, see Fixed). A compiled region body keeps the
  custom rule nodes of the functions it calls, so the region's derivatives
  (loop JVP, VJP, and Hessian-vector products, and `vmap` of them) apply the
  rules exactly as `unroll=True` does. Values are evaluated on CPU, MLX,
  and CUDA (fused, host-driven, and graph-replayed loops) as before; a
  custom rule node is the identity on its value, like `stop_gradient`.
- Forward mode for `linalg.cg`, `linalg.gmres`, and `newton`: `jvp` used
  to raise. The tangent follows the implicit function theorem at the
  computed solution, as the gradient does: one more solve, `x_dot = A^-1
  (b_dot - A_dot x)` with the same Krylov method for the linear solvers and
  `x_dot = -J^-1 (df/dargs) args_dot` with the dense Jacobian at the root
  for `newton`. Every combination of two derivative passes now uses the
  rules (`jvp(grad(...))`, `grad` of `jvp`, `jvp(jvp(...))`, and `vmap` of
  them, which gives forward-mode Jacobians), and a third reverse pass
  (`grad(grad(grad(...)))`) works too; a third pass involving forward mode
  raises instead of differentiating the iterations. Each solver keeps its
  `custom_vjp` rule and gains a forward-mode rule beside it, so every
  reverse-mode result is unchanged, and `jacobian` and `hessian` of a
  solution still use reverse mode.
- Reverse mode over a loop's reverse pass: `grad(grad(f))` with a
  `fori_loop` or `scan` inside `f`, `hessian` of a function that calls a
  `custom_vjp` solver after a loop (for example `newton` with `args`
  computed by `odeint`) or inside one (an implicit time stepper calling
  `linalg.cg` every step), and `grad` of a `jvp` through a `fori_loop`
  used to raise "symbolic VJP through a Fori VJP (or JVP) result is not
  implemented". For the gradient `G = J^T g` of a loop `Phi` with output
  cotangent `g`, the reverse pass with cotangents `u` is `H u`, by the
  symmetry of the Hessian the existing forward-over-reverse loop in the
  direction `u`, and `J u`, the loop's forward mode; reverse mode over a
  loop JVP uses the same two. So it reuses the loop derivatives and their
  checkpointing on every backend and composes with `vmap`; the loop body
  needs a forward-mode rule (a `custom_vjp` function without one raises).
  Forward mode over a `fori_loop` JVP and third derivatives through loops
  still raise.

### Changed

- Staging a `linalg.cg`, `linalg.gmres`, or `newton` call (the first call
  of a `jit` function, or of a transform) traces the solver's new
  forward-mode rules too: about 3 to 6 times longer than before for the
  Krylov solvers (a float64 `gmres` of size 8 under `jit`: 7 ms before, 29
  ms after), with no change to the compiled plans' run time.

- Eager `Tensor` ops no longer carry their own numerics: each evaluates
  the Tensor IR nodes that a trace of it records with the core's CPU
  evaluator, so eager results, dtypes, weak types, and errors are those of
  CPU `jit` by construction. Ops that are one IR node (arithmetic,
  comparisons, `where`, the elementwise math functions, `sum`/`mean`,
  `matmul`) call that node's kernel directly and are as fast as before or
  faster (`x + y` on 100000 float32 elements: 225 us before, 37 us after).
  The composite ops `abs`, `relu`, `maximum`/`minimum`, `sigmoid`, and
  `softplus` run their graph as one fused CPU kernel (see the fused CPU
  evaluator below); other multi-node ops (`norm`, ...) run their nodes one
  by one. Eager Cholesky keeps its documented symmetric positive-definite
  validation, which the traced op does not apply.
- The CPU runs chains of elementwise nodes as fused programs instead of
  node by node. Plan compilation groups each maximal elementwise subgraph
  whose inner values no other node reads into a region and compiles it to
  a flat instruction list, each instruction a closure with its operation,
  dtype, and operand kinds fixed; a region runs over tiles of 256 elements
  and stores only its result. Every instruction applies its node's own rule
  in `f64` and rounds to the node dtype, so results are unchanged bit for
  bit (NaN payloads, signed zeros, and `float32` rounding after every op
  included); a sum or product that meets two NaN operands, whose NaN the
  compiled kernels pick, makes that evaluation run node by node instead.
  Every CPU plan uses it, loop bodies and derivative plans included, and so
  do the eager composites, through a kernel cached per operand shape,
  dtype, and weak type. Measured on Apple silicon (macOS arm64, minimum
  over interleaved runs, before -> after; v0.5.0 in parentheses where the
  eager op had a hand-written loop): CPU `jit` of `x * y + sin(x)` over
  2^20 `float32` elements 9.7 ms -> 6.6 ms, a chain of `sigmoid`,
  `softplus`, `relu`, and `tanh` over 2^20 `float32` elements 101.7 ms ->
  23.2 ms, a PINN residual loss (a 2-32-32-1 `tanh` network, value,
  gradient, and Hessian per point, 1024 points) 7.1 ms -> 4.8 ms and its
  `grad` 14.8 ms -> 10.8 ms, the `grad` of an MLP activation loss 93.2 ms ->
  21.1 ms, and a 20-step `fori_loop` with an elementwise body over 2^16
  elements 52.2 ms -> 13.5 ms. Eager `float64` composites on 100000
  elements: `relu` 590 us -> 70 us (324 us), `abs` 488 us -> 53 us (375 us),
  `sigmoid` 1391 us -> 389 us (283 us), `softplus` 2073 us -> 1040 us (1531
  us), `maximum` 557 us -> 77 us (415 us); on one element `relu` 318 ns ->
  146 ns (105 ns), `abs` 228 ns -> 142 ns (92 ns), `sigmoid` 697 ns -> 165
  ns (91 ns), and `softplus` 785 ns -> 180 ns (99 ns), where the fixed cost
  of running a dozen instructions keeps `sigmoid` and `softplus` above the
  hand-written loops. Single-node ops are unchanged.

- Internal: the elementwise math functions of one operand (`exp`, `log`,
  `log1p`, `expm1`, `erf`, `erfc`, `sin`, `cos`, `tanh`, and the `tan` ...
  `round` family) are one IR op, and `power`, `atan2`, and `fmod` another;
  each function's kind owns every rule of the function in one place
  (`tensor_ir/elementwise.rs`): its value, derivative rules, CUDA spelling
  and admission, MLX lowering, and constant folding. Values, derivatives,
  and IR text are unchanged.
- Internal: the nine control-flow region ops (`Cond`, `While`, `Fori`,
  `ForiJvp`, `ForiVjp`, `ForiVjpJvp`, `Scan`, `ScanVjp`, `ScanVjpJvp`) are
  one IR op, `Region`, whose kind holds the kind's operand slots, plan, and
  result selection beside the captures every kind shares
  (`tensor_ir/region.rs`). Operand lists and remapping, groups, CSE and
  placement exclusion, op names, IR text, and the MLX and CUDA plan
  validators handle every region kind once; evaluation, differentiation,
  and batching still match on the kind. Values, derivatives, errors, and
  IR text are unchanged.
- Tests only: the GPU test gates `QUABLA_MLX_TEST`, `QUABLA_CUDA_TEST`, and
  `QUABLA_CUDA_NCCL_TEST` are on exactly when the variable is `1`, in the
  Python suites and the Rust tests alike. Some suites (most of
  `tests/python/test_matrix.py`, the device checks in
  `tests/python/test_api.py`, and nearly all Rust tests) used to switch on
  for any value, so `QUABLA_CUDA_TEST=0` enabled them; it no longer does.
  The Python suites share one harness (`tests/python/_support.py`) whose
  runner prints `PASS`, `SKIP` with its reason, or `FAIL` for every test
  and a summary line, and exits non-zero on a failure; a gated test that
  used to return silently and print `PASS` now prints `SKIP`.
- On the CPU, derivatives through `fori_loop` and `scan` regions (`grad`,
  `vjp`, `jvp`, `hessian`, and their `jit` and `vmap` forms) differentiate
  the loop body with the same compiled symbolic VJP and JVP plans as MLX,
  the CUDA host loop, and `unroll=True`, instead of the v0.1 runtime
  derivative engines. Each region compiles its body derivative plans once,
  on first use. Results change at the rounding level: over a 2,000-case
  sweep of loop bodies (`sqrt`/`abs`, `relu`, `log`/division, `exp`,
  `power`, `where`, `clip`/`sign`, `minimum`/`max`, fan-out, smooth), inputs
  (regular, signed zeros, subnormal, overflow, inf/NaN), 3 and 40 steps,
  and every transform, 6.7% of `float64` results changed, all within 5 ulp
  (at most 7.2e-16 relative); 40% of `float32` results changed, 92% of the
  changed elements within 8 ulp and at most 5.6e-5 relative on small
  cancelling components, because the runtime engine did the body's
  derivative arithmetic in `float64` and rounded once while the symbolic
  plans round every operation. No result became non-finite and no error
  appeared or disappeared. In that sweep, carry gradients and loop JVPs
  now match `unroll=True` bit for bit; capture gradients still sum the
  iterations' contributions in a different order than the unrolled graph.
  The
  deprecated v0.1 `tensor_*` entry points keep the runtime engines, also
  through loops, so their results are unchanged.
- MLX `scan` derivatives run one joint VJP of the body's carry and output
  per iteration, as the CPU and CUDA do, instead of two VJPs whose
  gradients were added: results change at the rounding level (at most
  7.1e-6 relative over the sweep above), and an `inf` gradient that the
  sum turned into NaN stays `inf`.

### Removed

- `quabla_core::tensor_ir::TensorForiMultiExecutionPlan` (and its
  `TensorForiMultiVjpResult` alias), a multi-carry loop plan that no IR
  node, backend, or Python entry point used.

### Fixed

- Host-driven CUDA loops whose bodies use `fmod`, `tan`, the inverse
  trigonometric and hyperbolic functions, `sinh`, `cosh`, `log2`, `log10`,
  `cbrt`, `floor`, `ceil`, or `round` replay their iterations as CUDA
  graphs like every other elementwise body, instead of launching each
  kernel from the host; results are bit-identical.
- Eager `Tensor` results that differed from CPU `jit` now equal it bit for
  bit (eager values only; `jit` results are unchanged):
  - `abs(+0.0)` is `+0.0`, not `-0.0`, and `sqrt(-0.0)` is `+0.0`, not
    `-0.0`, in both dtypes.
  - `sigmoid(nan)` keeps the sign of the input NaN instead of flipping it.
  - `x ** c` for a float32 `x` and a Python float `c` (other than a
    non-negative int) rounds `c` to float32 first, like every other weak
    scalar operand; it used to apply the float64 `c`, which could differ
    in the last bit (`x ** 0.1`).
  - `x.powi(n)` and `x ** n` for a non-negative int `n` use `powi`, as the
    traced op does, instead of `powf`; float64 results can differ in the
    last bit for `n >= 3`.
  - Float32 `cholesky()` rounds every step of the factorization to
    float32, and float32 `scatter_add` rounds every accumulated update, as
    the traced ops do; both used to compute in float64 and round once.
  - A weak value (the result of a `bool` tensor and a Python number, such
    as `mask * 0.5`) stays weak through `sum`, `mean`, `max`, `min`,
    `prod`, `norm`, transposes, `broadcast_to`, `gather`, indexing,
    `tril`/`triu`, and `abs`, so it adopts the dtype of a float32 operand
    it meets later instead of raising a dtype-mismatch error.
  - Error messages are those of the traced op, for example
    `add is not defined for bool tensors` instead of
    `+ is not defined for bool tensors`, `add operands have mismatched
    dtypes ...` instead of `tensor + operands have mismatched dtypes ...`,
    and `isnan requires a floating operand, got dtype bool` for a `bool`
    tensor.
- Host-driven CUDA loops record their CUDA graphs reliably in multi-threaded
  processes. Dropping a CUDA plan on another thread destroys its cuBLAS and
  cuSOLVER handles, which synchronizes the device and invalidated a graph
  recording in progress; the loop then silently fell back to launching every
  kernel from the host. Handle destruction now waits for running recordings.
- Forward-over-reverse derivatives (`hessian`, `jvp(grad(f))`) of a
  `float32` function whose `cond` result is the loss raised `ValueError:
  conditional binds "..._tangent_..." of dtype f64 to a region input of
  dtype f32`; `float64` worked. The forward-mode tangent of a scalar
  constant, such as the ones seed of `grad` that the reverse-mode `cond`
  binds as a capture, was a `float64` zero whatever the constant's dtype;
  it now has the constant's dtype. Values are unchanged where it worked.
- A `while_loop` body that called a `custom_jvp`, `custom_vjp`, or
  `checkpoint` function was differentiated (in forward mode) through the
  function instead of its rule: the compiled body dropped the rule. Forward
  mode now applies a `custom_jvp` rule, and raises for a `custom_vjp`
  function without a forward-mode rule, as it does outside a loop.

## [0.5.0] - 2026-10-06

The v0.5 plan in `docs/jax_like_roadmap.md`: `vmap` batches `cond`,
`fori_loop`, `scan`, and `while_loop` regions with JAX's semantics, which
makes `hessian` and `jacobian` work through loops and `vmap` compose with
`odeint` and the iterative solvers, plus fixes found on the way. All v0.4
call forms keep working.

### Added

- `vmap` batches `fori_loop` and `scan` regions, and the JVP, VJP, and
  forward-over-reverse regions derived from them, on the CPU, CUDA, and
  MLX. A mapped capture, carry, or scanned operand batches the loop body
  with exactly those inputs mapped; a carry that depends on a mapped
  capture is mapped from the first iteration (the carry fixed point JAX
  computes), unmapped operands stay unbatched, and stacked scan outputs are
  `[B, length, ...]`. `vmap`, `jacobian` in both modes, and `hessian` now
  work through loops, nested loops, and loops inside `jit`, and `vmap` of
  `ode.odeint` works for every method, with `save` and `saveat`.
- `vmap` batches `cond`, and with it the JVP and VJP of a `cond`, on the
  CPU, CUDA, and MLX, with JAX's semantics. Under an unmapped predicate it
  stays one lazy `cond` whose branches are batched over the mapped
  operands, and its output is mapped when either branch maps it. Under a
  mapped predicate both branches run for every example and `where` selects
  each example's result, with no predicate readback; a branch's NaN or
  infinite value or derivative on the examples that take the other branch
  does not reach the result or the gradient with respect to a mapped
  operand. `vmap`, `jacobian` in both modes, and `hessian` work through
  `cond`, `cond` inside `fori_loop` and `scan` bodies, and loops inside
  `cond` branches.
- `vmap` batches `while_loop` regions (and the forward-mode `while_loop`
  regions of `jvp` and forward `jacobian`) on the CPU, CUDA, and MLX, with
  JAX's semantics: a predicate that depends on a mapped value runs the loop
  while any example continues, and the body selects
  `where(pred, body(carry), carry)` per example, so each example stops at
  its own trip count and a finished example's carry and tangent stay bit
  for bit what an unbatched loop returns (`NaN` or `inf` that the body
  computes for it is discarded); a predicate that reads only unmapped
  values keeps one trip count for the batch. The batched predicate stays
  one scalar, so CUDA still reads back one flag per iteration.
- `vmap` of `linalg.cg`, `linalg.gmres`, and `newton` over the right-hand
  side, the initial guess, and `args`, composed with their implicit
  derivatives in both orders (`vmap(grad(...))` and `grad` of a loss over
  `vmap`): each example stops at its own tolerance, and `info=True` reports
  per-example `iterations`, `residual_norm`, and `success`. The
  reverse-mode `jacobian` and `hessian` of a `cg` or `gmres` solution, which
  batch the adjoint solve, work too.

### Fixed

- An eager `cond` with a floating `Tensor` predicate took the true branch
  even for `0.0`, because a floating `Tensor` is always truthy; it now
  follows the traced rule (nonzero selects the true branch, a non-finite or
  non-scalar predicate raises), so eager and `jit` agree.
- The forward-mode tangent of a legacy `TensorIr::greater` mask has the
  mask's shape instead of a scalar, so forward-over-reverse
  differentiation of a graph that reshapes such a mask no longer fails.
- A `fori_loop`, `scan`, or `while_loop` body whose result does not read
  the carry (it depends only on the operands or the index, or is a
  constant) no longer fails at trace time; as in JAX, it returns that value
  every iteration, and the carry gets a zero derivative.
- Reverse mode through a `scan` region that uses only its final carry or
  only its stacked outputs, such as a `cond` branch returning
  `scan(...)[0]`, failed with "symbolic Scan group ... has no output
  result" (or "no carry result"), eagerly and under `jit`, and so did
  `hessian` through a `fori_loop` whose body runs such a scan. Compiling a
  region removes the unused result, while the symbolic VJP required both;
  the discarded result now contributes a zero cotangent.

## [0.4.0] - 2026-10-06

The v0.4 plan in `docs/jax_like_roadmap.md`: the jax.numpy functions a PINN
code base reaches for, stiff and implicit solvers, MLX factorizations,
device `Trainer` parity, and faster host-driven CUDA loops, plus native
`max`/`min` reductions. All v0.3 call forms keep working; gradients of
`max`/`min` at ties and a few float32 device optimizer results change as
listed under Changed.

### Added

- PyPI distributions built by the `Wheels` workflow: `quabla` (Linux x86_64
  wheels with the CPU and CUDA + NCCL backends, macOS arm64 CPU wheels, and
  the source distribution) and `quabla-mlx` (macOS arm64 wheels with the CPU
  and MLX backends). Both provide the `quabla` package; install one per
  environment. Wheels cover CPython 3.10 to 3.14. Version tags publish to
  TestPyPI and then PyPI through trusted publishing.
- `linalg.cg` (symmetric positive-definite operators, optional
  preconditioner) and `linalg.gmres` (restarted GMRES with right
  preconditioning, CGS2 Arnoldi, and Givens rotations): matrix-free solvers
  for `matvec(x, *args)`, run eagerly or as one `while_loop` region under
  `jit`. Gradients with respect to `b` and the arrays in `args` follow the
  implicit function theorem (one adjoint solve) instead of differentiating
  the iterations; reverse mode composes twice. `info=True` returns the
  iteration count, true residual norm, and success flag; an eager solve that
  does not converge raises `RuntimeError` otherwise.
- `quabla.newton(f, x0, *, args=(), tol=None, maxiter=50, info=False)`:
  Newton's method for `f(x, *args) = 0` with a dense Jacobian, Householder
  QR steps, and an Armijo backtracking line search on `||f||^2`, run as one
  `while_loop` region under `jit`. Gradients with respect to the arrays in
  `args` follow the implicit function theorem at the root; reverse mode
  composes twice. An exactly singular Jacobian stops with failure instead of
  raising; `info=True` returns the iteration count, residual norm, and
  success flag.
- `quabla.ode.odeint(method="rosenbrock23")`: the adaptive, L-stable
  Rosenbrock 2(3) method of Shampine and Reichelt (MATLAB's ode23s) for
  stiff problems. It forms `df/dy` and `df/dt` by one batched forward-mode
  pass per step and solves with `W = I - h d J` by LU; step control,
  `rtol`/`atol`, `max_steps`, `info`, and the eager and `jit` behavior match
  `dopri5`. It runs on every backend and is
  reverse-mode differentiable, through the Jacobian, with respect to the
  initial state, time span, and parameters.
- `odeint(saveat=ts)` for every method: the states at the times `ts`,
  stacked on axis zero, from each method's continuous extension (Shampine's
  fourth-order interpolant for `dopri5`, the method's own for
  `rosenbrock23`, cubic Hermite for the fixed-step methods), written by
  masked updates inside the loop so adaptive steps are not shortened, and
  differentiable.
- jax.numpy-style functions composed from existing ops, so they
  differentiate and run under `jit` and `vmap` on every device: `flip`,
  `roll`, `pad` (`constant`, `edge`, `reflect`, `symmetric`, `wrap`),
  `tile`, `repeat`, `moveaxis`, `swapaxes`, `ravel`, `diag`, `diagonal`,
  `trace`, `outer`, `dot`, `tensordot`, `kron`, `cross`, `diff`,
  `trapezoid`, `interp`, `polyval`, `logaddexp`, `hypot`, `exp2`, `isinf`,
  and `nan_to_num`. `logaddexp` and `hypot` neither overflow nor underflow
  and have finite gradients at ties and at the origin; `interp` evaluates
  every interval (no `searchsorted` without integer arrays) and is
  differentiable in `x`, `xp`, and `fp`.
- `quabla.linalg.norm` with NumPy's vector and matrix `ord` values and
  `axis`/`keepdims` (the vector 2-norm and `"fro"` reuse the scaled `norm`
  method, and general `p` norms are scaled likewise),
  `quabla.linalg.matrix_power`, and `quabla.linalg.pinv` (NumPy's
  `rtol=None` cutoff).
- MLX runs `solve` and every `quabla.linalg` function (`solve_triangular`,
  `cho_solve`, `slogdet`, `det`, `inv`, `eigh`, `qr`, `svd`, `lstsq`) and
  their derivatives instead of raising `UnsupportedOperationError`. MLX
  0.32.2 has LU, `eigh`, QR, and SVD only on its CPU stream, so LAPACK
  factors there in `float32` and the CPU backend's conventions (eigenvalue
  order, vector signs, the sign of `R`, the Householder completion of
  complete and full bases, NaN for non-finite matrices) are applied on the
  GPU stream; `solve` substitutes with the LU factors in a Metal kernel and
  raises on an exactly zero pivot like the CPU, after reading back one flag.
- Native elementwise `tan`, `arcsin`, `arccos`, `arctan`, `sinh`, `cosh`,
  `arcsinh`, `arccosh`, `arctanh`, `log2`, `log10`, `cbrt`, `floor`, `ceil`,
  and `round` (half to even) as module functions, `Tensor` and
  `TraceTensor` methods, and one IR op on the CPU, CUDA (float32 and
  `precision="float64"`), and MLX, with derivatives of every order under
  `grad`, `jvp`, `vmap`, and `hessian`. Out-of-domain inputs give NaN, not
  an error. The derivative forms avoid cancellation near the domain edges
  and overflow at large magnitudes (`arcsinh'(1e200) == 1e-200`).
  `quabla.round` is not in `__all__`, like `abs`.
- `fmod(x1, x2)` (C `fmod`, sign of `x1`, exact) as a native broadcasting
  op on every backend with partials `1` and `-trunc(x1 / x2)`, and
  `mod`/`remainder` with NumPy's floor-mod semantics (sign of `x2`),
  composed from `fmod` as NumPy does.
- `examples/benchmark_host_loop_cuda.py` measures the per-iteration cost of
  host-driven CUDA loops and compares two builds bit for bit.
- Device `optim.Trainer` parity: CUDA and MLX accept `AdamW`, `SGD`, and
  `clip_norm` (previously `UnsupportedOperationError`), with the CPU's update
  definitions and operation order, including AdamW's decay of parameters the
  loss ignores. Global-norm clipping is computed on the device without
  reading gradients back: `m * sqrt(sum((g / m)^2))` with `m = max |g|` over
  all parameters (accumulated in float64 on CUDA, in float32 on MLX; every
  term is at most one, so neither overflows), then the factor
  `min(1, clip_norm / norm)` scales every gradient before the moment updates;
  a zero norm leaves gradients unchanged and a non-finite norm makes every
  parameter NaN, as on the CPU. Over eight steps of a small PINN, float32
  device parameters agree with the CPU trainer to about `6e-8`.
- `Trainer(..., precision="float64")`, validated as in `jit`: on CUDA a
  float64 loss trains natively in double with float64 parameters and moments
  on the device (agreeing with the CPU trainer to about `1e-16` over eight
  PINN steps); a no-op on the CPU; `UnsupportedOperationError` on MLX.

### Changed

- The device Adam updates behind `Trainer` and the deprecated
  `cuda_adam_loss_optimizer`, `cuda_adam_vjp_optimizer`, and
  `mlx_adam_loss_optimizer` follow the CPU's operation order and form
  `1 - beta` and the bias corrections in float64, rounding them once.
  `Trainer` passes its hyperparameters in float64 (the deprecated factories
  still take float32), so device runs use the CPU's exact betas instead of
  their float32 roundings. Device Adam trajectories change at the float32
  rounding level. The `learning_rate` attribute of a CUDA executor holds the
  float64 value that was set rather than its float32 rounding.
- `quabla.trace` is the array `trace(a, offset=0, axis1=0, axis2=1)`. The
  v0.1 call form `trace(function, input_specs)` keeps working and warns on
  the call, as `grad` and `jit` do, instead of on attribute access.
- Host-driven CUDA loops (bodies that are not elementwise) run each
  iteration as one CUDA graph launch: after two eager iterations a region
  whose program only launches NVRTC kernels, device copies and cuBLAS
  products is recorded once, and later iterations retarget its input and
  output copies. Loop-invariant captures are bound once per loop instead of
  every iteration, and the loop index is bound without an intermediate copy.
  On a GTX 1660 SUPER a small `fori_loop` or `scan` iteration drops from
  about 120-180 µs to about 30-50 µs, a `while_loop` iteration from about
  220 µs to about 100 µs, and reverse-pass iterations about fourfold; results
  are bit-identical to the previous implementation.
- The gradient of a `max` or `min` reduction at a tie is split equally among
  the tied entries (JAX's rule), including ties across several reduced axes,
  instead of going entirely to the last one. This reaches every function
  built on the reductions, such as `linalg.norm` with `ord=inf` and the
  matrix 1- and inf-norms. A NaN maximum has a NaN gradient.
- `max` and `min` order the sign of zero as IEEE 754-2019 `maximum` and
  `minimum` do (and NumPy on arm64): the `max` of `-0.0` and `+0.0` is
  `+0.0` and the `min` is `-0.0`, eagerly and under `jit` on every backend,
  instead of whichever zero came last.
- Traced `max` and `min` reductions are one native IR op instead of a slice,
  a reshape and an elementwise `maximum` per reduced element, so a staged
  program has a constant node count in the reduced size: a 600-element `jit`
  `max` has 2 nodes instead of 3,597 (its gradient 11 instead of 9,590) and
  takes 2.3 µs per call on the CPU instead of 470 µs, 0.18 ms instead of
  14 ms on MLX, and 0.14 ms instead of 40 ms on a GTX 1660 SUPER. The scaled
  `norm` gains as much. CUDA reduces each line with one thread, or one
  block of 256 threads for lines of 256 or more entries, with no atomics, so
  results are run-to-run identical and equal to the CPU bit for bit in
  float32 and `precision="float64"`; MLX restores the sign of a zero result,
  which its own reduction does not keep.

### Fixed

- Hessian-vector products (forward over reverse) through a `scan` whose body
  is not elementwise, or whose step output has a different lane count than
  its carry, run on CUDA as host-driven loops instead of being rejected.
- A CUDA request on a host without the NVIDIA driver library, or a
  data-parallel request without NCCL, raises an error naming the missing
  library instead of a Rust panic.

## [0.3.0] - 2026-10-06

The JAX-ecosystem gaps of the v0.3 plan in `docs/jax_like_roadmap.md`:
optimizers, linear algebra, ODE integration, custom derivatives, pytrees,
random numbers, numerically stable compositions, packaging, and CUDA loop and
`float64` support. All v0.2 call forms keep working.

### Changed

- A transformed function that needs more than `max_traces` traces (8 by
  default) evicts its least recently used trace and emits the new
  `quabla.RetraceWarning` instead of raising `RetraceLimitError`, so a
  training loop whose batch shape changes keeps running. Trace caches,
  including `distributed.value_and_grad`, no longer raise
  `RetraceLimitError`; the class remains for existing handlers.
- `norm` computes `m * sqrt(sum((x / m)**2))` with `m = max|x|`, so it no
  longer overflows or underflows: the `float32` norm of `[1e20, 1e20]` is
  1.414e20 with gradient 0.707 instead of `inf` with gradient 0. Results and
  gradients can change in the last bits.
- `quabla.tree.flatten` treats NamedTuples as nodes (they were leaves) and
  accepts any mutually orderable dict keys, such as ints (they were
  rejected); dict entries are visited in sorted key order.
- Indexing accepts `None`, `...`, and strided slices such as `x[::2]` and
  `x[::-1]`, which used to be rejected.
- `solve` accepts stacks of matrices with leading batch axes on the CPU and
  CUDA, and `vmap` batches it (it used to reject a mapped `solve`).
- The `repr` of an eager `Tensor` shows its values NumPy-style and always
  names the dtype, for example `Tensor([1., 2.], dtype=float32)`; a
  `TraceTensor` repr adds its dtype.
- The package version has one source, `crates/quabla-python/Cargo.toml`;
  `pyproject.toml` reads it dynamically.
- CUDA runs `fori_loop` and `scan` bodies that are not purely elementwise
  (slices, concatenations, `cond`, array constants, broadcast operands in the
  VJP) as host-driven loops over per-node device programs instead of
  rejecting them, so adaptive `odeint` and reverse-mode `odeint` run on CUDA.
  Such loops cost a kernel launch sequence per iteration.

### Added

- Optimizers: `optim.AdamW` with decoupled weight decay; learning-rate
  schedules (`constant`, `exponential_decay`, `cosine_decay`,
  `warmup_cosine_decay`, `piecewise_constant`, or any callable of the step)
  for Adam, AdamW, SGD, and the CPU and device `Trainer`;
  `optim.clip_by_global_norm` and a `clip_norm=` option; and `optim.LBFGS`,
  a full-batch L-BFGS with a strong Wolfe line search for the usual
  "Adam, then L-BFGS" PINN schedule (Rosenbrock from (-1.2, 1) converges in
  38 iterations).
- Native elementwise and scan operations on CPU, CUDA, and MLX with forward,
  reverse, and second-order derivatives: `expm1`, `erf`, `atan2`,
  `stop_gradient`, and `cumsum(axis, reverse)`.
- Numerically stable compositions: `softmax`, `log_softmax`, `logsumexp`
  (shifted by `stop_gradient(max)`), two-pass `var` and `std`, `silu`,
  `gelu` (tanh approximation or exact `erf` form), `clip`, `sign`,
  `square`, and `reciprocal`.
- Shape helpers: `reshape(-1)` and varargs, `.T`, `squeeze`,
  `expand_dims`, `split`, `meshgrid`, `zeros_like`, `ones_like`,
  `full_like`, and NumPy-style 1-D operands for `quabla.matmul`.
- Pytrees: NamedTuples, dataclasses registered with
  `tree.register_dataclass`, and custom nodes registered with
  `tree.register`, in every transform, optimizer, and `Trainer`; plus
  `tree.leaves`, `tree.structure`, and `tree.flatten_with_path`.
- `quabla.random`: explicit keys (`key`, `split`, `fold_in`) with
  `uniform`, `normal`, `bernoulli`, and the `glorot_normal`,
  `glorot_uniform`, and `he_normal` initializers.
- `jit(static_argnames=...)`, keyword arguments to jitted functions, and
  keyword-only decorator forms of `jit`, `grad`, and `value_and_grad`.
- `quabla.ode.odeint`: fixed-step RK4, Heun, and Euler integration over a
  single loop region, and adaptive Dormand-Prince 5(4) (`method="dopri5"`,
  `rtol`, `atol`, `max_steps`) with PI step-size control run as a bounded
  loop, all differentiable with respect to the initial state, time span,
  and parameters.
- `quabla.while_loop` with a traced predicate on the CPU, CUDA, and MLX,
  with forward-mode derivatives; reverse mode and `vmap` raise and point to a
  bounded `fori_loop`, as in JAX.
- `quabla.linalg`: `solve`, `solve_triangular`, `cholesky`, `cho_solve`,
  `slogdet`, `det`, `inv`, `eigh` (cyclic Jacobi on the CPU, cuSOLVER
  `syevd` on CUDA), `qr` (Householder; cuSOLVER `geqrf`/`orgqr`), `svd`
  (one-sided Jacobi; cuSOLVER `gesvdj`), and `lstsq` (through `qr`), with
  derivatives of every order written without explicit inverses.
- `prod`, exact with zeros and differentiated without division, and a
  native `erfc`; exact `gelu` uses `erfc` so its negative tail keeps
  relative accuracy.
- `jit(..., device="cuda", precision="float64")` runs `float64` programs as
  native double on CUDA (cuBLAS `dgemm`, double cuSOLVER and NVRTC kernels),
  matching the CPU `float64` reference to about `1e-14`. The default keeps
  `float32` execution because consumer GPUs run `float64` much slower (an
  MLP step is about 9x slower on a GTX 1660 SUPER).
- `quabla.custom_vjp`, `quabla.custom_jvp`, and `quabla.checkpoint`
  (`remat`) with JAX's interfaces, under `jit`, `vmap`, and on every device.
- `quabla.__version__`, `quabla.save`/`quabla.load` for pytrees of arrays in
  a versioned format that is never unpickled, a `_quabla.pyi` type stub with
  `py.typed`, and a wheel workflow that builds CPU (Linux) and MLX (macOS)
  wheels as artifacts without publishing them.

## [0.2.3] - 2026-10-06

### Changed

- The CPU executor and eager tensors return IEEE 754 values for `log` of a
  non-positive value and for division by zero (`±inf`, `NaN`), as CUDA and
  MLX already did, instead of raising. A guard such as
  `where(x > 0, log(x), 0)` now works under CPU `jit`, which evaluates both
  branches. The legacy 2D `Matrix` API keeps its checked errors.
- Division derivatives no longer square the denominator: `d(l/r)` is
  `(dl - (l/r) dr) / r`, and the native Cholesky jets use the same rule.
  `float32` gradients with |denominator| below about 1e-19 or above 1e19 no
  longer underflow, overflow, or fail (`d(x/y)/dy` at `x = y = 1e-25` is
  `-1e25`, not an error or `-inf`). Division derivatives can change in the
  last bits.
- The CPU runs purely elementwise plans node by node instead of through a
  per-element interpreter: `jit(lambda x, y: x + y)` over 2^20 `float32`
  elements takes 19 ms instead of 76 ms, the same as eager. Results are
  unchanged.
- Traced `gather` and `scatter_add` lower to native IR nodes instead of one
  slice, or one padded add, per index, so a staged program and its gradient
  keep a constant node count. With 16000 indices into a 4000 x 4 array, jit
  `scatter_add` takes 0.22 ms instead of 513 ms on the CPU and 0.42 ms
  instead of 201 ms on Apple silicon, and jit `grad` of a gather loss 1.5 ms
  instead of 514 ms and 0.46 ms instead of 256 ms. On CUDA (GTX 1660 SUPER)
  with 4000 indices, the first call compiles in 22 ms instead of 320 s and a
  call takes 0.26 ms instead of 184 ms. Results, including gradients, JVPs,
  and HVPs, are bitwise unchanged on the CPU, CUDA, and Metal, except that a
  `-0.0` entry is no longer turned into `+0.0` by an added zero.

### Added

- `quabla.log1p`, `Tensor.log1p`, and `TraceTensor.log1p`: a native
  elementwise `ln(1 + x)` with derivative `1 / (1 + x)` that follows IEEE
  semantics instead of raising (`log1p(-1)` is `-inf`, `x < -1` gives
  `NaN`). It lowers to `log1pf` on CUDA and `log1p` on MLX.

### Fixed

- Device `Trainer`s (MLX and CUDA) accept parameters the loss does not
  depend on, such as an output bias that a second derivative removes, and
  leave them unchanged like the CPU `Trainer`; they used to fail with
  "... is not a plan input" or "CUDA plan has no input".
- Traced `softplus` adds `log1p(exp(-|x|))` instead of `log(1 + exp(-|x|))`,
  which rounded the correction away in `float32`: `jit(softplus)(-20)` now
  returns 2.06e-9 instead of 0. Eager `softplus` evaluates the same per-op
  rounded expression, so eager and CPU `jit` agree bitwise.
- `sigmoid` is `where(x > 0, 1 / (1 + z), z / (1 + z))` with
  `z = exp(-|x|)`. The textbook form overflowed `exp(-x)` for large negative
  `x`, so its `float32` gradient was `NaN` there on CPU and MLX. Results
  where the old form was finite change by at most one ulp; eager and CPU
  `jit` agree bitwise.
- `maximum`, `minimum`, `relu`, and the `max`/`min` reductions propagate
  `NaN` from any operand or position, like NumPy and JAX, eagerly and under
  `jit`; they used to drop it depending on the operand order. Results and
  gradient routing for `NaN`-free inputs, ties included, are unchanged.

## [0.2.2] - 2026-10-06

### Changed

- `float32` Cholesky JVPs, VJPs, and second derivatives use the native
  kernels instead of a scalar expansion whose graph grew as O(n^3); the CPU
  rounds every jet operation to `f32`. A `float32` Cholesky gradient at
  n = 512 takes 0.15 s on the CPU, 0.09 s on CUDA (GTX 1660 SUPER), and
  0.09 s on Apple silicon. Staged gradients, JVPs, and HVPs on the CPU and
  on Metal, and gradients on CUDA, are bitwise unchanged; forward-over-forward
  results, and CUDA JVPs and HVPs, can differ in the last bit.

## [0.2.1] - 2026-10-06

### Changed

- Native Cholesky derivative kernels on CUDA, and the Metal primal and
  derivative kernels, run one block or threadgroup of 256 threads per matrix
  instead of one thread. Results are bitwise identical to v0.2.0. A
  `float64` Cholesky gradient at n = 512 takes 0.08 s instead of 2.6 s on a
  GTX 1660 SUPER, and 0.09 s instead of 5.4 s on Apple silicon.

### Fixed

- `from quabla import *` binds deprecated and legacy names without emitting
  a `DeprecationWarning` for each, so it no longer fails under
  `-W error::DeprecationWarning` or uses up the once-per-name warning that
  explicit access emits.

## [0.2.0] - 2026-10-06

The JAX-style Python API described in `docs/api_v0_2_design.md` (slices S0
through S9), released as a source-only pre-release like v0.1.0. All v0.1 call
forms remain available; migrated names warn once as described below.

### Added

- **Devices and AOT.** Explicit CPU/CUDA/MLX `jit`, `cuda:N`, built-target
  `devices()`, `ShapeDtype` and `.lower().compile()` with ordered output
  programs; eager typed MLX/CUDA lowering checks and a once-per-function
  warning for float64 device execution.
- **Training and control flow.** Pure pytree `optim.Adam`/`SGD`, CPU and
  device Adam `optim.Trainer`, and `cond`/`fori_loop`/`scan` wrappers with
  explicit region operands and the existing backend limits.
- **Distributed.** Experimental single-node
  `distributed.value_and_grad` with equal axis-zero shards, replicated
  parameter gradients, bounded signature caching and explicit Sum/Mean.
- **Migration.** `quabla.legacy` preserves the 2D API without warnings;
  migrated top-level names warn once, legacy `grad`/`jit` forms still
  dispatch, and `quabla.Adam` aliases the new Adam with its old `step`.
- **Memory and kernels.** Host tensors store `float32` and `bool` in 4 and 1
  bytes per element instead of widening to `f64`; native `Cholesky` on CPU,
  CUDA, and Metal with first- and second-order AD for logical-`float64`
  graphs; `fori`/`scan` gradients on CPU and MLX (and eligible CUDA loops)
  keep about 2*sqrt(T) carries instead of a full tape; dense Jacobians are
  staged in bounded basis batches.
- **Packaging.** The Python package is a mixed Rust/Python project: a
  pure-Python `quabla` package over the compiled `quabla._quabla` extension.
- **Arrays and NumPy.** `quabla.array`/`asarray` from nested lists, scalars,
  and NumPy arrays; `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`;
  `Tensor.numpy()`, `tolist()`, `item()`, `__array__`, and the buffer
  protocol; module-level math functions such as `quabla.sin`; `-x` and
  `x ** n` on traced values.
- **Pow.** A differentiable elementwise `Pow` op on CPU, CUDA, and MLX,
  exposed as `quabla.power` and `x ** y` for float and tensor exponents.
- **Function transforms.** `grad`, `value_and_grad`, `jvp`, `vjp`,
  `jacobian`, `hessian`, `jit`, and `vmap` with `argnums`, `has_aux`,
  pytrees (`quabla.tree`), and trace-on-first-call caching. Transforms nest
  inside traced functions, eager arrays and closed-over tracers are captured
  automatically, and the canonical PINN form
  `vmap(grad(grad(u)), in_axes=(0, None))` works. New error classes
  `QuablaError`, `TracerError`, `RetraceLimitError`, and
  `UnsupportedOperationError`.

### Changed

- `solve` with a triangular coefficient matrix uses substitution instead of
  LU, and the legacy `tensor_hessian_scalar_fn`/`tensor_hvp_scalar_fn` use
  symbolic forward-over-reverse for finite `float64` graphs. Results can
  differ from v0.1.0 in the last bits, and such Hessians are not bitwise
  symmetric.
- Rust: `DynamicTensor::data()` returns `Cow<'_, [f64]>` instead of
  `&[f64]`. The Rust crate APIs are not covered by the compatibility policy.

### Fixed

- `jit(static_argnums=...)` distinguishes static values that compare equal,
  such as `1`, `True`, and `1.0`, or `0.0` and `-0.0`, instead of reusing a
  program traced for another value; a NaN static value no longer retraces on
  every call.
- Traced `cond`, `fori_loop`, and `scan` bodies may ignore operands, and
  `cond` branches may return constants, as in eager execution.
- `grad(f, [0, 1])` treats a list of ints as `argnums` instead of the v0.1
  input-spec form.
- The float64-on-device warning points at the caller's line.
- Square-root derivatives are NaN for negative inputs, including `-inf`, on
  every backend; MLX previously returned 0 and CPU/CUDA returned 0 or inf at
  `-inf`.
- Symbolic Hessians, HVPs, and zero gradients no longer turn into NaN when an
  input or the loss value is infinite or NaN.

## [0.1.0] - 2026-09-28

First public release: a research-grade, source-only pre-release published as a
git tag and GitHub Release, without prebuilt wheels. The project was developed
under the name Nabla and renamed to Quabla before this release; the Python
package, import name, crates, types (`Quabla*`), and environment variables
(`QUABLA_*`) all use the new name.

### Added

- **Tensor IR and dtypes.** A rank-N tensor IR with per-node dtypes
  `float64`, `float32`, and `bool`. Tensors of different float dtypes must be
  converted explicitly with `astype`; Python scalars are weakly typed and adopt
  the other operand's dtype. On the CPU, each `float32` operation is the `f64`
  result rounded to `f32`, which gives an `f32` reference for backend parity.
- **Automatic differentiation.** Runtime and symbolic JVP and VJP, dense
  Jacobians and Hessians, Hessian-vector products, and `vmap` composed with JVP,
  VJP, and HVP.
- **Operations.** Elementwise arithmetic and math (`tanh`, `exp`, `log`,
  `sqrt`, `sin`, `cos`, integer `powi`), `relu`, `abs`, `sigmoid`, `softplus`,
  matmul and a scoped `einsum` subset, multi-axis `sum`/`mean`/`max`/`min`
  reductions, L2 `norm`, contiguous-slice indexing, static-index `gather` and
  `scatter_add`, `solve`, `solve_triangular`, `cholesky`, `tril`/`triu`, and
  `where`.
- **Bool masks.** Comparisons (`greater`, `greater_equal`, `less`,
  `less_equal`, `equal`, `not_equal`, and the `<`, `<=`, `>`, `>=` operators),
  logical `&`, `|`, `~`, `isfinite`, `isnan`, and `any`/`all` reductions.
  `where` and `cond` accept bool predicates. `==` and `!=` keep Python identity
  semantics, and `.gt()` keeps returning a float mask.
- **Structured control flow.** `cond`, `fori_loop`, and `scan` regions with
  explicit captures, supporting JVP, VJP, and forward-over-reverse HVP. Traced
  Python branches are rejected instead of being specialized silently, and
  bounded batch JIT specialization caches plans per batch size.
- **Compiler.** A `Compiler` → `Program` → `compile(target)` → `Executable`
  facade in Rust and Python, with ordered multi-output programs in Rust. It
  includes scalar constant folding, dead-node pruning, common-subexpression
  elimination, layout canonicalization, buffer planning, elementwise fusion
  regions, a structured kernel IR, `lower_text()`, and a `stablehlo_text()`
  interoperability probe for a static `f64` subset.
- **CPU backend.** The default `f64` reference backend, which interprets frozen
  execution plans.
- **CUDA backend (Linux, `cuda` feature).** NVRTC-generated fused elementwise
  kernels, cuBLAS matmul, cuSOLVER `solve`, device-resident `fori`/`scan` kernels
  for a restricted body subset, device-predicate `cond`, retained device
  buffers, and device SGD/Adam optimizers. CUDA libraries are loaded at runtime,
  so building does not require a CUDA toolkit.
- **NCCL data parallelism (Linux, `cuda-nccl` feature).** Single-node data
  parallelism that shards axis-zero batches across explicit GPUs, all-reduces
  gradients according to a typed sharding plan, reuses NCCL communicators across
  calls, and recreates them after a failed call.
- **MLX backend (Apple silicon, `mlx` feature).** `f32` execution with
  multi-output value-and-gradient plans, device-resident Adam training, and
  `cond`/`fori`/`scan` regions. MLX evaluation is serialized across threads.
- **Python API.** A PyO3 extension exposing `Tensor`, `trace_tensor`, the
  `tensor_*_fn` transform helpers, `Compiler`, dtype objects
  (`quabla.float32`, `quabla.float64`, `quabla.bool_`), and stateless random
  keys with Glorot initialization. The earlier 2D `Matrix`/`trace` API remains
  available as a legacy interface.
- **Rust macros.** The `forward_diff!` and `forward_gradient!` procedural
  macros in `quabla-macros`, a restricted source-level forward-mode prototype.
- **Examples and validation.** Poisson and MLP PINN examples for the CPU, CUDA,
  and MLX backends, benchmarks, and two-GPU data-parallel parity and training
  validation scripts.
- **Project infrastructure.** Dual MIT/Apache-2.0 license files, a GitHub
  Actions workflow for the Linux development gates (fmt, ruff, clippy
  including a compile-only CUDA/NCCL check, `cargo test`, and the Python test
  matrix), and an on-demand macOS MLX check.

### Validated

- CPU, MLX, and CUDA backends agree within documented `f32` tolerances across
  the Rust and Python test suites. The MLX suites run on Apple silicon (M3), the
  CUDA suites on a GTX 1660 SUPER, and the data-parallel suites on two RTX 3090s.
- Two-GPU data-parallel training matches single-GPU and CPU references over
  200 steps (maximum relative loss difference 2.7e-7), and scaled runs up to
  65,536 rows and hidden width 512 also match. The steady-state collective
  median is 0.106 ms in the 256-row, width-32 configuration.

### Known Limitations

- There is no general machine-code JIT; CPU plans are interpreted.
- Shapes are static; there are no symbolic dimensions.
- CUDA loop bodies cannot contain matmul, reductions, or nested regions.
- `float16`, `bfloat16`, and integer dtypes are not available, and host storage
  is `f64`.
- MLX rejects `solve` because MLX 0.32.2 provides it only on a CPU stream.
- Data parallelism is limited to a single node, and parameter updates happen on
  the host.

See the README's Known Limitations section and `docs/jax_like_roadmap.md` for
details and planned work.

[Unreleased]: https://github.com/latteine1217/quabla/compare/v1.1.1...HEAD
[1.1.1]: https://github.com/latteine1217/quabla/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/latteine1217/quabla/compare/v1.0.3...v1.1.0
[1.0.3]: https://github.com/latteine1217/quabla/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/latteine1217/quabla/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/latteine1217/quabla/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/latteine1217/quabla/compare/v0.7.1...v1.0.0
[0.7.1]: https://github.com/latteine1217/quabla/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/latteine1217/quabla/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/latteine1217/quabla/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/latteine1217/quabla/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/latteine1217/quabla/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/latteine1217/quabla/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/latteine1217/quabla/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/latteine1217/quabla/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/latteine1217/quabla/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/latteine1217/quabla/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/latteine1217/quabla/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/latteine1217/quabla/releases/tag/v0.1.0
