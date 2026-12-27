# Contributing to Quabla

Thank you for your interest in Quabla. This guide covers what a change needs
before it can be reviewed.

## Scope and Status

For anything beyond a small fix, open an issue first to discuss the
approach.

From 1.0 the public Python API follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html):

- A name exported by `quabla` (its `__all__` and public submodules,
  `quabla.distributed` included) keeps its behaviour through 1.x. Minor
  releases may add names and arguments.
- A name to be removed first emits a `DeprecationWarning` for at least one
  minor release and is removed only in the next major release.
- The minimum supported Rust version (`rust-version` in `Cargo.toml`) is
  raised only in minor releases, and the CHANGELOG names the new version.
- Numerical results may change in the last bits between releases when an
  operation's evaluation order changes; such changes are listed in the
  CHANGELOG.

Where quabla's behaviour is ambiguous, it follows JAX (with
`jax_enable_x64`) and NumPy. It deviates only for a clear reason that the
other design serves the project better in the long term. When JAX and NumPy
disagree, or quabla deviates from them, the decision and its reason are
recorded in the reference semantics decision record of
[docs/jax_like_roadmap.md](docs/jax_like_roadmap.md); check ambiguous
behaviour by running both references rather than from memory.

v1.0 removed the v0.1 names that the v0.2 API design
([docs/api_v0_2_design.md](docs/api_v0_2_design.md), decision D14 and
section 5) had deprecated, together with `quabla.legacy`.

Backends, the tensor IR, execution plans, the private module
`quabla._quabla`, and the Rust crate APIs are not covered by this policy
and may change between releases.

## Building From Source

Follow [Installation From Source](README.md#installation-from-source) in the
README. It lists the prerequisites for the CPU, MLX, CUDA, and CUDA + NCCL
builds and the `maturin develop` command for each.

## Development Gates

Run these before opening a pull request:

```sh
cargo fmt --all --check
ruff check tests examples python
pyright                    # type check of python/quabla (pyrightconfig.json)
cargo clippy --workspace --all-targets -- -D warnings
# macOS:
cargo clippy --workspace --all-targets --features quabla-core/mlx -- -D warnings
# Linux:
cargo clippy --workspace --all-targets --features quabla-core/cuda-nccl \
  -- -D warnings
cargo test --workspace
cargo deny check           # dependency audit (deny.toml); cargo install cargo-deny

maturin develop --release              # add --features mlx or --features cuda
tests/python/run_suites.sh python        # every tests/python/test_*.py
actionlint                             # when a workflow changes (.yml, .yaml)
```

The repository ships [Claude Code](https://code.claude.com/docs/en/hooks)
hooks in `.claude/settings.json`. When a session ends a turn with code
changes, `.claude/hooks/check.sh` runs the gates above that cover the changed
files against a `.venv` holding maturin, and sends a failure back to the
session; after each edit, `.claude/hooks/post-edit.sh` formats the edited Rust
file (not the modules it declares) and lints an edited Python or workflow
file. The hooks skip the GPU suites, the MLX Rust tests, the CUDA clippy
check, and `cargo deny`; run those by hand when a change needs them. To turn
the hooks off for your clone, set `"disableAllHooks": true` in
`.claude/settings.local.json`, which git ignores.

The `quabla` package is a mixed Rust/Python project: the pure-Python
package lives in `python/quabla/`, and the compiled extension is its
private submodule `quabla._quabla`. `maturin develop` installs the package
in editable mode and writes the extension next to it as
`python/quabla/_quabla.*.so` (ignored by git), so edits to the Python files
take effect without a rebuild while Rust changes still need one. The first
`maturin develop` in an environment that holds a pre-0.2 build replaces
that build; if `quabla.__file__` does not point into `python/quabla/`
afterwards, run `python -m pip uninstall quabla` and build again.

`tests/python/test_program_size.py` is the performance gate CI can run
exactly: it fails when a representative program (the PINN gradient, loops,
solvers, `gather`, `norm`, and others) compiles to more nodes than
`tests/python/program_size_baseline.json` records, or when its size grows
with the data size. When a change grows a program on purpose, rewrite the
baseline with `QUABLA_UPDATE_PROGRAM_SIZE=1 python
tests/python/test_program_size.py` and say why in the commit message.

Wall time is gated before each release, on the machines that ship it
rather than in CI: `tests/perf/ab_training.py --baseline <last tag>
--device cpu` (and `--device cuda` on the CUDA host) builds the last release
and the candidate, runs resident PINN training on both interleaved in one
session, and fails when the candidate's median step time exceeds 1.10 times
the baseline's. Use `--runs 9` or more on a noisy host; the reported 95%
interval shows how much of a ratio is noise. It builds committed revisions,
not the working tree, and keeps its worktrees and builds under `--workdir`.

`tests/coverage.sh PYTHON` measures Rust and Python line coverage of the CPU
build (it needs `cargo-llvm-cov` and the `llvm-tools-preview` component);
`.github/workflows/coverage.yml` runs it on `main` and reports the totals in
the job summary, without a threshold.

NumPy is an optional runtime dependency: importing `quabla` never imports
it, and the tests that need it report `SKIP` without it. Install it
(`python -m pip install numpy`) to run them; CI does.

CI (`.github/workflows/ci.yml`) runs the Linux gates on every push to `main`
and every pull request. The macOS MLX check
(`.github/workflows/macos-mlx.yml`) runs on pull requests that touch the MLX
backend or the Cargo manifests, and on demand. The wheel build
(`.github/workflows/wheels.yml`) runs on version tags and on demand. It
builds the `quabla` and `quabla-mlx` distributions; a version tag then
publishes them to TestPyPI and PyPI, each upload waiting for approval in the
`testpypi` or `pypi` GitHub environment, and a manual run can publish to
TestPyPI only. To build and check a wheel locally, see
[Building Wheels](README.md#building-wheels) in the README.

The extension's type stub `python/quabla/_quabla.pyi` is maintained by hand.
When an extension class or function is added or renamed, update the stub;
`tests/python/test_packaging_api.py` fails while an exported name is
missing from it or a typed array method does not exist at run time. The
package version lives only in `crates/quabla-python/Cargo.toml`
(`pyproject.toml` declares it dynamic).

Each Python suite is a plain script built on the shared harness
`tests/python/_support.py`, and runs on its own with `python
tests/python/test_x.py`. Its runner calls the `test_*` functions in
definition order and prints one line per test: `PASS name`, `PASS name
(gate off: ...)` when part of the test was gated off, `SKIP name: reason`
when the test could not run, or `FAIL name` with the traceback; then a
summary line such as `test_api.py: 102 passed, 4 skipped, 0 failed`. The
script exits non-zero when any test failed. A new suite ends with
`run(globals())` and takes `raises`, `skip`, and the gate helpers from the
harness.

`tests/python/run_suites.sh PYTHON` runs every `tests/python/test_*.py`
with the given interpreter, so a new suite needs no list entry, and exits
non-zero when any suite failed. CI runs it on Python 3.10 to 3.14, the
versions the classifiers in `pyproject.toml` list, and the wheel build runs
it against every wheel it builds (`tests/python/check_wheels.sh`).

The robustness suites use fixed seeds and bounded case counts, with scalar
and Cartesian-coordinate oracles independent of the tensor evaluator. Failures
report their seed/case for replay. `test_robustness_api.py` puts stack-exhaustion
and nontermination regressions in subprocesses with timeouts; neither suite
catches `BaseException`, so a leaked PyO3 panic fails the run. The production
core and bindings also deny Clippy's `unwrap_used` and `panic` lints. Keep
internal assertions that protect unsafe invariants; validate user inputs before
they reach those assertions.

`crates/quabla-core/tests/architecture.rs` checks architecture rules over the
sources of every crate as part of `cargo test --workspace`. Three are hard
rules: the MLX and CUDA modules do not name each other, the front-end modules
(`autodiff`, `compiler`, `models`, `ode`, `optim`, `tensor`) do not name a
backend module, and `unsafe` appears only in the files listed in
`UNSAFE_ALLOWED`. Two are ratchets on existing debt: a source file stays under
its entry in `FILE_LINE_CEILINGS` (1500 lines for any file not listed), and
`TensorOp::` mentions outside the op module (`tensor_ir/op.rs` and the files
under `tensor_ir/op/`) stay under their entry in `TENSOR_OP_CEILINGS` (none
for a file not listed; `*_tests.rs` files are exempt). A ceiling may only go
down: when a change shrinks a file or moves dispatch into the op module, the
test fails until the entry is lowered to the new
value, so the gain cannot be spent again. Raising a ceiling or allowing
`unsafe` in a new file is a design decision to justify in the pull request.

PyO3 vector arguments use `safe_extract::vec` or `optional_vec` through
`from_py_with`; nested input specifications must use checked extraction too.
Do not delegate an untrusted length directly to PyO3's generic `Vec`
conversion or `Vec::with_capacity`. The extractor preserves the sequence
protocol, including finite unsized sequences, and returns allocation failures
as ordinary Python errors.

GPU runtime suites are opt-in through environment variables and need the
matching hardware, so CI does not run them. A gate is on exactly when its
variable is `1`; any other value, `0` included, leaves it off. The Python
suites (`enabled`, `require`, and `devices` in `tests/python/_support.py`)
and the Rust tests (`Gate` in `crates/quabla-core/tests/support/mod.rs`)
apply the same rule. A gated-off Python test reports `SKIP` with the
variable to set, and one whose gate is on for a build without that target
fails; a gated-off Rust test returns early and passes:

```sh
# MLX build on Apple silicon:
QUABLA_MLX_TEST=1 python tests/python/test_api.py
# CUDA build with an NVIDIA GPU:
QUABLA_CUDA_TEST=1 python tests/python/test_api.py
QUABLA_CUDA_TEST=1 cargo test -p quabla-core --features cuda
# Two CUDA GPUs and a loadable libnccl.so:
QUABLA_CUDA_NCCL_TEST=1 cargo test -p quabla-core --features cuda-nccl
```

The Rust MLX tests run whenever `quabla-core/mlx` is enabled on macOS
(`cargo test --workspace --features quabla-core/mlx`); a few of them also
need `QUABLA_MLX_TEST=1`. If a change touches a GPU backend and you do not
have the hardware, say so in the pull request.

## Commits and Pull Requests

- Write commit messages in the
  [Conventional Commits](https://www.conventionalcommits.org/) format, for
  example `fix: accept zero tangents for bool inputs in jvp`.
- Write code comments and documentation in English.
- In the pull request, state which gates you ran and on which hardware (OS,
  CPU or Apple silicon model, GPU model and driver/CUDA version). Name any
  gate you could not run.
- Keep a pull request to one logical change.

## License

Quabla is licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE)
or the [MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in Quabla by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.
