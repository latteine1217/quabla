//! Architecture rules for the workspace sources, checked as ordinary tests so
//! that `cargo test --workspace` enforces them without a separate gate.
//!
//! Two kinds of rule live here. Hard rules hold today and must keep holding:
//! the MLX and CUDA backends stay independent, the front-end modules do not
//! reach into a backend module, and `unsafe` stays in a reviewed set of files.
//! Ratchet rules record today's size of a known debt (file length, and
//! `TensorOp` dispatch outside the `tensor_ir/op` module) as a ceiling that may only
//! go down: a change that shrinks the debt should lower the ceiling here.
//!
//! The checks scan source text, not types. Lines whose first token is a
//! comment are skipped so prose about CUDA or MLX does not count, which makes
//! the counts close approximations rather than exact metrics.

use std::fs;
use std::path::{Path, PathBuf};

/// Line ceiling for a source file not listed in `FILE_LINE_CEILINGS`.
const NEW_FILE_LINE_LIMIT: usize = 1500;

/// Files that already exceed `NEW_FILE_LINE_LIMIT`, with their length when
/// the rule was introduced. Lower an entry when its file shrinks, and remove
/// it once the file fits under the general limit.
const FILE_LINE_CEILINGS: &[(&str, usize)] = &[
    ("quabla-core/src/tensor_ir.rs", 14315),
    ("quabla-core/src/tensor_ir/cuda.rs", 10174),
    ("quabla-python/src/tensor_trace.rs", 5707),
    ("quabla-python/src/tensor.rs", 3340),
    ("quabla-core/src/tensor_ir/mlx.rs", 2657),
    ("quabla-core/src/tensor_ir/cuda_host_loop.rs", 2173),
    ("quabla-core/src/tensor_ir/fusion.rs", 2075),
];

/// Ceilings on `TensorOp::` mentions outside the op module, `tensor_ir/op.rs`
/// and its `tensor_ir/op/` submodules (ADR 0001: per-op answers belong in the
/// op module). A file not listed must have none; `*_tests.rs` files are
/// exempt because tests build programs by hand.
const TENSOR_OP_CEILINGS: &[(&str, usize)] = &[
    ("quabla-core/src/tensor_ir.rs", 321),
    ("quabla-core/src/tensor_ir/cuda.rs", 270),
    ("quabla-core/src/tensor_ir/cuda_host_loop.rs", 59),
    ("quabla-core/src/tensor_ir/mlx.rs", 49),
    ("quabla-core/src/tensor_ir/fusion.rs", 35),
    ("quabla-core/src/tensor_ir/region_batching.rs", 14),
    ("quabla-core/src/tensor_ir/custom.rs", 6),
    ("quabla-core/src/tensor_ir/extremum.rs", 1),
    ("quabla-core/src/tensor_ir/elementwise.rs", 2),
    ("quabla-core/src/tensor_ir/region.rs", 1),
];

/// Files allowed to contain `unsafe`: FFI to CUDA, MLX, and Python, plus the
/// fused CPU kernels. Adding a file here is a design decision for review.
const UNSAFE_ALLOWED: &[&str] = &[
    "quabla-core/src/lib.rs",
    "quabla-core/src/tensor_ir/cuda.rs",
    "quabla-core/src/tensor_ir/cuda_decompositions.rs",
    "quabla-core/src/tensor_ir/cuda_host_loop.rs",
    "quabla-core/src/tensor_ir/cuda_optimizer.rs",
    "quabla-core/src/tensor_ir/cuda_real.rs",
    "quabla-core/src/tensor_ir/fusion.rs",
    "quabla-core/src/tensor_ir/mlx_cholesky.rs",
    "quabla-core/src/tensor_ir/mlx_linalg.rs",
    "quabla-core/src/tensor_ir/mlx_scatter.rs",
    "quabla-python/src/interop.rs",
    "quabla-python/src/lib.rs",
    "quabla-python/src/safe_extract.rs",
    "quabla-python/src/tensor.rs",
];

/// Backend-independent modules of `quabla-core`; they reach a backend only
/// through the `tensor_ir` dispatch layer, never through its modules.
const FRONT_END_MODULES: &[&str] = &[
    "quabla-core/src/autodiff.rs",
    "quabla-core/src/compiler.rs",
    "quabla-core/src/models.rs",
    "quabla-core/src/ode.rs",
    "quabla-core/src/optim.rs",
    "quabla-core/src/tensor.rs",
];

struct Source {
    /// Path relative to `crates/`, with `/` separators.
    name: String,
    text: String,
}

impl Source {
    /// Non-comment lines with their 1-based line numbers.
    fn code_lines(&self) -> impl Iterator<Item = (usize, &str)> {
        self.text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim_start().starts_with("//"))
            .map(|(index, line)| (index + 1, line))
    }

    fn file_stem(&self) -> &str {
        Path::new(&self.name)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default()
    }
}

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("quabla-core lives in crates/")
        .to_path_buf()
}

/// Every `.rs` file under `crates/*/src`.
fn workspace_sources() -> Vec<Source> {
    let root = crates_dir();
    let mut pending: Vec<PathBuf> = fs::read_dir(&root)
        .expect("read crates/")
        .map(|entry| entry.expect("crates/ entry").path().join("src"))
        .filter(|path| path.is_dir())
        .collect();
    let mut sources = Vec::new();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read source directory") {
            let path = entry.expect("source entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let name = path
                    .strip_prefix(&root)
                    .expect("source under crates/")
                    .to_string_lossy()
                    .replace('\\', "/");
                let text = fs::read_to_string(&path).expect("read source file");
                sources.push(Source { name, text });
            }
        }
    }
    sources.sort_by(|a, b| a.name.cmp(&b.name));
    assert!(
        sources
            .iter()
            .any(|s| s.name == "quabla-core/src/tensor_ir.rs"),
        "source scan found no tensor_ir.rs; the crate layout changed"
    );
    sources
}

/// Whether `line` names the module `module` as a path segment (`cuda::`),
/// so identifiers such as `CudaKernel` or `mlx_sys::` do not match. A `use`
/// line also matches the module as a whole word, which catches an imported
/// module (`use super::mlx as other;`, `use super::{cuda, region};`); an
/// import group split over several lines is not seen.
fn names_module(line: &str, module: &str) -> bool {
    let code = line.trim_start();
    let is_use = code.starts_with("use ") || (code.starts_with("pub") && code.contains(" use "));
    if is_use {
        return code
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| word == module);
    }
    let needle = format!("{module}::");
    line.match_indices(&needle).any(|(at, _)| {
        line[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
    })
}

fn ceiling(table: &[(&str, usize)], name: &str) -> Option<usize> {
    table
        .iter()
        .find(|(file, _)| *file == name)
        .map(|(_, limit)| *limit)
}

/// Fails with every violation listed, one per line.
fn report(rule: &str, fix: &str, violations: Vec<String>) {
    assert!(
        violations.is_empty(),
        "architecture rule `{rule}` violated:\n  {}\n{fix}",
        violations.join("\n  ")
    );
}

/// Asks for a lower ceiling when a ratchet entry has room or no file left.
fn report_stale(table_name: &str, stale: Vec<String>) {
    report(
        &format!("{table_name} has slack"),
        &format!("Lower or remove these entries in {table_name} in tests/architecture.rs."),
        stale,
    );
}

#[test]
fn names_module_sees_paths_and_imported_modules_only() {
    for line in [
        "let plan = mlx::compile(ir);",
        "use super::mlx as other;",
        "use super::{mlx, region};",
        "pub(crate) use super::mlx;",
    ] {
        assert!(names_module(line, "mlx"), "{line}");
    }
    for line in [
        "let kernel = MlxKernel::new();",
        "use mlx_sys::mlx_array;",
        "let name = \"mlx_backend\";",
        "use super::region;",
    ] {
        assert!(!names_module(line, "mlx"), "{line}");
    }
}

#[test]
fn backends_do_not_reference_each_other() {
    let mut violations = Vec::new();
    for source in workspace_sources() {
        let stem = source.file_stem();
        let other = if stem.starts_with("mlx") {
            "cuda"
        } else if stem.starts_with("cuda") {
            "mlx"
        } else {
            continue;
        };
        for (line_no, line) in source.code_lines() {
            if names_module(line, other) {
                violations.push(format!("{}:{line_no}: {}", source.name, line.trim()));
            }
        }
    }
    report(
        "backend isolation",
        "MLX and CUDA modules must not use each other. Move the shared logic \
         into a backend-neutral tensor_ir module.",
        violations,
    );
}

#[test]
fn front_end_modules_do_not_reach_into_backends() {
    let mut violations = Vec::new();
    for source in workspace_sources() {
        if !FRONT_END_MODULES.contains(&source.name.as_str()) {
            continue;
        }
        for (line_no, line) in source.code_lines() {
            if names_module(line, "cuda") || names_module(line, "mlx") {
                violations.push(format!("{}:{line_no}: {}", source.name, line.trim()));
            }
        }
    }
    report(
        "front-end layering",
        "Front-end modules reach a backend only through the tensor_ir dispatch \
         API. Expose what is needed there instead of naming a backend module.",
        violations,
    );
}

#[test]
fn unsafe_stays_in_allowed_files() {
    let mut violations = Vec::new();
    for source in workspace_sources() {
        if UNSAFE_ALLOWED.contains(&source.name.as_str()) {
            continue;
        }
        for (line_no, line) in source.code_lines() {
            let mentions_unsafe = line
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .any(|word| word == "unsafe");
            if mentions_unsafe {
                violations.push(format!("{}:{line_no}: {}", source.name, line.trim()));
            }
        }
    }
    report(
        "unsafe confinement",
        "Keep unsafe code in the FFI and kernel files listed in UNSAFE_ALLOWED. \
         If a new file truly needs it, add the file there for review.",
        violations,
    );
}

#[test]
fn source_files_stay_under_line_ceilings() {
    let sources = workspace_sources();
    let mut violations = Vec::new();
    for source in &sources {
        let lines = source.text.lines().count();
        let limit = ceiling(FILE_LINE_CEILINGS, &source.name).unwrap_or(NEW_FILE_LINE_LIMIT);
        if lines > limit {
            violations.push(format!("{}: {lines} lines > ceiling {limit}", source.name));
        }
    }
    report(
        "file size ratchet",
        "Split the new code into its own module instead of growing the file.",
        violations,
    );

    let stale = FILE_LINE_CEILINGS
        .iter()
        .filter_map(|(file, limit)| {
            let lines = sources
                .iter()
                .find(|s| s.name == *file)
                .map(|s| s.text.lines().count());
            match lines {
                None => Some(format!("{file}: file no longer exists")),
                Some(n) if n < *limit => Some(format!("{file}: {n} lines < ceiling {limit}")),
                Some(_) => None,
            }
        })
        .collect();
    report_stale("FILE_LINE_CEILINGS", stale);
}

#[test]
fn tensor_op_dispatch_stays_under_ceilings() {
    let sources = workspace_sources();
    let count = |source: &Source| {
        source
            .code_lines()
            .map(|(_, line)| line.matches("TensorOp::").count())
            .sum::<usize>()
    };
    let mut violations = Vec::new();
    for source in &sources {
        let op_module =
            source.name.ends_with("tensor_ir/op.rs") || source.name.contains("tensor_ir/op/");
        if op_module || source.file_stem().ends_with("_tests") {
            continue;
        }
        let found = count(source);
        let limit = ceiling(TENSOR_OP_CEILINGS, &source.name).unwrap_or(0);
        if found > limit {
            violations.push(format!(
                "{}: {found} TensorOp:: > ceiling {limit}",
                source.name
            ));
        }
    }
    report(
        "TensorOp dispatch ratchet",
        "Give the op its answer in tensor_ir/op.rs and call that instead of \
         matching on TensorOp variants here.",
        violations,
    );

    let stale = TENSOR_OP_CEILINGS
        .iter()
        .filter_map(
            |(file, limit)| match sources.iter().find(|s| s.name == *file).map(count) {
                None => Some(format!("{file}: file no longer exists")),
                Some(n) if n < *limit => Some(format!("{file}: {n} TensorOp:: < ceiling {limit}")),
                Some(_) => None,
            },
        )
        .collect();
    report_stale("TENSOR_OP_CEILINGS", stale);
}
