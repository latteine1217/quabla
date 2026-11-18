# Quabla Documentation

Quabla provides differentiable arrays and function transforms for scientific
computing in Python, with a Rust runtime for CPU, CUDA, and Apple silicon.

## Start Here

1. [Install Quabla and compute a gradient](guide/01-getting-started.md).
2. Learn [arrays and dtypes](guide/02-arrays.md), then compose
   [function transforms](guide/03-transforms.md).
3. Work through the [PINN tutorial](guide/11-pinn-tutorial.md) to train a
   model constrained by a differential equation and boundary conditions.

The [user guide](guide/README.md) lists all chapters and reading paths.

## Find an Answer

| Need | Reference |
| --- | --- |
| Function signatures, numerical conventions, and limitations | [API reference](api.md) |
| GPU setup, precision, and device selection | [Devices and Compilation](guide/10-devices.md) |
| Tracing errors and performance problems | [Performance and debugging](guide/12-performance-debugging.md) |
| Measured comparisons with PyTorch and JAX | [Framework performance comparison](performance.md) |
| Runnable scripts and benchmarks | [Examples](https://github.com/latteine1217/quabla/blob/main/examples/README.md) |
| Changes between releases | [Changelog](https://github.com/latteine1217/quabla/blob/main/CHANGELOG.md) |
| Development setup and checks | [Contributing](https://github.com/latteine1217/quabla/blob/main/CONTRIBUTING.md) |

## Design and Development

- [Architecture](guide/13-architecture.md)
- [Roadmap and validation records](jax_like_roadmap.md)
- [v0.2 API design](api_v0_2_design.md)
- [Core design notes](design.md)

Source code and issue tracking are on [GitHub](https://github.com/latteine1217/quabla).
