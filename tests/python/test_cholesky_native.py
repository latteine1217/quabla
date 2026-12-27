"""Staged native Cholesky contracts and derivative composition regressions."""

import math

import quabla as qb

from _support import raises, require, run


def reference_cholesky(matrix):
    """The staged lower-triangle recurrence, including scalar rounding, with
    JAX's failure rule: a pivot that is not positive makes the lower triangle
    NaN, in the factor and in its derivatives. `where(ok, l, l + l * c)` with
    the constant `c = where(ok, 0, nan)` leaves a matrix that factors with
    the value and derivatives of `l`."""
    n = matrix.shape[0]
    rows = []
    for row in range(n):
        current = []
        for column in range(n):
            if column > row:
                current.append(qb.asarray(0.0, dtype=matrix.dtype))
                continue
            reduced = matrix[row, column]
            for inner in range(column):
                other = current[inner] if row == column else rows[column][inner]
                reduced = reduced - current[inner] * other
            value = reduced.sqrt() if row == column else reduced / rows[column][column]
            current.append(value)
        rows.append(current)
    positive = rows[0][0] > 0.0
    for index in range(1, n):
        positive = positive.logical_and(rows[index][index] > 0.0)
    coefficient = qb.stop_gradient(qb.where(positive, 0.0, math.nan))
    rows = [
        [
            qb.where(positive, value, value + value * coefficient) if column <= row else value
            for column, value in enumerate(values)
        ]
        for row, values in enumerate(rows)
    ]
    return qb.concat(
        [
            qb.concat([value.reshape([1]) for value in row], 0).reshape([1, n])
            for row in rows
        ],
        0,
    )


def assert_close(actual, expected, tolerance=1e-12):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    for value, reference in zip(actual.to_flat_list(), expected.to_flat_list()):
        assert (
            value == reference
            or math.isnan(value)
            and math.isnan(reference)
            or math.isclose(value, reference, rel_tol=tolerance, abs_tol=tolerance)
        ), (value, reference)


def test_native_cholesky_primal_shapes_and_staged_validation():
    for dtype in (qb.float64, qb.float32):
        for values in (
            [[4.0, 2.0], [2.0, 5.0]],
            [[4.0, 99.0], [2.0, 5.0]],
            [[0.0]],
            [[-1.0]],
            [[math.nan]],
        ):
            matrix = qb.asarray(values, dtype=dtype)
            assert_close(
                qb.jit(qb.cholesky)(matrix), qb.jit(reference_cholesky)(matrix)
            )
        lowered = qb.jit(qb.cholesky).lower(
            qb.asarray([[4.0, 2.0], [2.0, 5.0]], dtype=dtype)
        )
        assert "cholesky(" in lowered.as_text()
        assert lowered.program.compile().node_count == 2


def test_native_cholesky_complete_derivative_composition():
    for dtype in (qb.float64, qb.float32):
        first = qb.asarray([[4.0, 2.0], [2.0, 5.0]], dtype=dtype)
        second = qb.asarray([[3.0, -19.0], [0.5, 2.0]], dtype=dtype)
        batch = qb.stack([first, second])

        def loss(matrix):
            return qb.cholesky(matrix).sum()

        def reference_loss(matrix):
            return reference_cholesky(matrix).sum()

        tolerance = 1e-12 if dtype == qb.float64 else 1e-5
        for transform, reference in (
            (qb.vmap(qb.cholesky), qb.vmap(reference_cholesky)),
            (qb.vmap(qb.grad(loss)), qb.vmap(qb.grad(reference_loss))),
        ):
            assert_close(transform(batch), reference(batch), tolerance)
            assert_close(qb.jit(transform)(batch), qb.jit(reference)(batch), tolerance)
        for transform, reference in (
            (qb.jacobian(qb.cholesky), qb.jacobian(reference_cholesky)),
            (qb.hessian(loss), qb.hessian(reference_loss)),
        ):
            assert_close(transform(first), reference(first), tolerance)
            assert_close(qb.jit(transform)(first), qb.jit(reference)(first), tolerance)
        direction = qb.asarray([[0.17, 0.29], [-0.13, 0.31]], dtype=dtype)
        _, actual = qb.jvp(qb.cholesky, (first,), (direction,))
        _, expected = qb.jvp(reference_cholesky, (first,), (direction,))
        assert_close(actual, expected, tolerance)


def assert_failed_factor(factor):
    """JAX's result for a matrix that is not positive definite: NaN on and
    below the diagonal, 0 above it."""
    n = factor.shape[-1]
    for row, values in enumerate(factor.tolist()):
        for column, value in enumerate(values):
            if column <= row:
                assert math.isnan(value), (row, column, value)
            else:
                assert value == 0.0 and math.copysign(1.0, value) == 1.0, (row, column, value)
    assert len(factor.tolist()) == n


def check_failure_rule(device=None):
    indefinite = [[1.0, 2.0], [2.0, 1.0]]
    for dtype in (qb.float64, qb.float32):
        if device is not None and dtype == qb.float64:
            continue
        factor = qb.jit(qb.linalg.cholesky, device=device)(qb.asarray(indefinite, dtype=dtype))
        assert_failed_factor(factor)
        # Each matrix of a batch fails alone: the positive-definite one keeps
        # its exact factor [[2, 0], [1, 2]].
        batch = qb.asarray([[[4.0, 2.0], [2.0, 5.0]], indefinite], dtype=dtype)
        factors = qb.jit(qb.linalg.cholesky, device=device)(batch)
        assert factors[0].tolist() == [[2.0, 0.0], [1.0, 2.0]], factors[0].tolist()
        assert_failed_factor(factors[1])
        # A zero pivot fails too (LAPACK `potrf` requires a positive pivot).
        assert_failed_factor(qb.jit(qb.linalg.cholesky, device=device)(qb.zeros([3, 3], dtype=dtype)))
        # The derivatives follow: JAX's JVP of the failed matrix along
        # [[1, 0], [0, 0]] is [[nan, 0], [nan, nan]], and the gradient is NaN
        # on the lower triangle (the upper one is never read).
        direction = qb.asarray([[[0.5, 0.0], [0.25, 1.0]], [[1.0, 0.0], [0.0, 0.0]]], dtype=dtype)
        tangent = qb.jit(lambda m, d: qb.jvp(qb.linalg.cholesky, (m,), (d,))[1], device=device)(batch, direction)
        assert all(math.isfinite(value) for value in tangent[0].to_flat_list()), tangent[0].tolist()
        assert_failed_factor(tangent[1])
        gradient = qb.jit(qb.grad(lambda m: qb.linalg.cholesky(m).sum()), device=device)(batch)
        assert all(math.isfinite(value) for value in gradient[0].to_flat_list()), gradient[0].tolist()
        assert_failed_factor(gradient[1])


def test_cholesky_failure_returns_nan_lower_triangle_under_jit():
    check_failure_rule()
    # Eager keeps raising: it has the values, so it fails fast.
    for values in ([[1.0, 2.0], [2.0, 1.0]], [[[4.0, 2.0], [2.0, 5.0]], [[1.0, 2.0], [2.0, 1.0]]]):
        raises(ValueError, qb.linalg.cholesky, qb.asarray(values), match="positive-definite")


def test_cholesky_failure_returns_nan_lower_triangle_on_mlx():
    require("mlx")
    check_failure_rule("mlx")


if __name__ == "__main__":
    run(globals())
