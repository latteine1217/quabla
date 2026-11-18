"""Custom differentiation rules: custom_vjp, custom_jvp, and checkpoint."""

import math

import quabla as qb

from _support import assert_close, devices, raises, run


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# -- custom_vjp ----------------------------------------------------------------


@qb.custom_vjp
def log1pexp(x):
    return qb.log(1.0 + qb.exp(x))


def log1pexp_fwd(x):
    return log1pexp(x), x


def log1pexp_bwd(x, g):
    return (g * (1.0 - 1.0 / (1.0 + qb.exp(x))),)


log1pexp.defvjp(log1pexp_fwd, log1pexp_bwd)


def test_custom_vjp_value_is_the_function_and_gradient_is_the_rule():
    x = qb.array([0.0, 10.0, 100.0, 1000.0])
    assert_close(log1pexp(x)[0:3], qb.log(1.0 + qb.exp(x))[0:3])

    def total(v):
        return qb.sum(log1pexp(v))

    expected = [sigmoid(value) for value in (0.0, 10.0, 100.0, 1000.0)]
    assert_close(qb.grad(total)(x), expected)
    # The naive gradient overflows to NaN at 1000; the rule does not.
    naive = qb.grad(lambda v: qb.sum(qb.log(1.0 + qb.exp(v))))(x).tolist()
    assert math.isnan(naive[3])
    value, gradient = qb.value_and_grad(total)(x)
    assert_close(gradient, expected)
    out, pullback = qb.vjp(log1pexp, x)
    (cotangent,) = pullback(qb.array([1.0, 2.0, 3.0, 4.0]))
    assert_close(cotangent, [w * s for w, s in zip([1.0, 2.0, 3.0, 4.0], expected)])
    assert_close(qb.jit(qb.grad(total))(x), expected)
    assert_close(qb.jacobian(log1pexp)(qb.array([0.0, 2.0])), [[0.5, 0.0], [0.0, sigmoid(2.0)]])


def test_custom_vjp_backward_is_differentiable():
    second = qb.grad(qb.grad(lambda v: log1pexp(v)))(qb.array(1.0)).item()
    assert abs(second - sigmoid(1.0) * (1.0 - sigmoid(1.0))) < 1e-12
    hessian = qb.hessian(lambda v: qb.sum(log1pexp(v)))(qb.array([0.0, 1.0]))
    assert_close(hessian, [[0.25, 0.0], [0.0, sigmoid(1.0) * (1.0 - sigmoid(1.0))]])


def test_custom_vjp_forward_mode_raises():
    raises(
        ValueError,
        qb.jvp,
        log1pexp,
        (qb.array(1.0),),
        (qb.array(1.0),),
        match="forward-mode differentiation",
    )
    # A call that does not depend on the primals does not need a forward rule.
    primal, tangent = qb.jvp(lambda x: x * log1pexp(qb.array(0.0)), (qb.array(2.0),), (1.0,))
    assert_close(tangent, math.log(2.0))


def identity(lo, hi, x):
    return x


def clip_fwd(lo, hi, x):
    return x, None


def clip_bwd(lo, hi, residuals, g):
    return (qb.minimum(qb.maximum(g, lo), hi),)


clip_gradient = qb.custom_vjp(identity, nondiff_argnums=(0, 1))
clip_gradient.defvjp(clip_fwd, clip_bwd)


def test_custom_vjp_clips_gradients_with_nondiff_arguments():
    def loss(x):
        return qb.sum(clip_gradient(-1.0, 1.0, x) * qb.array([5.0, -0.5, -3.0]))

    x = qb.array([1.0, 2.0, 3.0])
    assert_close(qb.grad(loss)(x), [1.0, -0.5, -1.0])
    assert_close(clip_gradient(-1.0, 1.0, x), x)


@qb.custom_vjp
def scaled_pair(params, scale):
    return {"sum": params["a"] * scale + params["b"], "product": params["a"] * params["b"]}


def scaled_pair_fwd(params, scale):
    return scaled_pair(params, scale), (params["a"], params["b"], scale)


def scaled_pair_bwd(residuals, cotangent):
    a, b, scale = residuals
    g_sum, g_product = cotangent["sum"], cotangent["product"]
    # Deliberately doubled, so the test sees the rule and not the derivative.
    return (
        {"a": 2.0 * (g_sum * scale + g_product * b), "b": 2.0 * (g_sum + g_product * a)},
        None,
    )


scaled_pair.defvjp(scaled_pair_fwd, scaled_pair_bwd)


def test_custom_rules_and_checkpoint_share_collision_safe_argument_names():
    def objective(p):
        return p["a"]["b"] + p["a/b"] + p["a/b#1"]

    params = {"a": {"b": qb.array(1.0)}, "a/b": qb.array(2.0), "a/b#1": qb.array(4.0)}
    reverse = qb.custom_vjp(objective)
    reverse.defvjp(
        lambda p: (objective(p), p),
        lambda residual, g: (qb.tree.map(lambda _: g, residual),),
    )
    forward = qb.custom_jvp(objective)

    @forward.defjvp
    def tangent(primals, tangents):
        return objective(primals[0]), objective(tangents[0])

    for function in (reverse, forward, qb.checkpoint(objective)):
        value, gradients = qb.jit(qb.value_and_grad(function))(params)
        assert_close(value, 7.0)
        for leaf in qb.tree.flatten(gradients)[0]:
            assert_close(leaf, 1.0)


def test_custom_vjp_takes_and_returns_pytrees():
    params = {"a": qb.array([1.0, 2.0]), "b": qb.array([3.0, -1.0])}
    scale = qb.array(0.5)

    def loss(params, scale):
        out = scaled_pair(params, scale)
        return qb.sum(out["sum"]) + qb.sum(out["product"])

    grads, scale_grad = qb.grad(loss, argnums=(0, 1))(params, scale)
    assert_close(grads["a"], [2.0 * (0.5 + 3.0), 2.0 * (0.5 - 1.0)])
    assert_close(grads["b"], [2.0 * (1.0 + 1.0), 2.0 * (1.0 + 2.0)])
    assert_close(scale_grad, 0.0)


def test_custom_vjp_under_vmap_and_jit():
    x = qb.array([0.0, 1.0, 1000.0])
    expected = [sigmoid(value) for value in (0.0, 1.0, 1000.0)]
    assert_close(qb.vmap(qb.grad(lambda v: log1pexp(v)))(x), expected)
    assert_close(qb.grad(lambda v: qb.sum(qb.vmap(log1pexp)(v)))(x), expected)
    # A shared (unmapped) operand receives the sum of the per-example cotangents.
    w = qb.array(2.0)
    shared = qb.grad(lambda w: qb.sum(qb.vmap(lambda v: log1pexp(v * w))(x)), argnums=0)(w)
    assert_close(shared, sum(v * sigmoid(2.0 * v) for v in (0.0, 1.0, 1000.0)))
    assert_close(qb.jit(qb.vmap(qb.grad(lambda v: log1pexp(v))))(x), expected)


def test_custom_vjp_rejects_closures_and_bad_rules():
    def outer(y):
        @qb.custom_vjp
        def closes(x):
            return x * y

        closes.defvjp(lambda x: (x * y, None), lambda r, g: (g,))
        return qb.sum(closes(qb.array([1.0])))

    raises(TypeError, qb.grad(outer), qb.array(2.0), match="closes over a traced value")

    @qb.custom_vjp
    def bad(x):
        return x * 2.0

    bad.defvjp(lambda x: (x * 2.0, None), lambda r, g: (g[0:1],))
    raises(TypeError, qb.grad(lambda x: qb.sum(bad(x))), qb.array([1.0, 2.0]), match="shape")
    undefined = qb.custom_vjp(lambda x: x)
    raises(AttributeError, undefined, qb.array(1.0))


# -- custom_jvp ----------------------------------------------------------------


@qb.custom_jvp
def sinc(x):
    # sin(0) / 0 is NaN but not selected; its derivative still poisons the
    # naive gradient at 0 through the unselected branch.
    return qb.where(qb.equal(x, 0.0), 1.0, qb.sin(x) / x)


@sinc.defjvp
def sinc_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    safe = qb.where(qb.equal(x, 0.0), 1.0, x)
    slope = qb.where(qb.equal(x, 0.0), 0.0, (safe * qb.cos(safe) - qb.sin(safe)) / (safe * safe))
    return sinc(x), t * slope


def test_custom_jvp_forward_and_reverse_use_the_rule():
    x = qb.array([0.0, 1.0])
    slope = math.cos(1.0) - math.sin(1.0)
    primal, tangent = qb.jvp(sinc, (x,), (qb.array([1.0, 2.0]),))
    assert_close(primal, [1.0, math.sin(1.0)])
    assert_close(tangent, [0.0, 2.0 * slope])
    assert_close(qb.grad(lambda v: qb.sum(sinc(v)))(x), [0.0, slope])
    assert_close(qb.jit(qb.grad(lambda v: qb.sum(sinc(v))))(x), [0.0, slope])
    assert_close(qb.jacobian(sinc)(x), [[0.0, 0.0], [0.0, slope]])
    # The rule replaces a gradient that is NaN at the removable singularity.
    naive = qb.grad(lambda v: qb.sum(sinc.fun(v)))(x).tolist()
    assert math.isnan(naive[0])


def log_domain_norm(x):
    # |x| through exp(log(.) / 2): the value at 0 is exp(-inf) = 0, but the
    # derivative of log there makes the naive gradient NaN.
    return qb.exp(0.5 * qb.log(qb.sum(x * x)))


safe_norm = qb.custom_jvp(log_domain_norm)


@safe_norm.defjvp
def safe_norm_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    norm = safe_norm(x)
    return norm, qb.sum(x * t) / qb.where(qb.equal(norm, 0.0), 1.0, norm)


def test_custom_jvp_fixes_a_nan_gradient_at_zero():
    zero = qb.array([0.0, 0.0])
    naive = qb.grad(log_domain_norm)(zero).tolist()
    assert all(math.isnan(value) for value in naive)
    assert_close(qb.grad(safe_norm)(zero), [0.0, 0.0])
    assert_close(qb.grad(safe_norm)(qb.array([3.0, 4.0])), [0.6, 0.8])
    # Second order differentiates the rule: the Hessian of |x| at (3, 4).
    hessian = qb.hessian(safe_norm)(qb.array([3.0, 4.0]))
    assert_close(hessian, [[16.0 / 125.0, -12.0 / 125.0], [-12.0 / 125.0, 9.0 / 125.0]])


def test_custom_jvp_with_nondiff_arguments_and_vmap():
    def power(n, x):
        return x**n

    power = qb.custom_jvp(power, nondiff_argnums=(0,))

    @power.defjvp
    def power_jvp(n, primals, tangents):
        (x,), (t,) = primals, tangents
        return power(n, x), 10.0 * n * x ** (n - 1) * t  # scaled to observe the rule

    x = qb.array([1.0, 2.0])
    assert_close(qb.vmap(qb.grad(lambda v: power(3, v)))(x), [30.0, 120.0])
    assert_close(qb.grad(lambda v: qb.sum(qb.vmap(lambda u: power(3, u))(v)))(x), [30.0, 120.0])


# -- checkpoint ----------------------------------------------------------------


def mlp(params, x, checkpointed):
    for w, b in params:
        layer = lambda h, w=w, b=b: qb.tanh(h @ w + b)  # noqa: E731
        x = qb.checkpoint(layer)(x) if checkpointed else layer(x)
    return qb.sum(x * x)


def mlp_params():
    params = []
    for layer in range(3):
        w = qb.array([[0.1 * (i + 2 * j + layer) - 0.4 for j in range(4)] for i in range(4)])
        b = qb.array([0.05 * (j - layer) for j in range(4)])
        params.append((w, b))
    return params


def test_checkpoint_gradients_match_the_unchecked_function():
    params = mlp_params()
    x = qb.array([[0.3, -0.2, 0.5, 0.1], [-0.4, 0.6, 0.2, -0.3]])
    plain = qb.grad(lambda p: mlp(p, x, False))(params)
    remat = qb.grad(lambda p: mlp(p, x, True))(params)
    for (w0, b0), (w1, b1) in zip(plain, remat):
        assert_close(w1, w0, 1e-14)
        assert_close(b1, b0, 1e-14)
    assert_close(mlp(params, x, True), mlp(params, x, False), 0.0)
    jitted = qb.jit(qb.grad(lambda p: mlp(p, x, True)))(params)
    for (w0, _), (w1, _) in zip(plain, jitted):
        assert_close(w1, w0, 1e-14)


def test_checkpoint_recomputes_in_the_backward_pass():
    params = mlp_params()
    x = qb.array([[0.3, -0.2, 0.5, 0.1]])

    def compiled_nodes(checkpointed):
        lowered = qb.jit(qb.grad(lambda p: mlp(p, x, checkpointed))).lower(params)
        return lowered.program.compile("cpu").node_count

    # Without the rule the backward pass reuses the forward tanh values; with
    # it, each layer is recomputed from its input, which plan CSE keeps.
    assert compiled_nodes(True) > compiled_nodes(False), (
        compiled_nodes(True),
        compiled_nodes(False),
    )


def test_checkpoint_higher_order_forward_mode_and_static_arguments():
    def f(x):
        return qb.sum(qb.sin(x) * qb.exp(x))

    g = qb.checkpoint(f)
    x = qb.array([0.3, -0.7])
    assert_close(qb.hessian(g)(x), qb.hessian(f)(x), 1e-13)
    assert_close(qb.jvp(g, (x,), (qb.array([1.0, 2.0]),))[1], qb.jvp(f, (x,), (qb.array([1.0, 2.0]),))[1])
    assert_close(qb.grad(qb.grad(lambda s: g(s * x)))(qb.array(1.0)), qb.grad(qb.grad(lambda s: f(s * x)))(qb.array(1.0)), 1e-13)

    def scaled(x, power):
        return qb.sum(x**power)

    h = qb.remat(scaled, static_argnums=1)
    assert_close(qb.grad(lambda v: h(v, 3))(x), [3.0 * 0.09, 3.0 * 0.49])


# -- custom rules inside control-flow bodies ------------------------------------


@qb.custom_jvp
def tripled(x):
    return qb.sin(x)


@tripled.defjvp
def tripled_jvp(primals, tangents):
    # Deliberately not the derivative of sin, so a test can tell the rule
    # from the derivative of the function.
    (x,), (t,) = primals, tangents
    return qb.sin(x), 3.0 * t


@qb.custom_vjp
def tripled_back(x):
    return qb.sin(x)


tripled_back.defvjp(lambda x: (qb.sin(x), x), lambda x, g: (3.0 * g,))


def custom_region_losses(rule, unroll):
    """Losses whose control-flow bodies call `rule`, by region kind; the
    `fori_loop` and `scan` bodies run as regions or unrolled."""

    def looped(x):
        return qb.fori_loop(
            0, 3, lambda i, c, x: 0.5 * c + rule(x * c), x, operands=(x,), unroll=unroll
        ).sum()

    def scanned(x):
        carry, outputs = qb.scan(
            lambda c, i, x: (0.5 * c + rule(x * c), rule(c)),
            x,
            length=3,
            operands=(x,),
            unroll=unroll,
        )
        return carry.sum() + outputs.sum()

    def branchy(x):
        return qb.cond(x.sum() > 0, lambda x: rule(x) * x, lambda x: x * x, x).sum()

    def nested(x):
        # A custom call inside a cond inside a fori_loop.
        def body(i, c, x):
            return qb.cond(c.sum() > 0, lambda c, x: rule(c * x), lambda c, x: c - x, c, x)

        return qb.fori_loop(0, 3, body, x, operands=(x,), unroll=unroll).sum()

    return {"fori": looped, "scan": scanned, "cond": branchy, "cond in fori": nested}


def test_custom_rules_inside_control_flow_bodies_use_the_rule():
    x = qb.array([0.3, 0.5])
    # Closed forms: each of 3 iterations adds rule(x), whose derivative is
    # the rule's 3, not cos(x).
    for rule in (tripled, tripled_back):

        def accumulate(x, rule=rule):
            return qb.fori_loop(0, 3, lambda i, c, x: c + rule(x), x, operands=(x,)).sum()

        assert_close(accumulate(x), qb.sum(x + 3.0 * qb.sin(x)), 1e-14)
        assert_close(qb.grad(accumulate)(x), [10.0, 10.0], 1e-14)
        assert_close(qb.jit(qb.grad(accumulate))(x), [10.0, 10.0], 1e-14)
    assert_close(qb.jvp(lambda x: qb.fori_loop(0, 3, lambda i, c, x: c + tripled(x), x, operands=(x,)), (x,), (qb.ones_like(x),))[1], [10.0, 10.0], 1e-14)
    # Regions match the unrolled loops, which apply the rule as top-level
    # calls do: reverse mode for both rules, forward mode for custom_jvp.
    for rule in (tripled, tripled_back):
        regions = custom_region_losses(rule, False)
        unrolled = custom_region_losses(rule, True)
        for kind, loss in regions.items():
            assert_close(loss(x), unrolled[kind](x), 1e-14)
            assert_close(qb.grad(loss)(x), qb.grad(unrolled[kind])(x), 1e-13)
            assert_close(qb.jit(qb.grad(loss))(x), qb.grad(unrolled[kind])(x), 1e-13)
            if rule is tripled:
                direction = qb.array([1.0, -2.0])
                assert_close(
                    qb.jvp(loss, (x,), (direction,))[1],
                    qb.jvp(unrolled[kind], (x,), (direction,))[1],
                    1e-13,
                )
            else:
                raises(
                    ValueError,
                    lambda loss=loss: qb.jvp(loss, (x,), (qb.ones_like(x),)),
                    match="defines only a reverse-mode rule",
                )


def test_custom_rules_in_loop_bodies_fix_a_nan_gradient():
    # The carry reaches 0, where the naive derivative of sin(x) / x is NaN;
    # sinc's rule keeps every derivative of the loop finite.
    def loss(w, rule):
        return qb.fori_loop(0, 4, lambda i, c, w: rule(c * w), w, operands=(w,)).sum()

    w = qb.array([0.0, 0.7])
    naive = qb.grad(lambda w: loss(w, sinc.fun))(w).tolist()
    assert math.isnan(naive[0])
    gradient = qb.grad(lambda w: loss(w, sinc))(w)
    unrolled = qb.grad(
        lambda w: qb.fori_loop(0, 4, lambda i, c, w: sinc(c * w), w, operands=(w,), unroll=True).sum()
    )(w)
    assert all(math.isfinite(value) for value in gradient.tolist())
    assert_close(gradient, unrolled, 1e-13)


def test_second_derivatives_of_loops_with_custom_rules():
    # Consistent rules (sinc's custom_jvp, a checkpointed body) give the
    # second derivatives of the unrolled loop and of finite differences.
    def loss(w, unroll):
        def body(i, c, w):
            return qb.checkpoint(lambda c, w: sinc(c * w) + 0.25 * c)(c, w)

        return qb.fori_loop(0, 3, body, w, operands=(w,), unroll=unroll).sum()

    w = qb.array([0.4, -0.9, 1.3])
    v = qb.array([0.5, 0.2, -1.0])
    hessian = qb.hessian(lambda w: loss(w, False))(w)
    assert_close(hessian, qb.hessian(lambda w: loss(w, True))(w), 1e-12)
    hvp = qb.jvp(qb.grad(lambda w: loss(w, False)), (w,), (v,))[1]
    assert_close(hvp, (hessian @ v.reshape([3, 1])).reshape([3]), 1e-12)
    # Central differences of the gradient.
    step = 1e-5
    gradient = qb.grad(lambda w: loss(w, False))
    difference = (gradient(w + step * v) - gradient(w - step * v)) / (2.0 * step)
    assert_close(hvp, difference, 1e-8)
    # Reverse over reverse (the VJP of the loop's VJP) gives the same.
    assert_close(qb.vjp(gradient, w)[1](v)[0], hvp, 1e-12)


def test_hessian_through_a_loop_needs_the_body_forward_mode():
    # Reverse mode over a loop's reverse pass differentiates the body in
    # forward mode, which a custom_vjp function without a forward-mode rule
    # does not have.
    def loss(x):
        return qb.fori_loop(0, 3, lambda i, c, x: 0.5 * c + tripled_back(x * c), x, operands=(x,)).sum()

    x = qb.array([0.3, 0.5])
    raises(ValueError, qb.hessian(loss), x, match="reverse mode over a loop's reverse pass")
    raises(ValueError, qb.hessian(loss), x, match="defines only a reverse-mode rule")


def test_vmap_of_loops_with_custom_rules_matches_per_example_calls():
    xs = qb.array([[0.3, 0.5], [1.1, -0.4], [-0.6, 0.2]])
    for rule in (tripled, tripled_back):
        for kind, loss in custom_region_losses(rule, False).items():
            for transform in (lambda f: f, qb.grad):
                batched = qb.vmap(transform(loss))(xs)
                for index in range(3):
                    assert_close(batched[index], transform(loss)(xs[index]), 1e-13)


def test_while_loop_bodies_apply_custom_jvp_rules():
    # Forward mode through a while_loop body uses the rule (3 per
    # iteration, not cos(x)); it used to differentiate the function.
    def grow(x, rule):
        return qb.while_loop(lambda c, x: c.sum() < 3.0, lambda c, x: c + rule(x), x, operands=(x,))

    x = qb.array([0.3, 0.5])
    trips = 0
    carry = x.tolist()
    while sum(carry) < 3.0:
        carry = [c + math.sin(value) for c, value in zip(carry, x.tolist())]
        trips += 1
    value, tangent = qb.jvp(lambda x: grow(x, tripled), (x,), (qb.ones_like(x),))
    assert_close(value, carry, 1e-14)
    assert_close(tangent, [1.0 + 3.0 * trips] * 2, 1e-14)
    raises(
        ValueError,
        lambda: qb.jvp(lambda x: grow(x, tripled_back), (x,), (qb.ones_like(x),)),
        match="defines only a reverse-mode rule",
    )


def test_custom_rules_on_devices_match_cpu():
    # float32, which every device runs (MLX has no float64).
    single = lambda tree: qb.tree.map(lambda a: a.astype(qb.float32), tree)  # noqa: E731
    params = single(mlp_params())
    x = qb.array([[0.3, -0.2, 0.5, 0.1]], dtype=qb.float32)
    functions = (
        qb.grad(lambda v: qb.sum(log1pexp(v))),
        qb.grad(lambda v: qb.sum(sinc(v))),
        qb.grad(lambda p: mlp(p, x, True)),
    )
    arguments = single((qb.array([0.0, 1.0, 50.0]), qb.array([0.0, 1.0]), params))
    for device in devices():
        for function, argument in zip(functions, arguments):
            expected = qb.tree.leaves(qb.jit(function)(argument))
            actual = qb.tree.leaves(qb.jit(function, device=device)(argument))
            for got, want in zip(actual, expected):
                assert_close(got, want, 1e-5)



def test_custom_rules_inside_control_flow_on_devices_match_cpu():
    precisions = {"mlx": (None,), "cuda": (None, "float64")}
    runs = [(device, precision) for device in devices(*precisions) for precision in precisions[device]]
    for device, precision in runs:
        dtype = qb.float64 if precision == "float64" else qb.float32
        tolerance = 1e-11 if precision == "float64" else 2e-5
        options = {"device": device}
        if precision is not None:
            options["precision"] = precision
        x = qb.array([0.3, 0.5], dtype=dtype)
        xs = qb.array([[0.3, 0.5], [1.1, -0.4]], dtype=dtype)
        direction = qb.array([1.0, -2.0], dtype=dtype)
        functions = []
        for rule in (tripled, tripled_back):
            for loss in custom_region_losses(rule, False).values():
                functions.append((loss, x))
                functions.append((qb.grad(loss), x))
                functions.append((qb.vmap(qb.grad(loss)), xs))
                if rule is tripled:
                    functions.append((lambda x, loss=loss: qb.jvp(loss, (x,), (direction,)), x))
                    functions.append((qb.hessian(loss), x))
        for function, argument in functions:
            expected = qb.tree.leaves(qb.jit(function)(argument))
            actual = qb.tree.leaves(qb.jit(function, **options)(argument))
            for got, want in zip(actual, expected):
                assert got.dtype == want.dtype
                scale = max([1.0] + [abs(value) for value in want.to_flat_list()])
                assert_close(got, want, tolerance * scale)


# Rules whose derivative graphs hold an infinite constant: a clip at an
# infinite bound changes no finite value, but no device kernel can spell the
# bound. A loop compiles such a rule's graph only into the derivative plans it
# builds from its body, never into the body itself.
@qb.custom_jvp
def clipped(x):
    return qb.sin(x)


@clipped.defjvp
def clipped_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return qb.sin(x), qb.minimum(qb.cos(x) * t, math.inf)


@qb.custom_vjp
def clipped_back(x):
    return qb.sin(x)


clipped_back.defvjp(
    lambda x: (qb.sin(x), x), lambda x, g: (qb.minimum(qb.cos(x) * g, math.inf),)
)


def test_devices_reject_unsupported_loop_derivatives_at_compile_time():
    # Device validation used to check a loop's body but not the derivative
    # plans the loop runs, so these compiled and then failed: MLX in the
    # middle of the run, after the forward pass, and CUDA while compiling
    # the host-driven loop's region programs, with a generic error. Both
    # now raise UnsupportedOperationError when the function compiles.
    x = qb.array([0.3, 0.5], dtype=qb.float32)
    direction = qb.array([1.0, -2.0], dtype=qb.float32)
    functions = []
    for rule in (clipped, clipped_back):
        losses = custom_region_losses(rule, False)
        for kind in ("fori", "scan", "cond in fori"):
            functions.append((losses[kind], qb.grad(losses[kind])))
    losses = custom_region_losses(clipped, False)
    for kind in ("fori", "cond in fori"):
        loss = losses[kind]
        functions.append((loss, lambda x, loss=loss: qb.jvp(loss, (x,), (direction,))))
    for device in devices():
        for loss, derivative in functions:
            # The body runs on the device; the CPU runs the derivative.
            assert_close(qb.jit(loss, device=device)(x), qb.jit(loss)(x), 2e-5)
            for leaf in qb.tree.leaves(qb.jit(derivative)(x)):
                assert all(math.isfinite(value) for value in leaf.to_flat_list())
            lowered = qb.jit(derivative, device=device).lower(x)
            error = raises(qb.UnsupportedOperationError, lowered.compile, match="non-finite")
            assert (error.op, error.device) == ("constant", device), (error.op, error.device)
            assert "derived from its body" in str(error), str(error)


def test_mlx_reports_a_missing_loop_forward_rule_at_compile_time():
    # Forward mode through a loop whose body calls a custom_vjp function has
    # no rule to apply; the CPU reports it when the loop runs, MLX (like
    # CUDA) now when the function compiles.
    x = qb.array([0.3, 0.5], dtype=qb.float32)
    loss = custom_region_losses(tripled_back, False)["fori"]
    function = qb.jit(lambda x: qb.jvp(loss, (x,), (qb.ones_like(x),)), device=devices("mlx")[0])
    raises(
        qb.UnsupportedOperationError,
        function.lower(x).compile,
        match="defines only a reverse-mode rule",
    )


@qb.custom_vjp
def rounded_back(x):
    return qb.sin(x)


# The backward rule rounds the cotangent through float32.
rounded_back.defvjp(
    lambda x: (qb.sin(x), x),
    lambda x, g: ((qb.cos(x) * g).astype(qb.float32).astype(qb.float64),),
)


def test_cuda_float64_rejects_float32_nodes_in_loop_derivatives():
    # precision="float64" refuses float32 nodes, which it would run in
    # double. It used to check only a loop's body, so a float32 node of a
    # rule applied in the loop's derivative ran in double and silently
    # skipped the rounding the CPU applies.
    device = devices("cuda")[0]
    x = qb.array([0.3, 0.5], dtype=qb.float64)
    loss = custom_region_losses(rounded_back, False)["fori"]
    assert_close(
        qb.jit(loss, device=device, precision="float64")(x), qb.jit(loss)(x), 1e-12
    )
    lowered = qb.jit(qb.grad(loss), device=device, precision="float64").lower(x)
    error = raises(qb.UnsupportedOperationError, lowered.compile, match="float32 node")
    assert error.op == "float32", error.op
    assert "derived from its body" in str(error), str(error)
    # The default precision rejects them the same way: a float64 program is
    # never run in float32.
    lowered = qb.jit(qb.grad(loss), device=device).lower(x)
    error = raises(qb.UnsupportedOperationError, lowered.compile, match="float32 node")
    assert error.op == "float32", error.op


if __name__ == "__main__":
    run(globals())
