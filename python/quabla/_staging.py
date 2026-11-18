"""Trace staging owns argument names, bindings, captures, and result layout.

Transform algorithms and caches live in _transforms. Device, distributed and
custom-rule adapters retain their own restrictions; they share this module's
call bookkeeping rather than independently rebuilding it.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import weakref

from ._array import asarray
from ._errors import UnsupportedOperationError
from ._quabla import Tensor, TensorTraceGraph, TraceTensor
from .random import Key
from .tree import _LEAF, _flatten, _leaf_count, _leaf_paths, _unflatten

_STATIC_TYPES = (bool, int, float)


class _Aval:
    """The shape and dtype of an array leaf without data: `vmap` stages its
    function for one example with these leaves."""

    __slots__ = ("shape", "dtype")

    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype


# Leaves that become graph inputs when a function is staged: arrays, the
# tracers of an enclosing trace when a transformed function is inlined, and
# the per-example leaves of `vmap`.
_ARRAY_LEAVES = (Tensor, TraceTensor, _Aval)


class _Static:
    """An argument made static as a whole by `jit(static_argnums=...)`."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def _static_key(value):
    # The type keeps 1, 1.0, and True apart; `hex` keeps -0.0 apart from 0.0
    # and makes a NaN equal to itself. Tuples, the usual static_argnums
    # containers, apply the same rule to every element.
    kind = type(value)
    if kind is float:
        return (kind, value.hex())
    if kind is tuple:
        return (kind, tuple(_static_key(item) for item in value))
    return (kind, value)


def _static_value(key):
    """Inverts `_static_key` for rendering signatures."""
    kind, value = key
    if kind is float:
        return float.fromhex(value)
    if kind is tuple:
        return tuple(_static_value(item) for item in value)
    return value


def _as_array_leaf(leaf):
    if isinstance(leaf, (tuple, list, dict)):
        raise TypeError(
            f"{type(leaf).__name__} is not a pytree container: dict, list, tuple, None, "
            "NamedTuple, and classes registered with quabla.tree.register are; register "
            "other container subclasses explicitly"
        )
    if dataclasses.is_dataclass(leaf):
        raise TypeError(
            f"dataclass {type(leaf).__name__} is not a pytree node; register it with "
            "quabla.tree.register_dataclass"
        )
    if type(leaf) is Key:
        raise TypeError(
            "a quabla.random key cannot be a traced argument: keys are host values, so "
            "sample outside the transformed function and pass the arrays, or make the key "
            "static with static_argnums/static_argnames (one trace per key)"
        )
    try:
        return asarray(leaf)
    except TypeError as error:
        raise TypeError(
            f"unsupported argument leaf of type {type(leaf).__name__}: transformed functions "
            "take pytrees of arrays and Python scalars"
        ) from error


def _signature(args, static_argnums, converted_argnums):
    """Flattens positional arguments for a call.

    Returns `(in_node, leaves, arrays, key, traced)`: the structure node of
    the argument tuple, every leaf (array leaves converted to `Tensor`), the
    array leaves in order, the cache key, and whether a leaf is a tracer of
    an enclosing trace.
    """
    leaves = []
    nodes = []
    for index, arg in enumerate(args):
        if index in static_argnums:
            try:
                hash(arg)
            except TypeError:
                raise TypeError(
                    f"static argument {index} must be hashable, got {type(arg).__name__}"
                ) from None
            nodes.append(_LEAF)
            leaves.append(_Static(arg))
            continue
        start = len(leaves)
        nodes.append(_flatten(arg, leaves))
        if index in converted_argnums:
            for position in range(start, len(leaves)):
                if type(leaves[position]) in _STATIC_TYPES:
                    leaves[position] = asarray(leaves[position])
    in_node = (tuple, tuple(nodes))
    key = []
    arrays = []
    traced = False
    for position, leaf in enumerate(leaves):
        kind = type(leaf)
        if kind is Tensor or kind is _Aval:
            pass
        elif kind in _STATIC_TYPES:
            key.append(_static_key(leaf))
            continue
        elif kind is _Static:
            key.append((_Static, _static_key(leaf.value)))
            continue
        elif kind is TraceTensor:
            traced = True
            continue
        else:
            leaf = leaves[position] = _as_array_leaf(leaf)
        arrays.append(leaf)
        key.append((tuple(leaf.shape), leaf.dtype))
    return in_node, leaves, arrays, (in_node, tuple(key)), traced


def _traced_signature(args, static_argnums, converted_argnums):
    """Flattens a call whose arguments hold tracers of an enclosing trace.

    Returns `(in_node, leaves, key, bindings)`. Each tracer leaf stands for
    an input of the staged callee with the tracer's shape and dtype, and a
    Python scalar in a differentiated position becomes a `float64` array
    leaf as in `_signature`; `bindings` holds, per array leaf in order, the
    value its callee input is bound to when the callee is inlined: the
    tracer, or the Python scalar or eager array as a constant of the
    enclosing trace.
    """
    leaves = []
    nodes = []
    key = []
    bindings = []
    for index, arg in enumerate(args):
        if index in static_argnums:
            nodes.append(_LEAF)
            leaves.append(_Static(arg))
            key.append((_Static, _static_key(arg)))
            continue
        start = len(leaves)
        nodes.append(_flatten(arg, leaves))
        for position in range(start, len(leaves)):
            leaf = leaves[position]
            kind = type(leaf)
            if kind is TraceTensor:
                if leaf._batched:
                    raise UnsupportedOperationError(
                        "a transformed function was called on a batched tracer of a "
                        "tensor_vmap_* helper; batch transformed functions with quabla.vmap "
                        "instead",
                        op="nested transform",
                    )
                bindings.append(leaf)
            elif kind in _STATIC_TYPES:
                if index not in converted_argnums:
                    key.append(_static_key(leaf))
                    continue
                bindings.append(leaf)
                leaf = leaves[position] = asarray(leaf)
            else:
                leaf = leaves[position] = _as_array_leaf(leaf)
                bindings.append(leaf)
            key.append((tuple(leaf.shape), leaf.dtype))
    in_node = (tuple, tuple(nodes))
    return in_node, leaves, (in_node, tuple(key)), bindings


def _argument_ranges(in_node):
    """The `range` of leaf positions of each positional argument."""
    ranges = []
    start = 0
    for child in in_node[1]:
        count = _leaf_count(child)
        ranges.append(range(start, start + count))
        start += count
    return ranges


def _parameter_names(fun, count):
    """Names for the first `count` positional parameters of `fun`: its own
    parameter names where they are positional, `argN` otherwise."""
    names = [f"arg{index}" for index in range(count)]
    try:
        parameters = list(inspect.signature(fun).parameters.values())
    except (TypeError, ValueError):
        return names
    for index, parameter in enumerate(parameters[:count]):
        if parameter.kind not in (
            parameter.POSITIONAL_ONLY,
            parameter.POSITIONAL_OR_KEYWORD,
        ):
            break
        names[index] = parameter.name
    return names


def _leaf_names(fun, in_node):
    """Graph input names for the leaves of an argument tuple: key paths
    rooted at the parameter names (`params/layers/0/w`), unique."""
    arguments = in_node[1]
    names = []
    for name, node in zip(_parameter_names(fun, len(arguments)), arguments):
        names.extend(_leaf_paths(node, name))
    # Preserve existing names and Trainer's established collision escaping.
    seen, occupied = {}, set()
    for index, original in enumerate(names):
        count = seen.get(original, 0)
        seen[original] = count + 1
        name = original if count == 0 else f"{original}#{count}"
        while name in occupied:
            name += "#"
        names[index] = name
        occupied.add(name)
    return names


class _Staged:
    """A traced and possibly transformed program: `graph` takes the array
    leaves of the arguments as inputs named `input_names`, and `outputs` are
    the flat result leaves, each a tracer of `graph` or a constant.

    `captures` holds the tracers of enclosing traces that the function
    closed over, one per capture input; those inputs follow the argument
    inputs in `input_names` (the tangent and cotangent inputs of `jvp` and
    `vjp` graphs come after them). `probe` finds the captures of a later
    call (see `_Transform._inline_staged`), or is `None` without captures.
    A staged graph kept in an inline cache has `captures` set to `None`.
    """

    __slots__ = ("graph", "input_names", "outputs", "out_node", "captures", "probe")

    def __init__(self, graph, input_names, outputs, out_node, captures=(), probe=None):
        self.graph = graph
        self.input_names = input_names
        self.outputs = outputs
        self.out_node = out_node
        self.captures = captures
        self.probe = probe

    def scalar_loss(self, what, dtype):
        """Bind a single scalar array or constant for a device Trainer."""
        if len(self.outputs) != 1:
            raise ValueError(f"{what} must return one scalar Tensor")
        output = self.outputs[0]
        if not isinstance(output, TraceTensor):
            if isinstance(output, bool) or not isinstance(output, (Tensor, float, int)):
                raise ValueError(f"{what} must return one scalar Tensor")
            if not isinstance(output, Tensor):
                output = asarray(output, dtype=dtype)
            output = self.graph._constant(output)
        if math.prod(output.shape) != 1:
            raise ValueError(f"{what} must be scalar")
        return output

    def custom_call(self, rule, bindings, positions):
        """Apply a custom rule and reconstruct the original result pytree."""
        outputs = list(self.outputs)
        if positions:
            spliced = self.graph._custom_call(
                rule,
                self.input_names,
                bindings + list(self.captures),
                [outputs[position] for position in positions],
            )
            for position, output in zip(positions, spliced):
                outputs[position] = output
        return _unflatten(self.out_node, iter(outputs))


def _capture_names(staged):
    """The capture input names of a staged function (not of a `jvp`/`vjp`
    graph, whose tangent or cotangent inputs follow them)."""
    return staged.input_names[len(staged.input_names) - len(staged.captures) :]


class _Probe:
    """Traces the root function of a staged graph that captured tracers
    again, with the same argument avals, to find the tracers that a new call
    captures. The function is held weakly where possible, since the caches
    holding the probe are keyed weakly on it."""

    __slots__ = ("fun", "in_node", "leaves", "names", "kwargs")

    def __init__(self, fun, in_node, leaves, names, kwargs=None):
        self.kwargs = kwargs
        try:
            self.fun = weakref.ref(fun)
        except TypeError:
            self.fun = lambda: fun
        self.in_node = in_node
        self.leaves = [
            _Aval(leaf.shape, leaf.dtype) if type(leaf) in _ARRAY_LEAVES else leaf
            for leaf in leaves
        ]
        self.names = names

    def captures(self):
        return _trace(
            self.fun(), self.in_node, self.leaves, self.names, self.kwargs
        ).captures


def _trace(fun, in_node, leaves, names, kwargs=None):
    """Traces `fun` called on the pytree `in_node` of `leaves`, plus the
    static keyword arguments `kwargs` of a jitted call, if any."""
    graph = TensorTraceGraph()
    values = []
    input_names = []
    for leaf, name in zip(leaves, names):
        kind = type(leaf)
        if kind is Tensor or kind is TraceTensor or kind is _Aval:
            values.append(graph.input(name, leaf.shape, leaf.dtype))
            input_names.append(name)
        elif kind is _Static:
            values.append(leaf.value)
        else:
            values.append(leaf)
    # While `fun` runs, tracers of enclosing traces that meet this graph are
    # lifted into it as capture inputs (see the module notes).
    graph._begin_trace()
    try:
        args = _unflatten(in_node, iter(values))
        result = fun(*args, **kwargs) if kwargs else fun(*args)
        outputs = []
        out_node = _flatten(result, outputs)
        outputs = [
            graph._lift(output) if _is_traced(output) else output for output in outputs
        ]
    finally:
        captured = graph._end_trace()
    if not captured:
        return _Staged(graph, input_names, outputs, out_node)
    return _Staged(
        graph,
        input_names + [name for name, _ in captured],
        outputs,
        out_node,
        [source for _, source in captured],
        _Probe(fun, in_node, leaves, names, kwargs),
    )


def _is_traced(value):
    return type(value) is TraceTensor


def _splice(staged, bindings):
    """Inlines `staged` into the enclosing trace, binding its inputs in order
    to `bindings`, and returns its result pytree; constant results (Python
    scalars, `None`) are returned unchanged."""
    traced = [output for output in staged.outputs if _is_traced(output)]
    spliced = iter(
        staged.graph._inline(staged.input_names, bindings, traced) if traced else ()
    )
    flat = [
        next(spliced) if _is_traced(output) else output for output in staged.outputs
    ]
    return _unflatten(staged.out_node, iter(flat))


class _TraceArguments:
    """One call's leaf names and bindings, shared by staging adapters."""

    __slots__ = (
        "in_node",
        "leaves",
        "names",
        "_ranges",
        "_array_positions",
        "key",
        "traced",
    )

    def __init__(self, fun, in_node, leaves):
        self.in_node = in_node
        self.leaves = leaves
        self.names = _leaf_names(fun, in_node)
        self._ranges = _argument_ranges(in_node)
        self._array_positions = [
            position
            for position, leaf in enumerate(leaves)
            if type(leaf) in _ARRAY_LEAVES
        ]
        self.key = None
        self.traced = any(type(leaf) is TraceTensor for leaf in leaves)

    @classmethod
    def prepare(cls, fun, args, converted_argnums):
        in_node, leaves, _, key, traced = _signature(args, (), converted_argnums)
        arguments = cls(fun, in_node, leaves)
        arguments.key, arguments.traced = key, traced
        return arguments

    def positions(self, argnums):
        return [position for index in argnums for position in self._ranges[index]]

    def names_for(self, index):
        return [self.names[position] for position in self._ranges[index]]

    def input_specs(self):
        return [
            (
                self.names[position],
                self.leaves[position].shape,
                self.leaves[position].dtype,
            )
            for position in self._array_positions
        ]

    def input_values(self):
        return {
            self.names[position]: self.leaves[position]
            for position in self._array_positions
        }

    def trace(self, fun):
        return _trace(fun, self.in_node, self.leaves, self.names)

    def flat_function(self, fun):
        """A native Trace callback without retaining this call's array data."""
        in_node = self.in_node
        positions = self._array_positions
        template = [
            None if type(leaf) in _ARRAY_LEAVES else leaf
            for leaf in self.leaves
        ]

        def apply(*arrays):
            values = template.copy()
            for position, value in zip(positions, arrays):
                values[position] = value
            return fun(*_unflatten(in_node, iter(values)))

        return apply
