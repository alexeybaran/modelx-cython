"""Differential checks of the verified control tree before native emission."""

import operator
import random
from dataclasses import dataclass
from textwrap import dedent, indent
from types import SimpleNamespace

import modelx as mx
import pytest

from modelx_cython.loops._ir import Unsupported
from modelx_cython.loops._plan import plan


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    pytest.importorskip("islpy")
    model = mx.new_model("LoopPlanSource")
    try:
        space = model.new_space("Projection")
        space.x = (1.0,)
        space.new_cells(formula="def A(t):\n    return x[t]\n")
        space.new_cells(formula="def B(t):\n    return A(t)\n")
        space.new_cells(formula="def total():\n    return A(0)\n")
        path = tmp_path_factory.mktemp("modelx-loop") / "LoopPlanSource"
        model.export(path)
        return (path / "_mx_classes.py").read_text(encoding="utf-8")
    finally:
        model.close()


def _spliced(source, formulas):
    first = source.index("    def _f_A(")
    last = source.index("    def A(", first)
    return source[:first] + indent(formulas, "    ") + "\n" + source[last:]


def _plan(source, formulas, size, *, dtype="float"):
    spec = {"spaces": {"Projection": {
        "cells_param_size": {"t": max(size, 1)},
        "cells": {name: {"return_type": dtype} for name in ("A", "B", "total")},
    }}}
    return plan({"LoopPlanSource._mx_classes": _spliced(source, formulas)}, ("Projection.total",), spec)


@dataclass(frozen=True)
class _Result:
    answer: object
    error: object
    events: tuple
    values: dict


def _execute_source(formulas, x):
    """Use Python's evaluator and recursive memoization as the reference."""
    names = {}
    exec(formulas, names)
    events, stack, published = [], [], {}
    error = None

    class Array:
        def __getitem__(self, point):
            events.append(("index", *stack[-1], point))
            return x[point]

    host = SimpleNamespace(x=Array())

    def load(name, point):
        nonlocal error
        coordinate = name, point
        if coordinate not in published:
            stack.append(coordinate)
            try:
                value = names[f"_f_{name}"](host, point)
            except Exception as exc:
                if error is None:
                    error = (type(exc), coordinate)
                raise
            finally:
                stack.pop()
            published[coordinate] = value
            events.append(("publish", *coordinate))
        events.append(("read", *coordinate))
        return published[coordinate]

    host.A = lambda point: load("A", point)
    host.B = lambda point: load("B", point)
    try:
        answer = names["_f_total"](host)
    except (ZeroDivisionError, IndexError):
        answer = None
    return _Result(answer, error, tuple(events), published)


_OPERATORS = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
    "<": operator.lt, "<=": operator.le, "==": operator.eq, "!=": operator.ne,
    ">": operator.gt, ">=": operator.ge, "not": operator.not_, "float": float,
}


def _execute_ir(program, x, *, corrupt=None):
    """Interpret the emitted tree, using ring slots and exact load coordinates."""
    cells = {cell.id: cell for cell in program.cells}
    scratch = {cell.id: {} for cell in program.cells}
    events, published = [], {}
    cursor = 0
    coordinate = None
    failure = None
    corrupt_pending = corrupt

    def expression(expr, key, local):
        nonlocal corrupt_pending
        tag, args = expr.tag, expr.args
        if tag == "const":
            return args[0]
        if tag == "param":
            return key[args[0]]
        if tag == "local":
            return local[args[0]]
        if tag in ("cur", "hist", "index"):
            ident, (item,) = args
            point = expression(item, key, local)
            if tag == "index":
                events.append(("index", *coordinate, point))
                return x[point]
            if expr == program.outputs[0].read:
                block(program.control, (point, cursor), {}, sweep=True)
            cell = cells[ident]
            events.append(("read", cell.site.cell, point))
            if corrupt_pending is not None and corrupt_pending[:2] == (cell.site.cell, point):
                point = corrupt_pending[2]
                corrupt_pending = None
            stored, value = scratch[ident].get(point % cell.storage.slots, (None, None))
            assert stored == point, (cell.site.cell, point, stored)
            return value
        if tag == "select":
            return expression(args[1] if expression(args[0], key, local) else args[2], key, local)
        if tag == "op":
            op, *operands = args
            values = (expression(operand, key, local) for operand in operands)
            if op in ("and", "or"):
                return all(values) if op == "and" else any(values)
            if op == "-" and len(operands) == 1:
                return -next(values)
            return _OPERATORS[op](*values)
        raise AssertionError(tag)

    unset = object()

    def block(body, key, local, *, sweep=False):
        nonlocal cursor, coordinate, failure
        for stmt in body:
            tag, args = stmt.tag, stmt.args
            if tag == "let":
                name, value = args
                local[name] = expression(value, key, local)
            elif tag == "if":
                test, yes, no = args
                result = block(yes if expression(test, key, local) else no, key, local)
                if result is not unset:
                    return result
            elif tag == "range":
                name, first, last, step, inner = args
                for point in range(*(expression(value, key, local) for value in (first, last, step))):
                    local[name] = point
                    assert block(inner, key, local) is unset
                    if sweep:
                        cursor += 1
            elif tag == "call":
                ident, (index,) = args
                point = expression(index, key, local)
                cell = cells[ident]
                coordinate = (cell.site.cell, point)
                assert coordinate not in published
                try:
                    result = block(cell.body, (point,), {})
                except (ZeroDivisionError, IndexError) as exc:
                    failure = (type(exc), coordinate)
                    raise
                scratch[ident][point % cell.storage.slots] = (point, result)
                published[coordinate] = result
                events.append(("publish", *coordinate))
                coordinate = None
            elif tag == "return":
                return expression(args[0], key, local)
            else:
                raise AssertionError(tag)
        return unset

    try:
        result = block(cells[program.roots[0].cell].body, (), {})
    except (ZeroDivisionError, IndexError):
        result = None
    return _Result(result, failure, tuple(events), published)


def _formulas(family, direction, order, horizon, variant):
    boundary = 0 if direction == 1 else horizon - 1
    shift = "t - 1" if direction == 1 else "t + 1"
    if family == "simple":
        previous, helper = f"_self.A({shift})", "0.0"
    elif family == "mutual":
        previous, helper = "_self.B(t)", f"_self.A({shift}) * 0.5"
    elif family == "phase-offset":
        previous, helper = f"_self.B({shift})", "_self.A(t) * 0.5"
    else:
        raise ValueError(family)
    access = "float(_self.x[t])"
    error = "1.0 / float(t - t)"
    debit = (
        access,
        f"({access} if t >= 0 else {error})",
        f"({error} if t == {horizon // 2} else {access})",
        f"({access} if (t >= 0 or {error} > 0.0) else -2.0)",
        f"({error} if (t < 0 and {error} > 0.0) else {access})",
        f"(1.0 if {access} > 0.0 else -1.0)",
        f"({access} * 0.25)",
    )[variant]
    limits = str(horizon) if order == 1 else f"{horizon - 1}, -1, -1"
    return dedent(f"""
        def _f_A(_self, t):
            if t == {boundary}:
                return _self.x[t]
            previous = {previous}
            return previous * 0.75 + {debit}

        def _f_B(_self, t):
            return {helper}

        def _f_total(_self):
            total = 0.0
            for t in range({limits}):
                total += _self.A(t)
            return total
    """)


@pytest.mark.parametrize("family", ["simple", "mutual", "phase-offset"])
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("order", [1, -1])
def test_small_exported_graphs(source, family, direction, order):
    for horizon in range(16):
        for variant in range(7):
            case = family, direction, order, horizon, variant
            rng = random.Random(repr(case))
            x = tuple(rng.randrange(-512, 513) / 32 for _ in range(horizon))
            formulas = _formulas(*case)
            program = _plan(source, formulas, horizon)
            expected = _execute_source(formulas, x)
            actual = _execute_ir(program, x)
            assert expected == actual, case
            assert type(expected.answer) is type(actual.answer), case
            if horizon > 0 and actual.error is None:
                assert {point for name, point in actual.values if name == "A"} == set(range(horizon)), case


@pytest.mark.parametrize("family", ["simple", "mutual", "phase-offset"])
@pytest.mark.parametrize("direction", [1, -1])
def test_consumed_coordinate_corruption(source, family, direction):
    formulas = _formulas(family, direction, 1, 5, 0)
    x = (1.0, 3.0, 5.0, 7.0, 9.0)
    program = _plan(source, formulas, 5)
    expected = _execute_source(formulas, x)
    assert _execute_ir(program, x) == expected
    # Replace the read with another valid point still resident in the ring.
    consumed = ("A", 1, 0) if direction == 1 else ("A", 0, 1)
    assert _execute_ir(program, x, corrupt=consumed).answer != expected.answer
    assert _execute_ir(program, x) == expected


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ("if t == 0:", "if t == -1:", "edge_outside_cell_bounds"),
        ("previous = _self.B(t)", "previous = _self.A(t)", "cyclic_schedule"),
        ("return _self.x[t]", "return _self.x[t - 1]", "array_index_outside_bounds"),
        ("previous = _self.B(t)", "ignored = float(_self.x[t])\n    previous = _self.B(t)",
         "observable_prefix_before_dependency"),
        ("if t == 0:", "if float(_self.x[t]) > 0.0:", "conditional_cell_demand"),
        ("return previous * 0.75", "float = 1.0\n    return previous * 0.75", "shadowed_builtin"),
        ("if t == 0:\n        return _self.x[t]", "if t == 0:\n        amount = 0.0\n    return amount",
         "unbound_local_or_global"),
    ],
)
def test_source_refusals(source, old, new, reason):
    formulas = _formulas("mutual", 1, 1, 4, 0).replace(old, new)
    with pytest.raises(Unsupported) as err:
        _plan(source, formulas, 4)
    refusal = err.value
    assert refusal.reason == reason
    assert refusal.target == "Projection.total"
    assert refusal.site.module == "LoopPlanSource._mx_classes"
    assert refusal.site.line > 0
    if reason == "edge_outside_cell_bounds":
        assert refusal.key == (-1, 0)


@pytest.mark.parametrize(
    "debit,helper,reason,site",
    [
        ("2.0 ** 0.5", "1.0", "unsupported_expression", "A"),
        ("(-2.0) ** 0.5", "1.0", "unsupported_expression", "A"),
        ("_self.math.sqrt(2.0)", "1.0", "unsupported_call", "A"),
        ("_self.B(t)", "_self.math.sqrt(2.0)", "unsupported_call", "B"),
        ("sqrt(2.0)", "1.0", "unsupported_call", "A"),
    ],
)
def test_unverified_arithmetic_refuses_before_scheduling(source, monkeypatch, debit, helper, reason, site):
    import builtins

    original_import = builtins.__import__

    def without_planner(name, *args, **kwargs):
        assert name not in ("_schedule", "islpy")
        return original_import(name, *args, **kwargs)

    formulas = _formulas("simple", 1, 1, 6, 0)
    formulas = formulas.replace("previous * 0.75 + float(_self.x[t])", f"previous * 0.75 + {debit}")
    formulas = formulas.replace("return 0.0", f"return {helper}")
    monkeypatch.setattr(builtins, "__import__", without_planner)
    with pytest.raises(Unsupported) as err:
        _plan(source, formulas, 6)
    assert (err.value.reason, err.value.site.cell) == (reason, site)


def test_constant_arithmetic_and_unselected_exception(source):
    formulas = _formulas("simple", -1, 1, 6, 0)
    formulas = formulas.replace("return _self.x[t]", "return 2.0")
    formulas = formulas.replace("float(_self.x[t])", "(1.0 / float(t - t) if t > 5 else 2.0)")
    compiled = _plan(source, formulas, 6)
    expected = _execute_source(formulas, ())
    assert _execute_ir(compiled, ()) == expected
    assert len(expected.values) == 6
    assert not compiled.inputs


def test_schedule_checks_emitted_coordinates(source, monkeypatch):
    from dataclasses import replace

    from modelx_cython.loops import _schedule

    generate = _schedule._control

    def incorrect_coordinate(*args, **kwargs):
        outer, = generate(*args, **kwargs)
        iterator, start, stop, step, (phase,) = outer.args
        test, (call,), other = phase.args
        cell, (coordinate,) = call.args
        expression = replace(coordinate, tag="const", args=(0,))
        changed_phase = replace(phase, args=(test, (replace(call, args=(cell, (expression,))),), other))
        return (replace(outer, args=(iterator, start, stop, step, (changed_phase,))),)

    formulas = _formulas("simple", 1, 1, 6, 0)
    monkeypatch.setattr(_schedule, "_control", incorrect_coordinate)
    with pytest.raises(Unsupported) as err:
        _plan(source, formulas, 6)
    assert err.value.reason == "nonunique_schedule"


def test_scratch_growth_for_larger_horizons(source):
    for horizon in (100, 1000):
        formulas = _formulas("mutual", 1, 1, horizon, 0)
        program = _plan(source, formulas, horizon)
        assert [c.storage.slots for c in program.cells] == [1, 2, 1]
        assert program.inputs[0].shape == (horizon,)
        formulas = _formulas("mutual", -1, 1, horizon, 0)
        program = _plan(source, formulas, horizon)
        assert [c.storage.slots for c in program.cells] == [1, horizon, 1]


def test_bound_source_reference_and_range_shadowing(source):
    formulas = _formulas("simple", 1, 1, 4, 0)
    with pytest.raises(Unsupported) as err:
        _plan("range = 0\n" + source, formulas, 4)
    assert err.value.reason == "shadowed_builtin"
    with pytest.raises(Unsupported) as err:
        _plan(source.replace("_self.x = pickle_data[", "_self.other = pickle_data["), formulas, 4)
    assert err.value.reason == "unsupported_input_owner"


def test_scalar_integer_root_and_bound(source):
    formulas = dedent("""
        def _f_A(_self, t):
            return 2 * t - 1

        def _f_total(_self):
            return _self.A(2)
    """)
    program = _plan(source, formulas, 3, dtype="int")
    assert _execute_ir(program, ()) == _execute_source(formulas, ())
    assert program.cells[0].storage.slots == 1
    assert program.outputs[0].reduction == "value"
    with pytest.raises(Unsupported) as err:
        _plan(source, formulas, 2, dtype="int")
    assert (err.value.reason, err.value.key) == ("root_outside_cell_bounds", (2,))
