"""Compare emitted native schedules with independent recursive evaluation."""

import importlib
import random
import subprocess
import sys
from textwrap import dedent, indent

import modelx as mx
import numpy as np
import pytest

from modelx_cython.loops import prepare
from modelx_cython.loops._binding import find
from modelx_cython.loops._emit import _ABI, _Cache, emit
from modelx_cython.loops._ir import Unsupported
from modelx_cython.loops._plan import plan


CASES = ((0, 1, False), (1, 1, True), (5, 1, False), (5, -1, True))


def _reference(values, direction, mutual, *, initial=None):
    n = len(values)
    boundary = 0 if direction == 1 else n - 1
    cache = {name: dict((initial or {}).get(name, {})) for name in ("A", "B")}
    events = []

    def array(t):
        events.append(("index", t))
        return values[t]

    def get(cell, t):
        prior = cache[cell]
        if t not in prior:
            if cell == "B":
                value = get("A", t - direction) * 0.5
            elif t == boundary:
                value = array(t)
            else:
                previous = get("B", t) if mutual else get("A", t - direction)
                x = array(t)
                value = previous + (1.0 / x if x == 0.0 else -x)
            prior[t] = value
            events.append(("point", cell, t, value))
        events.append(("read", cell, t))
        return prior[t]

    result = 0.0
    try:
        for t in range(n):
            result += get("A", t)
    except ZeroDivisionError:
        return None, events, cache
    return result, events, cache


def _source_for_case(folder, module, n, direction, mutual):
    edge = 0 if direction == 1 else n - 1
    shifted = "t - 1" if direction == 1 else "t + 1"
    prev = "B(t)" if mutual else f"A({shifted})"
    formulas = [f"""def A(t):
    if t == {edge}:
        return x[t]
    prior = {prev}
    value = float(x[t])
    return prior + (1.0 / value if value == 0.0 else -value)
""", f"""def total():
    result = 0.0
    for t in range({n}):
        result += A(t)
    return result
"""]
    if mutual:
        formulas.append(f"def B(t):\n    return A({shifted}) * 0.5\n")
    model = mx.new_model(module)
    try:
        projection = model.new_space("Projection")
        projection.x = np.ones(n, dtype=np.float64)
        for formula in formulas:
            projection.new_cells(formula=formula)
        model.export(folder / (module + "Source"))
    finally:
        model.close()
    return (folder / (module + "Source") / "_mx_classes.py").read_text(encoding="utf-8")


def _render(folder, module, n, direction, mutual, *, corrupt=False):
    source = _source_for_case(folder, module, n, direction, mutual)
    fqname, cls = module + "._mx_classes", "_c_Projection"
    names = ("total", "A", "B") if mutual else ("total", "A")
    spec = {"spaces": {"Projection": {
        "cells_param_size": {"t": max(n, 1)},
        "cells": {name: {"return_type": "float"} for name in names},
    }}}
    lowering = plan({fqname: source}, ("Projection.total",), spec)
    size = max(n, 1)
    caches = []
    fields = []
    domains = {guard.args[0]: guard.args[1:] for guard in lowering.guards if guard.kind == "domain"}
    for cell in lowering.cells[1:]:
        name = cell.site.cell
        has = f"_self._has_{name}[_mx_l_key]"
        value = f"_self._v_{name}[_mx_l_key]"
        start, stop = domains[cell.id]
        if start != stop:
            caches.append((cell.id, _Cache(f"0 <= _mx_l_key < {size}", has, value,
                                           f"{value} = _mx_l_value\n{has} = True\n")))
        fields.extend((f"_has_{name}: _mx_cy.uchar[{size}]", f"_v_{name}: _mx_cy.double[{size}]"))
    fragments = emit(lowering, _ABI(fqname, cls, tuple(caches)), mode="require")
    prefix = fragments.formulas[fqname, cls, "_f_total"]
    class_source = dedent(f"""
        import cython as _mx_cy

        @_mx_cy.cclass
        class {cls}:
            x = _mx_cy.declare(object, visibility='public')
            _has_total: _mx_cy.uchar
            _v_total: _mx_cy.double
    """) + indent("\n".join(fields), "    ") + "\n"
    class_source += "\n    @_mx_cy.cfunc\n    def _f_total(_self) -> _mx_cy.double:\n"
    class_source += indent(prefix + "return -1000.0\n", "        ")
    class_source += indent(dedent("""
        def total(_self):
            if not _self._has_total:
                _self._v_total = _self._f_total()
                _self._has_total = True
            return _self._v_total

        def cache(_self):
            values = {}
    """), "    ")
    for cell in lowering.cells[1:]:
        name = cell.site.cell
        class_source += (
            f"        values[{name!r}] = {{t: _self._v_{name}[t] for t in range({n}) "
            f"if _self._has_{name}[t]}}\n"
        )
    class_source += "        return values\n"
    generated = fragments.modules[fqname]
    if corrupt:
        # Change a point after its native arithmetic and before it is consumed.
        first = generated.index("_mx_l_value = _mx_loop_0_formula_1(")
        end = generated.index("\n", first)
        generated = generated[:end] + "\n        if _mx_l_key == 0:\n            _mx_l_value += 1.0" + generated[end:]
    (folder / (module + ".py")).write_text(class_source + "\n" + generated, encoding="utf-8")
    return {cell.id: cell.site.cell for cell in lowering.cells}


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    pytest.importorskip("islpy")
    folder = tmp_path_factory.mktemp("m2-emit")
    configs = {f"m2_emit_{index}": case for index, case in enumerate(CASES)}
    configs["m2_emit_mutant"] = CASES[-1]
    labels = {
        name: _render(folder, name, *case, corrupt=name.endswith("mutant"))
        for name, case in configs.items()
    }
    filenames = [name + ".py" for name in configs]
    (folder / "setup.py").write_text(
        "from Cython.Build import cythonize\nfrom setuptools import setup\n"
        f"setup(ext_modules=cythonize({filenames!r}))\n", encoding="utf-8",
    )
    result = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                            cwd=folder, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    sys.path.insert(0, str(folder))
    try:
        yield [(configs[name], importlib.import_module(name)._c_Projection, labels[name])
               for name in configs]
    finally:
        sys.path.remove(str(folder))


def _array(values):
    return np.frombuffer(np.array(values, dtype=np.float64).tobytes(), dtype=np.float64)


def _trace(events, labels):
    for event in events:
        kind, *items = event
        if kind == "index":
            yield kind, items[1]
        elif kind == "point":
            yield kind, labels[items[0]], *items[1:]
        elif kind == "read":
            yield kind, labels[items[0]], items[1]


def test_native_points_and_publication(native):
    rng = random.Random(420311)
    for (n, direction, mutual), cls, labels in native[:-1]:
        samples = {()}
        if n == 1:
            samples = {(value / 4,) for value in range(-20, 21)}
        elif n > 1:
            samples = set()
            while len(samples) < 600:
                samples.add(tuple(rng.randrange(-7, 8) / 4 for _ in range(n)))
        for values in sorted(samples):
            expected, events, cache = _reference(values, direction, mutual)
            cache = {key: cache[key] for key in labels.values() if key != "total"}
            host = cls()
            host.x = _array(values)
            entry = find(host, ("total",))
            trace = []
            if expected is None:
                with pytest.raises(ZeroDivisionError):
                    entry.run(entry.bind(host), trace=trace)
                with pytest.raises(ZeroDivisionError):
                    host.total()
            else:
                assert entry.run(entry.bind(host), trace=trace) == expected
                direct = host.total()
                assert type(direct) is float and direct == expected
                assert host.total() == expected
            assert list(_trace(trace, labels)) == events
            assert host.cache() == cache


def test_native_corruption_changes_consumed_value(native):
    (n, direction, mutual), cls, _ = native[-1]
    values = [1.0] * n
    expected, _, _ = _reference(values, direction, mutual)
    host = cls()
    host.x = _array(values)
    entry = find(host, ("total",))
    assert entry.run(entry.bind(host)) != expected
    assert host.total() != expected


def test_native_short_input_and_warm_binding(native):
    (n, _, _), cls, _ = native[2]
    host = cls()
    entry = find(host, ("total",))
    host.x = _array([1.0] * (n - 1))
    for run in (host.total, lambda: entry.bind(host)):
        with pytest.raises(Unsupported, match="input_array_shape"):
            run()
    assert host.cache() == {"A": {}}
    host.x = _array([1.0] * n)
    assert host.total() == _reference([1.0] * n, 1, False)[0]
    with pytest.raises(Unsupported, match="warm_root_cache"):
        entry.bind(host)


def test_native_direct_reuses_completed_prefix_after_error(native):
    for (n, direction, mutual), cls, _ in native[2:-1]:
        values = [1.0] * n
        values[2] = 0.0
        host = cls()
        host.x = _array(values)
        with pytest.raises(ZeroDivisionError):
            host.total()
        prior = host.cache()
        _, _, reference_cache = _reference(values, direction, mutual)
        assert prior == {name: reference_cache[name] for name in prior}
        rebound = [4.0] * n
        host.x = _array(rebound)
        entry = find(host, ("total",))
        with pytest.raises(Unsupported, match="warm_intermediate_cache"):
            entry.bind(host)
        expected, _, reference_cache = _reference(rebound, direction, mutual, initial=prior)
        assert expected != _reference(rebound, direction, mutual)[0]
        assert host.total() == expected
        assert host.cache() == {name: reference_cache[name] for name in prior}


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_native_host_route_bypasses_direct(native, mode):
    (n, direction, mutual), cls, _ = native[-1]
    values = [1.0] * n
    expected, _, _ = _reference(values, direction, mutual)

    for writable in (True, False):
        space = cls()
        space.x = np.array(values) if writable else _array(values)
        query = prepare(space, targets=["total"], mode=mode)
        assert query.explain()["route"] == "host"
        assert query.run() == {"total": -1000.0}
        assert space.total() == -1000.0  # The public cache still owns the warm value.
        assert not any(space.cache().values())

    space = cls()
    space.x = _array(values)

    class Parent:
        def indirect(self):
            query = prepare(space, targets=["total"], mode=mode)
            return query.run()["total"]

        def explicit(self):
            query = prepare(space, targets=["total"], mode="require")
            return query.run()["total"]

    parent = Parent()
    query = prepare(parent, targets=["explicit", "indirect"], mode=mode)
    results = query.run()
    assert list(results) == ["explicit", "indirect"]
    assert results["explicit"] != expected  # The explicitly required kernel is corrupt.
    assert results["indirect"] == -1000.0

    fresh = cls()
    fresh.x = _array(values)
    assert fresh.total() == results["explicit"]
    rejected = cls()
    rejected.x = np.array(values)
    with pytest.raises(Unsupported, match="input_array_owner"):
        rejected.total()
