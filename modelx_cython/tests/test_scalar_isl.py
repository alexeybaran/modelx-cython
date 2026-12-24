"""Audit ISL's generated control flow independently of the Cython compiler."""

import ast
from random import Random

import islpy as isl
import pytest

from modelx_cython._isl import render
from modelx_cython.loops import _Reads, _Unsupported, _schedule


def _bounds():
    return isl.Set("{ [i] : 0 <= i < 10 }", isl.Context())


def _reads(formulas, bounds):
    result = {}
    for key, source in formulas.items():
        analysis = _Reads("i", bounds, formulas.keys(), set())
        remaining, _ = analysis.block(ast.parse(source).body, bounds, {})
        assert remaining.is_empty()
        result[key] = analysis.maps
    return result


def _run(reads, bounds):
    # Record one event per user node. Verify the execution order over multiple
    # incremental requests without relying on a particular schedule or order.
    def record(call):
        name, (index,) = call["name"], call["args"]
        yield f"events.append(({name!r}, {index}))"

    lines = render(_schedule(reads, bounds, 10), record, "")
    code = compile("\n".join(lines), "<scalar test>", "exec")
    events = []
    start = 0
    for stop in (1, 2, 6, 9, 10):
        exec(code, {"events": events, "_mx_loop_start": start, "_mx_loop_stop": stop})
        assert {(name, t) for name in reads for t in range(stop)} <= set(events)
        assert len(set(events)) == len(events)
        start = stop
    assert len(events) == 10 * len(reads)
    return {entry: i for i, entry in enumerate(events)}


def test_mixed_directions_and_constant_base_read():
    bounds = _bounds()
    reads = _reads({"capital": "return 2 if i == 0 else self.capital(i-1) + 1",
                    "reserve": "return self.capital(i) + (self.reserve(i+1) if i < 9 else 0)",
                    "result": "return self.reserve(i) - self.reserve(0)"}, bounds)
    before = _run(reads, bounds)
    for i in range(10):
        assert before["capital", i] < before["reserve", i] < before["result", i]
        assert before["reserve", 0] < before["result", i]
        if i:
            assert before["capital", i-1] < before["capital", i]
            assert before["reserve", i] < before["reserve", i-1]


def test_incremental_fill_includes_futures_without_repeating_them():
    bounds = _bounds()
    reads = _reads({"a": "return self.b(i+1) if i < 9 else 0",
                    "b": "return self.a(i-2) if i >= 2 else 1"}, bounds)
    before = _run(reads, bounds)
    for i in range(9):
        assert before["b", i + 1] < before["a", i]
        if i:
            assert before["a", i - 1] < before["b", i + 1]


def test_disjoint_branches():
    bounds = _bounds()
    reads = _reads({"f": "if i == 5: return 0\nif i == 5: return self.f(i)\n"
                         "return self.f(i-1) if i else 0"}, bounds)
    assert reads["f"]["f"].is_equal(isl.Map("{ [i] -> [i-1] : 0 < i < 10 and i != 5 }",
                                             bounds.get_ctx()))
    _run(reads, bounds)


@pytest.mark.parametrize("formula", ["return self.f(i - 1)", "return self.f(i + 1)",
                                      "return self.f(i * i)", "return self.unknown(i)"])
def test_unproven_call_preserves_checked_path(formula):
    with pytest.raises(_Unsupported):
        _reads({"f": formula}, _bounds())


@pytest.mark.parametrize("formulas", [{"a": "return self.a(i)"},
                                      {"a": "return self.b(i)", "b": "return self.a(i)"}])
def test_cyclic_instances_rejected(formulas):
    bounds = _bounds()
    with pytest.raises((_Unsupported, isl.Error)):
        _schedule(_reads(formulas, bounds), bounds, 10)


def test_random_legal_graphs():
    # The independent reference order is (i + delay[cell], cell).
    rng = Random(731)
    for _ in range(40):
        bounds = _bounds()
        delays = [rng.randrange(4) for _ in range(3)]
        edges = [(reader, source, delays[reader] - delays[source] - (reader <= source))
                 for reader in range(3) for source in range(3)
                 if reader == source or rng.random() < 0.6]
        reads = {i: {} for i in range(3)}
        for reader, source, offset in edges:
            access = isl.Map("{ [i] -> [i + (" + str(offset) + ")] }", bounds.get_ctx())
            reads[reader][source] = access.intersect_domain(bounds).intersect_range(bounds)
        before = _run(reads, bounds)
        for reader, source, offset in edges:
            for i in range(10):
                if 0 <= i + offset < 10:
                    assert before[source, i + offset] < before[reader, i]


def test_scalar_plan_switch_and_explanations(caplog):
    from types import SimpleNamespace

    from modelx_cython.config import TransSpec
    from modelx_cython.loops import plan_loops

    module = SimpleNamespace(fqname='Book._mx_classes', spec=TransSpec({"scalar_loops": False}))
    assert plan_loops(module) == {}  # no need to parse formula sources when disabled
    with pytest.raises(ValueError, match="scalar_loops"):
        TransSpec({"scalar_loops": "yes"})

    module.spec = TransSpec({})
    cell = SimpleNamespace(params=['t'], has_formula_def=True, has_typeinfo=lambda: True,
                           called_with_kwargs=False, body_has_closure=False, formula_is_generator=False,
                           is_arrayable=lambda: True, get_argtype_expr=lambda *args, **kwargs: "long long")
    space = SimpleNamespace(fqname='Book._mx_classes._c_S', module=module,
                            cells={'reserve': cell, 'early': cell}, cells_arg_sizes={('t',): (6,)})
    module.classes = {'_c_S': space}
    module.ordinary_formulas = {'_c_S': {f.name: f for f in ast.parse("""
def reserve(_self, t):
    return _self.reserve(t - 1) + 2 if t else 1
def early(_self, t):
    return _self.reserve(t - 1)
""").body}}
    caplog.set_level("DEBUG", logger="modelx_cython.loops")
    loop, = plan_loops(module)['_c_S']
    assert set(loop.locals) == {'reserve'}
    assert "0 <= t < 6" in caplog.text
    assert "early excluded" in caplog.text
    assert "outside its cache" in caplog.text


def test_lazy_fill_includes_only_the_demanded_recurrence():
    from modelx_cython.loops import _components

    bounds = _bounds()
    reads = _reads({
        "discount": "return 0.98 if i else 1.0",
        "reserve": "return self.reserve(i-1) * self.discount(i) if i else 10.",
        "benefit": "return self.reserve(i) + 5",
        "sibling": "return self.discount(i) * 2",
    }, bounds)
    component, = _components(reads)
    assert set(component) == {"reserve"}
    assert set(component["reserve"]) == {"reserve"}
    _schedule(component, bounds, 10, lazy=True)
    # A reset makes the complete prefix unnecessary for a late read.
    reset = _reads({"reserve": "return 1 if i == 0 or i == 5 else self.reserve(i-1)"}, bounds)
    with pytest.raises(_Unsupported, match="single read"):
        _schedule(reset, bounds, 10, lazy=True)


def test_unknown_reset_cannot_establish_prefix_demand():
    with pytest.raises(_Unsupported, match="branch domain"):
        _reads({"f": "return 1 if i*i == 25 or i == 0 else self.f(i-1)+1"}, _bounds())


def test_chained_comparison_guards_later_reads():
    bounds = _bounds()
    reads = _reads({"f": "return 0 < i < self.f(i-1)"}, bounds)
    assert reads["f"]["f"].is_equal(isl.Map("{ [i] -> [i-1] : 0 < i < 10 }", bounds.get_ctx()))
