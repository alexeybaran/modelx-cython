"""Source closure, integer calendars and isolated monthly compiler regression tests."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import islpy as isl
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._isl import FiniteRelation, ScheduleError, Series, render
from modelx_cython._monthly.absint import const, month_map, range_values, sub, sym
from modelx_cython.loops import _components
from modelx_cython.prepared_loops import _stream_ast, _validate


def test_weak_cache_groups_and_directed_cycles():
    calls = FiniteRelation(range(6), [(0, 1), (1, 1), (1, 2), (3, 4), (4, 3)])
    assert calls.reachable([0]) == {0, 1, 2}
    assert calls.cyclic() == {1, 3, 4}
    assert calls.reachable([1], reverse=True) == {0, 1}
    assert list(calls.groups()) == [{1}, {3, 4}]
    assert list(calls.groups(weak=True)) == [{0, 1, 2}, {3, 4}]
    assert calls.path([1], 1) == [1, 1]
    assert calls.path([4], 4) == [4, 3, 4]
    assert calls.path([0], 3) is None
    assert not FiniteRelation([], []).cyclic()
    with pytest.raises(ScheduleError, match="Unknown statement"):
        FiniteRelation(["fee"], [("fee", "missing")])
    # Reject transitive dependents of unavailable formulas only.
    reads = dict(lives={"lives": 1}, net={"lives": 1}, price={"price": 1, "fee": 1},
                 fee={"external": 1}, assumption={})
    # An ordinary net read can demand lives. A lives read must never populate net.
    assert list(_components(reads)) == [dict(lives=reads["lives"])]


@pytest.mark.parametrize("start,stop,step", [(0, 37, 12), (24, -13, -12), (-8, 3, 2), (0, 0, 1)])
def test_calendar_ordinal(start, stop, step):
    value = range_values(const(start), const(stop), step)
    expected = isl.Set.empty(value.space)
    for i in range(start, stop, step):
        expected = expected.union(const(i))
    assert value.is_equal(expected)
    with pytest.raises(ValueError, match="nonzero"):
        range_values(const(0), const(1), 0)


def test_annual_cohorts_keep_key_and_stride():
    t = sym("t")
    months = month_map(range_values(t, sub(t, const(25)), -12), "t")
    row = Series(0, 4)
    other = Series(1, 4)
    actual = row.dependence(other, (-24, 0), months=str(months), same_key=True)
    expected = isl.Map("{ P0[s,k] -> P1[t,k] : 0<=k<4 and exists j : 0<=j<=2 and s=t-12j }")
    assert actual.is_equal(expected)
    with pytest.raises(ScheduleError, match="offset interval"):
        row.dependence(other, (-23, 0), months=str(months))
    with pytest.raises(ScheduleError, match="outside"):
        row.dependence(Series(1, 5), (-24, 0), same_key=True)


def test_triangular_cohort_calendar():
    phases = [dict(name="state", delay=0, reads=[], dense={"width": 3, "triangular": True})]
    block = _stream_ast(phases, 0, {"state": 0}, set(), False)
    def record(op):
        if op["name"] == "P0":
            yield "out.append((" + ", ".join(op["args"]) + "))"
        else:
            yield "pass"
    out = []
    exec("\n".join(render(block, record, "")), {"out": out, "_mx_loop_N": 6})
    assert out == [(t, k) for t in range(6) for k in range(min(t + 1, 3))]


def request():
    return dict(space="Projection", time_param="t", item_param="idx", refs={}, math_refs=[],
                dense_phases={}, data={}, horizon_cell="length", engine="isl",
                formulas=dict(length="def length(): return 124",
                              cap="def cap(): return 10",
                              stock="def stock(t): return 1.0 if t == 0 else stock(t-1) * 0.99",
                              due="""def due(t):
    x = 0.0
    for j in range(cap()):
        if t >= 12 * j:
            x += stock(t - 12 * j)
    return x
"""), policy_bounds=dict(cap=[2, 10]),
                results=dict(T=124, points=2, quantities=["due"], calls={"due": ["due"]}))


def test_sized_stateful_keys_choose_a_verified_dense_calendar():
    data = request()
    data["policy_bounds"] = {}
    data["formulas"].update(
        stock="def stock(t, k): return 1.0 + k if t == 0 else stock(t-1, k) * 0.99",
        due="def due(t): return stock(t, t % 2)")
    domain = {"stock": dict(name="k", width=2)}
    inferred = export_report(dict(data, sized_monthly_domains=domain), fixed=True)
    assert inferred.pop("inferred_dense_phases") == ["stock"]
    explicit = export_report(dict(data, dense_phases=domain), fixed=True)
    assert inferred == explicit


def test_guarded_history_and_missing_access():
    plan = export_report(request(), fixed=True)
    _validate(plan, {})
    stock, due = plan["month"]["cells"]
    assert stock["ring_depth"] == 108
    edge, = due["accesses"]
    assert edge["source"] == "stock" and edge["line"] == 5
    assert isl.Map(edge["months"]).is_equal(isl.Map(
        "{ [s] -> [t] : exists j: 0<=j<10 and s=t-12j and s>=0 }"))
    damaged = deepcopy(plan)
    damaged["month"]["cells"][1]["reads"] = []
    with pytest.raises(ValueError, match="Missing phase dependency"):
        _validate(damaged, {})
    for limits in ([10, 1], [False, 1], [0.5, 10]):
        with pytest.raises(ValueError, match="ordered integer"):
            export_report(dict(request(), policy_bounds=dict(cap=limits)), fixed=True)
        with pytest.raises(ValueError, match="ordered integer"):
            _validate(dict(plan, policy_bounds=dict(cap=limits)), {})
    with pytest.raises(ValueError, match="integer policy Cell"):
        _validate(dict(plan, policy_bounds=dict(stock=[0, 1])), {})


def test_current_value_cannot_be_covered_by_an_old_lag():
    data = request()
    data["formulas"]["due"] = "def due(t): return stock(t)"
    plan = export_report(dict(data, policy_bounds={}), fixed=True)
    _validate(plan, {})
    plan["month"]["cells"][-1]["reads"] = [("stock", -1, -1)]
    with pytest.raises(ValueError, match="due reads stock"):
        _validate(plan, {})


def test_long_chain_of_keyed_helpers_retains_the_month_read():
    data = request()
    data["formulas"]["due"] = "def due(t): return 0.0 if t < 3 else h0(t-3)"
    for i in range(18):
        data["formulas"][f"h{i}"] = f"def h{i}(key): return h{i+1}(key)"
    data["formulas"]["h18"] = "def h18(key): return stock(key)"
    plan = export_report(dict(data, policy_bounds={}), fixed=True)
    _validate(plan, {})
    assert ("stock", -3, -3) in plan["month"]["cells"][1]["reads"]


def test_isolated_compiler_without_host_or_graph_library():
    # -I cannot see environment hooks. Install the blocker in the isolated
    # interpreter itself, then invoke the planner.
    root = Path(__file__).resolve().parents[2]
    code = """
import sys, json
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'modelx', 'networkx'}:
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv.pop(1))
import modelx_cython.cli
import modelx_cython.loops
import modelx_cython.prepared_loops
import modelx_cython.loop_compiler.compiler
from modelx_cython.monthly_planner import make_plan
print(json.dumps(make_plan(json.load(sys.stdin))))
"""
    result = subprocess.run([sys.executable, "-I", "-c", code, str(root)],
                            input=json.dumps(request()), text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["scheduler"] == "isl" and "fallback_reason" not in plan


@pytest.mark.parametrize("body, cached, direct", [
    ("return rate(t)", False, False),
    ("return rate(t) if t else 0.0", False, True),
    ("return rate(t) + rate(t) if t else 0.0", True, False),
    ("if t == 0:\n        return 0.0\n    return rate(t)", False, True),
])
def test_first_use_and_mandatory_reads(body, cached, direct):
    from modelx_cython._monthly.execution import EvaluationPolicy

    request_data = dict(request(), policy_bounds={})
    request_data["formulas"] = dict(length="def length(): return 3",
                                    rate="def rate(t):\n    if not t: raise ValueError()\n    return 100.0/t",
                                    due="def due(t):\n    " + body)
    plan = export_report(request_data, fixed=True)
    _validate(plan, {})
    policy = EvaluationPolicy(plan)
    assert ("rate" in policy.once) is direct
    assert ("rate" in policy.cached_phases) is cached
    assert ("rate" in policy.conditional_phases) is (cached or direct)


@pytest.mark.parametrize("explicit", [True, False])
def test_no_retry_on_strict_rejection(explicit):
    from modelx_cython.monthly_planner import make_plan

    data = dict(request(), policy_bounds={})
    if not explicit:
        data.pop("engine")
    data["formulas"]["due"] = "def due(t): return due(t) + 1.0"
    with pytest.raises(ValueError, match="Fixed ISL report unavailable"):
        make_plan(data)


def test_shared_reset_date_keeps_a_single_cache_across_callers():
    """A direct and an anniversary read can share a fallible helper."""
    from modelx_cython._isl import _walk
    from modelx_cython.prepared_loops import _Emitter

    data = dict(request(), policy_bounds={})
    data["formulas"] = dict(
        length="def length(): return 36",
        rate="def rate(t):\n    if t < -1: raise ValueError()\n    return 100.0/(t+2)",
        reset="def reset(t): return rate(t) + 2.0",
        due="def due(t): return rate(t) + reset(t - t % 12 - 1)")
    plan = export_report(data, fixed=True)
    _validate(plan, {})
    pure = {c["name"] for c in plan["pure_functions"] if c["month_cached"]}
    assert {"reset", "rate"} <= pure
    assert not any(c["name"] == "rate" for c in plan["month"]["cells"])
    assert all(n["cached"] for n in _walk(plan) if n.get("op") == "call_pure"
               and n["name"] in {"rate", "reset"})
    # A first call at month -1 must miss the uninitialized cache.
    code = _Emitter(plan, {}, "Sample", "Projection").render()
    assert "if t == -1 or s.time_reset != t" in code


def test_history_origin_survives_helper_composition():
    data = dict(request(), policy_bounds={})
    data["formulas"]["at"] = "def at(k): return stock(k)"
    data["formulas"]["due"] = "def due(t): return at(t)"
    plan = export_report(data, fixed=True)
    _validate(plan, {})
    # Corrupt *both* summaries in agreement with each other. Check the
    # obligation attached to the actual helper load after lowering.
    plan["month"]["cells"].reverse()
    due = plan["month"]["cells"][0]
    due["reads"] = [("stock", -1, -1)]
    due["accesses"][0].update(offsets=[-1, -1], months="{ [s] -> [s+1] }")
    with pytest.raises(ValueError, match="Missing source access"):
        _validate(plan, {})


@pytest.mark.parametrize("fixed", [True, False])
def test_generic_coordinates_do_not_truncate_financial_rates(fixed):
    data = dict(request(), policy_bounds={})
    data["data"] = {"rate": dict(kind="array", dtype="float64", shape=[2])}
    data["formulas"]["factor"] = "def factor(t, rate): return 100.0 * rate"
    data["formulas"]["due"] = "def due(t): return factor(t, data.rate()[idx])"
    with pytest.raises(ValueError, match="integer coordinate"):
        export_report(data, fixed=fixed)


def test_cache_scope_includes_transitive_helper_effects():
    from modelx_cython._monthly.execution import _helper_effects

    def calls(*ops):
        return dict(stmts=[dict(op=op, name=name) for op, name in ops])

    state = ("call_keyed", "holding")
    date = ("call_pure", "date")
    quote = ("call_keyed", "quote")
    path = ("call_pure", "path")
    price = ("call_keyed", "price")
    helpers = {state: calls(("hist", "balance")), date: calls(("month", "")),
               quote: calls(date), path: calls(state, quote), price: calls(("const_ref", "price"))}
    projected, timed = _helper_effects(helpers)
    assert projected == {state, path}
    assert timed == {date, quote, path}


def test_explicit_dates_close_only_the_clock_dependency():
    from modelx_cython._monthly.execution import _helper_effects

    def quote(name, t):
        return dict(op="call_pure", name=name, t=t, args=[])

    fixed = dict(op="param", name="year")
    now = dict(op="month")
    cells = {
        ("call_pure", "curve"): [now],
        ("call_pure", "position"): [now, dict(op="hist", name="units")],
        ("call_keyed", "fixed"): [quote("curve", fixed)],
        ("call_keyed", "floating"): [quote("curve", dict(op="add", a=fixed, b=now))],
        ("call_keyed", "nested"): [dict(op="call_keyed", name="floating")],
        ("call_keyed", "held"): [quote("position", fixed)],
    }
    state, timed = _helper_effects({k: dict(stmts=v) for k, v in cells.items()})
    assert {n for _, n in state} == {"position", "held"}
    assert {n for _, n in timed} == {"curve", "position", "floating", "nested"}


def test_early_return_preserves_symbolic_horizon_in_lookahead():
    data = dict(request(), policy_bounds={})
    data["formulas"]["due"] = """def due(t):
    if t + 1 >= length():
        return 0.0
    return stock(t + 1)
"""
    plan = export_report(data, fixed=True)
    _validate(plan, {})
    due = next(c for c in plan["month"]["cells"] if c["name"] == "due")
    edge, = due["accesses"]
    assert isl.Map(edge["months"]).is_equal(isl.Map("[N] -> { [s] -> [t] : s=t+1 and s<N }"))
    edge["months"] = "{ [s] -> [t] : s=t+1 and s<0 }"
    with pytest.raises(ValueError, match="Missing source access"):
        _validate(plan, {})


def test_shifted_report_keeps_conditional_scan_at_its_caller():
    from modelx_cython._monthly.execution import EvaluationPolicy

    data = dict(request(), policy_bounds={})
    data["formulas"] = dict(
        length="def length(): return 124",
        value="""def value(t):
    result = 0.0
    for j in range(t):
        result += j * 2.0
    return result""",
        stock="""def stock(t):
    if t == 0:
        return 1.0
    return stock(t - 1) + (value(t) if t % 12 == 0 else 0.0)""",
        due="def due(t): return stock(t + 1)")
    plan = export_report(data, fixed=True)
    _validate(plan, {})
    assert plan['month']['max_delay'] == 1
    policy = EvaluationPolicy(plan)
    assert 'value' in policy.once
    assert 'stock' not in policy.conditional_phases


def test_dense_zero_suffix_requires_contiguous_keys_and_a_total_test():
    from modelx_cython._monthly.reuse import zero_suffixes

    key = dict(op='param', type='i64', name='cohort')
    limit = dict(op='cur', name='live', type='i64')
    bound = dict(op='gt', a=key, b=limit)
    zero = dict(op='const', value=0.0)
    terms = [dict(op='lt', a=key, b=dict(op='const', value=1)), bound]
    branch = dict(s='if', c=dict(op='or', args=terms), then=[dict(s='return', x=zero)])
    phases = [dict(dense=dict(name='cohort', width=8), stmts=[branch])]
    call = dict(s='call', name='S0', args=('t', 'k'))
    loop = dict(s='range', name='k', start='0', stop='7 + 1', step='1', body=[call])

    def batch(deferred=()):
        return zero_suffixes([loop], phases, deferred)

    assert batch() == {id(call): (bound, '7 + 1')}
    assert not batch({'live'})
    for obj, attr, unsafe in [(loop, 'step', '2'), (call, 'args', ('k', 'k')),
                              (loop, 'body', [call, call]), (zero, 'value', -0.0),
                              (terms[0], 'b', dict(op='div_checked'))]:
        old, obj[attr] = obj[attr], unsafe
        assert not batch()
        obj[attr] = old
    limit['check_month'] = dict(op='month')
    assert not batch()

    probe = dict(op='call_pure', type='i64', name='width', args=[], t=dict(op='month'), cached=True)
    bound.update(op='ge', b=probe)
    assert not batch()  # The preceding or-term could suppress a failing width lookup.
    branch['c'] = bound
    assert batch() == {id(call): (bound, '7 + 1')}
    for variant in (dict(cached=False), dict(args=[key]), dict(t=key), dict(type='f64')):
        bound['b'] = dict(probe, **variant)
        assert not batch()
