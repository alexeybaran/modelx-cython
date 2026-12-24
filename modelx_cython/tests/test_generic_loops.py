"""Differential and structural tests for native generic prepared reports."""

import json
import subprocess
import sys
from contextlib import closing
from types import SimpleNamespace

import islpy as isl
import modelx as mx
import numpy as np
import pytest

from modelx_cython._isl import Program
from modelx_cython.loop_compiler.compiler import stage_generic_report
from modelx_cython.loop_compiler.frontend import CompileError


def _units(path):
    return [SimpleNamespace(fqname=".".join(file.relative_to(path.parent).with_suffix("").parts),
                            source=file.read_text(encoding="utf-8"))
            for file in sorted(path.rglob("_mx_classes.py"))]


def _projection(model):
    data = model.new_space("Data")
    data.N = 7
    data.P = 4
    data.D = 3
    data.S = 2
    data.market = np.arange(data.N, dtype=np.float64) / 8 + 1
    data.opening = 5.0
    data.trial_opening = 20.0
    data.make_trade = float

    outer = model.new_space("Book", formula="lambda p: None")
    outer.N = data.N
    outer.market = data.market
    outer.new_cells("active", """
def active(t):
    if t == 0:
        return 12.0 + p
    if t % 3 == 0:
        duration = ((t - 1) // 3) * 3
        return active(t-1) * 0.75 + disabled(duration) * 0.125
    return active(t-1) * 0.75 + disabled(t-1) * 0.125
""")
    outer.new_cells("disabled", """
def disabled(t):
    return 2.0 if t == 0 else active(t-1) * 0.125 + disabled(t-1) * 0.5
""")
    outer.new_cells("idx", "def idx(t): return t")
    outer.new_cells("payment", """
def payment(t):
    return active(t) * market[idx(t)]
""")
    outer.new_cells("snapshot", "def snapshot(t): return (payment(t), active(t))")
    inner = outer.new_space("Valuation", formula="lambda d, s=-1: None")
    inner.N = data.N
    inner.new_cells("amount", """
def amount(u):
    if u:
        return amount(u-1) * 0.75 + s * 0.25
    return _space._parent._parent.snapshot(d * 2)[0]
""")
    inner.new_cells("discount", """
def discount(u):
    if u >= N:
        return 0.0
    return amount(u) * 0.875 + discount(u+1)
""")

    outer.new_cells("default_valuation", """
def default_valuation(d):
    return Valuation(d).discount(0)
""")
    assets = model.new_space("Assets")
    assets.P = data.P
    assets.opening = data.opening
    assets.new_cells("policy", """
def policy(t, p):
    if t == 0:
        return p + 1.0
    return policy(t-1, p) * 0.75 + fund(t-1) * 0.125
""")
    assets.new_cells("portfolio", """
def portfolio(t):
    total = 0.0
    for p in range(P):
        total += policy(t, p)
    return total
""")
    assets.new_cells("fund", """
def fund(t):
    return portfolio(t) * 0.25 + opening
""")
    assets.trial_opening = data.trial_opening
    assets.trade = float
    assets.new_cells("inventory", "def inventory(t): return trade(t)")
    assets.new_cells("funding_cash", """
def funding_cash(t):
    if t == 0:
        return trial_opening - fund(t)
    return funding_cash(t-1) * 1.125 - fund(t)
""")
    bonds = model.new_space("Bonds")
    bonds.P = data.P
    bonds.new_cells("holding", """
def holding(t, p, s):
    if t == 0:
        return 10.0 + p
    if (t + p) % 4 == 0:
        return holding(t-1, p, s) - 0.25
    return holding(t-1, p, s) + s * 0.125
""")
    bonds.new_cells("receipts", """
def receipts(t, s):
    total = 0.0
    for p in range(P):
        total += holding(t, p, s) * 0.0625
    return total
""")
    bonds.new_cells("peak", """
def peak(t, s):
    if s == 0:
        return receipts(t, s)
    return max(peak(t, s-1), receipts(t, s))
""")
    bonds.new_cells("binding", """
def binding(t, s):
    if s == 0 or receipts(t, s) > peak(t, s-1):
        return s
    return binding(t, s-1)
""")
    return data, outer, assets, bonds


def _options():
    return dict(
        kind="generic",
        axes=dict(t="N", u="N", p="P", d="D", s={"start": -1, "stop": "S - 1"}),
        constraints=["D * 2 <= N", "S >= 1"],
        parameters={key: "Data." + key for key in ("N", "P", "D", "S")},
        domains={
            "Book.Valuation.discount": {"u": "N + 1"},
            **{f"Bonds.{cell}": {"s": "S"} for cell in ("holding", "receipts", "peak", "binding")},
        },
        types={"Bonds.binding": "i64"},
        inputs={
            "market": {"source": "Data.market", "shape": ["N"]},
            "opening": "Data.opening",
            "trial_opening": {"source": "Data.trial_opening", "trial": True},
        },
        operations={"trade": {"source": "Data.make_trade", "factory": True,
                               "writes": ["positions"], "axis": "t"}},
        outputs={
            "inventory": "Assets.inventory",
            "default": "Book.default_valuation",
            "bond_receipts": "Bonds.receipts",
            "binding": {"cell": "Bonds.binding", "at": {"s": "S - 1"}},
            "valuation": {"cell": "Book.Valuation.discount", "at": {"u": 0}},
            "funding": "Assets.funding_cash",
            "portfolio": "Assets.portfolio",
            "actual": "Book.payment",
        },
    )


def test_native_generic_report(tmp_path):
    with closing(mx.new_model("GenericSample")) as model:
        data, outer, assets, bonds = _projection(model)
        reference = {
            "valuation": np.array([[[outer[p].Valuation[d, s].discount(0)
                                     for s in range(-1, data.S - 1)] for d in range(data.D)]
                                   for p in range(data.P)]),
            "bond_receipts": np.array([[bonds.receipts(t, s) for s in range(data.S)]
                                       for t in range(data.N)]),
            "binding": np.array([bonds.binding(t, data.S - 1) for t in range(data.N)]),
            "default": np.array([[outer[p].Valuation(d).discount(0) for d in range(data.D)]
                                 for p in range(data.P)]),
            "funding": np.array([assets.funding_cash(t) for t in range(data.N)]),
            "portfolio": np.array([assets.portfolio(t) for t in range(data.N)]),
            "actual": np.array([[outer[p].payment(t) for t in range(data.N)] for p in range(data.P)]),
        }
        from modelx_cython.report_export import export_for_reports

        export_for_reports(model, tmp_path / "GenericSample")
    np.savez(tmp_path / "expected.npz", **reference)
    (tmp_path / "spec.py").write_text(repr({"prepared_loop": {"planner": _options()}}))
    (tmp_path / "sample.py").write_text(
        "from GenericSample import mx_model\n"
        "mx_model.Book[0].Valuation[0, 0].discount(0)\n"
        "mx_model.Assets.funding_cash(0)\n")
    subprocess.run([sys.executable, "-m", "modelx_cython", "GenericSample",
                    "--sample", "sample.py", "--spec", "spec.py"],
                   check=True, cwd=tmp_path)
    script = """
import sys
import numpy as np
from GenericSample_cy import mx_model
from GenericSample_cy._mx_prepared_loop import PreparedReport
def make_trade():
    inventory = 0.0
    def trade(t):
        nonlocal inventory
        inventory += t + 1
        return inventory
    return trade

mx_model.Data.make_trade = make_trade
report = PreparedReport(mx_model)
first = report.run()
np.testing.assert_array_equal(first['inventory'], np.cumsum(np.arange(1, mx_model.Data.N + 1)))
np.testing.assert_array_equal(report.run()['inventory'], first['inventory'])
expected = np.load('expected.npz')
for name in expected.files:
    np.testing.assert_array_equal(first[name], expected[name])
    np.testing.assert_array_equal(report.run()[name], first[name])
assert 'modelx' not in sys.modules
assert report.plan()['scheduler'] == 'isl'
assert 'Assets.fund' in report.plan()['trial_retained']
assert 'Assets.funding_cash' not in report.plan()['trial_invariants']
assert report.memory_stats()['cached_output_bytes'] > 0
assert report.memory_stats()['workspace_bytes'] > 0
assert report.memory_stats()['output_bytes'] == sum(x.nbytes for x in first.values())
assert (report.run(trial={'trial_opening': 100.0})['funding'] > first['funding']).all()
np.testing.assert_array_equal(report.run()['funding'], first['funding'])
def least_feasible(feasible):
    low, high = 0, 1000
    while low < high:
        mid = (low + high) // 2
        if feasible(mid):
            high = mid
        else:
            low = mid + 1
    return high

def reference_trial(amount):
    for i, liability in enumerate(first['portfolio'] * 0.25 + 5.0):
        amount = (amount * 1.125 if i else amount) - liability
        if amount < 0:
            return False
    return True

# The bisection works in integer ticks. Its valuation input is a float.
with np.testing.assert_raises_regex(TypeError, 'trial_opening.*i64'):
    report.run(trial={'trial_opening': 500})
np.testing.assert_array_equal(report.run()['funding'], first['funding'])
assert least_feasible(reference_trial) == least_feasible(
    lambda amount: np.all(report.run(trial={'trial_opening': float(amount)})['funding'] >= 0))
mx_model.Data.opening = 8.0
np.testing.assert_array_equal(report.run()['portfolio'], first['portfolio'])
saved_S = mx_model.Data.S
mx_model.Data.S = 0
try:
    report.rebind()
except ValueError as exc:
    assert 'parameter constraint' in str(exc)
else:
    raise AssertionError('invalid binding was accepted')
np.testing.assert_array_equal(report.run()['portfolio'], first['portfolio'])
mx_model.Data.S = saved_S
report.rebind()
assert (report.run()['portfolio'][1:] > first['portfolio'][1:]).all()
np.testing.assert_array_equal(first['portfolio'], expected['portfolio'])
from types import SimpleNamespace
data_only = SimpleNamespace(Data=mx_model.Data)
detached = PreparedReport(data_only)
for name, value in report.run().items():
    np.testing.assert_array_equal(detached.run()[name], value)
detached.close()
mx_model.Data.P = 0
report.rebind()
empty_book = report.run()
assert empty_book['valuation'].shape == (0, mx_model.Data.D, mx_model.Data.S)
np.testing.assert_array_equal(empty_book['portfolio'], np.zeros(mx_model.Data.N))
np.testing.assert_array_equal(empty_book['binding'], np.zeros(mx_model.Data.N, dtype=np.int64))
report.close()
assert not any(report.memory_stats().values())
mx_model.Data.make_trade = lambda: (lambda t: "invalid")
failure = PreparedReport(mx_model)
try:
    failure.run()
except TypeError as exc:
    assert "must return a f64 scalar" in str(exc)
else:
    raise AssertionError("an invalid operation result was accepted")
mx_model.Data.make_trade = make_trade
failure.rebind()
np.testing.assert_array_equal(failure.run()['inventory'], first['inventory'])
failure.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=tmp_path)


@pytest.mark.parametrize("formula, error", [
    ("return f(t)", "scheduling failed"),
    ("return f(t - 1)", "leave its declared domain"),
    ("return f(t * t) if t else 0.0", "affine integer subset"),
    ("return globals()", "Unsupported call"),
])
def test_generic_diagnostics(tmp_path, formula, error):
    with closing(mx.new_model("Invalid")) as model:
        space = model.new_space("Space")
        space.new_cells("f", "def f(t):\n    " + formula + "\n")
        model.export(tmp_path / "Invalid")
    export = tmp_path / "Invalid"
    with pytest.raises(CompileError, match=error):
        stage_generic_report(export, _units(export), dict(axes={"t": 5}, outputs={"f": "Space.f"}))


def test_calendar_schedule_and_slots(tmp_path):
    with closing(mx.new_model("Calendar")) as model:
        space = model.new_space("Schedule")
        space.new_cells("value", """
def value(t):
    if t < 12:
        return 1.0
    return value(t-1) + value(((t-12)//12)*12)
""")
        model.export(tmp_path / "Calendar")
    export = tmp_path / "Calendar"
    stage_generic_report(export, _units(export),
                         dict(axes={"t": "T"}, parameters={"T": 100}, outputs={"v": "Schedule.value"}))
    plan = json.loads((export / "_mx_prepared_plan.json").read_text())
    program = Program(isl.UnionSet(plan["domain"]), isl.UnionMap(plan["dependencies"]))
    program.check(isl.UnionMap(plan["order"]))
    assert all(value.isdecimal() for value in plan["storage"]["S0"])


def test_bounded_gather_has_a_conservative_relation(tmp_path):
    with closing(mx.new_model("Gather")) as model:
        space = model.new_space("Projection")
        space.lag = np.array([1, 1, 2, 1, 1, 2], dtype=np.int64)
        space.new_cells("amount", """
def amount(t):
    if t < 2:
        return 1.0
    return amount(t-lag[t]) + 0.125
""")
        model.export(tmp_path / "Gather")
    export = tmp_path / "Gather"
    stage_generic_report(export, _units(export), dict(
        axes={"t": 6}, outputs={"v": "Projection.amount"},
        inputs={"lag": {"source": "Projection.lag", "shape": [6], "range": [1, 2], "type": "i64"}},
    ))
    plan = json.loads((export / "_mx_prepared_plan.json").read_text())
    actual = isl.UnionMap(plan["dependencies"])
    assert actual.is_equal(isl.UnionMap("{ S0[i] -> S0[j] : 2 <= j <= 5 and 1 <= j-i <= 2 }"))
    from modelx_cython.loop_compiler.runtime import bind_value
    with pytest.raises(ValueError, match="violates its declared range"):
        bind_value(np.array([1, 3]), "lag", (2,), "int64", (1, 2))


def test_runtime_guard_does_not_speculate_a_failing_cell(tmp_path):
    with closing(mx.new_model("Conditional")) as model:
        space = model.new_space("Projection")
        space.allow = False
        space.new_cells("part", "def part(t): return 1.0 / t")
        space.new_cells("amount", "def amount(t): return part(t) if allow else 0.0")
        model.export(tmp_path / "Conditional")
    export = tmp_path / "Conditional"
    stage_generic_report(export, _units(export), dict(
        axes={"t": 6}, outputs={"v": "Projection.amount"},
        inputs={"allow": {"source": "Projection.allow", "type": "bool"}},
    ))
    plan = json.loads((export / "_mx_prepared_plan.json").read_text())
    assert plan["deferred"] == ["Projection.part"]
    assert set(plan["storage"]) == {key for key, name in plan["statements"].items()
                                    if name == "Projection.amount"}


@pytest.mark.parametrize("reducer, seed", [("min", "5.0"), ("max", "0.0"), ("or", "False"), ("and", "True")])
def test_ordered_reduction_forms(tmp_path, reducer, seed):
    if reducer in ("min", "max"):
        update = f"result = {reducer}(result, key + 1.0)"
    else:
        update = f"result = result {reducer} (key > 2)"
    with closing(mx.new_model("Ordered")) as model:
        space = model.new_space("Report")
        space.count = 3
        space.new_cells("total", f"""
def total():
    result = {seed}
    for key in range(count):
        {update}
    return result
""")
        model.export(tmp_path / "Ordered")
    export = tmp_path / "Ordered"
    stage_generic_report(export, _units(export), dict(
        parameters={"count": "Report.count"}, outputs={"total": "Report.total"},
    ))
    plan = json.loads((export / "_mx_prepared_plan.json").read_text())
    assert len(plan["statements"]) == 2
    assert plan["storage"]["S1"] == ["1"]


def test_nonzero_start(tmp_path):
    with closing(mx.new_model("Start")) as model:
        space = model.new_space("Projection")
        space.start = 2
        space.new_cells("reserve", """
def reserve(t):
    if t == start:
        return 1.0
    return reserve(t-1) * 0.875
""")
        model.export(tmp_path / "Start")
    export = tmp_path / "Start"
    stage_generic_report(export, _units(export), dict(
        axes={"t": {"start": "start", "stop": "start + 8"}},
        parameters={"start": "Projection.start"}, outputs={"v": "Projection.reserve"},
    ))
    plan = json.loads((export / "_mx_prepared_plan.json").read_text())
    expected = isl.UnionSet("[_n0] -> { S0[t] : 0 <= _n0 <= 2147483647 and _n0 <= t < _n0+8 }")
    assert isl.UnionSet(plan["domain"]).is_equal(expected)


def test_scheduled_reads_match_independent_enumeration(tmp_path):
    from random import Random

    from modelx_cython._isl import render

    random = Random(181)
    for case in range(10):
        count = random.randrange(8, 24)
        lags = random.sample(range(1, 7), 2)
        direction = random.choice([-1, 1])
        first, second = lags
        boundary = str(max(lags)) if direction == -1 else str(count - max(lags))
        op = "<" if direction == -1 else ">="
        with closing(mx.new_model(f"Enumerated{case}")) as model:
            space = model.new_space("Projection")
            space.new_cells("amount", f"""
def amount(t):
    if t {op} {boundary}:
        return 1.0
    return amount(t+({direction * first})) + amount(t+({direction * second}))
""")
            export = tmp_path / f"Enumerated{case}"
            model.export(export)
        stage_generic_report(export, _units(export),
                             dict(axes={"t": count}, outputs={"values": "Projection.amount"}))
        plan = json.loads((export / "_mx_prepared_plan.json").read_text())

        def record(call):
            yield f"visited.append({call['args'][0]})"

        by_step = []
        exec("\n".join(render(plan["control"], record, "")), {"visited": by_step})
        assert sorted(by_step) == list(range(count))
        timestamps = {t: position for position, t in enumerate(by_step)}
        edges = [(t + direction * lag, t) for t in range(count) for lag in lags
                 if (t >= max(lags) if direction == -1 else t < count - max(lags))]
        for producer, consumer in edges:
            assert timestamps[producer] < timestamps[consumer]
        for position, t in enumerate(by_step):
            overwritten = {i for i in by_step[:position] if i % int(plan["storage"]["S0"][0]) ==
                           t % int(plan["storage"]["S0"][0])}
            assert all(timestamps[reader] <= position for i, reader in edges if i in overwritten)


def test_long_fixed_lag_does_not_scale_storage_with_horizon(tmp_path):
    with closing(mx.new_model("LongLag")) as model:
        space = model.new_space("Projection")
        space.new_cells("value", """
def value(t):
    if t < 300:
        return 1.0
    return value(t-300) + 1.0
""")
        model.export(tmp_path / "LongLag")
    export = tmp_path / "LongLag"
    stage_generic_report(export, _units(export),
                         dict(axes={"t": "T"}, parameters={"T": 1200}, outputs={"v": "Projection.value"}))
    plan = json.loads((export / "_mx_prepared_plan.json").read_text())
    assert int(plan["storage"]["S0"][0]) <= 300
