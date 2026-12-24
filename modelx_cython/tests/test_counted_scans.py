"""Static proofs for the exit index of a counted search within a monthly Cell."""
import islpy as isl
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython.prepared_loops import _validate
from modelx_cython.tests.test_isl_relations import request


def schedule(formula):
    data = request()
    data["refs"]["years"] = dict(kind="float", value=(3.0).hex())
    data["formulas"].update(due=formula, window="def window(): return 12.0 * years")
    plan = export_report(dict(data, policy_bounds={}), fixed=True)
    _validate(plan, {})
    return next(c for c in plan["month"]["cells"] if c["name"] == "due")


@pytest.mark.parametrize("direction", [-1, 1])
def test_counted_search_preserves_projection_clock(direction):
    start, compare, update = ("t", "t - s < 3.0", "s - 1") if direction < 0 else (
        "t - 5", "s < t - 3", "s + 1")
    phase = schedule(f"""def due(t):
    if t < 3:
        return 0.0
    s = {start}
    while {compare}:
        s = {update}
    return stock(s)
""")
    assert ("stock", -3, -3) in phase["reads"]
    assert any(s["s"] == "while" for s in phase["stmts"])


def test_opening_and_rolling_window_have_distinct_bounds():
    phase = schedule("""def due(t):
    s = t
    w = window()
    while s > 2 and t - s < w:
        s = s - 1
    total = 0.0
    for j in range(s, t):
        total = total + stock(j)
    return total
""")
    access, = phase["accesses"]
    assert ("stock", -36, -1) in phase["reads"]
    assert isl.Map(access["months"]).is_equal(isl.Map("{ [s] -> [t] : 2 <= s < t and t-s <= 36 }"))


def test_policy_specific_settlement_lag_preserves_opening_history():
    data = request()
    data["formulas"]["due"] = """def due(t):
    s = t
    while t - s < cap():
        s = s - 1
    if s < 0:
        return 2.0
    return stock(s)
"""
    plan = export_report(data, fixed=True)
    _validate(plan, {})
    phase = next(c for c in plan["month"]["cells"] if c["name"] == "due")
    access, = phase["accesses"]
    assert ("stock", -10, -2) in phase["reads"]
    assert isl.Map(access["months"]).is_equal(isl.Map("{ [s] -> [t] : s >= 0 and 2 <= t-s <= 10 }"))
    with pytest.raises(ValueError, match="bounded offset"):
        export_report(dict(data, policy_bounds={}), fixed=True)


def test_scan_inside_calendar_helper_cannot_alias_callers_counter():
    data = request()
    data["formulas"]["elapsed"] = """def elapsed(t):
    n = 0
    while n < t:
        n = n + 1
    return n
"""
    data["formulas"]["due"] = """def due(t):
    if t < 3:
        return 0.0
    s = t
    while elapsed(s) > t - 3:
        s = s - 1
    return stock(s)
"""
    plan = export_report(dict(data, policy_bounds={}), fixed=True)
    _validate(plan, {})
    phase = next(c for c in plan["month"]["cells"] if c["name"] == "due")
    assert ("stock", -3, -3) in phase["reads"]


@pytest.mark.parametrize("bound", ["0.0", "-1.0"])
def test_empty_scan_returns_initial_counter(bound):
    phase = schedule(f"""def due(t):
    s = t
    while t - s < {bound}:
        s = s - 1
    return stock(s)
""")
    assert ("stock", 0, 0) in phase["reads"]


@pytest.mark.parametrize("change", ["fractional", "conditional", "mutated", "interrupted"])
def test_unknown_counter_does_not_inherit_initial_value(change):
    source = """def due(t):
    w = window()
    s = t
    while t - s < w:
        s = s - 1
    return stock(s)
"""
    if change == "fractional":
        source = source.replace("w = window()", "w = 2.5")
    elif change == "conditional":
        source = source.replace("s = s - 1", "s = s - 1 if t > 1 else s - 2")
    elif change == "mutated":
        source = source.replace("s = t", "if t > 12:\n        w = 3.5\n    s = t")
    else:
        source = source.replace("s = s - 1", "s = s - 1\n        if s == 7:\n            break")
    with pytest.raises(ValueError, match="bounded offset"):
        schedule(source)
