"""Financial and scheduling contracts of the monthly report emitters."""
from contextlib import closing
import json
import os
import subprocess
import sys

import modelx as mx
import numpy as np
import pytest

from modelx_cython.prepared_loops import _order_initializers, _validate


def _cell(name, *expressions):
    return dict(name=name, stmts=[dict(s="return", x=dict(op=op, name=n)) for op, n in expressions])


def test_initializer_order_through_time_and_keyed_helpers():
    premium = _cell("premium", ("call_pure", "fx"))
    plan = dict(constants=[premium, _cell("spot"), _cell("path"), _cell("code")],
                pure_functions=[_cell("fx", ("const_ref", "spot"), ("call_keyed", "lookup"))],
                keyed_functions=[_cell("lookup", ("const_ref", "path"), ("const_ref", "code"))])
    _order_initializers(plan)
    assert plan["constants"][-1] is premium
    plan["keyed_functions"] = [_cell("lookup", ("hist", "balance"))]
    with pytest.raises(ValueError, match="monthly state balance"):
        _order_initializers(plan)


def test_table_access_requires_consistent_policy_axis():
    field = dict(name="q", role="table", shape=[2, 3], dtype="f64")
    read = dict(op="data_table", name="q", per_policy=True, type="f64", idx=[{}])
    cell = dict(name="payment", delay=0, stmts=[dict(s="return", x=read)])
    plan = dict(format="modelx-monthly", version=1, inputs=dict(fields=[field], T=2),
                month=dict(max_delay=0, cells=[cell]), pure_functions=[], keyed_functions=[],
                horizon=dict(constant="length"), constants=[], quantities=[dict(cell="payment", delay=0)])
    _validate(plan, {})
    assert field["per_policy"] is True
    read.update(per_policy=False, idx=[{}, {}])
    with pytest.raises(ValueError, match="table axes"):
        _validate(plan, {})


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_native_monthly_semantics(tmp_path, engine):
    """Run the actual prepared extension on a mixed-duration policy book."""
    with closing(mx.new_model("Financial")) as model:
        data = model.new_space("Data")
        data.curve = np.asfortranarray(np.arange(12.0).reshape((4, 3)))
        data.new_cells("model_point_table", "lambda: [1, 2, 3, 4]")
        data.new_cells("wait", "lambda: [0, 1, 0, 1]")
        data.new_cells("length", "lambda: [3, 2, 3, 3]")
        data.new_cells("amount", "lambda: [1e16, 1.0, 1.0, -1e16]")
        data.new_cells("coi", "lambda: [102.0, -102.0, 102.0, 102.0]")
        data.new_cells("precision", "lambda: [2, 2, -1, 29]")
        projection = model.new_space("Projection", formula="lambda idx: None")
        projection.data = data
        projection.new_cells("proj_len", "def proj_len(): return data.length()[idx]")
        projection.new_cells("premium", """
def premium(t):
    return 100.0 / (t + 1 - data.wait()[idx])
""")
        projection.new_cells("paid", """
def paid(t):
    if t < data.wait()[idx]:
        return 0.0
    return premium(t)
""")
        projection.new_cells("credit", """
def credit(t):
    return round(0.65 * (data.coi()[idx] / 12.0), data.precision()[idx])
""")
        projection.new_cells("flow", "def flow(t): return data.amount()[idx] + 0.0 * t")
        projection.new_cells("rate", "def rate(t): return data.curve[idx, t]")
        model.export(tmp_path / "Financial")
    options = dict(engine=engine, months=3, quantities={n: n for n in ("paid", "credit", "flow", "rate")})
    spec = {"prepared_loop": {"space": "Projection", "planner": options}}
    (tmp_path / "spec.py").write_text(repr(spec))
    (tmp_path / "sample.py").write_text("""
from Financial import mx_model
for i in range(4):
    p = mx_model.Projection[i]
    for t in range(p.proj_len()):
        p.paid(t)
        p.credit(t)
        p.flow(t)
        p.rate(t)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Financial",
                    "--spec", "spec.py", "--sample", "sample.py"], cwd=tmp_path, env=env, check=True)
    plan = json.loads((tmp_path / "Financial_cy" / "_mx_prepared_plan.json").read_text())
    assert plan.get("mode", "isl") == engine
    subprocess.run([sys.executable, "-c", """
import numpy as np
from Financial_cy import mx_model
from Financial_cy._mx_prepared_loop import PreparedLoop
report = PreparedLoop(mx_model.Projection)
data = mx_model.Data
cube = report.shipped()
np.testing.assert_array_equal(cube[1,0], [0.0, 100.0, 0.0])
np.testing.assert_array_equal(cube[:,1,0], [5.53, -5.53, 10.0, 5.525])
assert report.totals(4)[2,0] == 0.0
assert report.compensated_totals(4)[2,0] == 2.0
expected = np.zeros((4,3))
compensation = np.zeros_like(expected)
for i, length in enumerate(data.length()):
    y = cube[i,:,:length] - compensation[:,:length]
    result = expected[:,:length] + y
    compensation[:,:length] = (result - expected[:,:length]) - y
    expected[:,:length] = result
np.testing.assert_array_equal(report.compensated_totals(4), expected)
# A Fortran-order source is already layout-compatible. Binding must still snapshot.
table = np.asarray(data.curve)
table[0,0] = 77.0
data.coi()[0] = 0.0
np.testing.assert_array_equal(report.shipped(), cube)
rebound = PreparedLoop(mx_model.Projection).shipped()
assert rebound[0,1,0] == 0.0 and rebound[0,3,0] == 77.0
# Exercise both the FMA correction and the extreme-precision path. Rebind
# after each change so these tests use new snapshots.
for digits in (-2, 0, 1, 2, 4, 22, 23, 29, 300):
    half = 2.5 * (10.0 ** -digits) * 12.0 / 0.65
    for x in (half, -half, np.nextafter(half, np.inf), np.nextafter(half, 0.0)):
        data.coi()[0] = float(x)
        data.precision()[0] = digits
        v = PreparedLoop(mx_model.Projection).shipped()[0,1,0]
        assert v == round(0.65 * (float(x) / 12.0), digits)
data.coi()[0], data.precision()[0] = 0.0, 2
# Physically increase the book. Repeating the row number in totals is insufficient.
for f in (data.model_point_table, data.length, data.wait, data.coi, data.precision, data.amount):
    values = f()
    values.extend(values.copy())
data.curve = np.asfortranarray(np.vstack((table, table + 100.0)))
doubled = PreparedLoop(mx_model.Projection).shipped()
assert doubled.shape == (8, 4, 3)
np.testing.assert_array_equal(doubled[4,3], [177., 101., 102.])
np.testing.assert_array_equal(doubled[:4], rebound)
for invalid in (0.2, np.uint64(2**63)):
    original = data.wait().copy()
    data.wait()[:] = [invalid] * 8
    try:
        PreparedLoop(mx_model.Projection)
    except ValueError as exc:
        assert 'wait' in str(exc)
    else:
        raise AssertionError('lossy rebind')
    data.wait()[:] = original
data.curve = np.zeros((8, 2))
try:
    PreparedLoop(mx_model.Projection)
except ValueError as exc:
    assert 'curve' in str(exc)
else:
    raise AssertionError('invalid non-policy table axis accepted')
"""], cwd=tmp_path, env=env, check=True)


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_native_guarded_domains_and_checked_arguments(tmp_path, engine):
    """Prior-month state, a guarded lookahead, optional decisions and domain failures."""
    import math
    with closing(mx.new_model("Valuation")) as model:
        data = model.new_space("Data")
        data.new_cells("model_point_table", "lambda: [0]")
        data.new_cells("cutoff", "lambda: [4]")
        data.new_cells("amount", "lambda: [4.0]")
        projection = model.new_space("Projection", formula="lambda idx: None")
        projection.data = data
        projection.math = math
        projection.new_cells("proj_len", "def proj_len(): return 4")
        projection.new_cells("reserve", """
def reserve(t):
    if t >= proj_len():
        raise ValueError('unused closing month')
    return 1.0 if not t else reserve(t-1) + 1.0
""")
        projection.new_cells("check", """
def check(t):
    if t >= data.cutoff()[idx]:
        raise ValueError('invalid date')
    return t
""")
        projection.new_cells("rate", "def rate(t): return 100 // t")
        projection.new_cells("unit", "def unit(t): return math.sqrt(float(data.amount()[idx]))")
        projection.new_cells("expired", """
def expired(t):
    if not t:
        return False
    return expired(t - 1) or t >= data.cutoff()[idx]
""")
        projection.new_cells("exit_count", """
def exit_count(t):
    if expired(t) or not expired(t + 1):
        return 0.0
    return 1.0
""")
        projection.new_cells("checked_loop", """
def checked_loop(t):
    x = 0
    while 1.0 / data.amount()[idx] == 0.0:
        x += 1
    return x
""")
        projection.new_cells("paid", """
def paid(t):
    opening = reserve(check(t)) + checked_loop(t)
    closing = reserve(t+1) if t+1 < proj_len() else 0.0
    return opening + closing + (float(rate(t)) if t else 0.0) + unit(t)
""")
        model.export(tmp_path / "Valuation")
    planner = dict(engine=engine, months=4, quantities=dict(paid="paid", exits="exit_count"))
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Projection", planner=planner))))
    (tmp_path / "sample.py").write_text("""
from Valuation import mx_model
p = mx_model.Projection[0]
for t in range(p.proj_len()):
    p.paid(t)
    p.exit_count(t)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Valuation", "--spec", "spec.py",
                    "--sample", "sample.py"], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, "-c", """
import numpy as np
from Valuation_cy import mx_model
from Valuation_cy._mx_prepared_loop import PreparedLoop
def run():
    return PreparedLoop(mx_model.Projection).shipped()
expected = [[[5., 107., 59., 39.], [0., 0., 0., 1.]]]
np.testing.assert_array_equal(run(), expected)
data = mx_model.Data
for field, bad, flag in [(data.cutoff(), 3, 8), (data.amount(), -1.0, 256), (data.amount(), 0.0, 2)]:
    old, field[0] = field[0], bad
    try:
        run()
    except ValueError as exc:
        assert exc.args[0][1] & flag, exc
    else:
        raise AssertionError('Missing error for an evaluated expression')
    field[0] = old
np.testing.assert_array_equal(run(), expected)
"""], cwd=tmp_path, env=env, check=True, timeout=30)
