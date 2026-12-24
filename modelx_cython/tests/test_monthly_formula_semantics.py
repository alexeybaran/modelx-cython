# SPDX-License-Identifier: LGPL-3.0-only
"""Financial formulas must retain their Python meaning after specialization."""

import ast
from contextlib import closing
import os
import subprocess
import sys

import modelx as mx
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._formula_semantics import validate_flow


def _function(body):
    return ast.parse("def benefit(t):\n    " + body.replace("\n", "\n    ")).body[0]


@pytest.mark.parametrize("body", [
    "if t:\n    return 2.5\nelse:\n    x = 1.5\nreturn x",
    "if t:\n    x = 3.5\nelse:\n    raise ValueError()\nreturn x",
    "for x in range(3):\n    if t:\n        break\nreturn x",
    "while True:\n    x = 4.5\n    break\nreturn x",
    "x = 0\nfor j in range(t):\n    x += j\nreturn x",
])
def test_flow_merges_only_reachable_exits(body):
    validate_flow(_function(body))


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
@pytest.mark.parametrize("body, reason", [
    ("if t:\n    amount = 100.0\nreturn amount", "before assignment"),
    ("if t:\n    return 200.0", "without a numeric result"),
    ("amount += 100.0\nreturn amount", "before assignment"),
    ("for j in range(t):\n    amount = j\nreturn amount", "before assignment"),
    ("for j in range(2):\n    if t:\n        break\n    amount = j\nreturn amount", "before assignment"),
    ("for j in range(2):\n    if t:\n        continue\n    amount = j\nreturn amount", "before assignment"),
    ("while t:\n    amount = 300\n    break\nreturn amount", "before assignment"),
    ("x = 1.75\nfor x in range(t):\n    pass\nreturn x", "range target x"),
    ("return curve(t)", "changes type of parameter k"),
    ("return data.rate()[1.75]", "requires an integer index"),
    ("return data.rate()[t / 2]", "requires an integer index"),
])
def test_unsafe_formulas_fail_before_emission(fixed, body, reason):
    request = dict(
        time_param="t", item_param="idx", horizon_cell="length", refs={},
        formulas=dict(length="def length(): return 5", benefit=ast.unparse(_function(body)),
                      curve="def curve(k):\n    k = k * 0.125\n    return k"),
        data=dict(rate=dict(kind="array", dtype="float64", shape=[3])),
        results=dict(T=5, points=2, quantities=["net"], calls={"net": ["benefit"]}),
    )
    with pytest.raises(ValueError, match=reason):
        export_report(request, fixed=fixed)


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_native_parameters_specializations_and_overflow_handlers(tmp_path, engine):
    with closing(mx.new_model("Charges")) as model:
        data = model.new_space("Data")
        data.new_cells("model_point_table", "lambda: [10, 11]")
        data.new_cells("mode", "lambda: [0, 0]")
        space = model.new_space("Book", formula="lambda idx: None")
        space.data = data
        space.TERM = 2
        for source in (
            "def proj_len(): return 4",
            "def eligible(t): return 100. if data.mode()[idx] == 9007199254740992.0 else 0.",
            "def charge(t, kind): return 10 * kind + t",
            "def charge_TERM(t): return 99.0 + t",
            "def charge_TERM_1(t): return 30.0 + t",
            "def tax(rate):\n    rate *= 0.8\n    return rate",
            "def net(t): return tax((t + 1) * 0.03125)",
            '''def growth(t):
    x = -2.0 if t < 2 else 2.0
    y = 3 if t == 0 else 2049
    try:
        g = x ** y
        if g - g != 0.0 and x - x == 0.0:
            raise float.__pow__(x, y)
    except OverflowError:
        g = 111.0
    return g''',
            '''def limited(t):
    _mx_power = 15.0
    x = float("inf") if t == 0 else 2.0
    if data.mode()[idx] == 1:
        return x ** 2048
    if data.mode()[idx] == 2:
        x = 0.0
    y = -1 if data.mode()[idx] == 2 else 2048
    try:
        x = x ** y
    except OverflowError:
        x = x + _mx_power
    return x''',
            '''def capped(t):
    base = 2.0
    try:
        value = base ** t
        if value > 2.0:
            raise OverflowError()
    except OverflowError:
        value = 2.0
    return value''',
            '''def restricted(t):
    x = 2.0
    mode = data.mode()[idx]
    try:
        factor = x ** t
        if mode == 3 and factor > 1:
            raise ValueError()
    except OverflowError:
        factor = 4.0
    return factor''',
        ):
            space.new_cells(source.split("(")[0].split()[1], source)
        model.export(tmp_path / "Charges")
    outputs = dict(selected=["charge", "TERM"], literal="charge_TERM", suffix="charge_TERM_1",
                   net="net", growth="growth", limited="limited", capped="capped", restricted="restricted",
                   eligible="eligible")
    options = dict(engine=engine, months=4, quantities=outputs)
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Book", planner=options))))
    (tmp_path / "sample.py").write_text("""
from Charges import mx_model
for t in range(4):
    p = mx_model.Book[0]
    p.charge(t, p.TERM)
    p.charge_TERM(t)
    p.charge_TERM_1(t)
    p.net(t)
    p.eligible(t)
    p.growth(t)
    p.limited(t)
    p.capped(t)
    p.restricted(t)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Charges"], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, "-c", """
import numpy as np
from Charges import mx_model as reference
from Charges_cy import mx_model
from Charges_cy._mx_prepared_loop import PreparedLoop
expected = np.empty((2, 9, 4))
for i in range(2):
    p = reference.Book[i]
    for t in range(4):
        expected[i, :, t] = [p.charge(t, p.TERM), p.charge_TERM(t), p.charge_TERM_1(t),
                             p.net(t), p.growth(t), p.limited(t), p.capped(t), p.restricted(t),
                             p.eligible(t)]
report = PreparedLoop(mx_model.Book)
np.testing.assert_array_equal(report.shipped(), expected)
np.testing.assert_array_equal(report.totals(2), expected.sum(axis=0))
mx_model.Data.mode()[0] = 2**53
assert PreparedLoop(mx_model.Book).shipped()[0, -1, 0] == 100.0
for mode, flag in ((1, 4), (2, 4), (3, 8), (2**53 + 1, 1024)):
    mx_model.Data.mode()[0] = mode
    try:
        PreparedLoop(mx_model.Book).shipped()
    except ValueError as exc:
        assert exc.args[0][1] & flag, exc
    else:
        raise AssertionError("ordinary overflow, power domain failure or explicit refusal was swallowed")
"""], cwd=tmp_path, env=env, check=True)
