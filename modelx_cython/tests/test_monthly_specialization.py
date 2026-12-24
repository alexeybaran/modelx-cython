# SPDX-License-Identifier: LGPL-3.0-only
"""Specialization may neither identify equal-valued keys nor expand the time axis."""

from contextlib import closing
import os
import subprocess
import sys

import modelx as mx
import pytest

from modelx_cython._monthly import model
from modelx_cython._monthly.planner import export_report


def request(amount, reserve, **extra):
    return dict(time_param="t", item_param="idx", data={}, refs={}, horizon_cell="term",
                formulas=dict(term="def term(): return 2", amount="def amount(t): return " + amount,
                              reserve="def reserve(t, k): return " + reserve, **extra),
                results=dict(T=2, points=1, quantities=["amount"], calls={"amount": ["amount"]}))


@pytest.mark.parametrize("mutual", [False, True])
def test_changing_recursive_coordinates_stay_symbolic(monkeypatch, mutual):
    route = "next_step(t - 1, k)" if mutual else "reserve(t - 1, k + 1)"
    extra = {"next_step": "def next_step(t, j): return reserve(t, j + 1)"} if mutual else {}
    data = request("reserve(t, 0)", "100 + k if t == 0 else " + route, **extra)
    # The time domain has no effect on planning work. Even a tiny budget
    # permits one seed and one symbolic variant of each recursive Cell.
    monkeypatch.setattr(model, "MAX_INSTANCES", 6)
    with pytest.raises(ValueError, match=r"(reserve|next_step):1: .*known only at run time"):
        export_report(data, fixed=True)
    plan = export_report(data, fixed=False)
    variants = [c["params"] for c in plan["demand_cells"] if c["source"] == "reserve"]
    assert variants == [["t"], ["t", "k"]]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("mutual", [False, True])
def test_descending_label_has_a_finite_set_of_instances(fixed, mutual):
    route = "advance(t, k)" if mutual else "reserve(t, k - 1)"
    extra = {"advance": "def advance(t, i): return reserve(t, i - 1)"} if mutual else {}
    data = request("reserve(t, 3)", "100 if k == 0 else " + route, **extra)
    plan = export_report(data, fixed=fixed)
    cells = plan["month"]["cells"] if fixed else plan["demand_cells"]
    assert {c["name"] for c in cells if c["source"] == "reserve"} == {
        "reserve_0", "reserve_1", "reserve_2", "reserve_3"}


def test_recursive_loop_index_is_not_an_unrolled_label(monkeypatch):
    data = request("reserve(t, 0)", "k")
    data["formulas"]["reserve"] = """def reserve(t, k):
    if t == 0:
        return 100 + k
    for j in range(k + 1, k + 2):
        return reserve(t - 1, j)
    return 0"""
    monkeypatch.setattr(model, "MAX_INSTANCES", 4)
    with pytest.raises(ValueError, match=r"reserve:5: .*known only at run time"):
        export_report(data, fixed=True)
    plan = export_report(data, fixed=False)
    assert plan["demand_cells"][-1]["params"] == ["t", "k"]


@pytest.mark.parametrize("fixed", [False, True])
def test_specialization_budget_applies_before_expansion(monkeypatch, fixed):
    data = request("reserve(t, 0) + reserve(t, 1)", "k")
    monkeypatch.setattr(model, "MAX_INSTANCES", 3)
    with pytest.raises(ValueError, match=r"amount:1: reserve: specialization exceeds 3"):
        export_report(data, fixed=fixed)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("value", ["None", "1e400", "2j", "'1'"])
def test_reject_unrepresentable_keys_before_substitution(value, fixed):
    data = request(f"reserve(t, {value})", "100 if k else 0")
    with pytest.raises(ValueError, match=r"amount:1: reserve.k: unsupported specialization constant"):
        export_report(data, fixed=fixed)


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_native_specializations_in_both_orders(tmp_path, engine):
    helpers = {
        "benefit": ("1", "1.0", "100. if 9007199254740992 + k > 9007199254740992 else 0."),
        "rider": ("1", "True", "250. if data.flag()[idx] + k >= 2 else 0."),
        "sign": ("0.0", "-0.0", "k"),
    }
    outputs = []
    with closing(mx.new_model()) as host:
        data = host.new_space("Data")
        data.new_cells("model_point_table", "lambda: [0]")
        data.new_cells("flag", "def flag():\n    import numpy as np\n    return np.array([True])")
        p = host.new_space("Projection", formula="lambda idx: None")
        p.data = data
        p.new_cells("proj_len", "lambda: 2")
        for name, (x, y, body) in helpers.items():
            for suffix, a, b in (("", x, y), ("_reverse", y, x)):
                key = name + suffix
                output = key + "_value"
                p.new_cells(key, f"def {key}(t, k): return {body}")
                p.new_cells(output, f"def {output}(t): return {key}(t, {a}) if t == 0 else {key}(t, {b})")
                outputs.append(output)
        if engine == "demand":
            p.new_cells("reserve", "def reserve(t, k): return 100+k if t==0 else reserve(t-1, k+1)")
            p.new_cells("amount", "def amount(t): return reserve(t, 0)")
            outputs.append("amount")
        host.export(tmp_path / "Labels")
    planner = dict(engine=engine, months=2, quantities={q: q for q in outputs})
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Projection", planner=planner))))
    (tmp_path / "sample.py").write_text(f"""
from Labels import mx_model
for name in {outputs!r}:
    for t in range(2):
        getattr(mx_model.Projection[0], name)(t)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Labels"], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, "-c", """
import numpy as np
from Labels import mx_model as ref
from Labels_cy import mx_model
from Labels_cy._mx_prepared_loop import PreparedLoop, QUANTITIES

def values(host):
    return [[getattr(host.Projection[0], q)(t) for t in range(2)] for q in QUANTITIES]

expected = values(ref)
assert expected[:4] == [[100., 0.], [0., 100.], [250., 0.], [0., 250.]]
for actual in (values(mx_model), PreparedLoop(mx_model.Projection).shipped()[0]):
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
"""], cwd=tmp_path, env=env, check=True)
