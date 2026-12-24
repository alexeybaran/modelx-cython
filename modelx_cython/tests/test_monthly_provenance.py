# SPDX-License-Identifier: LGPL-3.0-only
"""The fixed and demand paths must agree about which scalar owns rounding."""

from types import SimpleNamespace

import numpy as np
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._monthly.provenance import check_rounding_input
from modelx_cython.monthly_planner import _sample_inputs
from modelx_cython.prepared_loops import _emitter, _validate


def request(values, formula, **helpers):
    data = SimpleNamespace(rate=lambda: values, digits=lambda: [2])
    fields, _ = _sample_inputs(data, ["rate", "digits"])
    return dict(space="Projection", time_param="t", item_param="idx", horizon_cell="length",
                refs={}, math_refs=[], dense_phases={}, data=fields,
                formulas=dict(length="def length(): return 2", credit=formula, **helpers),
                results=dict(T=2, points=1, quantities=["credit"], calls={"credit": ["credit"]}))


def emitted(config, fixed):
    plan = export_report(config, fixed=fixed)
    _validate(plan, {})
    source = _emitter(plan, {}, "Policy._mx_classes", "_c_Projection").render()
    return {field["name"]: field for field in plan["inputs"]["fields"]}, source


@pytest.mark.parametrize("fixed", [True, False])
def test_array_rounding_requires_explicit_python_conversion(fixed):
    rate = np.array([2.675])
    assert round(rate[0], 2) == 2.68
    assert round(float(rate[0]), 2) == 2.67
    with pytest.raises(ValueError, match=r"credit:1: round.*NumPy scalar.*data.rate"):
        export_report(request(rate, "def credit(t): return round(data.rate()[idx], 2)"), fixed=fixed)
    for conversion in ("float", "int"):
        formula = f"def credit(t): return round({conversion}(data.rate()[idx]), 2)"
        fields, source = emitted(request(rate, formula), fixed)
        assert "scalar_origin" not in fields["rate"]
        assert "check_rounding_input" not in source


@pytest.mark.parametrize("fixed", [True, False])
def test_python_sequence_proof_is_checked_again_at_bind(fixed):
    formula = "def credit(t): return round(0.65 * (data.rate()[idx] / 12.0), data.digits()[idx])"
    fields, source = emitted(request([102.], formula), fixed)
    assert fields["rate"]["scalar_origin"] == "python"
    assert "scalar_origin" not in fields["digits"]
    assert "check_rounding_input('rate', self.data.rate())" in source
    assert check_rounding_input("rate", [102.]) == [102.]
    for invalid in (np.array([102.]), [102., np.float64(2.675)]):
        with pytest.raises(ValueError, match="rate.*Python scalars"):
            check_rounding_input("rate", invalid)
        with pytest.raises(ValueError, match="data.rate"):
            export_report(request(invalid, formula), fixed=fixed)


@pytest.mark.parametrize("fixed", [True, False])
def test_argument_return_and_local_flow(fixed):
    config = request(np.array([2.675]), "def credit(t): return charge(rate(t))",
                     rate="def rate(t): return data.rate()[idx]",
                     charge="""def charge(x):
    fee = 0.0
    if x > 0:
        fee = x * 1.0
    return round(fee, 2)
""")
    with pytest.raises(ValueError, match=r"charge:5: round.*data.rate"):
        export_report(config, fixed=fixed)
    config["formulas"]["charge"] = """def charge(x):
    fee = x
    fee = float(fee)
    return round(fee, 2)
"""
    fields, source = emitted(config, fixed)
    assert "scalar_origin" not in fields["rate"]
    assert "check_rounding_input" not in source


@pytest.mark.parametrize("fixed", [True, False])
def test_scalar_data_and_recursive_return(fixed):
    config = request(np.float64(2.675), "def credit(t): return round(amount(t), 2)",
                     amount="def amount(t): return data.rate() if t == 0 else amount(t - 1) + 1.")
    with pytest.raises(ValueError, match=r"credit:1: round.*data.rate"):
        export_report(config, fixed=fixed)
    config["formulas"]["amount"] = "def amount(t): return float(data.rate()) if t == 0 else amount(t - 1) + 1."
    fields, source = emitted(config, fixed)
    assert "scalar_origin" not in fields["rate"]
    assert "check_rounding_input" not in source


@pytest.mark.parametrize("fixed", [True, False])
def test_loop_carried_rate_and_ignored_guard(fixed):
    config = request(np.array([2.675]), """def credit(t):
    x = 0.0
    result = 0.0
    for i in range(t + 1):
        result = round(x, 2)
        x = data.rate()[idx]
    return result
""")
    with pytest.raises(ValueError, match="NumPy scalar.*data.rate"):
        export_report(config, fixed=fixed)
    config["formulas"]["credit"] = "def credit(t): return round(2.675 if data.rate()[idx] > 0 else 0., 2)"
    _, source = emitted(config, fixed)
    assert "check_rounding_input" not in source


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
def test_loop_provenance_follows_back_edges(fixed):
    formula = """def credit(t):
    x = 0.0
    result = 0.0
    for i in range(t + 1):
        result += round(x, 2)
        x = data.rate()[idx]
        x = float(x)
    return result
"""
    fields, _ = emitted(request(np.array([2.675]), formula), fixed)
    assert "scalar_origin" not in fields["rate"]

    skipped_cast = formula.replace("        x = float(x)", "        if t:\n            continue\n        x = float(x)")
    with pytest.raises(ValueError, match="NumPy scalar.*data.rate"):
        export_report(request(np.array([2.675]), skipped_cast), fixed=fixed)


@pytest.mark.parametrize("fixed", [True, False])
def test_missing_origin_and_round_keyword(fixed):
    config = request([2.675], "def credit(t): return round(data.rate()[idx], ndigits=2)")
    fields, _ = emitted(config, fixed)
    assert fields["rate"]["scalar_origin"] == "python"
    del config["data"]["rate"]["scalar_origin"]
    with pytest.raises(ValueError, match="data.rate"):
        export_report(config, fixed=fixed)


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
@pytest.mark.parametrize("alternate, condition", [
    ("1.0", "9007199254740992 + k > 9007199254740992"),
    ("True", "data.rate()[idx] + k >= 2"),
])
def test_implicit_storage_conversion_cannot_change_payment(fixed, alternate, condition):
    formula = f"""def credit(t):
    k = 1 if t == 0 else {alternate}
    return 100. if {condition} else 0."""
    rate = np.array([True])
    source = {"idx": 0, "data": SimpleNamespace(rate=lambda: rate)}
    exec(formula, source)
    assert [source["credit"](t) for t in range(2)] == [100., 0.]
    with pytest.raises(ValueError, match=r"credit:3: mixed scalar kinds"):
        export_report(request(rate, formula), fixed=fixed)


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
@pytest.mark.parametrize("body", [
    "return 9007199254740992 + (1.0 if t else 1)",
    "if t:\n        k = 1.0\n    else:\n        k = 1\n    j = k\n    return 9007199254740992 + j",
    "return 9007199254740992 + stage(t)",
    "return 9007199254740992 + max(1, data.rate()[idx])",
    "k = 1\n    for i in range(t):\n        k = 1.0\n    return 9007199254740992 + k",
    "return helper(1.0 if t else 1)",
    "return (1.0 if t else 1) + (2.0 if t else 9007199254740992)",
])
def test_mixed_kinds_follow_value_paths(fixed, body):
    data = request([1.0], "def credit(t):\n    " + body,
                   stage="def stage(t):\n    if t:\n        return 1.0\n    return 1",
                   helper="def helper(x): return 9007199254740992 + x")
    with pytest.raises(ValueError, match=r"credit:\d+: mixed scalar kinds"):
        export_report(data, fixed=fixed)


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
@pytest.mark.parametrize("formula", [
    "return 9007199254740992 + int(1.0 if t else 1)",
    "return data.rate()[idx] + int(True if t else 1)",
    "return float(max(t, 1.0)) * 2",
    "return 1.5 * (1 if t else 1.0)",
    "return 1.0 if t else 1",
    "return 1 if (1.0 if t else 1) > 0 else 0",
])
def test_explicit_conversions_and_checked_outputs_remain_available(fixed, formula):
    emitted(request(np.array([True]), "def credit(t): " + formula), fixed)


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
@pytest.mark.parametrize("digits", ["0", "ndigits=2"])
def test_round_integer_keeps_threshold_arithmetic_exact(fixed, digits):
    formula = f"""def credit(t):
    return 100. if 9007199254740992 + round(t, {digits}) > 9007199254740992 else 0."""
    source = {}
    exec(formula, source)
    assert [source["credit"](t) for t in range(2)] == [0., 100.]
    plan = export_report(request([1], formula), fixed=fixed)
    _validate(plan, {})
    cells = plan.get("demand_cells", plan["month"]["cells"])
    result, = next(c["stmts"] for c in cells if c["name"] == "credit")
    decision = result["x"]["c"]
    assert decision["op"] == "gt" and decision["b"]["type"] == "i64"
    amount = decision["a"]
    assert amount["op"] == "add" and amount["type"] == "i64"
    assert amount["b"] == {"op": "month", "type": "i64"}
    assert amount["a"]["value"] == decision["b"]["value"] == 9007199254740992


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
@pytest.mark.parametrize("digits", ["-1", "t", "data.digits()[idx]"])
def test_integer_round_requires_proved_identity(fixed, digits):
    data = request([1], f"def credit(t): return round(9007199254740993 + t, {digits})")
    with pytest.raises(ValueError, match="credit:1: integer round requires constant nonnegative ndigits"):
        export_report(data, fixed=fixed)


@pytest.mark.parametrize("fixed", [True, False], ids=["isl", "demand"])
def test_short_circuit_comparison_owner_controls_payment(fixed):
    formula = """def credit(t):
    x = 1 > t > data.rate()[idx]
    return 100. if x + True + True >= 2 else 0."""
    rate = np.array([True])
    source = {"idx": 0, "data": SimpleNamespace(rate=lambda: rate)}
    exec(formula, source)
    assert [source["credit"](t) for t in range(2)] == [0., 100.]
    with pytest.raises(ValueError, match="credit:3: ambiguous scalar origin"):
        export_report(request(rate, formula), fixed=fixed)
    # When the shared operand is NumPy, both possible results have the
    # same owner. An explicit Python bool also resolves the original chain.
    common = formula.replace("1 > t > data.rate()[idx]", "1 > data.rate()[idx] > t")
    fields, _ = emitted(request(rate, common), fixed)
    assert fields["rate"]["boolean_origin"] == "numpy"
    emitted(request(rate, formula.replace("x +", "bool(x) +")), fixed)


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("expression", ["round(x)", "+x", "-x"])
def test_unary_boolean_requires_python_origin(fixed, expression):
    formula = f"""def credit(t):
    x = data.rate()[idx]
    return 100. if {expression} else 0."""
    with pytest.raises(ValueError, match="credit:3: unsupported NumPy Boolean"):
        emitted(request(np.array([True]), formula), fixed)
    fields, _ = emitted(request([True], formula), fixed)
    assert fields["rate"]["boolean_origin"] == "python"
    emitted(request(np.array([True]), formula.replace("x =", "x = bool(").replace("[idx]", "[idx])")), fixed)
