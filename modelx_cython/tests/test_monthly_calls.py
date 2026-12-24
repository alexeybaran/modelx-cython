"""Validate source calls and operand semantics before producing either monthly plan."""

import ast
from types import SimpleNamespace

import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython.monthly_planner import _extract
from modelx_cython.report_discovery import discover_report


@pytest.fixture(params=[True, False], ids=["isl", "demand"])
def fixed(request):
    return request.param


def request(body, *, discover=False):
    formulas = {
        "periods": "def periods(): return 5",
        "exposure": "def exposure(t): return t / 3.0",
        "due": "def due(t): return t > 0",
        "amount": "def amount(t):\n    " + body.replace("\n", "\n    "),
    }
    calls = {"cash": ["amount"]}
    if discover:
        pd = pytest.importorskip("pandas")
        source = """
def result_cf(self):
    months = list(range(self.periods()))
    return self.pd.DataFrame({"cash": [self.amount(t) for t in months]},
                             index=self.pd.Index(months, name="t"))
def periods(self): return 5
def exposure(self, t): return t / 3.0
def amount(self, t):
    """ + body.replace("exposure(", "self.exposure(")
        nodes = {n.name: n for n in ast.parse(source).body}
        report = discover_report("Projection.result_cf", nodes, SimpleNamespace(pd=pd), {"pd"})
        calls = report.quantities(nodes, {"pd"})
        formulas, _ = _extract(nodes, [report.horizon, calls["cash"][0]], "data")
    return dict(space="Projection", time_param="t", item_param="idx", refs={}, math_refs=["math"],
                dense_phases={}, data={"rate": {"kind": "scalar", "value": 0.2}},
                horizon_cell="periods", formulas=formulas,
                results=dict(T=5, points=1, quantities=list(calls), calls=calls))


def statements(plan):
    cells = plan.get("demand_cells", plan["month"]["cells"])
    return next(c["stmts"] for c in cells if c["name"] == "amount")


@pytest.mark.parametrize("discover", [True, False], ids=["discovered", "declared"])
def test_round_keyword_has_identical_typed_ir(fixed, discover):
    output = []
    for args in ("exposure(t), ndigits=2", "exposure(t), 2"):
        plan = export_report(request(f"return round({args})", discover=discover), fixed=fixed)
        output.append(statements(plan))
    assert output[0] == output[1]
    result = output[0][0]["x"]
    assert result["op"] == "round_n" and result["n"]["value"] == 2


@pytest.mark.parametrize("discover", [True, False], ids=["discovered", "declared"])
def test_unknown_keyword_cannot_disappear(fixed, discover):
    data = request("return round(exposure(t), digits=2)", discover=discover)
    with pytest.raises(ValueError, match=r"amount:\d+: round: unsupported keyword"):
        export_report(data, fixed=fixed)


@pytest.mark.parametrize("call", [
    "int(t, 10)", "float()", "bool(t, 0)", "abs(t, 0)", "abs()",
    "min(t)", "max(t, default=4)", "min(1, t, key=abs)", "round()",
    "round(t, 2, 3)", "round(number=t)", "round(t, 2, ndigits=4)",
    "round(t, **kw)", "round(*args)", "expm1(t, 2)", "log1p(t, base=2)",
    "math.exp()", "math.erf(t, 2)", "math.log(t, 2)", "math.sqrt(t, key=1)",
    "math.exp(*args)", "data.rate(t)", "data.rate(x=1)", "data.rate(**kw)",
    "exposure()", "exposure(t, 3)", "exposure(t=t)", "exposure(*args)",
    "exposure(t, **kw)", "periods(t)", "range(1, 2, 3, 4)",
])
def test_reject_invalid_calls_before_specialization(fixed, call):
    with pytest.raises(ValueError, match=r"amount:2: "):
        export_report(request(f"return {call}"), fixed=fixed)


@pytest.mark.parametrize("body", [
    "for j in range(2, start=0):\n    pass\nreturn t",
    "if False:\n    return min(t, key=0)\nreturn 2",
    "x = t\nx += abs(t, 0)\nreturn x",
])
def test_reject_before_unrolling_and_constant_folding(fixed, body):
    with pytest.raises(ValueError, match="amount:"):
        export_report(request(body), fixed=fixed)


def test_report_root_key_arity(fixed):
    data = request("return t")
    data["results"]["calls"]["cash"].append(1)
    with pytest.raises(ValueError, match="column 'cash'"):
        export_report(data, fixed=fixed)


@pytest.mark.parametrize("precision", ["2.5", "exposure(t)", "data.rate()"])
def test_round_precision_is_not_silently_truncated(fixed, precision):
    with pytest.raises(ValueError, match="ndigits must be an integer"):
        export_report(request(f"return round(t, ndigits={precision})"), fixed=fixed)


@pytest.mark.parametrize("body", [
    "return t or 9", "return t and 8", "return 4 + (t or 9)",
    "return (t or 9) == 9", "return float(t and 8)",
    "x = t or 9\nreturn x", "return due(t) and exposure(t)",
    "if (t or 9) == 9:\n    return t\nreturn 0",
])
def test_numeric_operands_cannot_be_replaced_by_a_boolean(fixed, body):
    with pytest.raises(ValueError, match="operand-valued and/or"):
        export_report(request(body), fixed=fixed)


@pytest.mark.parametrize("body", [
    "return t > 0 and t < 4", "return due(t) or t == 0",
    "return bool(t or 8)", "return not (t or 8)",
    "return 2 if t and (t or 8) else 4",
    "if t or 8:\n    return 2\nreturn 4",
    "return bool((t or 8) if t < 3 else (t and 9))",
    "return min(3, t, max(t, 9))",
    "return round(math.sqrt(exposure(t) + data.rate()), ndigits=-1)",
])
def test_supported_predicates_boolean_values_and_calls(fixed, body):
    assert statements(export_report(request(body), fixed=fixed))


@pytest.mark.parametrize("key", ["t", "anniversary"])
def test_reassigned_label_remains_an_argument(fixed, key):
    data = request("return premium(t, 2)")
    data["formulas"]["premium"] = f"""def premium({key}, mode):
    mode += 1
    return exposure({key}) * mode"""
    plan = export_report(data, fixed=fixed)
    helpers = plan.get("demand_cells", plan["keyed_functions"] + plan["pure_functions"])
    premium, = [c for c in helpers if c["name"].startswith("premium")]
    assert premium["params"] == [key, "mode"]
    update, result = premium["stmts"]
    assert (update["s"], update["name"]) == ("set_param", "mode")
    # The multiplication must load the updated mode.
    assert result["x"]["b"]["x"] == dict(op="param", type="i64", name="mode")


def test_reassigned_selector_cannot_be_erased_from_a_report_root(fixed):
    data = request("return t")
    data["formulas"]["amount"] = "def amount(t, mode):\n    mode += 1\n    return t * mode"
    data["results"]["calls"]["cash"].append(2)
    with pytest.raises(ValueError, match="reassigned report parameter mode"):
        export_report(data, fixed=fixed)
