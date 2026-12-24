# SPDX-License-Identifier: LGPL-3.0-only
"""Independent source comparisons at numeric and execution boundaries."""

from contextlib import closing
import json
import subprocess
import sys
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython._numeric import monthly_array
from modelx_cython.loop_compiler.frontend import Frontend
from modelx_cython.loop_compiler.runtime import bind_value
from modelx_cython.loop_compiler.scheduling import schedule
from modelx_cython.tests.test_generic_remediation import compile_report


@pytest.mark.parametrize("kind,dtype", [(bool, "uint8"), (np.int64, "int64"), (float, "float64")])
@pytest.mark.parametrize("container", [list, tuple])
def test_nested_masks_are_rejected_before_stacking(kind, dtype, container):
    row = np.ma.array([1, 0], mask=[True, False], dtype=kind)
    value = container([container([row])])
    with pytest.raises(ValueError, match="masked"):
        monthly_array(value, "eligible")
    with pytest.raises(ValueError, match="masked"):
        bind_value(value, "eligible", (1, 1, 2), dtype)
    row.mask = False
    np.testing.assert_array_equal(bind_value(value, "eligible", (1, 1, 2), dtype), [1, 0])


def test_array_promotion_callback_and_guard_survive_rebinding(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.arrays = np
        book.curve = np.ones(2)
        book.keys = [2**53, 2**53 + 1]
        book.allow = np.ones((1, 2), dtype=bool)
        book.trigger = bool
        for name, expr in {
            "snap": "arrays.array([t + 1., t + 2.])",
            "mix": "arrays.array([9007199254740993, t + .25])",
            "rate": "curve[t]",
            "key": "keys[t]",
            "cover": "((snap(t)[0] > 0) + (snap(t)[1] > 0)) * 100.",
            "event": "(trigger(rate(t)) + trigger(rate(t))) * 100.",
            "fee": "400. if int(mix(t)[0]) % 2 else 0.",
            "eligible": "100. if key(t) == 9007199254740992. else 0.",
            "payment": "100. if allow[0][t] else 0.",
        }.items():
            book.new_cells(name, f"def {name}(t): return {expr}")
        outputs = {key: "Book." + key for key in ("cover", "event", "fee", "eligible", "payment")}
        options = dict(axes={"t": 2}, outputs=outputs,
                       inputs=dict(curve=dict(source="Book.curve", shape=[2]),
                                   keys=dict(source="Book.keys", type="i64", shape=[2]),
                                   allow=dict(source="Book.allow", type="bool", shape=[1, 2])),
                       operations=dict(trigger=dict(source="Book.trigger", type="bool")))
        prepared = compile_report(model, options, "NumericBoundary")
        book.trigger = lambda z: z > 0
        report = prepared(model)
        plan = report.plan()
        assert plan["result_types"]["Book.snap"] == "ndarray"
        assert list(plan["statements"].values()).count("Book.snap") == 1
        assert any(r["operations"] == ["trigger"] for r in plan["regions"])

        def check():
            observed = report.run()
            for key in outputs:
                np.testing.assert_array_equal(observed[key], [book.cells[key](t) for t in range(2)])
            return observed

        assert check()["event"][0] == 100
        book.curve = book.curve.tolist()
        book.keys = np.array(book.keys, dtype=np.int64)
        report.rebind()
        previous = check()
        assert previous["event"][0] == 200
        book.allow = [np.ma.array([True, False], mask=[True, False])]
        with pytest.raises(ValueError, match="masked"):
            report.rebind()
        np.testing.assert_array_equal(report.run()["payment"], previous["payment"])


def test_native_sentinel_and_guarded_exception(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.factor = 1.
        book.new_cells("step", "def step(t): return (t - 1) / factor")
        book.new_cells("net", "def net(t):\n    value = step(t)\n    return value")
        prepared = compile_report(model, dict(
            axes={"t": 4}, inputs={"factor": dict(source="Book.factor", trial=True)},
            outputs={"cash": "Book.net"}), "SignedValue")
        report = prepared(model)
        assert [r["mode"] for r in report.plan()["regions"]] == ["native"]
        np.testing.assert_array_equal(report.run()["cash"], [-1., 0., 1., 2.])
        with pytest.raises(ZeroDivisionError):
            report.run(trial={"factor": 0.})
        np.testing.assert_array_equal(report.run()["cash"], [-1., 0., 1., 2.])


@pytest.mark.parametrize("policies,months", [(151, 23), (17, 137)])
def test_layout_score_uses_constrained_extents(policies, months):
    unit = SimpleNamespace(fqname="Product._mx_classes", source="""
class _c_Account:
    def _f_claims(self, p, t):
        return 1. if t == 0 else self.claims(p,t-1) * 0.9
    def _f_reserve(self, p, t):
        return self.claims(p,t) if t == self.T-1 else self.claims(p,t) + self.rate * self.reserve(p,t+1)
""")
    options = dict(parameters={"P": "Account.P", "T": "Account.T"}, axes={"p": "P", "t": "T"},
                   constraints=[f"P <= {policies}", "T >= 1", f"T <= {months}"],
                   inputs={"rate": dict(source="Account.rate", trial=True)},
                   outputs={"opening": dict(cell="Account.reserve", at={"t": 0})})
    for mode, claim_slots in (("retain", policies * months), ("recompute", months)):
        plan = schedule(Frontend([unit], dict(options, trial_cache=mode)))
        costs = [layout["workspace_upper_bytes"] for layout in plan["layouts"]]
        assert costs[plan["selected_layout"]] == min(costs) == 8 * (claim_slots + 1)


def test_explain_generic_partition_and_preserve_package(tmp_path):
    with closing(mx.new_model("Staged")) as model:
        book = model.new_space("Book")
        book.operation = abs
        book.new_cells("flow", "def flow(t): return 1. if t == 0 else flow(t-1) + 1.")
        book.new_cells("trade", "def trade(t): return operation(flow(t))")
        book.new_cells("value", "def value(t): return 5. + trade(t)")
        model.export(tmp_path / "Staged")
    options = dict(kind="generic", axes={"t": 4}, outputs={"value": "Book.value"},
                   operations={"operation": {"source": "Book.operation"}})
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(planner=options))))
    (tmp_path / "sample.py").write_text("from Staged import mx_model\nmx_model.Book.value(2)\n")
    package = tmp_path / "Staged_cy"
    package.mkdir()
    marker = package / "old"
    marker.write_text("unchanged")
    result = subprocess.run([sys.executable, "-m", "modelx_cython", "Staged", "--spec", "spec.py",
                             "--sample", "sample.py", "--native-arithmetic", "--explain-report"],
                            cwd=tmp_path, check=True, capture_output=True, text=True)
    plan = json.loads(result.stdout)
    assert plan["scheduler"] == "isl"
    regions = {tuple(r["cells"]): r for r in plan["regions"]}
    assert regions["Book.trade",]["operations"] == ["operation"]
    assert regions["Book.trade",]["reads"] == ["Book.flow"]
    assert regions["Book.value",]["reads"] == ["Book.trade"]
    assert marker.read_text() == "unchanged" and not (tmp_path / "setup.py").exists()
