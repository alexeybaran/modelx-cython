# SPDX-License-Identifier: LGPL-3.0-only
"""Agreement of source, ordinary and prepared calls on financial thresholds."""

from contextlib import closing
import os
import subprocess
import sys

import modelx as mx
import numpy as np
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._numeric import check_scalar_origin, monthly_array
from modelx_cython.tests.test_monthly_provenance import emitted, request


@pytest.mark.parametrize("fixed", [True, False])
def test_bool_storage_and_rebinding(fixed):
    config = request(np.array([True]), "def credit(t): return data.rate()[idx] + data.rate()[idx]")
    fields, source = emitted(config, fixed)
    assert fields["rate"]["boolean"]
    assert "'rate', 'bool')" in source
    assert monthly_array(np.array([True]), "rate", "bool").dtype.kind == "b"
    with pytest.raises(ValueError, match="Boolean input"):
        monthly_array(np.array([1]), "rate", "bool")
    with pytest.raises(ValueError, match="integers"):
        monthly_array(np.array([True]), "rate", "i64")


@pytest.mark.parametrize("fixed", [True, False])
def test_policy_parameter_identity(fixed):
    # The same lexical binding rules must cover formal arguments and locals.
    for parameter in ("idx", "other"):
        helpers = {"lookup": f"def lookup({parameter}): return data.rate()[{parameter}]"}
        fields, source = emitted(request([100.], "def credit(t): return lookup(t%1)", **helpers), fixed)
        assert fields["rate"]["role"] == "table"
        assert "p_" + parameter in source
    fields, _ = emitted(request([100.], "def credit(t):\n    idx = 0\n    return data.rate()[idx]"), fixed)
    assert fields["rate"]["role"] == "table"


@pytest.mark.parametrize("fixed", [True, False])
def test_scalar_predicate_kind_through_helpers(fixed):
    simple = request([20.], "def credit(t): return 100. if flag(t) + flag(t) else 0.",
                     flag="def flag(t): return True")
    emitted(simple, fixed)
    formula = "def credit(t): return (flag(t) + flag(t) + flag(t)) * 100."
    flag = "def flag(t): return data.rate()[idx] > 10."
    for values, expected in (([20.], "python"), (np.array([20.]), "numpy")):
        fields, _ = emitted(request(values, formula, flag=flag), fixed)
        assert fields["rate"]["boolean_origin"] == expected
    with pytest.raises(ValueError, match="ambiguous scalar origin"):
        export_report(request(np.array([20.]), formula,
                              flag="def flag(t): return data.rate()[idx] > 10. if t else True"), fixed=fixed)
    with pytest.raises(ValueError, match="Boolean arithmetic"):
        check_scalar_origin([20.], "rate", "numpy")
    with pytest.raises(ValueError, match="Boolean arithmetic"):
        check_scalar_origin(np.array([20.]), "rate", "python")


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("expression", [
    "data.rate()[idx] / 3", "max(data.rate()[idx], 0.)",
    "(data.rate()[idx] if t else 0.)"
])
def test_value_losing_integer_promotions_checked_before_use(fixed, expression):
    fields, source = emitted(request([2**53 + 1], f"def credit(t): return {expression}"), fixed)
    assert "comparison_float(&s.err," in source


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_native_policy_keys_labels_and_event_arithmetic(tmp_path, engine):
    pd = pytest.importorskip("pandas")
    with closing(mx.new_model("Valuation")) as model:
        d = model.new_space("Data")
        d.pd, d.np = pd, np
        d.new_cells("model_point_table", "lambda: [0,1]")
        d.new_cells("curve", "lambda: pd.Series([.1, .0], index=[1,0])")
        d.new_cells("benefit", "lambda: [300.,900.]")
        d.new_cells("ids", "lambda: [9007199254740993,9007199254740995]")
        d.new_cells("years", "lambda: np.array([120.,12.])")
        d.new_cells("months", "lambda: np.array([12.,120.])")
        p = model.new_space("Projection", formula="lambda idx: None")
        p.data, p.pd = d, pd
        for source in (
            "def proj_len(): return 2",
            "def helper(idx): return data.benefit()[idx]",
            "def indexed(t): return helper(t % 2)",
            "def rate(t): return data.curve()[t]",
            "def amount(t): return ((data.years()[idx] > 10.) + (data.months()[idx] > 10.)) * 100.",
            "def rounded(t): return 100. if round(data.ids()[idx]) == 9007199254740993 else 0.",
            "def identifier(t): return 9007199254740992 + t",
            "def digital(t): return 100. if identifier(t) == 9007199254740992.0 else 0.",
            """def result_cf():
    periods = list(range(proj_len()))
    return pd.DataFrame({
        "indexed": [indexed(t) for t in periods],
        "rate": [rate(t) for t in periods],
        "amount": [amount(t) for t in periods],
        "rounded": [rounded(t) for t in periods]
        }, index=pd.Index(periods, name="t"))""",
        ):
            p.new_cells(source.split("(")[0].split()[1], source)
        model.export(tmp_path / "Valuation")
    (tmp_path / "sample.py").write_text("""
from Valuation import mx_model
for i in range(2):
    mx_model.Projection[i].result_cf()
    for t in range(2):
        mx_model.Projection[i].digital(t)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Valuation", "--no-spec",
                    "--report", "Projection.result_cf", "--report-months", "2",
                    "--report-engine", engine], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, "-c", """
from Valuation import mx_model as ref
from Valuation_cy import mx_model
from Valuation_cy._mx_prepared_loop import PreparedLoop, QUANTITIES
import numpy as np
expected = np.stack([ref.Projection[i].result_cf().to_numpy().T for i in range(2)])
report = PreparedLoop(mx_model.Projection)
np.testing.assert_array_equal(report.shipped(), expected)
np.testing.assert_array_equal(report.totals(2), expected.sum(axis=0))
np.testing.assert_array_equal(report.compensated_totals(2), expected.sum(axis=0))
for i in range(2):
    p = mx_model.Projection[i]
    for k, name in enumerate(QUANTITIES):
        np.testing.assert_array_equal([getattr(p, name)(t) for t in range(2)], expected[i, k])
    np.testing.assert_array_equal([p.digital(t) for t in range(2)], [100., 0.])
"""], cwd=tmp_path, env=env, check=True)
