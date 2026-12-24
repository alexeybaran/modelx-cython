# SPDX-License-Identifier: LGPL-3.0-only
"""Monthly policy identity and operator dispatch at staging and binding."""

from contextlib import closing
import os
import subprocess
import sys
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pandas as pd
import pytest

from modelx_cython._numeric import auxiliary_input, monthly_array, snapshot_identity
from modelx_cython.monthly_planner import _sample_inputs


def test_declared_labels_and_auxiliary_inputs_follow_lookup_order():
    data = SimpleNamespace(
        policies=pd.Series(["B", "A"], index=[1, 0], dtype="string"),
        amount_keys=pd.Series(["B", "A"], index=[1, 0]),
        amount=pd.Series([25., 100.], index=[1, 0]),
    )
    _, keys = snapshot_identity(data, 2, None, "policies", {"amount": "amount_keys"})
    assert keys == ("A", "B")
    assert dict(zip(keys, monthly_array(data.amount, "amount"))) == {"A": 100., "B": 25.}
    data.policies = ["B", "A"]
    with pytest.raises(ValueError, match="row order.*amount"):
        snapshot_identity(data, 2, None, "policies", {"amount": "amount_keys"})
    starts = pd.Series([1, 0], index=[1, 0])
    assert auxiliary_input(starts, "starts", keys, data.amount_keys) is starts
    for supplied in (None, ["B", "A"]):
        with pytest.raises(ValueError, match="row order"):
            auxiliary_input(starts, "starts", keys, supplied)
    with pytest.raises(ValueError, match="declared row_key"):
        auxiliary_input(starts, "starts", None, keys)


def test_label_or_position_contract_is_fixed_at_staging():
    series = pd.Series([100., 25.], index=[1, 0])
    with pytest.raises(ValueError, match="label lookup"):
        monthly_array(series, "curve", "f64", label_lookup=False)
    with pytest.raises(ValueError, match="label lookup"):
        monthly_array(series.to_numpy(), "curve", "f64", label_lookup=True)


@pytest.mark.parametrize("value", [
    np.array([255], dtype=np.uint8), np.array([2**53 + 1], dtype=np.uint64),
    np.array([32767], dtype=np.int16), np.int32(1), [np.uint8(255), 0],
])
def test_integer_width_must_not_change_arithmetic(value):
    data = SimpleNamespace(amount=value)
    with pytest.raises(ValueError, match="amount.*signed 64-bit"):
        _sample_inputs(data, ["amount"])
    with pytest.raises(ValueError, match="amount.*signed 64-bit"):
        monthly_array(value, "amount", "i64")


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_native_series_and_boolean_selection(tmp_path, engine):
    with closing(mx.new_model("Indexed")) as model:
        d = model.new_space("Data")
        d.pd = pd
        d.np = np
        for name, definition in {
            "model_point_table": "[0,1]",
            "keys": "pd.Series(['B','A'], index=[1,0])",
            "amount_keys": "pd.Series(['B','A'], index=[1,0])",
            "curve": "pd.Series([0.10,0.02], index=[1,0])",
            "history": "[100.,200.]",
            "amount": "pd.Series([25.,100.], index=[1,0])",
            "lag": "[0,0]",
            "active": "np.array([True, True])",
        }.items():
            d.new_cells(name, f"lambda: {definition}")
        p = model.new_space("Projection", formula="lambda idx: None")
        p.data = d
        for name, expr in {
            "proj_len": "2",
            "pay": "data.amount()[idx] * data.curve()[t - data.lag()[idx]]",
            "prev": "data.history()[t - 1]",
            "predicate": "data.amount()[idx] > 10.",
            "count": "(max(predicate(t), predicate(t)) + abs(predicate(t))) * 100.",
            "both": "(min(data.active()[t], data.amount()[idx] > 0.) + predicate(t)) * 100.",
            "python_count": "(abs(t >= 0) + (t >= 0)) * 100.",
        }.items():
            p.new_cells(name, f"def {name}({'' if name == 'proj_len' else 't'}): return {expr}")
        model.export(tmp_path / "Indexed")

    names = ["pay", "prev", "count", "both", "python_count"]
    planner = dict(engine=engine, months=2, row_key="keys", input_row_keys={"amount": "amount_keys"},
                   quantities={k: k for k in names})
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Projection", planner=planner))))
    (tmp_path / "sample.py").write_text(f"""
from Indexed import mx_model
for i in range(2):
    for name in {names!r}:
        getattr(mx_model.Projection[i], name)(1)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Indexed"], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, "-c", """
import numpy as np
from Indexed import mx_model as ref
from Indexed_cy import mx_model
from Indexed_cy._mx_prepared_loop import PreparedLoop, QUANTITIES
expected = [[[getattr(ref.Projection[i], n)(t) for t in range(2)] for n in QUANTITIES] for i in range(2)]
report = PreparedLoop(mx_model.Projection)
assert report.row_keys == ("A", "B")
np.testing.assert_array_equal(report.shipped(), expected)
assert report.shipped()[0, 1:, 0].tolist() == [200., 100., 100., 200.]
mx_model.Data.lag()[0] = 1
with np.testing.assert_raises(ValueError) as failure:
    PreparedLoop(mx_model.Projection).shipped()
assert failure.exception.args[0][1] & 1, failure.exception
mx_model.Data.amount_keys().iloc[:] = ["A", "B"]
with np.testing.assert_raises_regex(ValueError, "row order"):
    PreparedLoop(mx_model.Projection)
"""], cwd=tmp_path, env=env, check=True)


@pytest.mark.parametrize("values", [[1, 1.0], [True, 1], [0., np.bool_(False)], [(1,), (np.float64(1),)]])
def test_monthly_lists_cannot_erase_integer_or_boolean_dispatch(values):
    with pytest.raises(ValueError, match="premium.*mixes scalar kinds"):
        monthly_array(values, "premium")
