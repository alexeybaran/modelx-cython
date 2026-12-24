# SPDX-License-Identifier: LGPL-3.0-only
"""A captured value must already exist on the executing path."""

from contextlib import closing
import json
import os
import subprocess
import sys

import modelx as mx
import numpy as np


def test_native_capture_refuses_future_date_after_wrapped_guard(tmp_path):
    with closing(mx.new_model("Observed")) as model:
        data = model.new_space("Data")
        data.np = np
        data.new_cells("model_point_table", "lambda: [0, 1]")
        data.new_cells("dates", "lambda: np.array([3, 8], dtype=np.int64)")
        space = model.new_space("Projection", formula="lambda row: None")
        space.data = data
        space.new_cells("proj_len", "def proj_len(): return 10")
        space.new_cells("event", "def event(): return data.dates()[row]")
        space.new_cells("balance", "def balance(t): return 10.0 if t == 0 else balance(t-1) + 1.0")
        # ISL can prove event() < 7 over mathematical integers. With int64
        # arithmetic the guard also accepts 8, a future date at month 7.
        space.new_cells("amount", """
def amount(t):
    if t >= 7 and event() >= 0 and event() + 9223372036854775800 < 9223372036854775807:
        return balance(event())
    return 0.0
""")
        model.export(tmp_path / "Observed")

    planner = dict(engine="isl", months=10, capture_events=True, quantities={"amount": "amount"})
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Projection", planner=planner))))
    (tmp_path / "sample.py").write_text("from Observed import mx_model\nmx_model.Projection[0].amount(7)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Observed"], cwd=tmp_path, env=env, check=True)
    plan = json.loads((tmp_path / "Observed_cy" / "_mx_prepared_plan.json").read_text())
    assert any(c["source"] == "balance" and c["reader"] == "amount" for c in plan["captures"])
    subprocess.run([sys.executable, "-c", """
import numpy as np
from Observed import mx_model as reference
from Observed_cy import mx_model
from Observed_cy._mx_prepared_loop import PreparedLoop

with np.errstate(over="ignore"):
    assert reference.Projection[1].amount(7) == 18.0
report = PreparedLoop(mx_model.Projection)
assert report.totals(1)[0, 7] == 13.0
with np.testing.assert_raises(ValueError) as failure:
    report.totals(2)
row, errors, _ = failure.exception.args[0]
assert row == 1 and errors & 8, failure.exception
"""], cwd=tmp_path, env=env, check=True)
