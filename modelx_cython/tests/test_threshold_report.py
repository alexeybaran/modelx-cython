"""Native first-hit queries share the report's schedule, values and policy bounds."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import modelx as mx
import pytest


@pytest.mark.parametrize("keyed,above", [(True, False), (False, False), (True, True)])
def test_checked_threshold_with_policy_horizons(tmp_path, keyed, above):
    with closing(mx.new_model("Scan")) as model:
        data = model.new_space("Data")
        data.new_cells("model_point_table", "lambda: [0, 1]")
        data.new_cells("level", "lambda: [4., 7.]")
        p = model.new_space("Projection", formula="lambda idx: None")
        p.data = data
        p.new_cells("length", "def length(): return 5")
        p.new_cells("balance", "def balance(t): return data.level()[idx] if t == 0 else balance(t-1) - 1.")
        if above:
            p.new_cells("hit", "def hit(t): return balance(t) <= 2.0")
        model.export(tmp_path / "Scan")
    method = "first_at_or_above" if above else "first_at_or_below"
    planner = dict(months=5, horizon_cell="length", bind_horizon=True, bound_override="length",
                   quantities={"net": "hit" if above else "balance"}, **{method: "net"})
    if keyed:
        planner["row_key"] = "model_point_table"
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Projection", planner=planner))))
    (tmp_path / "sample.py").write_text("""
from Scan import mx_model
for i in range(2):
    p = mx_model.Projection[i]
    p.balance(p.length() - 1)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), str(Path(__file__).resolve().parents[2]),
                                                       os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, "-m", "modelx_cython", "Scan"], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, "-c", f"above = {above!r}\nmethod = {method!r}\n" + """
import numpy as np
from Scan_cy import mx_model
from Scan_cy._mx_prepared_loop import PreparedLoop

p = mx_model.Projection
book = PreparedLoop(p)
starts = np.zeros(2, dtype=np.int64)
search = getattr(book, method)
threshold = 0.5 if above else 2.0
if book.row_keys is not None:
    assert book.row_keys == (0, 1)
    for bad_keys in (None, (1, 0)):
        with np.testing.assert_raises_regex(ValueError, "row order"):
            search(starts, threshold, row_keys=bad_keys)
        with np.testing.assert_raises_regex(ValueError, "row order"):
            PreparedLoop(p, bound_values_override=[2, 3], override_row_keys=bad_keys)
options = {"row_keys": (0, 1)} if book.row_keys is not None else {}
np.testing.assert_array_equal(search(starts, threshold, **options), [2, -1])
np.testing.assert_array_equal(search(np.array([3, 5], dtype=np.int64), threshold, **options), [3, -1])
np.testing.assert_array_equal(search(starts, 0. if above else 3., **options), [0, 0] if above else [1, 4])
short = PreparedLoop(p, bound_values_override=np.array([2, 3], dtype=np.int64), override_row_keys=book.row_keys)
np.testing.assert_array_equal(getattr(short, method)(starts, threshold, **options), [-1, -1])
values = np.array([[4.,3.,2.,1.,0.], [7.,6.,5.,4.,3.]])
np.testing.assert_array_equal(book.shipped()[:, 0], values <= 2. if above else values)
for begin, threshold in [(-starts - 1, 1.), (starts[:1], 1.), (starts, np.nan)]:
    with np.testing.assert_raises(ValueError):
        search(begin, threshold, **options)
with np.testing.assert_raises((TypeError, ValueError)):
    PreparedLoop(p, bound_values_override=np.array([2.1, 3.]), override_row_keys=book.row_keys)
"""], cwd=tmp_path, env=env, check=True)
