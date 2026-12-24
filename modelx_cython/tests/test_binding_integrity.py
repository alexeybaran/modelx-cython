# SPDX-License-Identifier: LGPL-3.0-only
"""Exercise the native binding as an exported package, including wrong builds."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython._numeric import monthly_array, snapshot_identity
from modelx_cython.loop_compiler.runtime import bind_value, size
from modelx_cython.monthly_planner import _sample_inputs


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"), reason="Linux loader regression")
def test_optimized_away_power_imports_in_isolation(tmp_path):
    """A load-time resolver once crashed before a single report instruction ran."""
    header_dir = Path(__file__).resolve().parents[1] / "_monthly"
    source = tmp_path / "valuation.cpp"
    source.write_text("""
#include "pyrt.h"
extern "C" double discount(double yield_rate) {
    i64 err = 0;
    return pow_d_(&err, 1.0 + yield_rate, 0.0);
}
""")
    subprocess.run(["g++", "-O2", "-fPIC", "-shared", "-I", str(header_dir), str(source),
                    "-o", "valuation.so"], cwd=tmp_path, check=True)
    subprocess.run([sys.executable, "-c", """
import ctypes
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
discount = ctypes.CDLL("./valuation.so").discount
discount.restype = ctypes.c_double
discount.argtypes = [ctypes.c_double]
assert discount(.05) == 1.
"""], cwd=tmp_path, check=True)


@pytest.mark.parametrize("value", [
    [2**53 + 1, 0.],
    [[np.uint64(2**63), 0.]],
    [np.float32(.1), np.float64(1.)],
    [np.array([.1], dtype=np.float32), [.2]],
    np.asarray([.1], dtype=np.float32),
    np.ma.array([1., 2.], mask=[False, True]),
])
def test_pre_conversion_validation(value):
    with pytest.raises((OverflowError, TypeError, ValueError), match="face"):
        bind_value(value, "face", np.shape(value), "float64")
    with pytest.raises(ValueError, match="face"):
        _sample_inputs(SimpleNamespace(face=value), ["face"])
    with pytest.raises(ValueError, match="face"):
        monthly_array(value, "face", "f64")


def test_range_checks_precede_encoding_and_storage():
    with pytest.raises(OverflowError, match="addressable"):
        size((np.int64(2**32), np.int64(2**32)))
    with pytest.raises(ValueError, match="extent"):
        size((True,))
    with pytest.raises(ValueError, match="declared range"):
        bind_value([1.25], "rate", (1,), "float64", (0, 1))
    flags = bind_value([np.array([True]), [True]], "active", (2, 1), "uint8",
                       (0, 1), boolean_provenance=True)
    assert flags.tolist() == [3, 1]
    rates = bind_value([np.array([1.]), [1.]], "rate", (2, 1), "float64", numeric_provenance=True)
    assert type(rates[0]) is np.float64 and type(rates[1]) is float


def test_unambiguous_identity():
    data = SimpleNamespace(keys=[1, 2], revision=np.uint64(8), rate_keys=[1, 2])
    identity = snapshot_identity(data, 2, "revision", "keys", {"rate": "rate_keys"})
    assert identity == (8, (1, 2))
    data.rate_keys.reverse()
    with pytest.raises(ValueError, match="row order.*rate"):
        snapshot_identity(data, 2, "revision", "keys", {"rate": "rate_keys"})
    data.keys = ["x", "x"]
    with pytest.raises(ValueError, match="Duplicate policy key"):
        snapshot_identity(data, 2, "revision", "keys", {})


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_snapshot_and_native_edge_cases(tmp_path, engine):
    with closing(mx.new_model("Integrity")) as model:
        data = model.new_space("Data")
        data.version = 1
        for name, value in {
            "model_point_table": [1, 2], "keys": [1, 2], "rate_keys": [1, 2],
            "divisor": [-1, -1], "key": [1, 2], "rate": [1., 2.],
        }.items():
            data.new_cells(name, f"lambda: {value!r}")
        p = model.new_space("Projection", formula="lambda idx: None")
        p.data = data
        p.new_cells("proj_len", "def proj_len(): return 2")
        p.new_cells("key_offset", """
def key_offset(t):
    if t:
        return data.key()[idx] // data.divisor()[idx]
    return data.key()[idx] % data.divisor()[idx]
""")
        p.new_cells("amount", "def amount(t): return int(data.rate()[idx]) + t")
        p.new_cells("step", "def step(t): return 2.0 ** data.rate()[idx] + t")
        model.export(tmp_path / "Integrity")
    planner = dict(engine=engine, months=2, input_version="version", row_key="keys",
                   input_row_keys={"rate": "rate_keys"},
                   quantities={name: name for name in ("key_offset", "amount", "step")})
    (tmp_path / "spec.py").write_text(repr(dict(prepared_loop=dict(space="Projection", planner=planner))))
    (tmp_path / "sample.py").write_text("""
from Integrity import mx_model
p = mx_model.Projection[0]
p.key_offset(0)
p.key_offset(1)
p.amount(0)
p.step(0)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))

    def execute(*args, check=True):
        return subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, text=True, check=check,
                              stderr=None if check else subprocess.PIPE)

    execute("-m", "modelx_cython", "Integrity", "--spec", "spec.py", "--sample", "sample.py")
    pkg = tmp_path / "Integrity_cy"
    plan = json.loads((pkg / "_mx_prepared_plan.json").read_text())
    assert len(plan["native_binding"]["fingerprint"]) == 64
    execute("-c", """
from Integrity_cy import _mx_classes
_mx_classes._mx_native_id = "another-build"
try:
    from Integrity_cy._mx_prepared_loop import PreparedLoop
except ImportError as error:
    assert "Incompatible prepared report binding" in str(error), error
else:
    raise AssertionError("Mismatched binding accepted")
""")
    execute("-c", """
import numpy as np
from Integrity_cy import mx_model
from Integrity_cy._mx_prepared_loop import PreparedLoop

p, data = mx_model.Projection, mx_model.Data
report = PreparedLoop(p)
cube = report.shipped()
assert cube.shape == (2, 3, 2)
assert report.input_version == 1 and report.row_keys == (1, 2)
np.testing.assert_array_equal(cube[0], [[0., -1.], [1., 2.], [2., 3.]])
with np.testing.assert_raises(TypeError):
    report.__init__(p)
with np.testing.assert_raises(ValueError):
    PreparedLoop.__new__(PreparedLoop).shipped()
for count in (False, 1.5):
    with np.testing.assert_raises(TypeError):
        report.totals(count)
    with np.testing.assert_raises(TypeError):
        report.compensated_totals(count)

data.version = 2
data.rate_keys().reverse()
with np.testing.assert_raises_regex(ValueError, 'row order'):
    PreparedLoop(p)
np.testing.assert_array_equal(report.shipped(), cube)
assert report.input_version == 1
for cell in (data.keys, data.key, data.rate):
    cell().reverse()
fresh = PreparedLoop(p)
assert fresh.input_version == 2 and fresh.row_keys == (2, 1)
np.testing.assert_array_equal(fresh.shipped(), cube[::-1])
data.key()[0] = -(2**63)
with np.testing.assert_raises(ValueError) as raised:
    PreparedLoop(p).shipped()
assert raised.exception.args[0][1] & 1024
data.key()[0] = 2
for invalid, flag in [(float('nan'), 1024), (float(2**63), 1024), (1024., 4)]:
    data.rate()[0] = invalid
    with np.testing.assert_raises(ValueError) as raised:
        PreparedLoop(p).shipped()
    assert raised.exception.args[0][1] & flag, raised.exception
data.rate()[0] = 2**53 + 1
with np.testing.assert_raises_regex(ValueError, 'rate'):
    PreparedLoop(p)

for cell in (data.model_point_table, data.keys, data.rate_keys, data.key, data.divisor, data.rate):
    cell().clear()
empty = PreparedLoop(p)
assert empty.shipped().shape == (0, 3, 2)
np.testing.assert_array_equal(empty.totals(0), np.zeros((3, 2)))
with np.testing.assert_raises(ValueError):
    empty.compensated_totals(1)
np.testing.assert_array_equal(report.shipped(), cube)
""")
    # Reject a changed interface before --compile-only can stamp an obsolete ID.
    with (pkg / "_mx_classes.pxd").open("a") as source:
        source.write("\n# interface edit\n")
    result = execute("setup.py", "--name", check=False)
    assert result.returncode and "Prepared report source changed" in result.stderr
