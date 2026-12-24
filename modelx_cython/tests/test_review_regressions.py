"""Regression tests added by review of the bondportfolio/mx2cy-improvements
changes.  Each test demonstrates a defect and fails on the reviewed code."""
import logging

import numpy as np

from modelx_cython.tracer import MxCallTraceLogger, RuntimeCellsInfo
from modelx_cython.monkeytype_tracing import CallTrace


def foo(_self, i):
    pass


FOO = foo.__module__ + ".foo"


def make_trace(ret_val, i):
    return CallTrace(foo, {"_self": None, "i": i}, ret_val=ret_val)


def test_dedup_keeps_varying_return_messages(caplog):
    """A repeated return type can still introduce a distinct fallback."""
    traces = [make_trace(1.0, 2), make_trace(np.array([1.0]), 1),
              make_trace(1.0, 0)]
    logger = MxCallTraceLogger(module="M")
    for tr in traces:
        logger.log(tr)
    kept = logger._observations[FOO]

    def messages(trs):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="modelx_cython.tracer"):
            info = RuntimeCellsInfo(trs)
        return info.ret_type, [r.message for r in caplog.records]

    full_ret, full_msgs = messages(traces)
    kept_ret, kept_msgs = messages(kept)
    assert full_ret == kept_ret
    assert full_msgs == kept_msgs, (full_msgs, kept_msgs)


UNCACHED_SAMPLE = """
from RevDu_nomx import mx_model as m
m.S.g(1.0, 2.0)
m.S.h(2, 3)
m.S.r(5)
"""


def test_uncached_cells_typing_keeps_compilable_signatures(tmp_path):
    """Typing an uncached cells must not make a model that compiled before
    fail to compile.  On main these three compiled as object; now:

    * ``g(x, y=None)`` traced with floats: ``y: double = None`` ->
      "Signature not compatible with previous declaration";
    * ``h(x, k=0.5)`` traced with ints: ``k: long long = 0.5`` ->
      "Cannot assign type 'double' to 'long long'";
    * ``r(rate)`` with ``rate = rate / 100`` in the body, traced with an
      int: ``rate: long long`` -> "Cannot assign type 'double' to
      'long long'".

    (Cached cells have the same problem in their ``_f_`` formula; the
    change extends it to every uncached cells the sample reaches.)
    """
    import os
    import subprocess
    import sys
    import modelx as mx

    m = mx.new_model("RevDu")
    s = m.new_space("S")

    def g(x, y=None):
        return x if y is None else x * y

    def h(x, k=0.5):
        return x * k

    def r(rate):
        rate = rate / 100
        return rate

    for f in (g, h, r):
        s.new_cells(f.__name__, f, is_cached=False)
    m.export(tmp_path / "RevDu_nomx")
    m.close()
    (tmp_path / "sample.py").write_text(UNCACHED_SAMPLE)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython", str(tmp_path / "RevDu_nomx"),
         "--sample", str(tmp_path / "sample.py"), "--no-spec",
         "--translate-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    src = (tmp_path / "RevDu_nomx_cy" / "_mx_classes.py").read_text(
        encoding="utf-8")
    assert "y: _mx_cy.double=None" not in src
    assert "k: _mx_cy.longlong=0.5" not in src
    assert "def r(_self, rate: _mx_cy.longlong)" not in src


def test_ordinary_receiver_numpy_and_integer_decisions(tmp_path):
    """Compare native cache misses and hits to the original exported formulas."""
    from contextlib import closing
    import subprocess
    import sys
    import modelx as mx

    with closing(mx.new_model()) as m:
        s = m.new_space("Projection")
        s.np = np
        s.new_cells("benefit", """def benefit(i):
    def pay(self):
        return 100 if self else 0
    return pay(i)
""")
        s.new_cells("alias_source", "lambda: np.array([2., 3.])")
        s.new_cells("alias_count", """def alias_count(i):
    read = alias_source
    a = read()[i]
    return (a > 0) + (a > 1)
""")
        s.new_cells("projected", "lambda: np.array([2., 3.])")
        s.new_cells("max_count", """def max_count(i):
    a = max(projected()[j] for j in range(2))
    return (a > 0) + (a > 1)
""")
        s.new_cells("amounts", "lambda: np.array([2., 3.])")
        s.new_cells("count", """def count(i):
    a = amounts()[i]
    return (a > 0) + (a > 1)
""")
        s.new_cells("rates", "lambda: np.array([2., 3.])")
        s.new_cells("amount", "lambda i: rates()[i]")
        s.new_cells("copy", "lambda i: amount(i)")
        s.new_cells("indirect", "lambda i: (copy(i) > 0) + (copy(i) > 1)")
        s.new_cells("factors", "lambda: np.array([2., 3.])")
        s.new_cells("check", "lambda value: (value > 0) + (value > 1)")
        s.new_cells("argument", "lambda i: check(factors()[i])")
        s.new_cells("threshold", "lambda i: 9007199254740993 + i")
        s.new_cells("limit", "lambda i: 9007199254740992.0 + i")
        s.new_cells("compare", "lambda i: (threshold(i) > limit(i), limit(i) < threshold(i))")
        s.new_cells("mixed", "lambda i: 9007199254740993 if i == 0 else 1.0")
        s.new_cells("odd", "lambda i: 100 if mixed(i) % 2 else 0")
        s.new_cells("public_mixed", "lambda i: 9007199254740993 if i == 0 else 1.0")
        s.new_cells("keys", "lambda: np.array([9007199254740993, 9007199254740994], dtype=np.int64)")
        s.new_cells("key", "lambda i: keys()[i]")
        s.new_cells("cash", "lambda i: 100 if key(i) == 9007199254740992.0 else 0")
        s.new_cells("fine", "lambda i: np.float32(1e8)")
        s.new_cells("rider", "lambda i: 100 if fine(i) + 1 == 1e8 else 0")
        s.new_cells("reset", "lambda i: 1 if i*i == 25 or i == 0 else reset(i-1) + 1")
        s.new_cells("pair", "lambda i, f: (i < f, i <= f, i == f, i != f, i > f, i >= f,"
                    " f < i, f <= i, f == i, f != i, f > i, f >= i)", is_cached=False)
        data = m.new_space("Data")
        data.np = np
        data.new_cells("charges", "lambda: np.array([3.,4.])")
        s.data = data
        s.new_cells("read", "lambda i: float(data.charges()[i])")
        s.new_cells("local_type", "lambda type: float(data.charges()[type])")
        m.export(tmp_path / "Ord")
    script = """
def results(m):
    p = m.Projection
    return [(p.benefit(i), p.count(i), p.indirect(i), p.argument(i),
             p.compare(i), p.odd(i), p.cash(i), p.rider(i), p.alias_count(i), p.max_count(i), p.public_mixed(i))
            for i in (0, 1, 0)]
from Ord import mx_model
expected = results(mx_model)
mx_model.Projection.pair(1, 2.0)
assert mx_model.Projection.reset(9) == 5
for i in (0, 1):
    mx_model.Projection.read(i)
    mx_model.Projection.local_type(i)
"""
    (tmp_path / "sample.py").write_text(script)
    subprocess.run([sys.executable, "-m", "modelx_cython", "Ord", "--no-spec"],
                   cwd=tmp_path, check=True)
    source = (tmp_path / "Ord_cy" / "_mx_classes.py").read_text()
    assert "_mx_loop_fill_" not in source
    assert "_v_charges[i] if type(" in source
    subprocess.run([sys.executable, "-c", script + """
from Ord_cy import mx_model as compiled
actual = results(compiled)
assert actual == expected, (actual, expected)
assert expected[0][:7] == (0, True, True, True, (True, True), 100, 100)
assert [type(row[-1]) for row in actual] == [int, float, int]
assert compiled.Projection.reset(9) == 5
for i in (0, 1, -1, 2**53, 2**53+1, -2**53-1, 2**63-1, -2**63):
    for f in (float(i), 0., 0.5, float('inf'), float('-inf'), float('nan')):
        assert compiled.Projection.pair(i, f) == mx_model.Projection.pair(i, f)
assert compiled.Projection.read(0) == 3
assert compiled.Projection.local_type(1) == 4
import numpy as np
class Changed(type(compiled.Data)):
    def charges(self):
        return np.array([11., 12.])
changed = Changed(compiled)
changed.np = np
type(compiled.Data).charges(changed)
compiled.Projection.data = changed
assert compiled.Projection.read(1) == 12
"""], cwd=tmp_path, check=True)
