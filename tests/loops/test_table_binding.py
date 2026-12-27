"""Exercise the report receiver with a real export and a tiny binary sidecar."""

import ast
import os
import subprocess
import sys

import modelx as mx
import pytest

from modelx_cython.cli import compile_main, create_setup
from modelx_cython.loops._table_build import ReportBuild, _check_boot, _sources

pd = pytest.importorskip("pandas")


def item(policy):
    return None


def rows():
    return pd.DataFrame({"n": [3, 0, 2]})


def length():
    return int(ledger.rows().iloc[policy]["n"])


def count(t):
    if fail and policy == 2 and t == 1:
        raise ValueError("first column")
    return float((policy + t) % 3)


def value(t):
    if fail and policy == 2:
        raise ValueError("second column")
    return count(t) + 2.0


def report():
    months = list(range(length()))
    return pd.DataFrame({"lives": [count(t) for t in months],
                         "cost": [value(t) for t in months]},
                        index=pd.Index(months, name="month"))


_SIDECAR = """
import cython
import numpy as np

def run_rows(host, inputs):
    n: cython.longlong = host.length()
    t: cython.longlong
    key: cython.longlong = host.policy
    first = np.empty(n)
    second = np.empty(n)
    for t in range(n):
        if inputs[0] and key == 2 and t == 1:
            raise ValueError('first column')
        first[t] = (key + t) % 3
    for t in range(n):
        if inputs[0] and key == 2:
            raise ValueError('second column')
        second[t] = first[t] + 2.0
    return n, (first, second)
"""


def _build(project):
    path = project / "Book"
    model = mx.new_model("Book")
    try:
        data = model.new_space("Ledger")
        data.pd = pd
        data.new_cells(formula=rows)
        cover = model.new_space("Cover", formula=item)
        cover.ledger = data
        cover.pd = pd
        cover.fail = False
        for formula in (length, count, value, report):
            cover.new_cells(formula=formula)
        model.export(path)
    finally:
        model.close()
    classes = ast.parse((path / "_mx_classes.py").read_bytes()).body
    cls = next(node for node in classes if isinstance(node, ast.ClassDef) and node.name == "_c_Cover")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    dictionaries, flags = _check_boot(methods, "Cover")
    metadata = dict(target="Cover.report", cls=cls.name, space="Cover", parameter="policy",
                    pandas_ref=["pd"], index_name="month", max_rows=3, labels=["lives", "cost"],
                    row_table=["ledger", "rows"], inputs=[(["fail"], "bool")], refs=[],
                    thunks=[["length"], ["ledger", "rows"]], sources=_sources(path),
                    cold_dicts=dictionaries, cold_flags=flags)
    sidecar = ReportBuild(_SIDECAR, metadata).stage(path)
    setup = project / "setup.py"
    create_setup("Book", [sidecar], setup, strict_float=sidecar)
    assert compile_main(project, setup) == 0
    assert _sources(path) == metadata["sources"]


_DRIVER = """
import sys

import pandas as pd

from Book import mx_model
from modelx_cython.loops import prepare
from modelx_cython.loops._ir import Unsupported

def query(host):
    result = prepare(host, targets=['report'], mode='require')
    assert result.explain()['route'] == 'kernel'
    return result

def reject(call, reason):
    try:
        call()
    except Unsupported as exc:
        assert exc.reason == reason, (exc.reason, reason)
    else:
        raise AssertionError('unsafe report request ran')

def fresh():
    return type(mx_model)()

for i in range(3):
    model = fresh()
    item = model.Cover(i)
    expected = fresh().Cover(i).report()
    pd.testing.assert_frame_equal(query(item).run()['report'], expected)
    reject(query(item).run, 'warm_report_host')
    reject(lambda: query(model.Cover).totals(3), 'warm_report_factory')
    del model.Cover[i]
    model.Cover(i)
    reject(query(item).run, 'report_item_host')

model = fresh()
projection = model.Cover
reject(lambda: query(projection).totals(True), 'report_book_count')
reject(lambda: query(projection).totals(2), 'report_book_count')
ordinary = fresh()
expected = pd.concat([ordinary.Cover(i).report() for i in range(3)]).groupby(level=0).sum()
pd.testing.assert_frame_equal(query(projection).totals(3)['report'], expected, check_index_type=False)

projection.fail = True
try:
    query(projection).totals(3)
except ValueError as exc:
    assert str(exc) == 'first column'
else:
    raise AssertionError('the kernel lost the first error')
projection.fail = False
pd.testing.assert_frame_equal(query(projection).totals(3)['report'], expected, check_index_type=False)

original = type(projection).__call__
type(projection).__call__ = lambda *args: (_ for _ in ()).throw(AssertionError('altered factory ran'))
reject(lambda: query(projection).totals(3), 'report_export_changed')
type(projection).__call__ = original
descriptor = vars(type(projection))['_mx_assign_params']
type(projection)._mx_assign_params = descriptor.__func__
reject(lambda: query(projection).totals(3), 'report_export_changed')
type(projection)._mx_assign_params = descriptor
projection.ledger = fresh().Ledger
reject(lambda: query(projection).totals(3), 'report_reference_changed')
assert 'islpy' not in sys.modules
"""


def test_native_table_receiver(tmp_path):
    _build(tmp_path)
    process = subprocess.run([sys.executable, "-c", _DRIVER], cwd=tmp_path,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                             text=True, capture_output=True)
    assert process.returncode == 0, process.stdout + process.stderr
