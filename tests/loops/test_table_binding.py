"""Exercise the report receiver with a real export and a tiny binary sidecar."""

import ast
import os
import subprocess
import sys

import modelx as mx
import numpy as np
import pytest

from modelx_cython.cli import compile_main, create_setup
from modelx_cython.loops._table_build import ReportBuild, _check_boot, _reference_graph, _sources

pd = pytest.importorskip("pandas")


def item(policy):
    return None


def rows():
    return pd.DataFrame({"n": np.array([3, 0, 2]) * factor})


def length():
    return int(ledger.rows().iloc[policy]["n"] * scale)


def count(t):
    if fail and policy == 2 and t == 1:
        raise ValueError("first column")
    return float((policy + t) % 3) + left


def value(t):
    if fail and policy == 2:
        raise ValueError("second column")
    return count(t) + right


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
        first[t] = (key + t) % 3 + inputs[1]
    for t in range(n):
        if inputs[0] and key == 2:
            raise ValueError('second column')
        second[t] = first[t] + inputs[2]
    return n, (first, second)
"""


def _build(project):
    path = project / "Book"
    model = mx.new_model("Book")
    try:
        data = model.new_space("Ledger")
        data.pd = pd
        data.np = np
        data.factor = 1.0
        data.new_cells(formula=rows)
        cover = model.new_space("Cover", formula=item)
        cover.ledger = data
        audit = model.new_space("Audit")
        audit.spare = 1.0
        cover.audit = audit
        cover.pd = pd
        cover.fail = False
        cover.scale = 1.0
        cover.left = 0.25
        cover.right = 2.0
        for formula in (length, count, value, report):
            cover.new_cells(formula=formula)
        model.export(path)
    finally:
        model.close()
    tree = ast.parse((path / "_mx_classes.py").read_bytes())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_c_Cover")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    dictionaries, flags = _check_boot(methods, "Cover")
    metadata = dict(target="Cover.report", cls=cls.name, space="Cover", parameter="policy",
                    pandas_ref=["pd"], index_name="month", max_rows=3, labels=["lives", "cost"],
                    row_table=["ledger", "rows"], inputs=[(["fail"], "bool"), (["left"], "f64"), (["right"], "f64")], refs=[],
                    thunks=[["length"], ["ledger", "rows"]], sources=_sources(path),
                    cold_dicts=dictionaries, cold_flags=flags, owner_refs=_reference_graph(tree, "Cover"))
    sidecar = ReportBuild(_SIDECAR, metadata).stage(path)
    setup = project / "setup.py"
    create_setup("Book", [sidecar], setup, strict_float=sidecar)
    assert compile_main(project, setup) == 0
    assert _sources(path) == metadata["sources"]


_DRIVER = """
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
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
actual = query(projection).totals(3)['report']
assert type(actual.index) is type(ordinary.Cover(0).report().index)
pd.testing.assert_frame_equal(actual, expected)

projection.fail = True
try:
    query(projection).totals(3)
except ValueError as exc:
    assert str(exc) == 'first column'
else:
    raise AssertionError('the kernel lost the first error')
projection.fail = False
pd.testing.assert_frame_equal(query(projection).totals(3)['report'], expected)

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

def begin(book):
    model = fresh()
    host = model.Cover if book else model.Cover(0)
    prepared = query(host)
    call = (lambda: prepared.totals(3)) if book else prepared.run
    return model, host, call

def clean(book, call):
    actual = call()['report']
    if book:
        pd.testing.assert_frame_equal(actual, expected)
    else:
        pd.testing.assert_frame_equal(actual, fresh().Cover(0).report())

bundle = Path('Book_loops')
manifest = bundle / 'report.json'
source = Path('Book/_mx_classes.py')
binary = next(file for file in bundle.iterdir() if file.name.endswith(tuple(EXTENSION_SUFFIXES)))
original = manifest.read_bytes()
source_bytes = source.read_bytes()
for book in (False, True):
    for edit in ('labels', 'inputs', 'extra', 'path', 'source+manifest', 'source'):
        model, host, call = begin(book)
        meta = json.loads(original)
        if edit == 'labels':
            meta['labels'].reverse()
        elif edit == 'inputs':
            meta['inputs'][1], meta['inputs'][2] = meta['inputs'][2], meta['inputs'][1]
        elif edit == 'extra':
            meta['unexpected'] = True
        elif edit == 'path':
            meta['module'] = '../unverified'
        else:
            source.write_bytes(source_bytes + b'\\n# changed source\\n')
            if edit == 'source+manifest':
                meta['sources']['_mx_classes.py'] = sha256(source.read_bytes()).hexdigest()
        reason = 'report_export_changed' if edit == 'source' else 'report_manifest_identity'
        if edit != 'source':
            manifest.write_text(json.dumps(meta))
        try:
            reject(call, reason)
            reject(lambda: query(host).totals(3) if book else query(host).run(), reason)
            assert not model.Ledger._has_rows
        finally:
            source.write_bytes(source_bytes)
            manifest.write_bytes(original)
        clean(book, call)

    for missing in (True, False):
        model, host, call = begin(book)
        original_binary = binary.with_suffix('.saved')
        binary.replace(original_binary)
        if not missing:
            binary.write_bytes(b'changed binary')
        try:
            reject(call, 'report_binary_missing' if missing else 'report_binary_identity')
            assert not model.Ledger._has_rows
        finally:
            original_binary.replace(binary)
        clean(book, call)

    for change in ('scale', 'factor', 'module', 'audit-scalar', 'audit-owner', 'parent', 'model-parent', 'model-owner', 'ancestry'):
        model, host, call = begin(book)
        edits = dict(scale=(host, 'scale', np.float64(1.0)),
                     factor=(model.Ledger, 'factor', np.float64(1.0)),
                     module=(model.Ledger, 'np', ModuleType('numpy')),
                     **{'audit-scalar': (model.Audit, 'spare', np.float64(1.0)),
                        'audit-owner': (host, 'audit', fresh().Audit),
                        'parent': (model.Ledger, '_parent', model.Ledger),
                        'model-parent': (model, '_parent', model),
                        'model-owner': (model, '_model', fresh()),
                        'ancestry': (type(model.Audit), '_mx_is_in', lambda *args: (_ for _ in ()).throw(AssertionError('unexpected ancestry call')))})
        owner, attr, value_ = edits[change]
        previous = getattr(owner, attr)
        setattr(owner, attr, value_)
        reason = ('report_owner_changed' if change in ('parent', 'ancestry') else
                  'report_export_changed' if change.startswith('model-') else 'report_reference_changed')
        try:
            reject(call, reason)
            assert not model.Ledger._has_rows
        finally:
            if change == 'ancestry':
                delattr(owner, attr)
            else:
                setattr(owner, attr, previous)
        clean(book, call)

    model, host, call = begin(book)
    host.scale = 0.5
    independent = fresh()
    if book:
        independent.Cover.scale = 0.5
        other = pd.concat([independent.Cover(i).report() for i in range(3)]).groupby(level=0).sum()
    else:
        item = independent.Cover(0)
        item.scale = 0.5
        other = item.report()
    pd.testing.assert_frame_equal(call()['report'], other)

model, host, call = begin(True)
clean(True, call)
data = json.loads(original)
data['labels'].reverse()
try:
    manifest.write_text(json.dumps(data))
    reject(call, 'report_manifest_identity')
finally:
    manifest.write_bytes(original)
clean(True, call)
assert 'islpy' not in sys.modules
"""


def test_native_table_receiver(tmp_path):
    _build(tmp_path)
    process = subprocess.run([sys.executable, "-c", _DRIVER], cwd=tmp_path,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                             text=True, capture_output=True)
    assert process.returncode == 0, process.stdout + process.stderr
