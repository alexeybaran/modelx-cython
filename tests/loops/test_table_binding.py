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
    return pd.DataFrame({"n": np.array([3, 0, 2])[::1] * factor})


def length():
    hook = getattr(ledger.np, "_report_item_hook", None)
    if hook is not None:
        hook(policy)
    return int(ledger.rows().iloc[policy]["n"] * scale)


def count(t):
    if fail and policy == 2 and t == 1:
        raise ValueError("first column")
    return float((policy + t) % 3) + left + float(offset - (1 << 90))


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

def run_rows(host, inputs, trace=None, *, count=None, validate=None):
    if count is not None:
        end = 0
        rates = np.zeros((3, 2))
        compensation = np.zeros_like(rates)
        for physical in range(count):
            item = host(physical)
            try:
                nrows, columns = run_rows(item, validate(item))
                end = max(end, nrows)
                values = np.column_stack(columns) - compensation[:nrows]
                updated = rates[:nrows] + values
                compensation[:nrows] = (updated - rates[:nrows]) - values
                rates[:nrows] = updated
            finally:
                del host[physical]
        return end, rates[:end]
    n: cython.longlong = host.length()
    t: cython.longlong
    key: cython.longlong = host.policy
    first = np.empty(n)
    second = np.empty(n)
    for t in range(n):
        if inputs[0] and key == 2 and t == 1:
            raise ValueError('first column')
        first[t] = (key + t) % 3 + inputs[1] + float(inputs[3] - (1 << 90))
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
        cover.offset = 1 << 90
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
                    row_table=["ledger", "rows"], refs=[],
                    inputs=[(["fail"], "bool"), (["left"], "f64"), (["right"], "f64"), (["offset"], "pyint")],
                    thunks=[["length"], ["ledger", "rows"]], sources=_sources(path),
                    cold_dicts=dictionaries, cold_flags=flags, owner_refs=_reference_graph(tree, "Cover"))
    sidecar = ReportBuild(_SIDECAR, metadata).stage(path)
    setup = project / "setup.py"
    create_setup("Book", [sidecar], setup, strict_float=sidecar)
    assert compile_main(project, setup) == 0
    assert _sources(path) == metadata["sources"]


_DRIVER = """
import builtins
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import sys
from types import FunctionType, ModuleType

import numpy as np
import pandas as pd

from Book import mx_model
import Book._mx_classes as classes
from Book._mx_sys import BaseModel, BaseParent, BaseSpace
from modelx_cython.loops import prepare
from modelx_cython.loops import _table_binding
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

wide = fresh()
wide.Cover.offset += 3
ordinary = fresh()
ordinary.Cover.offset += 3
result = query(wide.Cover(0)).run()['report']
pd.testing.assert_frame_equal(result, ordinary.Cover(0).report())
assert result['lives'].tolist() == [3.25, 4.25, 5.25]
del wide.Cover[0]
reference = pd.concat([ordinary.Cover(i).report() for i in range(3)]).groupby(level=0).sum()
pd.testing.assert_frame_equal(query(wide.Cover).totals(3)['report'], reference)

class IntegerSubclass(int):
    pass

wide.Cover.offset = IntegerSubclass(wide.Cover.offset)
reject(lambda: query(wide.Cover).totals(3), 'report_reference_changed')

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
        reason = ('report_owner_changed' if change == 'parent' else
                  'report_export_changed' if change.startswith('model-') or change == 'ancestry'
                  else 'report_reference_changed')
        try:
            reject(call, reason)
            assert not model.Ledger._has_rows
        finally:
            if change == 'ancestry':
                delattr(owner, attr)
            else:
                setattr(owner, attr, previous)
        clean(book, call)

    calls = []

    def descriptor(*args):
        calls.append('unexpected descriptor')
        raise AssertionError('descriptor before eligibility check')

    for edit in ('root-parent', 'ancestor-parent', 'class-path', 'instance-path',
                 'slot-alias', 'property-set', 'property-delete', 'slots-literal'):
        model, host, call = begin(book)
        factory = type(model.Cover)
        original_property = vars(BaseSpace)['_cells']
        edits = {'root-parent': (type(model), '_parent', property(descriptor)),
                 'ancestor-parent': (BaseParent, '_parent', property(descriptor)),
                 'class-path': (BaseModel, 'path', property(descriptor)),
                 'instance-path': (model, 'path', object()),
                 'slot-alias': (factory, '_v_value', vars(factory)['_v_count']),
                 'property-set': (BaseSpace, '_cells', original_property.setter(descriptor)),
                 'property-delete': (BaseSpace, '_cells', original_property.deleter(descriptor)),
                 'slots-literal': (factory, '__slots__', vars(factory)['__slots__'][:-1])}
        owner, attr, replacement = edits[edit]
        original_value = vars(owner).get(attr)
        was_present = attr in vars(owner)
        registry = model.Cover._mx_itemspaces.copy()
        setattr(owner, attr, replacement)
        try:
            reject(call, 'report_export_changed')
            reject(lambda: query(host).totals(3) if book else query(host).run(), 'report_export_changed')
            assert not calls and not model.Ledger._has_rows
            assert model.Cover._mx_itemspaces == registry
        finally:
            if was_present:
                setattr(owner, attr, original_value)
            else:
                delattr(owner, attr)
        clean(book, call)

    model, host, call = begin(book)
    original_cache = host._v_value
    host._v_value = host._v_count
    reject(call, 'warm_report_host')
    assert not model.Ledger._has_rows and not host._v_count
    host._v_value = original_cache
    clean(book, call)

    model, host, call = begin(book)
    model.path = Path.cwd()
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
analyze = _table_binding._analyze_source
analyzed = []

def track_analysis(path, payload):
    analyzed.append(path)
    return analyze(path, payload)

_table_binding._analyze_source = track_analysis
try:
    clean(True, call)
    first = tuple(analyzed)
    assert source.resolve() in first and len(set(first)) == len(first)
    clean(True, call)
    assert tuple(analyzed) == first
finally:
    _table_binding._analyze_source = analyze

def unexpected_digest(*args):
    raise AssertionError('prepared call hashed an attested file')

saved_binary = binary.with_suffix('.saved')
binary_bytes = binary.read_bytes()
binary_stat = binary.stat()
_table_binding.sha256 = unexpected_digest
try:
    clean(True, call)
    binary.replace(saved_binary)
    try:
        binary.write_bytes(binary_bytes[:-1] + bytes([binary_bytes[-1] ^ 1]))
        os.utime(binary, ns=(binary_stat.st_atime_ns, binary_stat.st_mtime_ns))
        reject(call, 'report_binary_identity')
    finally:
        saved_binary.replace(binary)
    clean(True, call)
finally:
    _table_binding.sha256 = sha256

source_stat = source.stat()
try:
    source.write_bytes(source_bytes.replace(b'class ', b'Class ', 1))
    os.utime(source, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
    assert source.stat().st_size == source_stat.st_size
    reject(call, 'report_export_changed')
finally:
    source.write_bytes(source_bytes)
clean(True, call)

try:
    classes.OverflowError = ValueError
    reject(call, 'report_export_changed')
finally:
    del classes.OverflowError
clean(True, call)

factory = type(host)
original_method = vars(factory)['length']
original_defaults = original_method.__defaults__
original_code = original_method.__code__
try:
    original_method.__defaults__ = (False,)
    reject(call, 'report_export_changed')
finally:
    original_method.__defaults__ = original_defaults
clean(True, call)
try:
    original_method.__code__ = unexpected_digest.__code__
    reject(call, 'report_export_changed')
finally:
    original_method.__code__ = original_code
clean(True, call)

globals_ = original_method.__globals__
builtin_mapping = globals_['__builtins__']
try:
    globals_['__builtins__'] = dict(vars(builtins), OverflowError=ValueError)
    altered = FunctionType(original_method.__code__, globals_, original_method.__name__, original_method.__defaults__)
finally:
    globals_['__builtins__'] = builtin_mapping
try:
    factory.length = altered
    reject(call, 'report_export_changed')
finally:
    factory.length = original_method
clean(True, call)

def alter_next_item(key):
    seen.append(key)
    if key == 0:
        host.right = replacement

np._report_item_hook = alter_next_item
try:
    seen, replacement = [], 9.0
    changed = expected.copy()
    changed.loc[[0, 1], 'cost'] += 7.0
    pd.testing.assert_frame_equal(call()['report'], changed)
    assert seen == [0, 1, 2] and not host._mx_itemspaces
    host.right = 2.0
    seen, replacement = [], np.float64(9.0)
    reject(call, 'report_reference_changed')
    assert seen == [0] and not host._mx_itemspaces
    host.right = 2.0
finally:
    del np._report_item_hook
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

model, host, call = begin(True)
host.scale = 0.5
frames = [call()['report'] for _ in range(1024)]
ordinary = fresh()
ordinary.Cover.scale = 0.5
short = pd.concat([ordinary.Cover(i).report() for i in range(3)]).groupby(level=0).sum()
pd.testing.assert_frame_equal(frames[0], short)
for frame in frames:
    values = frame.to_numpy(copy=False)
    owner = values
    while type(owner.base) is np.ndarray:
        owner = owner.base
    assert owner.size == values.size
frames[0].iloc[0, 0] = -999.0
for frame in frames[1:]:
    pd.testing.assert_frame_equal(frame, short)
pd.testing.assert_frame_equal(call()['report'], short)

# Assigning __new__ changes CPython's construction slot even after deletion.
# Leave this mutation until after the recoverable cases above.
factories = [(book, *begin(book)) for book in (False, True)]
factory = type(factories[0][1].Cover)
factory.__new__ = staticmethod(descriptor)
try:
    for book, model, host, call in factories:
        reject(call, 'report_export_changed')
        reject(lambda: query(host).totals(3) if book else query(host).run(), 'report_export_changed')
        assert not calls and not model.Ledger._has_rows
finally:
    del factory.__new__
"""


_IMAGE_DRIVER = """
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import sys

import pandas as pd

from Book import mx_model
from modelx_cython.loops import prepare
from modelx_cython.loops._ir import Unsupported

def call(which):
    model = type(mx_model)()
    host = model.Cover if which == 'book' else model.Cover(0)
    registry = model.Cover._mx_itemspaces.copy()
    try:
        prepared = prepare(host, targets=['report'], mode='require')
        return (prepared.totals(3) if which == 'book' else prepared.run())['report']
    except Unsupported as exc:
        assert not model.Ledger._has_rows and model.Cover._mx_itemspaces == registry
        assert exc.reason == 'report_binary_identity'
        return None

bundle = Path('Book_loops')
binary = next(file for file in bundle.iterdir() if file.name.endswith(tuple(EXTENSION_SUFFIXES)))
backup = binary.with_suffix('.saved')
route = sys.argv[1]
if route == 'preloaded':
    import_module('Book_loops._mx_table')
elif route == 'managed':
    baseline = [call(which) for which in ('item', 'book')]
    assert all(value is not None for value in baseline)

payload = binary.read_bytes()
binary.replace(backup)
try:
    # A valid image with a different SHA can still be opened by the system
    # loader. Deliberately keep the original manifest and extension name.
    binary.write_bytes(payload + b'different artifact' if route != 'fresh' else b'invalid artifact')
    assert call('item') is None and call('book') is None
finally:
    backup.replace(binary)

restored = [call(which) for which in ('item', 'book')]
assert all(value is not None for value in restored)
reference = type(mx_model)()
pd.testing.assert_frame_equal(restored[0], reference.Cover(0).report())
frames = [reference.Cover(key).report() for key in range(3)]
pd.testing.assert_frame_equal(restored[1], pd.concat(frames).groupby(level=0).sum())
if route == 'managed':
    for before, after in zip(baseline, restored):
        pd.testing.assert_frame_equal(before, after)
"""


def test_native_table_receiver(tmp_path):
    _build(tmp_path)
    drivers = [(_DRIVER,), *((_IMAGE_DRIVER, route) for route in ("fresh", "managed", "preloaded"))]
    for driver in drivers:
        process = subprocess.run([sys.executable, "-c", *driver], cwd=tmp_path,
                                 env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                                 text=True, capture_output=True)
        assert process.returncode == 0, process.stdout + process.stderr


def test_report_slot_batch_rechecks_descriptors():
    from modelx_cython.loops._table_binding import _slot_reader

    class Item:
        __slots__ = ("first", "second")

    item = Item()
    item.first = item.second = 1
    read = _slot_reader(Item, Item.__slots__)
    assert read(item)("second") == 1

    def unexpected(owner):
        pytest.fail("the slot reader ran a replacement descriptor")

    Item.second = property(unexpected)
    assert read(item)("first") == 1
    with pytest.raises(AttributeError):
        read(item)("second")


def test_native_lookup_uses_live_factory_key_and_owner_result(tmp_path):
    pytest.importorskip("islpy")
    from modelx_cython.cli import _read_loop_sources
    from modelx_cython.loops._translate import preflight

    path = tmp_path / "KeyedBook"
    model = mx.new_model("KeyedBook")
    try:
        data = model.new_space("Ledger")
        data.pd = pd
        data.np = np
        data.new_cells(formula="def rows():\n    return pd.DataFrame({'n': [3, 3]})\n")
        data.new_cells(formula="def limit():\n    return int(2) if len(rows()) else 0\n")
        data.new_cells(formula=("def values():\n"
                                "    hook = getattr(np, '_report_array_hook', None)\n"
                                "    return np.array([[1., 2.], [10., 20.]]) if hook is None else hook()\n"))
        cover = model.new_space("Cover", formula=item)
        cover.pd = pd
        cover.ledger = data
        cover.new_cells(formula="def row():\n    return ledger.rows().iloc[policy]\n")
        cover.new_cells(formula="def length():\n    return int(row()['n'])\n")
        cover.new_cells(formula=("def value(t):\n"
                                 "    if t >= ledger.limit():\n        return 0.0\n"
                                 "    return float(ledger.values()[policy, t])\n"))
        cover.new_cells(formula=("def report():\n    months = list(range(length()))\n"
                                 "    return pd.DataFrame({'cost': [value(t) for t in months]},\n"
                                 "                        index=pd.Index(months, name='month'))\n"))
        model.export(path)
    finally:
        model.close()

    targets = ("Cover.report",)
    spec = {"spaces": {"Cover": {"cells_param_size": {"t": 3}}}}
    plan, build = preflight(_read_loop_sources(path, path.name + "_cy"), targets, spec, path, None)
    assert any(value.path == ("policy",) for value in plan.inputs)
    assert any(cell.site.cell == "value" for cell in plan.cells)
    assert all(thunk.path != ("value",) for thunk in plan.thunks)
    native = build.stage(path)
    setup = tmp_path / "setup.py"
    create_setup(path.name, [native], setup, strict_float=native)
    assert compile_main(tmp_path, setup) == 0

    driver = """
import numpy as np
from KeyedBook import mx_model
from modelx_cython.loops import prepare

def query(host):
    return prepare(host, targets=['report'], mode='require')

assert query(type(mx_model)().Cover).totals(2)['report']['cost'].tolist() == [11., 22., 0.]
for compiled in (False, True):
    model = type(mx_model)()
    item = model.Cover(0)
    calls = []

    class First:
        def __getitem__(self, key):
            assert type(key[0]) is np.int64 and key == (1, 0)
            model.Ledger._v_values = np.array([[1., 2.], [10., 200.]])
            return 10.

    def array():
        calls.append(item.policy)
        item.policy = np.int64(1)
        return First()

    np._report_array_hook = array
    try:
        run = query(item).run()['report'] if compiled else item.report()
        assert run['cost'].tolist() == [10., 200., 0.]
        assert calls == [0]
    finally:
        del np._report_array_hook
"""
    run = subprocess.run([sys.executable, "-B", "-c", driver], cwd=tmp_path,
                         text=True, capture_output=True)
    assert run.returncode == 0, run.stdout + run.stderr
