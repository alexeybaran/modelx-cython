"""Report selection and the ordinary arithmetic profile on unchanged exports."""

import ast
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import modelx as mx
import pandas as pd
import pytest

from modelx_cython.config import TransSpec, cashflow_report
from modelx_cython.report_discovery import discover_report


TABLE = '''
def result_cf(self):
    """Cash flows in valuation-month order."""
    months = list(range(0, self.periods()))
    return self.pd.DataFrame({
        "paid": [self.claim(m, self.PAID) for m in months],
        "book": [self.balance(m) for m in months],
        "close": [self.balance(m + 1) for m in months],
        "alias": [self.balance(m + 1) for m in months],
    }, index=self.pd.Index(months, name="t"))
'''
DEFS = '''
def periods(self): return 3
def claim(self, t, k): return k * self.balance(t)
def balance(self, t): return 1 if t == 0 else self.balance(t-1) + 1
'''


def discover(table=TABLE, columns=None, pd_ref=pd):
    nodes = {f.name: f for f in ast.parse(DEFS + table).body}
    space = SimpleNamespace(pd=pd_ref, PAID=2)
    report = discover_report('Projection.result_cf', nodes, space, vars(space), columns)
    return report, nodes


def test_ordered_keys_offsets_and_capacity():
    report, nodes = discover()
    assert report.month_limit({}, nodes, {}) == (3, "periods()")
    assert report.month_limit({"months": 7}, nodes, {}) == (7, "planner.months")
    nodes['periods'] = ast.parse('def periods(self): return self.term').body[0]
    with pytest.raises(ValueError, match='sample maximum'):
        report.month_limit({}, nodes, {})
    assert report.month_limit({}, nodes, {'cells_param_size': {'t': 9}})[0] == 9
    calls = report.quantities(nodes, {'report_shift_1_balance'})
    assert list(calls) == ['paid', 'book', 'close', 'alias']
    assert calls['paid'] == ['claim', 'PAID']
    assert calls['book'] == ['balance']
    assert calls['close'] == calls['alias'] == ['report_shift_1_balance_']
    assert ast.unparse(nodes[calls['close'][0]].body[0]) == 'return self.balance(t + 1)'


def test_select_only_direct_columns_of_mixed_table():
    table = TABLE.replace('self.claim(m, self.PAID)', 'self.claim(m, m) if m else 0')
    report, _ = discover(table, ['alias', 'book'])
    assert list(report.columns) == ['book', 'alias']
    with pytest.raises(ValueError, match="column 'paid'"):
        discover(table)
    for columns in ([], 'alias', ['book', 'book'], ['unknown']):
        with pytest.raises(ValueError, match='columns'):
            discover(columns=columns)


@pytest.mark.parametrize('before,after', [
    ('self.PAID', 'm'), ('self.PAID', '"PAID"'), ('self.PAID', 'self.pd'),
    ('m + 1', 'm + 2'), ('m + 1', 'm - 1'), ('m + 1', 'm + True'),
    ('self.balance(m)', 'self.other(m)'), ('range(0,', 'range(1,'),
    ('range(0,', 'range(False,'), ('"alias"', '"close"'),
    ('months]', 'months if m]'),
    ('self.pd.Index', 'self.other.Index'), ('self.periods()', 'self.periods(1)'),
    ('return self.pd', 'print(123)\n    return self.pd'),
])
def test_refuse_ambiguous_wrappers(before, after):
    with pytest.raises(ValueError, match=r'Projection.result_cf \(line \d+\)'):
        discover(TABLE.replace(before, after))


def test_verify_pandas_module_identity():
    with pytest.raises(ValueError, match='pandas module'):
        discover(pd_ref=SimpleNamespace())


def test_explicit_engines_and_spec_conflicts():
    assert cashflow_report('Projection.result_cf')['planner'] == {'engine': 'isl', 'require_isl': True}
    assert cashflow_report('Projection.result_cf', engine='demand')['planner']['require_isl'] is False
    for entry in (dict(output='result_cf'), dict(output='a.b.c'), dict(space='Other'),
                  dict(planner={'engine': 'auto'}), dict(planner={'require_isl': False}),
                  dict(planner={'quantities': {'a': 'a'}})):
        item = {'output': 'Projection.result_cf', **entry}
        with pytest.raises(ValueError):
            TransSpec({'prepared_loop': item})
    assert not TransSpec({}).cpow
    with pytest.raises(ValueError, match='cpow'):
        TransSpec({'cpow': 1})


@pytest.mark.parametrize('engine', ['isl', 'demand'])
def test_discovered_output_cannot_skip_first_month(engine):
    from modelx_cython.monthly_planner import create_plan

    output = 'Projection.result_cf'
    options = {'engine': engine, 'start_cell': 'first', 'months': 3}
    with pytest.raises(ValueError, match='month zero.*start_cell'):
        cashflow_report(output, **options)
    with pytest.raises(ValueError, match='month zero.*start_cell'):
        create_plan({'output': output, 'planner': options}, None, None, None)
    # A separately declared active interval remains valid for explicit fixed outputs.
    legacy = {'space': 'Projection', 'planner': {'quantities': {'paid': 'paid'},
                                                 'start_cell': 'first', 'months': 3}}
    assert TransSpec({'prepared_loop': legacy}).prepared_loop == legacy


def export_book(root):
    with closing(mx.new_model('MonthlyBook')) as model:
        model.new_space('Data')
        model.Data.new_cells('model_point_table', 'lambda: [10, 20]')
        model.Data.new_cells('base', 'lambda: [10, 20]')
        p = model.new_space('Projection', formula='lambda idx: None')
        p.data = model.Data
        p.pd = pd
        p.PAID = 2
        p.new_cells('periods', 'def periods(): return 3')
        p.new_cells('claim', 'def claim(t, k): return k * balance(t)')
        p.new_cells('balance', 'def balance(t): return data.base()[idx] if t == 0 else balance(t-1) + 1')
        p.new_cells('result_cf', TABLE.replace('(self):', '():').replace('self.', ''))
        model.export(root/'MonthlyBook')
    (root/'sample.py').write_text('from MonthlyBook import mx_model\nmx_model.Projection[0].result_cf()\n')


def command(root, *args, check=True):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(Path(__file__).resolve().parents[2]),
                                                       os.environ.get('PYTHONPATH', ''))))
    return subprocess.run([sys.executable, '-m', 'modelx_cython', 'MonthlyBook',
                           '--no-spec', '--report', 'Projection.result_cf', *args],
                          cwd=root, env=env, capture_output=True, text=True, check=check)


def test_cli_explain_and_refusals(tmp_path):
    export_book(tmp_path)
    existing = tmp_path/'MonthlyBook_cy'
    existing.mkdir()
    marker = existing/'keep'
    marker.write_text('keep')
    result = command(tmp_path, '--explain-report', '--report-column', 'close', '--report-column', 'book')
    report = json.loads(result.stdout)
    assert list(report['columns']) == ['book', 'close']
    assert report['columns']['close']['offset'] == 1
    assert report['engine'] == 'isl' and report['item_parameter'] == 'idx'
    assert report['shape'] == [2, 2, 3] and report['output_bytes'] == 96
    assert marker.exists() and not (tmp_path/'setup.py').exists()
    error = command(tmp_path, '--explain-report', '--report-column', 'missing', check=False)
    assert error.returncode and 'unknown columns' in json.loads(error.stderr)['error']
    assert marker.exists()
    runtime = command(tmp_path, '--explain-report', '--report-engine', 'demand')
    assert json.loads(runtime.stdout)['engine'] == 'demand'


def test_build_ordinary_and_prepared_with_closing_balance(tmp_path):
    export_book(tmp_path)
    command(tmp_path, '--native-arithmetic')
    generated = tmp_path/'MonthlyBook_cy'
    text = (generated/'_mx_classes.py').read_text()
    assert '# cython: infer_types=True, cpow=True' in text
    assert 'report_shift_' not in text
    assert '-ffp-contract=off' in (tmp_path/'setup.py').read_text()
    plan = json.loads((generated/'_mx_prepared_plan.json').read_text())
    assert list(plan['report']['columns']) == ['paid', 'book', 'close', 'alias']
    subprocess.run([sys.executable, '-c', '''
import numpy as np
from MonthlyBook import mx_model as source
from MonthlyBook_cy import mx_model
from MonthlyBook_cy._mx_prepared_loop import PreparedLoop
expected = np.array([source.Projection[i].result_cf().values.T for i in range(2)])
np.testing.assert_array_equal(PreparedLoop(mx_model.Projection).shipped(), expected)
np.testing.assert_array_equal(mx_model.Projection[1].result_cf().values.T, expected[1])
assert mx_model.Projection[1].balance(2) == 22
'''], cwd=tmp_path, check=True)


def test_index_name_is_presentation_metadata():
    report, _ = discover(TABLE.replace('name="t"', 'name="policy month"'))
    assert (report.axis, report.index_label) == ('t', 'policy month')
