"""Checks on the final control, loaded dates, state lifetimes and error flow."""

from contextlib import closing
import json
import os
import subprocess
import sys

import islpy as isl
import modelx as mx
import pytest

from modelx_cython import _isl
from modelx_cython._monthly.planner import export_report
from modelx_cython._monthly.reuse import shared_keys
from modelx_cython.prepared_loops import _validate
from modelx_cython.tests.test_isl_relations import request


@pytest.mark.parametrize('defect', ['duplicate', 'drop', 'swap', 'wrong_coordinate'])
def test_final_lexical_order_independent_of_schedule(monkeypatch, defect):
    domain = isl.UnionSet('[N] -> { A[i]: 0<=i<N; B[i]: 0<=i<N }')
    deps = isl.UnionMap('{ A[i] -> B[i] }').intersect_domain(domain)
    order = isl.UnionMap('{ A[i] -> [i,0]; B[i] -> [i,1] }').intersect_domain(domain)
    plan = _isl.Program(domain, deps)
    block = plan.lower(order=order)
    body = block[0]['body']
    if defect == 'duplicate':
        body.append(body[0])
    elif defect == 'drop':
        body.pop()
    elif defect == 'swap':
        body.reverse()
    else:
        body[1]['args'] = ('_mx_loop_c0 - 1',)
    monkeypatch.setattr(_isl, '_block', lambda *args: block)
    with pytest.raises(_isl.ScheduleError, match='control validation'):
        plan.lower(order=order)


def test_load_shift_corrupted_after_analysis():
    plan = export_report(request(), fixed=True)
    _validate(plan, {})
    stock = plan['month']['cells'][0]
    history, = [n for n in _isl._walk(stock) if n.get('op') == 'hist']
    history['t']['b']['value'] = 2
    with pytest.raises(ValueError, match='Executable month'):
        _validate(plan, {})


def test_static_value_numbering_does_not_escape_branches():
    key = ('call_keyed', 'stress')
    literal = dict(op='const', value=1, type='i64')
    arg = dict(op='local', name='k', type='i64')
    call = dict(op='call_keyed', name='stress', args=[arg], type='i64')
    use = dict(s='eval', x=call)
    assign = dict(s='let', name='k', x=literal)
    case = dict(stmts=[assign, use, dict(s='if', c=literal, then=[assign], **{'else': []}), use])
    def groups(timed=(), state=()):
        return shared_keys([case], {key: {}}, state, timed, set())
    assert not groups()
    case['stmts'].insert(1, use)
    assert len(groups()[0][2]) == 2
    assert not groups([key]) and not groups(state=[key])


def test_native_negative_opening_and_guarded_recurrence(tmp_path):
    """Cold status follows history. An unused failure must not double-count the prefix."""
    with closing(mx.new_model('Runoff')) as model:
        data = model.new_space('Data')
        data.new_cells('model_point_table', 'lambda: [10, 11]')
        data.new_cells('start', 'lambda: [-2, -1]')
        data.new_cells('exercise', 'lambda: [0, 0]')
        data.new_cells('base', 'lambda: [4.0, 9.0]')
        space = model.new_space('Projection', formula='lambda idx: None')
        space.data = data
        for source in (
            'def proj_len(): return 5',
            'def first(): return data.start()[idx]',
            'def stock(t): return 10.0 if t == first() else stock(t-1) + 1.0',
            '''def impaired(t):
    if t == first():
        return 2.0
    if t == 2:
        raise ValueError('impairment not available')
    return impaired(t-1) + 1.0''',
            '''def cash(t):
    if t == 4 and data.exercise()[idx]:
        return impaired(t-1)
    if t == 1:
        return impaired(t)
    return stock(t)''',
            'def signed(t): return -0.0 if t == 1 else 0.0',
            'def discount(t): return data.base()[idx] ** (0.5 if t < 2 else -0.5)',
            'def rate(year): return year * 10 + 2',
            *('''def calls_''' + name + '''(t):
    year = 0
    before = rate(year)
    if t:
        for year in range(''' + stop + '''):
            x = year
    return before + rate(year)''' for name, stop in [('dynamic', 't+1'), ('fixed', '2')]),
        ):
            space.new_cells(source.split('(')[0].split()[1], source)
        model.export(tmp_path / 'Runoff')
    options = dict(engine='isl', months=5, quantities={n: n for n in ('cash', 'signed', 'calls_dynamic', 'calls_fixed', 'discount')},
                   start_cell='first', opening_months=2, workspace_budget_bytes=65536)
    (tmp_path / 'spec.py').write_text(repr(dict(prepared_loop=dict(space='Projection', planner=options))))
    (tmp_path / 'sample.py').write_text("""
from Runoff import mx_model
for idx in range(2):
    p = mx_model.Projection[idx]
    for t in range(5):
        p.cash(t)
        p.signed(t)
        p.calls_dynamic(t)
        p.calls_fixed(t)
        p.discount(t)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get('PYTHONPATH', ''))))
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'Runoff', '--spec', 'spec.py',
                    '--sample', 'sample.py'], cwd=tmp_path, env=env, check=True)
    plan = json.loads((tmp_path / 'Runoff_cy' / '_mx_prepared_plan.json').read_text())
    assert plan['month']['start']['opening_months'] == 2
    assert plan['workspace_budget_bytes'] == 65536
    subprocess.run([sys.executable, '-c', """
import numpy as np
from Runoff_cy import mx_model
from Runoff_cy._mx_prepared_loop import PreparedLoop
space = mx_model.Projection
data = mx_model.Data
report = PreparedLoop(space)
assert 0 < report.workspace_bytes < 65536
values = report.shipped()
assert np.signbit(values[:, 1, 1]).all()
np.testing.assert_array_equal(values[0,4], [2.,2.,0.5,0.5,0.5])
np.testing.assert_array_equal(values[1,4], [3.,3.,1./3.,1./3.,1./3.])
np.testing.assert_array_equal(values[0,2], [4,14,24,34,44])
np.testing.assert_array_equal(values[0,3], [4,14,14,14,14])
np.testing.assert_array_equal(values[:,0], [[12,5,14,15,16],[11,4,13,14,15]])
np.testing.assert_array_equal(report.totals(2), values.sum(axis=0))
np.testing.assert_array_equal(report.compensated_totals(2), values.sum(axis=0))
for field, bad, flag in [(data.exercise(), 1, 8), (data.start(), -3, 32), (data.base(), 0., 4)]:
    old, field[0] = field[0], bad
    try:
        PreparedLoop(space).shipped()
    except ValueError as exc:
        assert exc.args[0][1] & flag, exc
    else:
        raise AssertionError('missing refusal')
    field[0] = old
    np.testing.assert_array_equal(report.shipped(), values)
"""], cwd=tmp_path, env=env, check=True)
