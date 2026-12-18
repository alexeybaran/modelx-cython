from contextlib import closing
import hashlib
import json
import os
import subprocess
import sys

import modelx as mx
import pytest


@pytest.mark.parametrize("plan_kind", ["prepared", "planned", "structured", "demand", "dense", "bound", "memoized", "bound_monthly", "bound_keyed"])
def test_prepared_report_uses_compiled_space(tmp_path, plan_kind):
    reference = os.environ.get("MODELX_CYTHON_REFERENCE")
    if plan_kind != "prepared" and not reference:
        pytest.skip("Set MODELX_CYTHON_REFERENCE to test the pinned monthly planner")
    with closing(mx.new_model('PreparedSample')) as model:
        data = model.new_space('Data')
        data.new_cells('model_point_table', 'lambda: [10, 20]')
        data.new_cells('base', 'lambda: [10, 20]')
        projection = model.new_space('Projection', formula='lambda idx: None')
        projection.data = data
        projection.adjustment = 2
        projection.new_cells('length', 'def length(): return 3')
        projection.new_cells('optional', '''
def optional():
    if data.base()[idx] == 10:
        raise ValueError('this policy has no optional benefit')
    return 0
''')
        if plan_kind in ('structured', 'demand', 'dense'):
            projection.new_cells('balance', '''
def balance(t):
    if t:
        increase = 0
        for i in range(adjustment + t):
            if i >= adjustment:
                break
            increase += extra(t, i)
        return balance(t - 1) + increase
    return data.base()[idx]
''')
            formula = '''
def extra(t, i):
    if i < 0 and t <= 0:
        return optional()
    return 1
'''
            if plan_kind in ('demand', 'dense'):
                formula = formula.replace('    return 1\n',
                                          '    return extra(t - 1, i) if t > 0 else 1\n')
            projection.new_cells('extra', formula)
        elif plan_kind == 'memoized':
            projection.new_cells('amount', '''
def amount(year, scenario):
    return data.base()[idx] + year * 2 + scenario
''')
            projection.new_cells('balance', '''
def balance(t):
    if t:
        local = amount(t - 1, 0) + amount(t - 1, 1) - amount(t, 1) - amount(t, 0)
        return balance(t - 1) + local + 6
    return amount(0, 0)
''')
        elif plan_kind == 'bound_monthly':
            projection.new_cells('rate', '''
def rate(t):
    if t == 2:
        raise ValueError('only the first projected month uses this rate')
    return float(adjustment)
''')
            projection.new_cells('credit', '''
def credit(t):
    if t == 1:
        return rate(t)
    return float(adjustment)
''')
            projection.new_cells('balance', '''
def balance(t):
    if t:
        return balance(t - 1) + int(credit(t))
    return data.base()[idx]
''')
        elif plan_kind == 'bound_keyed':
            projection.new_cells('amount', '''
def amount(year):
    if year < 1:
        raise ValueError('year zero has no payment')
    return float(adjustment)
''')
            projection.new_cells('balance', '''
def balance(t):
    if t:
        return balance(t - 1) + int(amount(t))
    return data.base()[idx]
''')
        else:
            projection.new_cells('balance', '''
def balance(t):
    if t < 0:
        return optional()
    if t:
        return balance(t - 1) + adjustment
    return data.base()[idx]
''')
        export = tmp_path / 'PreparedSample'
        model.export(export)

    def constant(value):
        return {'op': 'const', 'type': 'i64', 'value': value}

    def binary(op, a, b, kind='i64'):
        return {'op': op, 'type': kind, 'a': a, 'b': b}

    def returned(expr):
        return {'s': 'return', 'x': expr}

    month = {'op': 'month', 'type': 'i64'}
    prior = {'op': 'hist', 'name': 'balance', 'type': 'i64', 'shift': 0,
             't': binary('sub', month, constant(1))}
    result = {'s': 'if', 'c': binary('eq', month, constant(0), 'bool'),
              'then': [returned({'op': 'data_policy', 'type': 'i64', 'name': 'base'})],
              'else': [returned(binary('add', prior, constant(2)))]}
    schedule = {
        'format': 'lifelib-loop-schedule', 'version': 1,
        'inputs': {'T': 3, 'fields': [{'name': 'base', 'role': 'policy', 'dtype': 'i64', 'shape': [2]}]},
        'horizon': {'type': 'i64', 'constant': 'length'},
        'constants': [{'name': 'length', 'type': 'i64', 'locals': [], 'stmts': [returned(constant(3))]}],
        'month': {'max_delay': 0, 'cells': [
            {'name': 'balance', 'type': 'i64', 'delay': 0, 'ring_size': 2, 'ring_depth': 1,
             'locals': [], 'stmts': [result]},
        ]},
        'pure_functions': [], 'keyed_functions': [],
        'quantities': [{'name': 'balance', 'cell': 'balance', 'delay': 0}],
    }
    (tmp_path / 'schedule.json').write_text(json.dumps(schedule))
    (tmp_path / 'arithmetic.h').write_text('')
    source = (export / '_mx_classes.py').read_text(encoding='utf-8')
    loop_spec = {
        'space': 'Projection', 'plan': 'schedule.json', 'arithmetic_header': 'arithmetic.h',
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'refs': {'adjustment': 2},
    }
    if plan_kind != "prepared":
        loop_spec = {'space': 'Projection', 'planner': {
            'reference_checkout': reference, 'months': 3, 'horizon_cell': 'length',
            'quantities': {'balance': 'balance'},
        }}
    settings = {'prepared_loop': loop_spec}
    if plan_kind == 'bound':
        loop_spec['planner']['bind_horizon'] = True
    if plan_kind == 'dense':
        loop_spec['planner']['dense_phases'] = ['extra']
        settings['spaces'] = {'Projection': {'cells_param_size': {('t', 'i'): (3, 2)}}}
    if plan_kind == 'memoized':
        loop_spec['planner']['memoized_keys'] = ['amount']
        settings['spaces'] = {'Projection': {'cells_param_size': {('year', 'scenario'): (3, 2)}}}
    if plan_kind == 'bound_monthly':
        loop_spec['planner']['bind_monthly_inputs'] = ['rate', 'credit']
    if plan_kind == 'bound_keyed':
        loop_spec['planner']['bind_keyed_inputs'] = ['amount']
        settings['spaces'] = {'Projection': {'cells_param_size': {'year': 3}}}
    (tmp_path / 'spec.py').write_text(repr(settings))
    (tmp_path / 'sample.py').write_text(
        'from PreparedSample import mx_model\nmx_model.Projection[0].balance(2)\n')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get('PYTHONPATH', ''))))
    subprocess.run([sys.executable, '-m', 'modelx_cython', str(export),
                    '--sample', 'sample.py', '--spec', 'spec.py'], cwd=tmp_path, env=env, check=True)
    if plan_kind != "prepared":
        plan = json.loads((tmp_path / 'PreparedSample_cy' / '_mx_prepared_plan.json').read_text())
        if plan_kind == 'demand':
            assert plan['mode'] == 'demand'
            assert {cell['name'] for cell in plan['demand_cells']} == {'length', 'balance', 'optional', 'extra_any'}
        elif plan_kind in ('planned', 'bound'):
            assert [(cell['name'], cell['ring_depth']) for cell in plan['month']['cells']] == [('balance', 1)]
            if plan_kind == 'bound':
                assert '_mx_bound_length' in {field['name'] for field in plan['inputs']['fields']}
        elif plan_kind == 'structured':
            assert plan['structured_control']
        elif plan_kind == 'memoized':
            assert [(cell['name'], cell['memo_shape']) for cell in plan['keyed_functions']] == [('amount', [3, 2])]
        elif plan_kind == 'bound_monthly':
            assert {cell['name'] for cell in plan['pure_functions'] if cell.get('bind_monthly')} == {'rate', 'credit'}
        elif plan_kind == 'bound_keyed':
            assert [(cell['name'], cell['bind_keys']) for cell in plan['keyed_functions']] == [('amount', 3)]
        else:
            assert any(cell.get('dense') == {'name': 'i', 'width': 2} for cell in plan['month']['cells'])
    subprocess.run([sys.executable, '-c', '''
import numpy as np
import sys
from PreparedSample_cy import mx_model
from PreparedSample_cy._mx_prepared_loop import PreparedLoop

space = mx_model.Projection if sys.argv[1] == 'bound' else mx_model.Projection[0]
report = PreparedLoop(space)
values, decisions = report.shipped(include_decisions=True)
assert np.array_equal(values, [[[10, 12, 14]], [[20, 22, 24]]])
if sys.argv[1] == 'demand':
    assert decisions.shape == (2, 0, 3)
else:
    assert np.array_equal(values[:,0,:], decisions[:,0,:])
assert np.array_equal(report.totals(3), [[40, 46, 52]])
assert np.array_equal(report.totals(1), [[10, 12, 14]])
space.adjustment = 3
try:
    report.totals(1)
except ValueError as exc:
    assert 'adjustment' in str(exc)
else:
    raise AssertionError('Changed specialized ref was accepted')
''', plan_kind], cwd=tmp_path, env=env, check=True)
