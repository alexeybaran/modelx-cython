from contextlib import closing
import json
import os
import subprocess
import sys

import modelx as mx
import pytest


@pytest.mark.parametrize("plan_kind", ["planned", "structured", "demand", "dense", "bound", "memoized", "prefix", "bound_monthly", "bound_keyed", "local", "limited", "tiny", "capture"])
def test_prepared_report_uses_compiled_space(tmp_path, plan_kind):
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
        if plan_kind in ('structured', 'demand', 'limited', 'tiny', 'dense'):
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
            if plan_kind in ('demand', 'limited', 'tiny', 'dense'):
                formula = formula.replace('    return 1\n',
                                          '    return extra(t - 1, i) if t > 0 else 1\n')
            projection.new_cells('extra', formula)
        elif plan_kind == 'capture':
            projection.new_cells('event', 'def event(): return data.base()[idx] // 10 - 1')
            projection.new_cells('balance', '''
def balance(t):
    if t > event() and event() >= 0:
        return balance(event()) + (t - event()) * adjustment
    if t > 0:
        return balance(t - 1) + adjustment
    return data.base()[idx]
''')
        elif plan_kind == 'prefix':
            data.new_cells('maximum', 'lambda: [1, 3]')
            # The cache covers years 0..2, scenarios 0..1. A read just
            # outside either axis must compute rather than alias a slot.
            projection.new_cells('amount', '''
def amount(year, scenario):
    if year <= scenario:
        return data.base()[idx] + scenario
    return carry(year - 1, scenario)
''')
            projection.new_cells('carry', '''
def carry(k, j):
    return amount(k, j) + adjustment
''')
            projection.new_cells('balance', '''
def balance(t):
    base = amount(t, 0)
    for j in range(-1, data.maximum()[idx]):
        if amount(t + j, j) != base + j:
            raise ValueError('scenario mismatch')
    return base
''')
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
        elif plan_kind in ('bound_monthly', 'local'):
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

    loop_spec = {'space': 'Projection', 'planner': {
        'months': 3, 'horizon_cell': 'length',
        'quantities': {'balance': 'balance'},
    }}
    settings = {'prepared_loop': loop_spec}
    if plan_kind in ('demand', 'limited', 'tiny'):
        loop_spec['planner']['engine'] = 'demand'
    if plan_kind == 'tiny':
        loop_spec['planner']['demand_limits'] = {'bytes': 1}
    if plan_kind == 'limited':
        loop_spec['planner']['demand_limits'] = {'depth': 1}
    if plan_kind == 'local':
        loop_spec['planner'].update(binding_scope='policy', binding_budget_bytes=48)
    if plan_kind == 'capture':
        loop_spec['planner']['capture_events'] = True
    if plan_kind == 'bound':
        loop_spec['planner']['bind_horizon'] = True
    if plan_kind == 'dense':
        loop_spec['planner']['dense_phases'] = ['extra']
        settings['spaces'] = {'Projection': {'cells_param_size': {('t', 'i'): (3, 2)}}}
    if plan_kind in ('memoized', 'prefix'):
        loop_spec['planner']['memoized_keys'] = ['amount']
        settings['spaces'] = {'Projection': {'cells_param_size': {('year', 'scenario'): (3, 2)}}}
    if plan_kind in ('bound_monthly', 'local'):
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
    plan = json.loads((tmp_path / 'PreparedSample_cy' / '_mx_prepared_plan.json').read_text())
    if plan_kind in ('demand', 'limited', 'tiny'):
        assert plan['mode'] == 'demand'
        assert {cell['name'] for cell in plan['demand_cells']} == {'length', 'balance', 'optional', 'extra_any'}
    elif plan_kind in ('planned', 'bound'):
        assert [(cell['name'], cell['ring_depth']) for cell in plan['month']['cells']] == [('balance', 1)]
        if plan_kind == 'bound':
            assert '_mx_bound_length' in {field['name'] for field in plan['inputs']['fields']}
    elif plan_kind == 'capture':
        assert [v['event'] for v in plan['captures']] == ['event()']
    elif plan_kind == 'structured':
        assert plan['structured_control']
    elif plan_kind == 'prefix':
        assert plan['isl_prefixes'] == ['amount']
        assert plan['report']['memoized_shapes'] == {'amount': [3, 2]}
    elif plan_kind == 'memoized':
        assert [(cell['name'], cell['memo_shape']) for cell in plan['keyed_functions']] == [('amount', [3, 2])]
    elif plan_kind in ('bound_monthly', 'local'):
        # A same-month input can be scheduled directly, or called as a
        # pure helper. Both representations must honor the binding.
        bound = [c['name'] for c in plan['pure_functions'] + plan['month']['cells'] if c.get('bind_monthly')]
        assert sorted(bound) == ['credit', 'rate']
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
if sys.argv[1] in ('tiny', 'limited'):
    tiny = sys.argv[1] == 'tiny'
    for run in (report.shipped, lambda: report.totals(2), lambda: report.compensated_totals(2)):
        with np.testing.assert_raises_regex(MemoryError, "exhausted bytes" if tiny else "exhausted depth"):
            run()
        assert report.demand_stats()['peak_depth'] == (0 if tiny else 1)
    sys.exit()
values, decisions = report.shipped(include_decisions=True)
assert np.array_equal(values, [[[10, 12, 14]], [[20, 22, 24]]])
if sys.argv[1] == 'demand':
    stats = report.demand_stats()
    assert stats["probes"] >= stats["keys"] > 0 and stats["peak_bytes"] > 0
    assert stats["retries"] > 0 and stats["peak_depth"] > 1
    assert decisions.shape == (2, 0, 3)
else:
    assert np.array_equal(values[:,0,:], decisions[:,0,:])
for entry in (report.totals, report.compensated_totals):
    try:
        entry(3)
    except ValueError:
        pass
    else:
        raise AssertionError("Implicit replication")
assert np.array_equal(report.totals(3, replicate=True), [[40, 46, 52]])
assert np.array_equal(report.totals(1), [[10, 12, 14]])
space.adjustment = 3
try:
    report.totals(1)
except ValueError as exc:
    assert 'adjustment' in str(exc)
else:
    raise AssertionError('Changed specialized ref was accepted')
''', plan_kind], cwd=tmp_path, env=env, check=True)
