# SPDX-License-Identifier: LGPL-3.0-only
"""Policy-date capture, bounded reuse and resource contract regressions."""

import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._monthly.materialize import choose_reuse
from modelx_cython.report_contract import validate_planner


def schedule(guard='t > event() and event() >= 0', **kwargs):
    formulas = dict(
        finish='def finish(): return 20',
        event='def event(): return data.dates()[row]',
        amount=('def amount(t):\n'
                f'    if {guard}:\n'
                '        return amount(event()) + 1.0\n'
                '    if t > 0:\n'
                '        return amount(t - 1) + 2.0\n'
                '    return 1.0\n'))
    request = dict(space='Projection', item_param='row', time_param='t',
                   horizon_cell='finish', formulas=formulas, refs={},
                   data={'dates': dict(kind='array', dtype='int64', shape=[2])},
                   dense_phases={}, policy_bounds={}, math_refs=[], capture_events=True,
                   results=dict(T=20, quantities=['amount'], calls={'amount': ['amount']}, points=2))
    return export_report(dict(request, **kwargs), fixed=True)


def test_observed_date_is_carried_and_rescheduled():
    plan = schedule()
    assert plan['scheduler'] == 'isl'
    entry, = plan['captures']
    assert (entry['event'], entry['source']) == ('event()', 'amount')
    assert any(c['name'] == entry['state'] and c['ring_depth'] == 1
               for c in plan['month']['cells'])


@pytest.mark.parametrize('guard', ['t >= event() and event() >= 0', 't > event()', 't < event()'])
def test_do_not_snapshot_uninitialized_states(guard):
    with pytest.raises(ValueError, match='strictly historical'):
        schedule(guard)


@pytest.mark.parametrize('options', [
    dict(engine='demand', demand_limits={'depth': 0}),
    dict(engine='demand', demand_limits={'work': 10}),
    dict(engine='demand', demand_limits={'bytes': True}),
    dict(engine='demand', capture_events=True),
    dict(engine='isl', demand_limits={'bytes': 8}),
    dict(binding_scope='policy'), dict(binding_budget_bytes=-1), dict(reuse_budget_bytes=-1),
])
def test_bad_limits_rejected(options):
    with pytest.raises(ValueError):
        validate_planner(options, 'monthly')


def test_budget_considers_work_of_transitive_helpers():
    def helper(name, *body):
        return dict(name=name, source=name, abi=['i64'], params=['k'], stmts=list(body))

    def read(name):
        return dict(op='call_keyed', name=name)

    cheap = helper('a', {'op': 'lit'}, {'op': 'lit'})
    expensive = helper('b', *[{'op': 'lit'} for _ in range(12)])
    wrapper = helper('c', read('b'))
    plan = dict(inputs={'T': 36}, pure_functions=[], keyed_functions=[cheap, expensive, wrapper],
                expressions=[read('a'), read('a'), read('c'), read('c')])
    choose_reuse(plan, {('k',): (4,)}, (), 48)
    assert wrapper['memo_shape'] == [4]
    assert 'memo_shape' not in expensive and 'memo_shape' not in cheap
    assert plan['reuse']['automatic_estimated_bytes'] == 48
    with pytest.raises(ValueError, match='Unknown or unused'):
        choose_reuse(plan, {}, ['typo'], 0)


def test_explicit_dense_input_scope_must_be_effective():
    with pytest.raises(ValueError, match='binding_scope'):
        validate_planner(dict(binding_scope='portfolio', bind_monthly_inputs=['credit']), 'monthly')


@pytest.mark.parametrize('fixed', [False, True])
def test_inconsistent_helper_keys_never_round_policy_ids(fixed):
    request = dict(space='Projection', item_param='row', time_param='t',
                   horizon_cell='finish', refs={}, data={}, math_refs=[], dense_phases={},
                   results=dict(T=2, quantities=['amount'], calls={'amount': ['amount']}, points=1),
                   formulas={'finish': 'def finish(): return 2',
                             'amount': 'def amount(t): return loss(t + 9007199254740993) + loss(0.5)',
                             'loss': 'def loss(k): return 100.0 if k > 9007199254740992.0 else 0.0'})
    with pytest.raises((TypeError, ValueError), match='inconsistent keys for loss'):
        export_report(request, fixed=fixed)


def test_demand_key_failure_precedes_recursive_second_argument():
    from modelx_cython.demand_loops import DemandEmitter

    plan = export_report(dict(
        space='Projection', item_param='row', time_param='t',
        horizon_cell='finish', refs={}, data={}, math_refs=[], dense_phases={},
        results=dict(T=1, quantities=['amount'], calls={'amount': ['amount']}, points=1),
        formulas={'finish': 'def finish(): return 1',
                  'amount': 'def amount(t): return take(1.0 / (t - t), runaway(t))',
                  'take': 'def take(u, v): return u + v',
                  'runaway': 'def runaway(t): return 0.0 if t < 0 else runaway(t + 1)'}),
        fixed=False)
    emitter = DemandEmitter(plan, {}, 'Package._mx_classes', '_c_Projection')
    body = '\n'.join(emitter.body(emitter.cells['amount']))
    div = body.index('divc_d_')
    assert div < body.index('if s.err:', div) < body.index('request(s, key)')
