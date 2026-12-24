# SPDX-License-Identifier: LGPL-3.0-only
"""A shifted clock can need a negative date at the very first tick."""

from contextlib import closing
import os
import subprocess
import sys

import islpy as isl
import modelx as mx
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._isl import ScheduleError, Series, render
from modelx_cython._monthly.execution import EvaluationPolicy
from modelx_cython._monthly.verify import boundary_demand
from modelx_cython.prepared_loops import _stream_ast, _validate


def schedule(reader, *, close='level(day+1)', damage=False):
    formulas = dict(
        length='def length(): return 4',
        level='def level(day): return 100. if day == 0 else level(day-1) + 10.',
        ahead='def ahead(day): return ' + close,
        bridge='def bridge(day): return ahead(day)',
        output='def output(day): return ' + reader,
    )
    request = dict(space='Book', time_param='day', item_param='row', horizon_cell='length',
                   refs={}, math_refs=[], dense_phases={}, data={}, formulas=formulas,
                   results=dict(T=4, points=1, quantities=['output'], calls={'output': ['output']}))
    plan = export_report(request, fixed=True)
    _validate(plan, {})
    policy = EvaluationPolicy(plan)
    if damage:
        policy.terminal_reads['level'] = 0
    phases = plan['month']['cells']
    block = _stream_ast(phases, plan['month']['max_delay'], policy.terminal_reads,
                        policy.conditional_phases, None)

    def observe(call):
        if call['name'].startswith('P'):
            name = phases[int(call['name'][1:])]['name']
            yield f"events.append(({name!r}, {call['args'][0]}))"
        else:
            yield 'pass'

    return '\n'.join(render(block, observe, ''))


@pytest.mark.parametrize('months', [0, 1, 2, 5])
@pytest.mark.parametrize('guarded', [False, True])
def test_guarded_two_step_opening_and_closing(months, guarded):
    operand = 'bridge(day-1)'
    if guarded:
        operand = '(bridge(day-1) if day > 0 else 200.)'
    program = schedule(operand + ' + bridge(day)')
    events = []
    exec(program, {'events': events, '_mx_loop_N': months})
    for day in range(months):
        for date in (day, day-1):
            if guarded and date < 0:
                continue
            required = [('level', date+1), ('ahead', date), ('bridge', date), ('output', day)]
            assert all(events.count(point) == 1 for point in required)
            assert sorted(required, key=events.index) == required
    assert (('bridge', -1) in events) == (months > 0 and not guarded)
    assert (('ahead', -1) in events) == (months > 0 and not guarded)
    assert ('level', months + 1) not in events
    if not months:
        assert not events


def test_guarded_terminal_access_and_missing_producer():
    program = schedule('bridge(day)', close='level(day+1) if day + 1 < length() else 0.')
    events = []
    exec(program, {'events': events, '_mx_loop_N': 5})
    assert ('level', 4) in events
    assert ('level', 5) not in events
    with pytest.raises(ScheduleError, match='Missing monthly producer'):
        schedule('bridge(day)', damage=True)


def test_missing_first_physical_producer_is_not_padding():
    # Tick zero must run A(-1) before B(0). Simulate a domain accidentally
    # clipped to the report's nonnegative dates before edge verification.
    domain = isl.UnionSet('[N] -> { P0[t] : 0 <= t < N; P1[t] : 0 <= t < N }')
    reads = isl.UnionMap('{ P0[s] -> P1[s+1] }')
    context = isl.Set('[N] -> { : N >= 0 }')
    with pytest.raises(ScheduleError, match='Missing monthly producer'):
        boundary_demand(domain, reads, {'a': Series(0), 'b': Series(1)},
                        {'a': 1, 'b': 0}, {'a': 0, 'b': 0}, context)


def test_unseeded_speculation_stops_at_nonnegative_consumer():
    domain = isl.UnionSet('[N] -> { P0[t] : 0 <= t < N; P1[t] : -1 <= t < N; '
                          'P2[t] : -1 <= t < N; P3[t] : 0 <= t < N }')
    reads = isl.UnionMap('{ P0[t] -> P1[t]; P1[t] -> P2[t]; P2[t] -> P3[t+1] }')
    context = isl.Set('[N] -> { : N >= 0 }')
    pending = set()
    series = {key: Series(i) for i, key in enumerate('abcd')}
    boundary_demand(domain, reads, series, dict(a=0, b=1, c=1, d=0),
                    dict.fromkeys(series, 0), context, speculative=pending)
    assert pending == {'b', 'c'}


def test_native_retimed_history_and_current_values(tmp_path):
    """Compare every active value to an unmodified exported model, including padding."""
    outputs = ['opening', 'closing', 'guarded', 'previous', 'before_expiry', 'current', 'historic']
    with closing(mx.new_model('Shifted')) as model:
        data = model.new_space('Data')
        data.new_cells('model_point_table', 'lambda: [0, 1, 2, 5]')
        data.new_cells('periods', 'lambda: [0, 1, 2, 5]')
        # Row 1 demands an opening immediately. Row 2 skips it altogether.
        # Row 3 first needs the same opening from history at the second tick.
        data.new_cells('shift', 'lambda: [0, 1, 0, 2]')
        space = model.new_space('Book', formula='lambda row: None')
        space.data = data
        for source in (
            'def length(): return data.periods()[row]',
            'def level(day): return 100. if day == 0 else level(day-1) + 10.',
            'def closing(day): return level(day+1)',
            'def opening(day): return closing(day-1)',
            'def guarded(day): return closing(day-1) if day > 0 else 200.',
            'def previous(day): return closing(day-2) if day > 0 else -5.',
            'def before_expiry(day): return closing(day-1) if day < length() else 0.',
            'def possible(day): return level(day+1) if data.shift()[row] else level(day)',
            'def current(day): return possible(day-1) if data.shift()[row] == 1 or day > 0 else 31.',
            'def historic(day): return possible(day-2) if day > 1 or (day == 1 and data.shift()[row]) else 41.',
        ):
            space.new_cells(source.split('(')[0].split()[1], source)
        model.export(tmp_path / 'Shifted')
    options = dict(engine='isl', axis='day', horizon_cell='length', months=5,
                   quantities={name: name for name in outputs})
    (tmp_path / 'spec.py').write_text(repr(dict(prepared_loop=dict(space='Book', planner=options))))
    (tmp_path / 'sample.py').write_text(f"""
from Shifted import mx_model
for day in range(5):
    for name in {outputs!r}:
        getattr(mx_model.Book[3], name)(day)
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get('PYTHONPATH', ''))))
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'Shifted'], cwd=tmp_path, env=env, check=True)
    generated = (tmp_path / 'Shifted_cy' / '_mx_prepared_loop.pyx').read_text()
    assert 's.pending_possible = t < 0' in generated
    subprocess.run([sys.executable, '-c', f"""
import numpy as np
from Shifted import mx_model as reference
from Shifted_cy import mx_model
from Shifted_cy._mx_prepared_loop import PreparedLoop
expected = np.zeros((4, {len(outputs)}, 5))
for i, n in enumerate([0, 1, 2, 5]):
    for j, name in enumerate({outputs!r}):
        for day in range(n):
            expected[i, j, day] = getattr(reference.Book[i], name)(day)
report = PreparedLoop(mx_model.Book)
np.testing.assert_array_equal(report.shipped(), expected)
np.testing.assert_array_equal(report.totals(4), expected.sum(axis=0))
np.testing.assert_array_equal(report.compensated_totals(4), expected.sum(axis=0))
"""], cwd=tmp_path, env=env, check=True)
