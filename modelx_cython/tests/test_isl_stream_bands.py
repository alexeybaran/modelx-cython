# SPDX-License-Identifier: LGPL-3.0-only
"""The steady projection and checked replay must visit identical Cell instances."""

from modelx_cython._isl import render
from modelx_cython.prepared_loops import _stream_ast


def _trace(block, months):
    def record(call):
        yield f"events.append(({call['name']!r}, {call['args'][0]}))"

    events = []
    exec('\n'.join(render(block, record, '')), {'events': events, '_mx_loop_N': months})
    return events


def test_delayed_stream_has_a_guard_free_interior_and_equivalent_replay():
    phases = [
        dict(name='cash', delay=0, ring_depth=4, reads=[]),
        dict(name='result', delay=3, reads=[('cash', -1, 3)],
             accesses=[dict(source='cash', offsets=[-1, 3],
                            months='[N] -> { [s] -> [t] : 0 <= s < N and -1 <= s-t <= 3 }')]),
    ]
    hot, replay = _stream_ast(phases, 3, {'cash': 0, 'result': 0}, set(), None, with_replay=True)
    # The full-coverage band needs no per-date branch around its phases.
    assert any(node['s'] == 'range' and
               [x.get('name') for x in node['body']] == ['P0', 'P1', 'Finish']
               for node in hot)
    for months in (0, 1, 2, 3, 4, 120):
        expected = []
        for i in range(months + 3):
            expected.append(('P0' if i < months else 'Z0', i))
            if i >= 3:
                expected.append(('P1', i - 3))
            expected.append(('Finish', i))
        assert _trace(hot, months) == _trace(replay, months) == expected


def test_unshifted_stream_reuses_one_control_tree():
    phases = [dict(name='cash', delay=0, reads=[])]
    hot, replay = _stream_ast(phases, 0, {'cash': 0}, set(), None, with_replay=True)
    assert hot is replay
