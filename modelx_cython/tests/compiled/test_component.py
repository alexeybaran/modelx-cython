"""A compiled block used as a component (ALM fork, experimental): modelx_cython.Component binds
the block's inputs from a mapping and lets a host write a step input month by month.

The block is compiled once from a small model. A host loop that computes the step input from its
own state and steps the block gives the values of the same block computed with its inputs given
in full; rewriting an earlier month with another value starts a fresh instance that keeps the
earlier months; months stepped out of order and inputs that do not fit are refused; the
Component pickles without its values."""
import json
import subprocess
import sys

import modelx as mx


def _model(name, n):
    import numpy as np
    m = mx.new_model(name)
    s = m.new_space('Blk')
    s.n, s.v0, s.rates = n, np.linspace(1.0, 2.0, n), np.full(13, np.nan)
    s.new_cells('v', '''def v(i, t):
    if t == 0:
        return v0[i]
    return v(i, t - 1) * (1.0 + rates[t])
''')
    s.new_cells('cf', '''def cf(t):
    x = 0.0
    for i in range(n):
        x += v(i, t)
    return x
''')
    return m


PROBE = r'''
import json, pickle, numpy as np
from modelx_cython import BindError
from modelx_cython.binding import bind_mapping
from modelx_cython.component import Component, StepOrderError
from blk_cy import mx_model as cy

n = 7
v0 = np.linspace(0.5, 3.0, n)
out = {}
# reference: the step inputs given in full on a bare instance
rates_full = np.full(13, np.nan)
ref = type(cy)()
bind_mapping(ref, {'Blk': {'n': n, 'v0': v0, 'rates': rates_full}})
c = Component('blk_cy', 'Blk', {'n': n, 'v0': v0}, {'rates': 13}, ('cf',))
state, got, want = 1.0, [], []
for t in range(1, 13):
    r = 0.01 * state / (1.0 + state)
    rates_full[t] = r
    got.append(c.step(t, rates=r)[0])
    want.append(ref.Blk.cf(t))
    state = got[-1]
out['equal'] = got == want
out['same_again'] = c.step(5, rates=rates_full[5])[0] == want[4] and c.resets == 0
c.step(5, rates=0.5)
out['reset'] = c.resets
out['kept_before'] = c.space.cf(4) == want[3]
try:
    c.step(7, rates=0.1)
    out['order'] = None
except StepOrderError as e:
    out['order'] = str(e)
try:
    Component('blk_cy', 'Blk', {'n': 7.5, 'v0': v0}, {'rates': 13}, ('cf',))
except BindError as e:
    out['bind_error'] = str(e)
c2 = pickle.loads(pickle.dumps(c))
out['pickled'] = [c2.inputs['n'], c2.resets, c2.step(1, rates=rates_full[1])[0] == want[0]]
print(json.dumps(out))
'''


def test_component(tmp_path):
    m = _model('Blk', 3)
    try:
        m.export(tmp_path / 'blk')
    finally:
        m.close()
    (tmp_path / 'sample.py').write_text('from blk import mx_model as m\nfor t in range(4):\n'
                                        '    m.Blk.rates[t] = 0.01\n    m.Blk.cf(t)\n')
    (tmp_path / 'spec.py').write_text(repr({'cells_param_size': {'t': 13, 'i': 50}}))
    done = subprocess.run([sys.executable, '-B', '-m', 'modelx_cython', 'blk'], cwd=tmp_path,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    probe = subprocess.run([sys.executable, '-B', '-c', PROBE], cwd=tmp_path, capture_output=True,
                           text=True)
    assert probe.returncode == 0, probe.stderr
    out = json.loads(probe.stdout)
    assert out['equal'] and out['same_again']
    assert out['reset'] == 1 and out['kept_before']
    assert 'month 7 stepped before month 6' in out['order']
    assert 'Blk.n: the compiled model was traced with an integer, got float 7.5' in out['bind_error']
    assert out['pickled'] == [7, 0, True]
