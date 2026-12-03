"""Compile small, run large: modelx_cython.bind sets a larger model's inputs on a compiled model.

A model is compiled from a five-month version with its ranges declared to 50 months; the inputs
of a 40-month export of the same structure are bound to it and its results equal that export's,
bit for bit. Inputs that do not fit (another dtype or number of dimensions, another kind of
number, a structure the compiled model does not have, ItemSpaces made already) are refused with
errors naming them, and a run beyond the declared range names the Cell, argument and value."""
import json
import subprocess
import sys

import modelx as mx


def _model(name, months):
    import numpy as np
    m = mx.new_model(name)
    p = m.new_space('Proj', formula=lambda i: None)
    p.T, p.scale, p.flag, p.label, p.np = months, 1.5, True, 'base', np
    p.rates = np.linspace(0.01, 0.05, months)
    p.new_cells('pv', '''def pv(t):
    if t >= T:
        return 0.0
    return (1.0 + pv(t + 1)) / (1.0 + rates[t]) * (scale if flag else 1.0)
''')
    p.new_cells('first', lambda: pv(0) * ((i or 0) + 1))
    sub = p.new_space('Sub')
    sub.k = 2
    sub.new_cells('twice', lambda: k * 2)
    return m


PROBE = r'''
import json, numpy as np
from modelx_cython import bind, BindError
from big import mx_model as big
from small_cy import mx_model as cy

def error(call):
    try:
        call()
    except (BindError, IndexError) as e:
        return [type(e).__name__, str(e), getattr(e, '_mx_cell', None)]
    return None

out = {}
good = big.Proj.rates
big.Proj.rates = good.astype(np.int64)
out['dtype'] = error(lambda: bind(cy, big))
big.Proj.rates = good.reshape(1, -1)
out['ndim'] = error(lambda: bind(cy, big))
big.Proj.rates = good
big.Proj.T = 40.0
out['kind'] = error(lambda: bind(cy, big))
big.Proj.T = 40
out['bound'] = bind(cy, big)
out['values'] = [cy.Proj.pv(0), cy.Proj[2].first(), cy.Proj.Sub.twice(), cy.Proj.T]
out['expected'] = [big.Proj.pv(0), big.Proj[2].first(), big.Proj.Sub.twice(), big.Proj.T]
out['after_items'] = error(lambda: bind(cy, big))
out['beyond'] = error(lambda: cy.Proj[3].pv(55))
from small_cy import _mx_sys
# the exported runtime's check of a Reference set over stale ItemSpaces is not compiled
out['hook'] = '__setattr__' in vars(_mx_sys.BaseSpace)
print(json.dumps(out))
'''


def test_compile_small_run_large(tmp_path):
    for name, months, folder in (('Small', 5, 'small'), ('Big', 40, 'big')):
        m = _model(name, months)
        try:
            m.export(tmp_path / folder)
        finally:
            m.close()
    (tmp_path / 'sample.py').write_text('from small import mx_model as m\nm.Proj.pv(0)\n'
                                        'm.Proj[1].first()\nm.Proj.Sub.twice()\n')
    (tmp_path / 'spec.py').write_text(repr({'spaces': {'Proj': {'cells_param_size': {'t': 51}}}}))
    done = subprocess.run([sys.executable, '-B', '-m', 'modelx_cython', 'small'], cwd=tmp_path,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    refs = json.loads((tmp_path / 'small_cy' / '_mx_refs.json').read_text())
    assert refs['Proj']['rates'] == {'kind': 'array', 'type': 'numpy.ndarray', 'dtype': '<f8', 'ndim': 1}
    assert refs['Proj']['T']['kind'] == 'int' and refs['Proj']['np']['kind'] == 'module'
    probe = subprocess.run([sys.executable, '-B', '-c', PROBE], cwd=tmp_path, capture_output=True,
                           text=True)
    assert probe.returncode == 0, probe.stderr
    out = json.loads(probe.stdout)
    assert out['values'] == out['expected']
    assert out['values'][3] == 40 and out['bound'] >= 5
    assert out['dtype'][0] == 'BindError' and 'Proj.rates: the compiled model was traced with a float64 ' \
        'array of 1 dimension(s), got int64 of 1' in out['dtype'][1]
    assert 'got float64 of 2' in out['ndim'][1]
    assert 'Proj.T: the compiled model was traced with an integer, got float 40.0' in out['kind'][1]
    assert out['after_items'][0] == 'BindError' and 'ItemSpaces exist in Proj (1)' in out['after_items'][1]
    assert out['hook'] is False
    kind, message, cell = out['beyond']
    assert kind == 'IndexError' and cell == 'Proj.pv'
    assert 'Expected t in [0, 51), got t=55.' in message
