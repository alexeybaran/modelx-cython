"""A call outside the range compiled for a Cell names the Cell, each argument, its value and range.

Ranges are declared in the spec or sampled; a compiled model run beyond them (a model compiled
small and run large) must say which Cell, which argument and value, and where to declare it."""
import json
import subprocess
import sys

import modelx as mx

PROBE = '''
import json
from exported_cy import mx_model as m
out = {}
for label, call in [('one', lambda: m.P.Q.f(12)), ('negative', lambda: m.P.Q.f(-2)),
                    ('two', lambda: m.P.g(1, 7)), ('inside', lambda: m.P.Q.f(9))]:
    try:
        out[label] = ['ok', call()]
    except IndexError as e:
        out[label] = [str(e), getattr(e, '_mx_cell', None)]
print(json.dumps(out))
'''


def test_out_of_range_names_cell_argument_value_and_range(tmp_path):
    model = mx.new_model('OutOfRange')
    try:
        p = model.new_space('P')
        q = p.new_space('Q')
        q.new_cells('f', lambda t: t * 2.0)
        p.new_cells('g', lambda i, j: i * 10.0 + j)
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text(
        'from exported import mx_model as m\nm.P.Q.f(3)\nm.P.g(1, 2)\n')
    (tmp_path / 'spec.py').write_text(repr({'spaces': {'P': {
        'cells_param_size': {('i', 'j'): (3, 5)},
        'spaces': {'Q': {'cells_param_size': {'t': (-1, 10)}}}}}}))
    done = subprocess.run([sys.executable, '-B', '-m', 'modelx_cython', 'exported'], cwd=tmp_path,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    probe = subprocess.run([sys.executable, '-B', '-c', PROBE], cwd=tmp_path, capture_output=True,
                           text=True)
    assert probe.returncode == 0, probe.stderr
    out = json.loads(probe.stdout)
    assert out['inside'] == ['ok', 18.0]
    message, cell = out['one']
    assert cell == 'P.Q.f'
    assert message.startswith('P.Q.f: argument index out of range. Expected t in [-1, 10), got t=12.')
    assert "'cells_param_size'" in message and 'rebuild' in message
    assert 'got t=-2.' in out['negative'][0]
    message, cell = out['two']
    assert cell == 'P.g'
    assert 'Expected i in [0, 3), j in [0, 5), got i=1, j=7.' in message
