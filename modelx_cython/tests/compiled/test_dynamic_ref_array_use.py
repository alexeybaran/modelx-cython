"""An array Cell reached through a dynamic Reference is not narrowed to a memoryview.

A dynamic Reference is ``None`` in the Space the sample reads its References from and holds a Space only
in the items. The usage analysis took such a Reference for a non-space one and ignored the calls through
it, so a 2-D array Cell whose row is fancy-indexed in another Space was typed ``const double[:, :]`` and
the compiled model raised TypeError where the export works.
"""
import json
import subprocess
import sys
import textwrap

import modelx as mx
import numpy as np

PROBE = textwrap.dedent('''\
    import json
    from exported_cy import mx_model as m
    print(json.dumps(m.S[0].total()))
    ''')


def test_row_of_array_through_dynamic_ref(tmp_path):
    model = mx.new_model('DynRefArray')
    try:
        p = model.new_space('P', formula=lambda k: None)
        p.np = np
        p.new_cells('mat', 'lambda: np.arange(12.0).reshape(3, 4) * (k + 1)')
        p.new_cells('first', 'lambda: mat()[0, 0]')       # element access in its own Space
        s = model.new_space('S', formula=lambda k: {'refs': {'path': P[k]}})
        s.P, s.path, s.np = p, None, np
        s.new_cells('idx', 'lambda: np.array([0, 2])')
        s.new_cells('val', 'lambda u: float(path.mat()[u][idx()].sum())')
        s.new_cells('total', 'lambda: val(0) + val(1) + val(2) + path.first()')
        live = s[0].total()
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.S[0].total()\n',
                                        encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                   cwd=tmp_path, check=True, capture_output=True)
    source = (tmp_path / 'exported_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    assert 'def _f_mat(self) -> object:' in source
    out = json.loads(subprocess.run([sys.executable, '-c', PROBE], cwd=tmp_path, check=True,
                                    capture_output=True, text=True).stdout)
    assert out == live
