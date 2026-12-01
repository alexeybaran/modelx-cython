"""The parameters of a Space the sample made no item of are declared untyped.

Parameters were declared only from the items the sample created, so the compiled class of a Space that
the sample never subscripted had no attribute for them, and creating its item after the build raised
AttributeError ('... has no attribute 'i' and no __dict__ for setting new attributes').
"""
import json
import subprocess
import sys
import textwrap

import modelx as mx

PROBE = textwrap.dedent('''\
    import json
    from exported_cy import mx_model as m
    print(json.dumps([m.Seen[1].x(), m.Unseen[1].x(), m.Unseen[2.5].x(),
                      m.Outer[1].y(), m.Outer[1].Inner[2].z(), m.Outer[3].Inner[4].z()]))
    ''')


def test_parameters_of_unsampled_spaces(tmp_path):
    model = mx.new_model('Unsampled')
    try:
        for name in ('Seen', 'Unseen'):
            s = model.new_space(name, formula=lambda i: None)
            s.new_cells('x', 'lambda: 2.0 * i')
        outer = model.new_space('Outer', formula=lambda i: None)
        outer.new_cells('y', 'lambda: 3.0 * i')
        inner = outer.new_space('Inner', formula=lambda j: None)
        inner.new_cells('z', 'lambda: 10.0 * i + j')
        m = model
        live = [m.Seen[1].x(), m.Unseen[1].x(), m.Unseen[2.5].x(),
                m.Outer[1].y(), m.Outer[1].Inner[2].z(), m.Outer[3].Inner[4].z()]
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.Seen[1].x(); m.Outer[1].y()\n',
                                        encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                   cwd=tmp_path, check=True, capture_output=True)
    pxd = (tmp_path / 'exported_cy' / '_mx_classes.pxd').read_text(encoding='utf-8')
    assert 'cdef public long long i' in pxd     # sampled: typed as before
    out = json.loads(subprocess.run([sys.executable, '-c', PROBE], cwd=tmp_path, check=True,
                                    capture_output=True, text=True).stdout)
    assert out == live
