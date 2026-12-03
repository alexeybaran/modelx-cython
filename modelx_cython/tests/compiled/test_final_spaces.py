"""The spec key final_spaces declares every compiled Space class final.

A final class has no Python override check in its cpdef methods (smaller C, direct calls) and
computes what the default build computes; without the key the classes stay open to subclasses."""
import subprocess
import sys

import modelx as mx

PROBE = ("from exported_cy import mx_model as m\n"
         "print(m.S.total(4), m.S[2].scaled(3), m.S.C.c(5))\n")


def _build(tmp_path, spec):
    (tmp_path / 'spec.py').write_text(repr(spec))
    done = subprocess.run([sys.executable, '-B', '-m', 'modelx_cython', 'exported'], cwd=tmp_path,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    probe = subprocess.run([sys.executable, '-B', '-c', PROBE], cwd=tmp_path, capture_output=True,
                           text=True)
    assert probe.returncode == 0, probe.stderr
    package = tmp_path / 'exported_cy'
    pxd = (package / '_mx_classes.pxd').read_text()
    c_source = (package / '_mx_classes.c').read_text()
    return probe.stdout.split(), pxd, c_source


def test_final_spaces(tmp_path):
    model = mx.new_model('FinalSpaces')
    try:
        s = model.new_space('S', formula=lambda i: None)
        s.k = 1.5
        s.new_cells('rate', lambda t: 0.01 * t)
        s.new_cells('total', lambda t: sum(rate(u) for u in range(t)) * k)
        s.new_cells('scaled', lambda t: rate(t) * (i or 1))
        c = s.new_space('C')
        c.new_cells('c', lambda t: t + 1)
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text(
        'from exported import mx_model as m\nm.S.total(3)\nm.S[1].scaled(2)\nm.S.C.c(1)\n')
    sizes = {'cells_param_size': {'t': 10}}
    open_values, open_pxd, open_c = _build(tmp_path, sizes)
    assert '@cython.final' not in open_pxd
    assert 'Check if overridden in Python' in open_c
    final_values, final_pxd, final_c = _build(tmp_path, {**sizes, 'final_spaces': True})
    assert final_values == open_values
    assert final_pxd.startswith('cimport cython\n') and '@cython.final\ncdef class _c_S(' in final_pxd
    assert 'Check if overridden in Python' not in final_c
    child = (tmp_path / 'exported_cy' / '_m_S' / '_mx_classes.pxd').read_text()
    assert '@cython.final\ncdef class _c_C(' in child
