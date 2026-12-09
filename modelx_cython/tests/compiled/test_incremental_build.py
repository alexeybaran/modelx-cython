"""mx2cy --incremental recompiles only the modules whose generated sources changed.

A model with a top-level Space and a child Space (two generated modules) is built, its child's
formula changed, and built again: the top-level module's C source and extension are the previous
build's, the child's are new, and the model computes the new formula. A build with another
option reuses nothing. A changed declaration (a Cell added to the child Space, a range changed in
the spec) reuses nothing: the unchanged top-level module cimports the child's declarations."""
import json
import os
import shutil
import subprocess
import sys

import modelx as mx

PROBE = "from exported_cy import mx_model as m\nprint(m.A.a(3), m.A.C.c(3))\n"


def _export(tmp_path, factor, extra=False):
    shutil.rmtree(tmp_path / 'exported', ignore_errors=True)
    model = mx.new_model('IncrementalBuild')
    try:
        a = model.new_space('A')
        c = a.new_space('C')
        c.new_cells('c', f'lambda t: t * {factor}')
        if extra:
            c.new_cells('z', 'lambda t: t * 100')
        a.new_cells('a', 'lambda t: C.c(t) + 1')
        model.export(tmp_path / 'exported')
    finally:
        model.close()


def _build(tmp_path, *options):
    done = subprocess.run([sys.executable, '-B', '-m', 'modelx_cython', 'exported',
                           '--incremental', '--log-level', 'INFO', *options],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    package = tmp_path / 'exported_cy'
    times = {}
    for path in package.rglob('*'):
        if path.suffix in ('.so', '.pyd', '.c'):
            times[path.relative_to(package).as_posix()] = path.stat().st_mtime_ns
    probe = subprocess.run([sys.executable, '-B', '-c', PROBE], cwd=tmp_path, capture_output=True,
                           text=True)
    assert probe.returncode == 0, probe.stderr
    return times, probe.stdout.split(), done.stderr


def _kind(times, module, suffix):
    found = [k for k in times if k.startswith(module + '.') and k.endswith(suffix)]
    assert len(found) == 1, (module, times)
    return times[found[0]]


def test_incremental_build_recompiles_the_changed_module(tmp_path):
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.A.a(2)\n')
    (tmp_path / 'spec.py').write_text(repr({'cells_param_size': {'t': 10}}))
    _export(tmp_path, 2)
    first, values, _ = _build(tmp_path)
    assert values == ['7', '6']
    fingerprint = json.loads((tmp_path / 'exported_cy' / '_mx_build.json').read_text())
    assert fingerprint['options'] == {'annotate': False, 'c_warnings': False, 'debug_info': False}

    _export(tmp_path, 3)
    second, values, log = _build(tmp_path)
    assert values == ['10', '9']
    assert '_mx_classes.py' in log and 'modules reused' in log
    for suffix in ('.c', '.so'):
        # the top-level module is the previous build's; the child Space's is new
        assert _kind(second, '_mx_classes', suffix) == _kind(first, '_mx_classes', suffix)
        assert _kind(second, '_m_A/_mx_classes', suffix) != _kind(first, '_m_A/_mx_classes', suffix)
    assert _kind(second, '_mx_sys', '.so') == _kind(first, '_mx_sys', '.so')

    # another build option: nothing is reused
    third, values, log = _build(tmp_path, '--debug-info')
    assert values == ['10', '9']
    assert 'every module is compiled' in log
    assert _kind(third, '_mx_classes', '.so') != _kind(second, '_mx_classes', '.so')


def test_incremental_build_compiles_everything_when_a_declaration_changes(tmp_path):
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.A.a(2)\n')
    (tmp_path / 'spec.py').write_text(repr({'cells_param_size': {'t': 10}}))
    _export(tmp_path, 2)
    first, values, _ = _build(tmp_path)
    assert values == ['7', '6']

    # a Cell added to the child Space after c: the parent's source is unchanged, the child's
    # vtable is not (review M1: the reused parent read z for c and gave 301)
    _export(tmp_path, 2, extra=True)
    second, values, log = _build(tmp_path)
    assert values == ['7', '6']
    assert 'declarations changed' in log and 'every module is compiled' in log
    assert _kind(second, '_mx_classes', '.so') != _kind(first, '_mx_classes', '.so')

    # a range changed in the spec only
    (tmp_path / 'spec.py').write_text(repr({'cells_param_size': {'t': 5}}))
    third, values, log = _build(tmp_path)
    assert values == ['7', '6']
    assert 'declarations changed' in log
    assert _kind(third, '_mx_classes', '.so') != _kind(second, '_mx_classes', '.so')
