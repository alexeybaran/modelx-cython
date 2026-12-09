"""Calls of a declared compiled kernel through a Reference compile to guarded C calls.

A Cython module with a .pxd is built; a model holds it in a Reference (module) and one of its
functions in another (function). With the spec key native_kernels, the compiled Cells call the
cpdef functions as C functions while the References hold the sampled objects, and as written
otherwise: the results equal the exported model's, and a Reference rebound on the compiled model
to a pure-Python stand-in is called.  The compiled package checks at import that the kernel's .pxd
and the interpreter are the build's (``abi_stamp``)."""
import json
import os
import re
import subprocess
import sys
import textwrap

import pytest
import modelx as mx

from modelx_cython.config import CompilerPolicy
from modelx_cython.native_kernels import KernelModule, kernel_modules

PXD = '''\
cpdef double step(const double[::1] x, long long t) noexcept nogil
cpdef long long twice(long long n) noexcept nogil
cpdef object pair(double a, double b)
'''

PYX = '''\
# cython: boundscheck=False, wraparound=False, freethreading_compatible=True
cpdef double step(const double[::1] x, long long t) noexcept nogil:
    return x[t % x.shape[0]] * 2.0

cpdef long long twice(long long n) noexcept nogil:
    return 2 * n

cpdef object pair(double a, double b):
    return (a, b)

def not_declared(x):
    return x
'''

STANDIN = '''\
def step(x, t):
    return -1.0

def twice(n):
    return 7

def pair(a, b):
    return ('stand-in', a)

def not_declared(x):
    return x
'''

PROBE = '''
import json, sys
import numpy as np
from {pkg} import mx_model as m
out = {{'g': [m.S.g(t) for t in range(5)], 'h': [m.S.h(t) for t in range(5)],
        'n': [m.S.n(t) for t in range(5)], 'p': list(m.S.p(2)), 'q': m.S.q(3)}}
if {rebind}:
    import standin
    m2 = m
    from {pkg} import mx_model
    S = mx_model.S
    S.K = standin
    S.f = standin.step
    out['rebound'] = [S[1].g(2), S[1].h(2), S[1].n(2), list(S[1].p(1))]
print(json.dumps(out))
'''


def _build_kernel(root):
    pkg = root / 'kpkg' / 'mxk7'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    (pkg / 'kern.pxd').write_text(PXD)
    (pkg / 'kern.pyx').write_text(PYX)
    (root / 'kpkg' / 'setup.py').write_text(
        'from setuptools import setup\nfrom Cython.Build import cythonize\n'
        'setup(ext_modules=cythonize(["mxk7/kern.pyx"], language_level=3))\n')
    done = subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'],
                          cwd=root / 'kpkg', capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    (root / 'standin.py').write_text(STANDIN)


def test_native_kernel_calls(tmp_path):
    _build_kernel(tmp_path)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(tmp_path / 'kpkg'), str(tmp_path), os.environ.get('PYTHONPATH', '')]))
    script = textwrap.dedent('''\
        import sys, numpy as np, modelx as mx
        from mxk7 import kern
        m = mx.new_model('NativeKernels')
        s = m.new_space('S', formula=lambda i: None)
        s.K, s.f, s.arr = kern, kern.step, np.arange(8.0)
        s.new_cells('g', 'lambda t: K.step(arr, t) + 1.0')
        s.new_cells('h', 'lambda t: f(arr, t) * 3.0')
        s.new_cells('n', 'lambda t: K.twice(t) + 1')
        s.new_cells('p', 'lambda t: K.pair(t * 1.0, 2.0)')
        s.new_cells('q', 'lambda t: K.not_declared(t)')
        m.export('exported')
        ''')
    done = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    (tmp_path / 'sample.py').write_text(
        'from exported import mx_model as m\n'
        'for t in range(3):\n    m.S.g(t); m.S.h(t); m.S.n(t); m.S.p(t); m.S.q(t)\n'
        'm.S[1].g(1); m.S[1].h(1); m.S[1].n(1); m.S[1].p(1)\n')
    (tmp_path / 'spec.py').write_text(repr({'cells_param_size': {'t': 10},
                                            'native_kernels': ['mxk7.kern']}))
    done = subprocess.run([sys.executable, '-B', '-m', 'modelx_cython', 'exported'], cwd=tmp_path,
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    source = (tmp_path / 'exported_cy' / '_mx_classes.py').read_text()
    assert 'from cython.cimports.mxk7 import kern as _mx_kc_0' in source
    assert '_mx_kc_0.step(self.arr, t) if self.K is _mx_km_0 else' in source
    assert '_mx_kc_0.step(self.arr, t) if self.f is _mx_km_0_step else' in source
    assert '_mx_kc_0.twice(t) if self.K is _mx_km_0 else _mx_cy.cast(_mx_cy.longlong,' in source
    assert 'self.K.not_declared(t)' in source and '_mx_kc_0.not_declared' not in source
    # the objects the check compares are C globals, not names looked up in the module's dict
    assert '_mx_km_0 = _mx_cy.declare(object, _mx_km_0_module)' in source
    assert '_mx_km_0_step = _mx_cy.declare(object, _mx_km_0_module.step)' in source
    c_source = (tmp_path / 'exported_cy' / '_mx_classes.c').read_text()
    assert 'static PyObject *__pyx_v_' in c_source and '_mx_km_0 = 0;' in c_source
    assert not re.search(r'__Pyx_GetModuleGlobalName\([^,]*, [^)]*_mx_km_0(_step)?\)', c_source)

    def probe(pkg, rebind):
        result = subprocess.run([sys.executable, '-B', '-c', PROBE.format(pkg=pkg, rebind=rebind)],
                                cwd=tmp_path, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    exported, compiled = probe('exported', True), probe('exported_cy', True)
    assert compiled == exported
    assert exported['g'] == [1.0, 3.0, 5.0, 7.0, 9.0] and exported['n'] == [1, 3, 5, 7, 9]
    # a rebound Reference is called as written; a C result converts its value
    assert exported['rebound'] == [0.0, -3.0, 8, ['stand-in', 1.0]]

    # abi_stamp: the build records the interpreter and the kernel's .pxd; another .pxd or another
    # interpreter's stamp makes the import raise ImportError naming it
    stamp = json.loads((tmp_path / 'exported_cy' / '_mx_abi.json').read_text())
    assert set(stamp['kernels']) == {'mxk7.kern'} and stamp['ext_suffix']
    pxd = tmp_path / 'kpkg' / 'mxk7' / 'kern.pxd'

    def imported():
        return subprocess.run([sys.executable, '-B', '-c', 'import exported_cy'], cwd=tmp_path,
                              env=env, capture_output=True, text=True)
    assert imported().returncode == 0
    pxd.write_text(PXD + 'cdef struct Added:\n    double x\n')
    done = imported()
    assert done.returncode != 0 and 'ImportError' in done.stderr and 'kern.pxd' in done.stderr
    pxd.write_text(PXD)
    assert imported().returncode == 0
    (tmp_path / 'exported_cy' / '_mx_abi.json').write_text(json.dumps(
        dict(stamp, gil_disabled=not stamp['gil_disabled'])))
    done = imported()
    assert done.returncode != 0 and 'ImportError' in done.stderr and 'was built for' in done.stderr


def test_kernel_declarations(tmp_path, monkeypatch):
    _build_kernel(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / 'kpkg'))
    module = KernelModule('mxk7.kern')
    assert module.functions == {'step': 'double', 'twice': 'long long', 'pair': 'object'}
    assert module.include_dir == str(tmp_path / 'kpkg')
    with pytest.raises(ValueError, match='has no .pxd'):
        kernel_modules(['mxk7'])
    with pytest.raises(ValueError, match='not importable'):
        kernel_modules(['no_such_kernel_module'])
    with pytest.raises(ValueError, match='native_kernels must be a list'):
        CompilerPolicy.resolve({'native_kernels': 'mxk7.kern'})
    assert CompilerPolicy.resolve({'native_kernels': ['mxk7.kern']}).native_kernels == ('mxk7.kern',)
