"""The sys.monitoring front end records what the profile hook records, and the trace logger
keeps neither receivers nor every object result.

The same exported model is traced in two processes, once with each front end; every value the
builder reads from the trace (cells, References, Space parameters) must be equal."""
import gc
import json
import os
import subprocess
import sys
import textwrap
import weakref

import numpy as np
import pytest

from modelx_cython.monkeytype_tracing import CallTrace
from modelx_cython.tracer import MxCallTraceLogger, RuntimeCellsInfo

needs_monitoring = pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='Python < 3.12')

SAMPLE = """
import numpy as np
from TrMon_nomx import mx_model as m
for t in range(5):
    m.S.f(t)
m.S.arr(3)
m.S.g(1.5)
m.S.u(2)
try:
    m.S.bad(1)
except ZeroDivisionError:
    pass
for i in range(3):
    m.S[i].h(2)
list(m.S.gen_user(3))
del m.S[1]
"""

DRIVER = """
import json, sys, runpy, numbers
sys.path.insert(0, {root!r})
from modelx_cython.tracer import trace_calls, MxCallTraceLogger, MxCodeFilter
import library_mod
logger = MxCallTraceLogger(module='TrMon_nomx')
with trace_calls('TrMon_nomx', logger, 0, MxCodeFilter(), use_monitoring={mon}):
    runpy.run_path({sample!r}, run_name='__main__')
def tname(t):
    return getattr(t, '__name__', repr(t))
out = {{'cells': {{}}, 'refs': {{}}, 'params': {{}}}}
for k, v in logger.cells_info.items():
    out['cells'][k] = dict(args={{a: tname(t) for a, t in v.arg_types.items()}}, max=v.max_args,
                          min=v.min_args, omin=v.observed_min_args, omax=v.observed_max_args,
                          ret=[tname(v.ret_type.value_type), v.ret_type.is_array, v.ret_type.ndim],
                          neg=v.has_negative_args, buf=v.array_buffer_compatible)
for k, v in logger.ref_info.items():
    out['refs'][k] = [tname(v.type_), v.mx_class]
for k, v in logger.param_info.items():
    out['params'][k] = {{p: [tname(i.type_), i.mx_class] for p, i in v.items()}}
out['library_calls'] = library_mod.CALLS
print(json.dumps(out, sort_keys=True))
"""

LIBRARY = """
CALLS = 0
def helper(x):
    global CALLS
    CALLS += 1
    return x + 1
"""


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    import modelx as mx
    root = tmp_path_factory.mktemp('trmon')
    (root / 'library_mod.py').write_text(LIBRARY)
    sys.path.insert(0, str(root))
    try:
        import library_mod
        m = mx.new_model('TrMon')
        s = m.new_space('S', formula=lambda i: None)
        s.lib = library_mod
        s.np = np
        s.k = 3
        s.new_cells('f', lambda t: lib.helper(t) * 1.5 if t > 0 else -1)
        s.new_cells('arr', lambda n: np.arange(float(n)))
        s.new_cells('g', lambda x: x * k)
        s.new_cells('u', lambda n: n * 2, is_cached=False)
        s.new_cells('bad', lambda x: x / 0)
        s.new_cells('h', lambda x: x + (i or 0))

        def gen_user(n):
            return (j for j in range(n))
        s.new_cells('gen_user', gen_user, is_cached=False)
        m.export(root / 'TrMon_nomx')
        m.close()
    finally:
        sys.path.remove(str(root))
        sys.modules.pop('library_mod', None)
    (root / 'sample.py').write_text(SAMPLE)
    return root


def _trace(root, mon):
    script = DRIVER.format(root=str(root), sample=str(root / 'sample.py'), mon=mon)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get('PYTHONPATH', '')]))
    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env,
                          cwd=str(root))
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@needs_monitoring
def test_monitoring_records_what_the_profile_hook_records(exported):
    profile = _trace(exported, False)
    monitored = _trace(exported, True)
    assert profile['cells'] and profile['refs'] and profile['params']
    assert monitored == profile
    names = {k.rsplit('.', 1)[-1] for k in monitored['cells']}
    # cached formulas, the uncached public method, a formula that raised, items' __call__
    assert {'_f_f', '_f_arr', '_f_g', 'u', '_f_bad', '_f_h', '__call__'} <= names


def test_kept_traces_do_not_hold_their_receiver():
    class Receiver:
        pass

    def _f_value(self, t):
        return np.zeros(3)

    logger = MxCallTraceLogger(module='M')
    receivers = [Receiver() for _ in range(5)]
    refs = [weakref.ref(r) for r in receivers]
    for t, r in enumerate(receivers):
        logger.log(CallTrace(_f_value, {'self': r, 't': t}, ret_val=np.zeros(3)))
    del receivers, r
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert logger._traces       # traces were kept (new argument maxima), without receivers


def test_object_results_are_kept_only_when_they_add_an_observation():
    """An array-returning formula called 10,000 times with arrays of one format keeps the traces
    that add an argument observation, not one per call, and derives the same cells info."""
    def _f_rates(self, t):
        return None

    logger = MxCallTraceLogger(module='M')
    traces = []
    for p in range(100):
        for t in range(100):
            value = np.full(4, float(t)) if t % 3 else np.full((2, 2), 1.0)
            traces.append(CallTrace(_f_rates, {'self': None, 't': t}, ret_val=value))
            logger.log(traces[-1])
    name = traces[0].funcname
    kept = logger._traces[name]
    assert len(kept) <= 101
    full, dedup = RuntimeCellsInfo(traces), RuntimeCellsInfo(kept)
    for attribute in ('arg_types', 'max_args', 'min_args', 'ret_type', 'array_buffer_compatible'):
        assert getattr(dedup, attribute) == getattr(full, attribute), attribute
