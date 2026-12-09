"""A compiled numeric collect's float sums are the one-worker sums for any number of workers.

With several workers (threads, free-threaded Python only) each row's float sum values are kept by
row and added in coordinate order when the collect finishes (``_mx_native_collect``), so the sum
is the left fold of the rows in coordinate order, bit for bit, whichever worker computed a row.
The values are chosen so that another order of the additions gives another result.
"""
import json
import subprocess
import sys
import textwrap

import modelx as mx
import pytest

collect_support = pytest.importorskip('modelx.export._mx_collect')

N = 600


@pytest.mark.skipif(not hasattr(collect_support, '_native_result'), reason='export without native result support')
@pytest.mark.skipif(getattr(sys, '_is_gil_enabled', lambda: True)(),
                    reason='several collect workers run only on free-threaded Python')
def test_float_sums_in_coordinate_order(tmp_path):
    model = mx.new_model('OrderedSums')
    try:
        src = model.new_space('Src', formula='lambda idx: None', refs={'indices': tuple(range(N))})
        src.new_cells('v', 'lambda t: ((-1.0) ** idx) * (1e15 / (idx + 1)) + t * 0.1 + idx * 1e-3')
        src.new_cells('n', 'lambda: idx')
        src.set_collect(over={'idx': 'indices'},
                        outputs=lambda: {'sum': {'s': {t: v(t) for t in range(4)}, 'n': n()}})
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.Src.collect()\n', encoding='utf-8')
    build = subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                           cwd=tmp_path, capture_output=True, text=True)
    assert build.returncode == 0, build.stdout + build.stderr
    probe = textwrap.dedent(f'''\
        import json
        from exported_cy import mx_model
        Model = type(mx_model)
        out = {{}}
        for workers in (1, 2, 4, 8):
            m = Model()
            m._mx_collect_workers = workers
            r = m.Src.collect()
            assert r._CollectResult__storage.native is not None
            out[workers] = [[r.sum.s[t].hex() for t in range(4)], r.sum.n]
        fold = []
        for t in range(4):
            s = None
            for idx in range({N}):
                x = mx_model.Src[idx].v(t)
                s = x if s is None else s + x
            fold.append(s.hex())
        out['fold'] = fold
        print(json.dumps(out))
        ''')
    run = subprocess.run([sys.executable, '-c', probe], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    for workers in ('1', '2', '4', '8'):
        assert out[workers] == [out['fold'], N * (N - 1) // 2], (workers, out)
