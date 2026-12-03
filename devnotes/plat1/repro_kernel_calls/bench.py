"""usage: bench.py PKG -- 600 Cell calls x 10 kernel calls each (fresh model per repeat): ns per inner call"""
import sys, time, importlib, json
sys.path.insert(0, 'kpkg'); sys.path.insert(0, '.')
pkg = sys.argv[1]
out, vals = {}, {}
for cell in ('base', 'g', 'h', 'sc', 'g2', 'use_vec'):
    best = None
    for rep in range(7):
        for k in [k for k in sys.modules if k.startswith(pkg)]:
            del sys.modules[k]
        m = importlib.import_module(pkg).mx_model
        f = getattr(m.S, cell)
        t0 = time.perf_counter()
        for t in range(600):
            f(t)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    out[cell] = round(best / 6000 * 1e9, 1)
    vals[cell] = sum(f(t) for t in range(600))
print(pkg, 'ns per inner call (min of 7):', json.dumps(out), 'checksums', json.dumps(vals))
