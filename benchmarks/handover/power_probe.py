from contextlib import closing
from pathlib import Path
import importlib
import json
import subprocess
import sys
import time

import modelx as mx
import numpy as np

from modelx_cython.cli import create_setup
from modelx_cython.report_export import stage_exported_report

path = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
name = "MarketPV"
package = path / name
sys.path.insert(0, str(path))
count, months = 512, 720
rates = np.linspace(-0.005, 0.06, count)
if mode == "build":
    path.mkdir()
    with closing(mx.new_model(name)) as model:
        market = model.new_space("Market")
        market.rate = rates
        market.new_cells("amount", "def amount(t): return (100.0 - t * 0.125)")
        market.new_cells("pv", """def pv(s,t):
    discount = (1.0 + rate[s]) ** (-t)
    adjustment = min(1.0, max(0.0, abs(rate[s])) + 0.95)
    return amount(t) * discount * adjustment
""")
        model.export(package)
    model = importlib.import_module(name + "._mx_model").mx_model
    cfg = dict(prepared_loop=dict(planner=dict(
        kind="generic", axes=dict(t=months, s=count),
        inputs=dict(rate=dict(source="Market.rate", shape=[count])),
        outputs=dict(pv="Market.pv"))))
    sources = stage_exported_report(package, model, cfg)
    create_setup(package.name, sources, path / "setup.py", strict_model_fp=True)
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=path, check=True)
else:
    model = importlib.import_module(name + "._mx_model").mx_model
    report = importlib.import_module(name + "._mx_prepared_loop").PreparedReport(model)
    expected = np.array([[(100.0 - t * 0.125) * (1.0 + r)**(-t)
                           * min(1.0, max(0.0, abs(r)) + 0.95)
                           for t in range(months)] for r in map(float, rates)])
    np.testing.assert_allclose(report.run()["pv"], expected, rtol=1e-10, atol=1e-6)
    for line in sys.stdin:
        start = time.perf_counter()
        cpu_start = time.process_time()
        report.rebind()
        actual = report.run()["pv"]
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu_start
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-6)
        print(json.dumps(dict(seconds=elapsed, cpu_seconds=cpu, native_power=report.plan().get("native_power_sites", []),
                              boxed_power=report.plan()["boxed_power_sites"], memory=report.memory_stats())), flush=True)
