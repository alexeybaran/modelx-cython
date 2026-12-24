"""Build and measure a generic forward projection and backward reserve."""

import argparse
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from contextlib import closing

import modelx as mx
import numpy as np
from modelx_cython.report_export import export_for_reports


def build(work):
    with closing(mx.new_model("ReserveExample")) as model:
        assumptions = model.new_space("Assumptions")
        assumptions.horizon = 480
        assumptions.count = 100
        assumptions.initialize = 100.0
        projection = model.new_space("Projection", formula="lambda p: None")
        projection.horizon = assumptions.horizon
        projection.initialize = assumptions.initialize
        projection.new_cells("amount", """
def amount(t):
    return initialize + p if t == 0 else amount(t-1) * 0.995
""")
        projection.new_cells("cashflow", """
def cashflow(t):
    return amount(t) * 0.0025
""")
        projection.new_cells("reserve", """
def reserve(t):
    if t >= horizon:
        return 0.0
    return cashflow(t) + reserve(t+1) * 0.997
""")
        export_for_reports(model, work / "ReserveExample")
    spec = {"prepared_loop": {"planner": {
        "kind": "generic",
        "parameters": {"horizon": "Assumptions.horizon", "count": "Assumptions.count"},
        "axes": {"t": "horizon", "p": "count"},
        "domains": {"Projection.reserve": {"t": "horizon + 1"}},
        "inputs": {"initialize": "Assumptions.initialize"},
        "outputs": {"reserve": {"cell": "Projection.reserve", "at": {"t": 0}}},
    }}}
    (work / "spec.py").write_text(repr(spec), encoding="utf-8")
    (work / "sample.py").write_text(
        "from ReserveExample import mx_model\nmx_model.Projection[0].reserve(480)\n", encoding="utf-8")
    start = time.perf_counter()
    subprocess.run([sys.executable, "-m", "modelx_cython", "ReserveExample", "--sample", "sample.py",
                    "--spec", "spec.py"], cwd=work, check=True)
    return time.perf_counter() - start


def reference(horizon, count):
    results = []
    for p in range(count):
        amount = 100.0 + p
        cf = []
        for t in range(horizon):
            if t:
                amount *= 0.995
            cf.append(amount * 0.0025)
        reserve = 0.0
        for cashflow in reversed(cf):
            reserve = cashflow + reserve * 0.997
        results.append(reserve)
    return results


def measure(operation, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        times.append(time.perf_counter() - start)
    return {"median_seconds": statistics.median(times), "seconds": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="New directory for generated files and results")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    work = args.work.resolve()
    work.mkdir(parents=True)
    build_seconds = build(work)
    sys.path.insert(0, str(work))
    model = importlib.import_module("ReserveExample_cy").mx_model
    prepared = importlib.import_module("ReserveExample_cy._mx_prepared_loop")
    measurements = []
    report = prepared.PreparedReport(model)
    for horizon, count in [(12, 1), (120, 10), (480, 100), (480, 1000), (1200, 100)]:
        model.Assumptions.horizon = horizon
        model.Assumptions.count = count
        report.rebind()
        expected = reference(horizon, count)
        np.testing.assert_array_equal(report.run()["reserve"], expected)
        measurements.append({
            "horizon": horizon, "policies": count,
            "python_iterative": measure(lambda: reference(horizon, count), args.repeats),
            "native_isl": measure(report.run, args.repeats), "memory": report.memory_stats(),
        })
    payload = {"compile_seconds": build_seconds, "python": sys.version, "measurements": measurements}
    (work / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
