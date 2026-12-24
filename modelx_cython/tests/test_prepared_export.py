# SPDX-License-Identifier: LGPL-3.0-only
"""Native report binding and suspension against a complete Python export."""

from contextlib import closing
import importlib
import json
import subprocess
import sys

import modelx as mx
import numpy as np
import pytest

from modelx_cython.cli import create_setup
from modelx_cython.report_export import stage_exported_report


def export(tmp_path, monkeypatch, name, engine, first_hit=False, *, use_keyed=True):
    package = tmp_path / name
    with closing(mx.new_model()) as model:
        data = model.new_space("Data")
        data.new_cells("model_point_table", "lambda: [0]")
        p = model.new_space("Projection", formula="lambda idx: None")
        p.data, p.factor = data, 1
        p.new_cells("proj_len", "lambda: 2")
        p.new_cells("part", "def part(k): return k * 0.5")
        p.new_cells("amount", """def amount(t):
    n = t + 12
    total = 0.
    for k in range(n):
        total += part(k)
        n -= 1
    for k in range(n):
        total += part(200 + k)
    total += part(55 + t)
    for j in range(5):
        if j == 1:
            continue
        total += part(30 + j)
        if j == 3:
            break
    return total * factor + part(100 + t)
""" if engine == "demand" and use_keyed else "def amount(t): return 100. * factor + t")
        model.export(package)
    monkeypatch.syspath_prepend(str(tmp_path))
    host = importlib.import_module(name + "._mx_model").mx_model
    options = dict(engine=engine, months=2, quantities={"net": "amount"})
    scan = None
    if first_hit:
        options.update(bind_horizon=True, bound_override="proj_len")
        scan = dict(space="Projection", planner=dict(options, first_at_or_below="net"))
    sources = stage_exported_report(package, host, dict(prepared_loop=dict(space="Projection", planner=options)),
                                    threshold=scan)
    create_setup(name, sources, tmp_path / "setup.py")
    return package, host


def test_resume_preserves_bound_locals_and_zero_trip_ranges(tmp_path, monkeypatch):
    # Load a smaller demand report before the report with a keyed helper.
    # Each C++ cache must retain its own table of Cell ranks.
    small = tmp_path / "small"
    small.mkdir()
    compact, compact_host = export(small, monkeypatch, "SmallDemand", "demand", use_keyed=False)
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=small, check=True)
    cls = importlib.import_module(compact.name + "._mx_prepared_loop").PreparedLoop
    np.testing.assert_array_equal(cls(compact_host.Projection).shipped()[0, 0], [100.0, 101.0])

    package, host = export(tmp_path, monkeypatch, "Liquidity", "demand")
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=tmp_path, check=True)
    report = importlib.import_module(package.name + "._mx_prepared_loop").PreparedLoop(host.Projection)
    expected = [host.Projection[0].amount(t) for t in range(2)]
    np.testing.assert_array_equal(report.shipped()[0, 0], expected)
    # Replaying each prefix would need over 90 probes for the first range alone.
    assert report.demand_stats()["probes"] < 90
    for changed in (True, 1.):
        host.Projection.factor = changed
        with pytest.raises(ValueError, match="Scheduled reference factor"):
            report.totals(1)


def test_standalone_threshold_and_report_share_preflight(tmp_path, monkeypatch):
    package, _ = export(tmp_path, monkeypatch, "Threshold", "isl", first_hit=True)
    ids = [json.loads(p.read_text())["native_binding"]["fingerprint"] for p in package.glob("*plan.json")]
    assert len(ids) == 2 and ids[0] == ids[1]
    for name in ("_mx_prepared_scan.pyx", "_mx_scan_plan.json", "_mx_loop_arithmetic.h",
                 "_mx_prepared_plan.json", "_mx_prepared_loop.pyx", "_mx_classes.py"):
        path = package / name
        saved = path.read_bytes()
        path.write_bytes(saved + b"\n")
        result = subprocess.run([sys.executable, "setup.py", "--name"], cwd=tmp_path,
                                capture_output=True, text=True)
        assert result.returncode and "Prepared report source changed" in result.stderr and name in result.stderr
        path.write_bytes(saved)
