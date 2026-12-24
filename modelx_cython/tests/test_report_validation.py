# SPDX-License-Identifier: LGPL-3.0-only
"""Host-side checks for complete capital reports and solver evidence."""

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from modelx_cython.report_validation import (
    PathRegistry, PathResult, checked_boundary, checked_root,
)


def test_required_paths_precede_aggregation():
    keys = tuple((block, month, shock) for block in ("A", "B")
                 for month in (0, 12) for shock in ("base", "up", "down"))
    registry = PathRegistry("rules-v1/book-a", keys)
    rows = [PathResult(registry.version, key, v) for key, v in zip(keys, (0., 10., 10.) * 4)]
    ordered = registry.validate(reversed(rows))
    assert tuple(ordered) == keys
    assert ordered[keys[0]] == 0.
    assert max(ordered, key=ordered.get) == keys[1]  # stable tie by registry order
    with pytest.raises(ValueError, match="Missing"):
        registry.validate(rows[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        registry.validate(rows + [rows[-1]])
    with pytest.raises(ValueError, match="Unexpected"):
        registry.validate(rows + [PathResult(registry.version, ("A", 60, "base"), 0.)])
    with pytest.raises(ValueError, match="version"):
        registry.validate([PathResult("stale", keys[0], 0.)] + rows[1:])
    for status in ("failed", "inapplicable", "nonconverged"):
        with pytest.raises(ValueError, match=status):
            registry.validate([PathResult(registry.version, keys[0], status=status)] + rows[1:])
    for value in (True, None, np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            registry.validate([PathResult(registry.version, keys[0], value)] + rows[1:])
    with pytest.raises(ValueError, match="unique"):
        PathRegistry(registry.version, keys + keys)


def test_solver_requires_status_and_evidence():
    config = dict(status="converged", iterations=3, max_iterations=3, tolerance=.125, residual=-.125)
    assert checked_root(0., **config) == 0.
    for changes in (dict(residual=.25), dict(status="nonconverged"), dict(tolerance=-1),
                    dict(max_iterations=2), dict(residual=np.nan), dict(iterations=True)):
        with pytest.raises(ValueError):
            checked_root(0., **dict(config, **changes))

    trials = [(80., False), (110., True), (99.875, False), (100., True)]
    config = dict(status="converged", trials=4, max_trials=4, lower=99.875,
                  tolerance=.125, observations=trials)
    assert checked_boundary(100., **config, verify_below=[80.]) == 100.
    for changes in (dict(trials=3), dict(max_trials=3), dict(lower=99.9), dict(tolerance=.1),
                    dict(status="max_trials"), dict(verify_below=[100. * (1. - 1e-20)]),
                    dict(verify_below=[80., 80.]), dict(verify_below=[50.]),
                    dict(observations=trials[1:] + [trials[1]]),
                    dict(observations=trials[1:] + [(70., True)])):
        with pytest.raises(ValueError):
            checked_boundary(100., **dict(config, **changes))


def test_numpy_solver_evidence_is_checked_without_scalar_overflow():
    low, high = np.int64(-(2**63)), np.int64(2**63 - 1)
    options = dict(status="converged", iterations=np.int64(1), max_iterations=np.uint64(1))
    with np.errstate(over="raise"):
        with pytest.raises(ValueError, match="residual"):
            checked_root(0., **options, residual=low, tolerance=np.float64(1.))
        assert checked_root(high, **options, residual=low, tolerance=np.uint64(2**63)) == int(high)
        for lower, value in ((low, high), (np.float64(2**53), np.int64(2**53 + 1))):
            with pytest.raises(ValueError, match="width"):
                checked_boundary(value, status="converged", trials=2, max_trials=2,
                                 lower=lower, tolerance=0., observations=[(lower, False), (value, True)])
    registry = PathRegistry("v1", ("base", "stress"))
    ordered = registry.validate([PathResult("v1", key, high) for key in registry.keys])
    assert sum(ordered.values()) == 2 * int(high)


def test_stateful_funding_replay_and_missing_stress(tmp_path, monkeypatch):
    # An exported unit avoids requiring a live modelx installation.
    import pyximport
    from modelx_cython.loop_compiler import stage_generic_report

    unit = SimpleNamespace(fqname="Funding._mx_classes", source="""
class _c_Book:
    def _f_balance(self, t):
        return self.advance(t, self.opening, 10. + self.stress)
""")
    stage_generic_report(tmp_path, [unit], dict(
        axes={"t": 4},
        inputs={name: dict(source="Book." + name, trial=True) for name in ("opening", "stress")},
        operations={"advance": dict(source="Book.advance", factory=True, axis="t", writes=["cash"])},
        outputs={"end": dict(cell="Book.balance", at={"t": 3})},
    ))
    (tmp_path / "_mx_prepared_loop.pyx").rename(tmp_path / "funding_validation.pyx")
    monkeypatch.syspath_prepend(str(tmp_path))
    hooks = pyximport.install(build_dir=str(tmp_path / "build"), language_level=3)
    try:
        prepared = importlib.import_module("funding_validation").PreparedReport
    finally:
        pyximport.uninstall(*hooks)

    def new_ledger():
        count = 0
        cash = 0.

        def advance(t, opening, payout):
            nonlocal count, cash
            assert count == t
            count += 1
            if t == 0:
                cash = opening
            if payout < 0 and t == 2:
                raise ValueError("Invalid payout")
            cash -= payout
            return cash

        return advance

    book = SimpleNamespace(opening=0., stress=0., advance=new_ledger)
    report = prepared(SimpleNamespace(Book=book))
    registry = PathRegistry("book1/strategy1", ("base", "stress"))
    rows = []
    for path, stress in (("stress", 5.), ("base", 0.)):
        value = 4 * (10. + stress)
        history = []
        for opening in (0., value - .125, value):
            result = report.run(trial={"opening": opening, "stress": stress})["end"].item()
            assert result == opening - value
            history.append((opening, result >= 0.))
        with pytest.raises(ValueError, match="Invalid payout"):
            report.run(trial={"opening": value, "stress": -20.})
        assert report.run(trial={"opening": value, "stress": stress})["end"] == 0.
        amount = checked_boundary(value, status="converged", trials=3, max_trials=5,
                                  lower=value - .125, tolerance=.125, observations=history)
        rows.append(PathResult(registry.version, path, amount))
    assert registry.validate(rows) == {"base": 40., "stress": 60.}
    with pytest.raises(ValueError, match="Missing"):
        registry.validate(rows[1:])


def test_archived_funding_receipts(tmp_path, monkeypatch):
    """Replay a separately checked out lifelib 13fa5e9 solver and its observations."""
    if not os.environ.get("MODELX_ALM_CORE"):
        pytest.skip("Set MODELX_ALM_CORE to lifelib 13fa5e9 devnotes/alm/core")
    core = Path(os.environ["MODELX_ALM_CORE"]).resolve()
    monkeypatch.syspath_prepend(str(core))
    monkeypatch.setenv("ALMCORE_PURE", "1")
    monkeypatch.setenv("ALM_BUILD", str(tmp_path))
    from frameworks.bermuda.solve import funding_solve

    directory = core / "frameworks" / "bermuda" / "results"

    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    small = read("parity_f2/parity_live.json")
    cases = []
    for strategy in ("exact", "rule"):
        data = read(f"m1/w1_{strategy}_4.json")
        cases.append((strategy, data["per_path"], data["bel"], data["binding"]))
    for strategy, binding in enumerate((2007, 2005, 2007)):
        source = {k.split("/")[0]: row for k, row in small["rows"].items() if k.endswith(f"/{strategy}")}
        cases.append((strategy, source, small["bel"][str(strategy)], binding))
    solves = observations = 0
    for strategy, source, expected, binding in cases:
        registry = PathRegistry(f"13fa5e9/{strategy}", range(2000, 2009))
        rows = []
        for key, row in source.items():
            # An unknown trial amount fails lookup. No projection or pricing
            # takes place during this host-side solver replay.
            history = {x: SimpleNamespace(feasible=ok, residual=r, digest=h)
                       for x, ok, r, phase, h in row["history"]}
            start = row["history"][0][0]
            result = funding_solve(history.__getitem__, start, xtol=row.get("xtol", start * 1e-7),
                                   probe_min=1e-9 * start)
            assert result.x == row["x"] and result.status == row["status"]
            assert [list(trial) for trial in result.history] == row["history"]
            amount = checked_boundary(
                result.x, status=result.status, trials=result.trials, max_trials=80,
                lower=result.lo, tolerance=result.xtol,
                observations=[(x, ok) for x, ok, *_ in result.history],
            )
            rows.append(PathResult(registry.version, int(key), amount))
            solves += 1
            observations += result.trials
        ordered = registry.validate(reversed(rows))
        assert max(ordered, key=ordered.get) == binding
        assert ordered[binding] == expected
        with pytest.raises(ValueError, match="Missing"):
            registry.validate(row for row in rows if row.key != binding)
    assert (solves, observations) == (45, 270)
