# SPDX-License-Identifier: LGPL-3.0-only
"""One host decision per date, with ordered transactions and disjoint state."""

from contextlib import closing

import modelx as mx
import numpy as np
import pytest

from modelx_cython.tests.test_generic_remediation import compile_report
from modelx_cython.report_validation import PathRegistry, PathResult, checked_root


def test_batched_feedback_and_trial_reset(compile_report):
    with closing(mx.new_model()) as model:
        b = model.new_space("Book")
        b.P, b.rate, b.settle = 3, 1.01, int
        b.new_cells("paid", "def paid(s,t): return 0.25 + s + t")
        b.new_cells("positions", "def positions(s,t): return settle(t, rate, paid(s,t))")
        b.new_cells("value", "def value(s,p,t): return positions(s,t)[p]")
        options = dict(axes={"s": 2, "p": "P", "t": 5}, parameters={"P": "Book.P"},
                       constraints=["P <= 100", "P >= 1"], trial_cache="recompute",
                       inputs={"rate": dict(source="Book.rate", trial=True)},
                       operations={"settle": dict(source="Book.settle", owner="Book.positions",
                                                  factory=True, batch="P", partition_by=["s"],
                                                  axis="t", writes=["units"])},
                       outputs={"end": dict(cell="Book.value", at={"t": 4})})
        cls = compile_report(model, options, "BatchFeedback")
        runs = []
        def factory(s):
            dates = []
            runs.append((s, dates))
            units = 10. + s + np.arange(b.P)
            def settle(t, rate, paid):
                assert t == len(dates)
                dates.append(t)
                if rate < 0 and t == 2:
                    raise ValueError("unavailable quote")
                units[:] = units * rate - paid
                return units
            return settle
        b.settle = factory
        report = cls(model)
        for rate in (1.01, .99, -1., 1.01):
            runs.clear()
            if rate < 0:
                with pytest.raises(ValueError, match="unavailable quote"):
                    report.run(trial={"rate": rate})
                continue
            data = report.run(trial={"rate": rate})
            expected = 10. + np.arange(2)[:, None] + np.arange(b.P)[None, :]
            for t in range(5):
                expected = expected * rate - (0.25 + np.arange(2)[:, None] + t)
            np.testing.assert_array_equal(data["end"], expected)
            assert sorted(runs) == [(s, list(range(5))) for s in range(2)]


def test_nested_valuation_with_financing_feedback(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.capital, book.settle = 20.0, int
        book.curve = np.array([[0.98, 0.97, 0.96], [0.97, 0.96, 0.95]])
        book.new_cells("claim", """def claim(s,p,t):
    if t == 0:
        return 2.0 + p
    return 2.0 + p + 0.125 * asset(s,p,t-1)
""")
        book.new_cells("debit", """def debit(s,t):
    total = 0.0
    for p in range(3):
        total += claim(s,p,t)
    return total
""")
        book.new_cells("positions", "def positions(s,t): return settle(t, capital, debit(s,t))")
        book.new_cells("asset", "def asset(s,p,t): return positions(s,t)[p]")
        book.new_cells("reserve", """def reserve(s,v,p,t):
    if t == 5:
        return claim(s,p,t)
    return claim(s,p,t) + curve[s,v] * reserve(s,v,p,t+1)
""")
        book.new_cells("valuation", "def valuation(s,v,p): return reserve(s,v,p,v)")
        options = dict(axes=dict(s=2, v=3, p=3, t=6), trial_cache="recompute",
                       inputs=dict(capital=dict(source="Book.capital", trial=True),
                                   curve=dict(source="Book.curve", shape=[2, 3])),
                       operations=dict(settle=dict(source="Book.settle", owner="Book.positions",
                                                   factory=True, batch=3, partition_by=["s"],
                                                   axis="t", writes=["assets"])),
                       outputs=dict(pv="Book.valuation", terminal=dict(cell="Book.asset", at={"t": 5})))
        cls = compile_report(model, options, "NestedFinancing")
        observed = []

        def factory(s):
            balance = 10.0 + s + np.arange(3, dtype=np.float64)
            dates = []
            observed.append((s, dates))

            def settle(t, capital, debit):
                assert t == len(dates)
                dates.append(t)
                if t == 0:
                    balance[:] += capital / 3.0
                balance[:] = balance * 1.01 - debit / 3.0
                return balance

            return settle

        def reference(capital):
            original = 2.0 + np.arange(3)
            assets = 10.0 + np.arange(2)[:, None] + np.arange(3) + capital / 3.0
            payments = np.empty((2, 3, 6))
            for t in range(6):
                payments[:, :, t] = original + (0.125 * assets if t else 0.0)
                assets = assets * 1.01 - payments[:, :, t].sum(axis=1, keepdims=True) / 3.0
            pv = np.empty((2, 3, 3))
            for v in range(3):
                pv[:, v, :] = (payments[:, :, v:] *
                               book.curve[:, v, None, None] ** np.arange(6 - v)).sum(axis=2)
            return assets, pv

        book.settle = factory
        report = cls(model)
        keys = tuple(np.ndindex(2, 3))
        registry = PathRegistry("valuation-v1", keys)

        def evaluate(capital):
            observed.clear()
            result = report.run(trial={"capital": capital})
            assets, pv = reference(capital)
            np.testing.assert_allclose(result["pv"], pv, rtol=1e-12)
            np.testing.assert_allclose(result["terminal"], assets, rtol=1e-12)
            assert sorted(observed) == [(s, list(range(6))) for s in range(2)]
            rows = [PathResult(registry.version, key, result["terminal"][key]) for key in keys]
            scenario = registry.validate(rows)
            return sum(value for key, value in scenario.items() if key[0] == 1) - 25.0

        lower, upper = evaluate(0.0), evaluate(160.0)
        assert lower < 0 < upper
        slope, intercept = np.linalg.solve([[0.0, 1.0], [160.0, 1.0]], [lower, upper])
        capital = -intercept / slope
        assert checked_root(capital, status="converged", iterations=2, max_iterations=2,
                            residual=evaluate(capital), tolerance=1e-12) == capital
        assert evaluate(0.0) == lower
