"""Check public worker contracts without requiring the private build."""
import unittest
from types import SimpleNamespace

import numpy as np

from .isl_workers import Queries, Reports


class WorkerContracts(unittest.TestCase):
    def setUp(self):
        self.calls = []
        ids = np.array([19, 8, 5, 23])

        def partition(n, width, fn):
            self.calls.append(("dispatch", width))
            return [(fn(i * n // width, (i+1) * n // width), {"worker": i})
                    for i in range(width)]

        self.runtime = SimpleNamespace(read=lambda _: (ids, {"key": ids}), partition=partition)

    def queries(self):
        def pack(requests, rows, slots):
            self.calls.append(("pack", len(requests)))
            keys = [(rows[i], slots[name], month) for name, i, month in requests]
            return np.asarray(keys).T

        def validate(fields, rows, cells, months):
            self.assertFalse(fields["key"].flags.writeable)
            self.calls.append(("validate", len(rows)))
            if (months >= 9).any():
                raise ValueError

            def run(start, stop, *, stats):
                self.assertTrue(stats)
                values = fields["key"][rows] + 10 * cells + months
                return values[start:stop], dict(peak_bytes=128)

            return SimpleNamespace(run=run)

        image = SimpleNamespace(program_id="q", root_names=("a", "b"),
                                pack_requests=pack, validate=validate)
        return Queries(self.runtime, image, ".", program_id="q")

    def test_full_validation_precedes_workers(self):
        query = self.queries()
        requests = [("b", 8, 1), ("a", 5, 2), ("b", 19, 0), ("a", 23, 1)]
        for width in (1, 4):
            self.calls.clear()
            result, info = query.batch(requests, workers=width)
            self.assertEqual(self.calls, [("pack", 4), ("validate", 4), ("dispatch", width)])
            self.assertEqual(result.tolist(), [19, 7, 29, 24])
            self.assertEqual(sum(r["queries_completed"] for r in info), 4)
            self.assertEqual([r["peak_bytes"] for r in info], [128] * width)
        self.calls.clear()
        with self.assertRaises(ValueError):
            query.batch(requests + [("a", 19, 9)], workers=4)
        self.assertEqual(self.calls, [("pack", 5), ("validate", 5)])
        self.assertEqual(query.query("b", 8, 1), 19)

    def test_unknown_roots_and_items_never_reach_dispatch(self):
        query = self.queries()
        with self.assertRaises(KeyError):
            query.query("hidden", 8, 1)
        with self.assertRaises(KeyError):
            query.query("a", 99, 1)
        with self.assertRaises(ValueError):
            query.batch([], workers=True)
        self.assertEqual(self.calls, [("pack", 1), ("pack", 1)])
        self.assertFalse(hasattr(query, "reports"))

    def test_only_selected_outputs_in_row_order(self):
        def run(fields, start, stop):
            keys = fields["key"][start:stop]
            return np.array([[keys.sum()]]), keys, np.ones(len(keys), dtype=int)

        image = SimpleNamespace(program_id="r", quantity_names=["x"], policy_column="x", run=run)
        with self.assertRaises(ValueError):
            Reports(self.runtime, image, ".", program_id="another")
        report = Reports(self.runtime, image, ".", program_id="r")
        for width in (1, 4):
            total, sums, meta = report.reports(workers=width)
            self.assertEqual(total.tolist(), [[55]])
            self.assertEqual(sums.tolist(), [19, 8, 5, 23])
            self.assertEqual(meta["point_ids"], sums.tolist())
            self.assertEqual(meta["quantity_names"], ("x",))
            self.assertEqual(len(meta["worker_ranges"]), width)
        for name in ("query", "batch", "precs", "succs", "set_value"):
            self.assertFalse(hasattr(report, name))
