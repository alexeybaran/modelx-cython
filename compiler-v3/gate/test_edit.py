"""Synthetic counterexamples for the exact edit receipt replay."""

from copy import deepcopy
import unittest

from gate import edit


class EditTests(unittest.TestCase):
    def setUp(self):
        self.receipt = {
            "schema": "m1r6-edit-v1", "precision": "fp64", "profile": edit.PROFILE.copy(),
            "arm": "declared", "mode": "previous-loaded", "measurement": "timed", "fallback": False,
            "source": {"relative_file": "Projection/__init__.py", "prior_sha256": "a" * 64,
                       "edited_sha256": "b" * 64, "loaded_sha256": "b" * 64,
                       "only_change": ["return 0.1875 * x", "return 0.25 * x"]},
            "artifact": {"prior_sha256": "c" * 64, "edited_sha256": "d" * 64, "loaded_sha256": "d" * 64},
            "previous_value": edit.PRIOR_EXPENSE,
            "first_request": {"idx": 13, "point_id": 14, "cell": "expenses", "args": [15],
                              "value": edit.EDITED_EXPENSE},
            "control_request": {"idx": 13, "point_id": 14, "cell": "expenses", "args": [14], "value": 0.0},
            "batch": {"rows": edit.ROW_COUNT, "ordered": True, "roles": ["idx", "point_id", "t", "expenses"]},
            "events": [{"name": event, "ns": 10 * i} for i, event in enumerate(edit.EVENTS)],
        }
        self.prior, self.oracle = [], []
        months, extra = divmod(edit.ROW_COUNT, 14)
        for idx in range(14):
            for t in range(months + (idx < extra)):
                key = (idx, idx + 1, t)
                prior, changed = idx + t / 10, idx + t / 10
                if key == edit.CHANGED:
                    prior, changed = edit.PRIOR_EXPENSE, edit.EDITED_EXPENSE
                elif key == edit.CONTROL:
                    prior, changed = 0.0, 0.0
                self.prior.append((*key, prior))
                self.oracle.append((*key, changed))
        self.rows = list(self.oracle)
        self.warm = list(self.oracle)

    def replay(self, receipt):
        return edit.validate_edit_receipt(receipt, self.rows, self.oracle, self.warm, self.prior)

    def test_timed_and_fresh_functional_replay(self):
        self.rows[0] = (0.0, 1.0, 0.0, 0.0000001)
        result = self.replay(self.receipt)
        self.assertEqual(result["rows"], edit.ROW_COUNT)
        self.assertEqual(result["max_abs_error"], 0.0000001)
        self.assertEqual(result["clock_ns"], {
            "save_to_first_consumed": 20, "save_to_outputs_consumed": 80,
            "save_to_independent_check": 120, "warm_batch": 10,
        })

        self.receipt.update(mode="fresh", measurement="functional", previous_value=None)
        self.receipt["artifact"]["prior_sha256"] = None
        for event in self.receipt["events"]:
            event["ns"] = None
        self.assertIsNone(self.replay(self.receipt)["clock_ns"])

    def test_reject_wrong_first_or_control_before_batch(self):
        for field, change in (
            ("first_request", dict(idx=0, point_id=1, cell="net_cf", args=[0])),
            ("first_request", dict(args=[15.0])),
            ("first_request", dict(point_id=13)),
            ("first_request", dict(value=edit.PRIOR_EXPENSE)),
            ("control_request", dict(args=[15])),
            ("control_request", dict(value=0.00001)),
        ):
            with self.subTest(field=field, change=change):
                receipt = deepcopy(self.receipt)
                receipt[field].update(change)
                with self.assertRaisesRegex(ValueError, field):
                    edit.validate_edit_preflight(receipt)

    def test_reject_stale_or_fallback_execution(self):
        for field in ("source", "artifact"):
            receipt = deepcopy(self.receipt)
            receipt[field]["loaded_sha256"] = receipt[field]["prior_sha256"]
            with self.assertRaisesRegex(ValueError, f"loaded {field}"):
                edit.validate_edit_preflight(receipt)

        with self.assertRaisesRegex(ValueError, "fallback"):
            edit.validate_edit_preflight({**self.receipt, "fallback": True})
        with self.assertRaisesRegex(ValueError, "previous-loaded"):
            edit.validate_edit_preflight({**self.receipt, "previous_value": edit.EDITED_EXPENSE})
        with self.assertRaisesRegex(ValueError, "FP64"):
            edit.validate_edit_preflight({**self.receipt, "profile": {"atol": 1, "rtol": 1}})

    def test_reject_corrupt_or_missing_output(self):
        original = self.rows[1]
        for erroneous, message in (
            ((0, 2, 1, original[3]), "receiver or key"),
            (self.rows[2], "receiver or key"),
            ((*original[:3], original[3] + 1e-5), "Incorrect batch expense"),
            ((*original[:3], float("nan")), "Incorrect batch expense"),
        ):
            with self.subTest(erroneous=erroneous):
                self.rows[1] = erroneous
                with self.assertRaisesRegex(ValueError, message):
                    self.replay(self.receipt)
        self.rows[1] = original
        self.warm.pop()
        with self.assertRaises(ValueError):
            self.replay(self.receipt)

    def test_reject_swapped_clocks_and_work_before_preflight(self):
        for a, b, field, error in (
            (3, 9, "ns", "Nonmonotonic clock"),
            (5, 7, "name", "reordered"),
        ):
            with self.subTest(field=field):
                receipt = deepcopy(self.receipt)
                events = receipt["events"]
                events[a][field], events[b][field] = events[b][field], events[a][field]
                with self.assertRaisesRegex(ValueError, error):
                    self.replay(receipt)

        self.receipt["save_to_ns"] = {
            "first_request_consumed": 80, "requested_outputs_consumed": 20,
            "independent_check_end": 120,
        }
        with self.assertRaisesRegex(ValueError, "Clock summary"):
            self.replay(self.receipt)

    def test_reject_wrong_independent_prior(self):
        idx = next(i for i, row in enumerate(self.prior) if row[:3] == edit.CHANGED)
        self.prior[idx] = (*edit.CHANGED, edit.EDITED_EXPENSE)
        with self.assertRaisesRegex(ValueError, "Wrong independent edit"):
            self.replay(self.receipt)


if __name__ == "__main__":
    unittest.main()
