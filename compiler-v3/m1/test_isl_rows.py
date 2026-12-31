"""Unit checks for portable execution decisions. Full schedule tests use the planner."""
import copy
import json
import unittest

from m1.isl_rows import _recurrence, fingerprint, row_decisions, verify, verify_uses


class RowContractTests(unittest.TestCase):
    def test_checked_zero_tail_requires_matching_execution(self):
        tail = dict(kind="zero", site=1)
        records = [dict(kind="row", site=0), tail]
        receipt = dict(program=["a", "b"], replay=["a", "b"], records=records,
                       speculative=[], prefetched=[], folds=[])
        self.assertEqual(row_decisions(receipt, checked=True), [tail])
        for field in ("replay", "speculative", "prefetched", "folds"):
            changed = dict(receipt, **{field: ["b", "a"]})
            self.assertEqual(row_decisions(changed, checked=True), [])
            self.assertEqual(row_decisions(changed, checked=False), records)

    def test_dropped_use_in_retained_group(self):
        groups = [{"indices": [3, 9]}, {"indices": [7, 11]}]
        valid = [(0, 3), (0, 9), (1, 7), (1, 11)]
        verify_uses(groups, valid)
        for wrong in (valid[1:], valid[1:] + [(1, 3)]):
            with self.assertRaisesRegex(ValueError, "helper uses"):
                verify_uses(groups, wrong)

    def test_preserve_operation_order_and_slots(self):
        prior, rate, adjusted = {}, {"rate": 1}, {"rate": 1}
        expr = dict(op="sub", a=dict(op="mul", a=prior, b=rate), b=adjusted)
        record = _recurrence(expr, 3, {id(prior): (2, 1), id(rate): rate, id(adjusted): adjusted})
        self.assertEqual((record["start"], record["lag"]), (3, 2))
        self.assertEqual(record["expr"], dict(
            op="sub", a=dict(op="mul", a=dict(op="prior", lag=2, offset=1),
                             b=dict(op="factor", index=0)), b=dict(op="factor", index=1)))
        self.assertEqual(record["factors"], [rate, adjusted])

    def test_unproved_operator(self):
        previous = {}
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            _recurrence(dict(op="div", a=previous, b={}), 0, {id(previous): (1, 0)})

    def test_bind_selection_to_request(self):
        plan = {"start": 0, "columns": ["a", "b"]}
        record = dict(plan=fingerprint(plan), records=[dict(kind="zero", site=0)])
        pin = fingerprint(record)
        verify(plan, json.loads(json.dumps(record)), pin)
        for changed in (dict(plan, start=1), dict(plan, columns=["b", "a"])):
            with self.assertRaises(ValueError):
                verify(changed, record, pin)
        for records in ([], record["records"] * 2):
            with self.assertRaises(ValueError):
                verify(plan, dict(record, records=records), pin)
        changed = copy.deepcopy(record)
        changed["records"][0]["site"] = 1
        with self.assertRaises(ValueError):
            verify(plan, changed, pin)
