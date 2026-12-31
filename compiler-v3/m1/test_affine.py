import copy
import json
import sys
import unittest
from unittest.mock import patch

from .affine import solve, verify


class AffineTest(unittest.TestCase):
    def test_stable_order_includes_disconnected_cells(self):
        cells = {"seed": [], "next": [("seed", 0)], "other": [], "copy": [("other", -3)]}
        outputs = ["copy", "next", "copy"]
        plan = solve(cells, outputs)
        self.assertEqual(plan, dict(order=["seed", "next", "other", "copy"],
                                    history={"seed": 0, "next": 0, "other": 3, "copy": 0},
                                    outputs=outputs, delays=dict.fromkeys(cells, 0), scheduler="isl"))
        verify(cells, outputs, plan)

    def test_retime_future_reads_and_recompute_history(self):
        cells = {"state": [("input", 2), ("state", -3)], "input": [("state", -3)],
                 "out": [("state", 0), ("input", -5)], "disconnected": []}
        plan = solve(cells, ["out"])
        self.assertEqual(plan, dict(order=["input", "state", "out", "disconnected"],
                                    history={"state": 3, "input": 7, "out": 0, "disconnected": 0},
                                    outputs=["out"], delays={"state": 2, "input": 0, "out": 2,
                                                           "disconnected": 0}, scheduler="isl"))
        with patch.dict(sys.modules, {"islpy": None}):
            verify(cells, ["out"], json.loads(json.dumps(plan)))

    def test_exact_integer_offsets_and_qualified_names(self):
        offset = 10**30
        cells = {"Derived.a": (("B[1].b", offset),), "B[1].b": (("Derived.a", -offset - 1),)}
        plan = solve(cells, ["Derived.a"])
        self.assertEqual(plan["delays"], {"Derived.a": offset, "B[1].b": 0})
        self.assertEqual(plan["history"], {"Derived.a": 1, "B[1].b": 0})
        verify(cells, ["Derived.a"], plan)

    def test_invalid_reads_and_cycles(self):
        for cells, outputs, message in (
            ({"a": [("b", 0)]}, ["a"], "unknown producer"),
            ({"a": []}, ["b"], "unknown affine output"),
            ({"a": [("a", True)]}, ["a"], "noninteger offset"),
            ({"a": [("a", 0)]}, ["a"], "impossible affine cycle"),
            ({"a": [("b", 2)], "b": [("a", -2)]}, ["a"], "impossible affine cycle"),
            ({"a": [("b", 2)], "b": [("a", -1)]}, ["a"], "impossible affine cycle"),
            ({"a": [], "b": [("b", 0)]}, ["a"], "impossible affine cycle"),
        ):
            with self.subTest(cells=cells, outputs=outputs), self.assertRaisesRegex(ValueError, message):
                solve(cells, outputs)

    def test_verifier_rejects_metadata_mutations(self):
        cells = {"a": [], "b": [("a", 0), ("a", -2)], "other": []}
        plan = solve(cells, ["b"])
        for field, value in (
            ("order", ["b", "a", "other"]), ("order", ["a", "other", "b"]),
            ("history", {"a": 1, "b": 0, "other": 0}),
            ("history", {"a": 2, "b": False, "other": 0}),
            ("delays", dict.fromkeys(cells, 1)),
            ("outputs", ["a"]), ("scheduler", "graph"), ("extra", []),
        ):
            with self.subTest(field=field, value=value):
                changed = copy.deepcopy(plan)
                changed[field] = value
                with self.assertRaises(ValueError):
                    verify(cells, ["b"], changed)

    def test_empty_region(self):
        plan = solve({}, [])
        self.assertEqual(plan, dict(order=[], history={}, outputs=[], delays={}, scheduler="isl"))
        verify({}, [], plan)
