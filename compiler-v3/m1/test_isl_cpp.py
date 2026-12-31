"""The native layout has one authority for geometry and order."""
from copy import deepcopy
import unittest
from unittest.mock import Mock

from .isl_cpp import book_binding, layout, report_headers


class NativeLayout(unittest.TestCase):
    def setUp(self):
        field = dict(name="weight", dtype="f64", role="policy", shape=[3])
        self.request = dict(engine="isl", capture_events=False, space="Depot", data={},
                            horizon_cell="end", time_param="day",
                            results=dict(points=3, T=9, quantities=["units", "cost"],
                                         calls={"units": ["stock"], "cost": ["price", "BULK"]}))
        self.fixed = dict(scheduler="isl", structured_control=True, policy_bounds={},
                          inputs=dict(points=3, T=9, fields=[field]), horizon=dict(constant="end"),
                          month=dict(max_delay=0, cells=[dict(name="stock", source="stock"),
                                                         dict(name="price_BULK", source="price")]),
                          errors=dict(cell_ids={}),
                          quantities=[dict(index=0, name="units", cell="stock", delay=0),
                                      dict(index=1, name="cost", cell="price_BULK", delay=0)])
        self.demand = dict(inputs=dict(T=9, fields=[field.copy()]), horizon=dict(constant="end"),
                           quantities=[{k: v for k, v in q.items() if k != "index"}
                                       for q in self.fixed["quantities"]],
                           demand_cells=[dict(name="step", time=True, abi=["i64"], params=["day"]),
                                         dict(name="price", time=False, abi=["i64"], params=["tier"])])
        self.sizes = {"day": 10, "tier": 4}
        self.spec = {"spaces": {"Depot": {"cells_param_size": self.sizes}}}

    def resolve(self, identity="item"):
        return layout(self.request, self.fixed, self.demand, self.spec, identity)

    def test_one_schedule_and_one_book(self):
        original = deepcopy(self.fixed)
        view, axes = self.resolve()
        self.assertEqual(self.fixed, original)
        self.assertEqual(axes, {"price": {"argument": "tier", "extent": 4}})
        self.assertIs(view["month"], self.fixed["month"])
        factory = Mock()
        factory.return_value.header.return_value = "// worker"
        headers = report_headers(view, factory)
        factory.assert_called_once_with(view, "f64")
        self.assertEqual(headers["model.h"], "// worker")
        self.assertIn('{"units", "cost"}', headers["join_meta.h"])
        self.assertIn("META_P = 3, META_T = 9", headers["meta.h"])
        self.assertIn("book.f_weight = input.template column<double>(1)", headers["join_meta.h"])
        query = book_binding(view["inputs"]["fields"], {"weight"})
        self.assertIn("book.v_weight = input.template column<double>(1)", query)
        self.assertNotIn("v_item", query)

    def test_time_only_and_new_order(self):
        self.demand["demand_cells"].pop()
        self.spec.clear()
        self.request["results"]["quantities"].reverse()
        self.fixed["quantities"].reverse()
        self.demand["quantities"].reverse()
        for index, q in enumerate(self.fixed["quantities"]):
            q["index"] = index
        view, axes = self.resolve("serial")
        self.assertEqual(axes, {})
        self.assertEqual([q["name"] for q in view["quantities"]], ["cost", "units"])

    def test_producer_swap_under_unchanged_label(self):
        for cell in ("stock", "price_RETAIL"):
            self.fixed["quantities"][1]["cell"] = cell
            with self.assertRaises(ValueError):
                self.resolve()
        self.fixed["quantities"][1]["cell"] = "stock"
        self.demand["quantities"][1]["cell"] = "stock"
        with self.assertRaises(ValueError):
            self.resolve()

    def test_missing_and_short_domains(self):
        for sizes in ({"day": 9}, {"day": 9, "tier": True}, {"day": 8, "tier": 4}):
            self.sizes.clear()
            self.sizes.update(sizes)
            with self.assertRaises(ValueError):
                self.resolve()

    def test_stale_geometry_and_layout(self):
        for obj, key, value in [(self.fixed["inputs"], "T", 4), (self.demand["inputs"], "T", 10),
                                (self.fixed["quantities"][1], "index", 0),
                                (self.fixed["quantities"][0], "name", "cost"),
                                (self.demand["inputs"]["fields"][0], "dtype", "i64"),
                                (self.fixed["month"], "max_delay", 2)]:
            original = obj[key]
            obj[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.resolve()
            obj[key] = original
        with self.assertRaises(ValueError):
            self.resolve("weight")
        with self.assertRaises(ValueError):
            self.resolve("invalid-id")
