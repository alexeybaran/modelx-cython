"""Program, session and schedule invariants independent of formula spelling."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from .fixture import make
from .planner import export, prepare, verify
from .runtime import _digest, bind


class Program(unittest.TestCase):
    def live(self, variant="F0"):
        model = make(variant)
        self.addCleanup(model.close)
        return model

    def test_receiver_specific_without_report_or_sample(self):
        model = self.live()
        model.Derived.new_cells("other", formula="lambda t: audit(t) + 1")
        model.spec = {"domains": dict(model.spec["domains"], other=0)}
        for profile in (False, True):
            plan = prepare(model, "recursive", profile=profile)
            self.assertIsNone(plan["report"])
            self.assertEqual(plan["samples"], [])
            with tempfile.TemporaryDirectory() as temp:
                export(json.loads(json.dumps(plan, sort_keys=True)), temp)
                source = (Path(temp) / "forecast.py").read_text()
                self.assertNotIn("import ast", source)
                manifest = json.loads((Path(temp) / "manifest.json").read_text())
                self.assertNotIn("other", manifest["receiver_cells"]["Base"])
                module = {}
                exec(source, module)
                obj = module["bind"]({(name, 39): (100, 2) for name in model.spaces})
                self.assertEqual(obj.cell("Derived", 39, "other", 2), model.Derived[39].other(2))
                with self.assertRaisesRegex(ValueError, "unknown Cell"):
                    obj.cell("Base", 39, "other", 2)
                self.assertFalse(hasattr(obj, "report"))

    def test_retry_rebind_and_cache_policy(self):
        model = self.live("F1")
        for cached in (True, False):
            model.Derived.audit.is_cached = cached
            plan = prepare(model, "recursive")
            calls = []

            def callback(value):
                calls.append(value)
                if len(calls) == 1:
                    raise ArithmeticError
                return value + 3

            query = ("Derived", 7, "audit", 2)
            obj = bind(plan, {query[:2]: (100, 2)}, callback=callback)
            with self.assertRaises(ArithmeticError):
                obj.cell(*query)
            for _ in range(2):
                self.assertEqual(obj.cell(*query), 105)
            self.assertEqual(len(calls), 2 if cached else 3)
            fresh = bind(plan, {query[:2]: (110, 2)}, callback=callback)
            self.assertEqual(fresh.cell(*query), 115)

    def test_inconsistent_metadata_and_required_features(self):
        plan = prepare(self.live(), "report")
        plan["reads"]["Base"]["pv"].clear()
        plan["identity"] = _digest(plan)
        with self.assertRaisesRegex(ValueError, "inconsistent reads"):
            verify(plan)
        plan["requires"] = ["unknown"]
        plan["identity"] = _digest(plan)
        for operation in (verify, lambda p: bind(p, {})):
            with self.assertRaisesRegex(ValueError, "unsupported plan"):
                operation(plan)

    def test_callback_sites(self):
        model = self.live("F2")
        calls = []
        obj = bind(prepare(model, "recursive"), {("Derived", 7): (100, 2)},
                   callback=lambda v: calls.append(v) or v + 3)
        for month in (0, 1):
            self.assertEqual(obj.cell("Derived", 7, "balance", month), 103)
        self.assertEqual(calls, [100])
        for expr in ("opening + t", "opening + adjust(opening, key)"):
            model.Derived.audit.formula = "lambda t: " + expr
            with self.assertRaisesRegex(ValueError, "mixed or repeated"):
                prepare(model, "recursive")
        model = self.live("F1")
        model.Derived.new_cells("outer", formula="lambda t: audit(t) + 1")
        model.spec["domains"]["outer"] = 0
        with self.assertRaisesRegex(ValueError, "nested result"):
            prepare(model, "recursive")

    def test_fresh_export_default_recursion_limit(self):
        model = self.live()
        model.spec = {"domains": model.spec["domains"]}
        model.Derived.pv.formula = (
            "lambda t: 0.0 if t == H else (fee(t + 1) + pv(t + 1)) / 1.002" + " + 0" * 6)
        model.Base.H = 120
        expected = model.Derived[7].pv(0)
        with tempfile.TemporaryDirectory() as folder:
            export(prepare(model, "recursive"), folder)
            value = subprocess.check_output([sys.executable, "-B", "-S", "-c",
                "import forecast; print(forecast.bind({('Derived',7):(100,120)})"
                ".cell('Derived',7,'pv',0))"], cwd=folder)
            self.assertEqual(float(value), expected)

    def test_hosted_callback_boundary(self):
        rows = {("Derived", 7): (100, 2)}
        model = self.live("F1")
        model.spec["report"].update(name="review", root="audit", at=2, forward=[], reverse=["audit"])
        plan = prepare(model, "report", schedule="ordinary")
        obj = bind(plan, rows, callback=lambda v: v + 3, backend=lambda *args: 102.)
        self.assertEqual(obj.report("review", list(rows)), (105.,))

        model = self.live("F2")
        calls = []

        def backend(receiver, key, opening, horizon, growth, name, month):
            if month:
                raise ArithmeticError
            return opening

        def bind_host():
            return bind(prepare(model, "recursive"), rows, backend=backend,
                        callback=lambda v: calls.append(v) or v + len(calls))

        obj = bind_host()
        with self.assertRaises(ArithmeticError):
            obj.cell("Derived", 7, "balance", 1)
        self.assertEqual(obj.cell("Derived", 7, "balance", 0), 101)
        model.Derived.audit.formula = "lambda t: 1.0 / (t - t) + adjust(opening, key)"
        with self.assertRaisesRegex(ValueError, "ordered opening callback"):
            bind_host().cell("Derived", 7, "audit", 0)
        model.Derived.balance.formula = "lambda t: adjust(opening, key) if t == H else 1.0 / (t - t)"
        model.Derived.fee.formula = "lambda t: balance(t) + balance(t - 1)"
        plan = prepare(model, "report")
        trial = bind(plan, {("Derived", 7): (100, 1)}, callback=calls.append, backend=backend)
        with self.assertRaisesRegex(ValueError, "scheduled callback"):
            trial.report("fee_pv", list(rows))
        self.assertEqual(calls, [100])

    def test_guarded_graph_placement(self):
        model = self.live()
        model.spec["domains"]["fee"] = 0
        model.Base.balance.formula = "lambda t: fee(t) if t == 0 else 0.0"
        model.Base.fee.formula = "lambda t: 0.0 if t == 0 else balance(t)"
        model.Base.pv.formula = "lambda t: balance(t) + fee(t) + (0.0 if t == H else pv(t + 1))"
        with self.assertRaisesRegex(ValueError, "unsupported fixed graph placement"):
            prepare(model, "report", schedule="reverse")

    @unittest.skipUnless(importlib.util.find_spec("islpy"), "requires the preparation solver")
    def test_reorder_and_verify_without_replanning(self):
        model = self.live()
        model.spec["report"].update(engine="isl", forward=["fee", "balance"])
        plan = json.loads(json.dumps(prepare(model, "report"), sort_keys=True))
        verify(plan)
        self.assertEqual(plan["regions"]["Derived"]["order"], ["balance", "fee"])
        events = []
        rows = {("Derived", 7): (100, 2)}
        report = bind(plan, rows, evidence=events)
        self.assertEqual(report.report("fee_pv", list(rows)), (model.Derived[7].pv(0),))
        self.assertEqual(sum(event[0] == "write" for event in events), 5)
        self.assertFalse(hasattr(report, "cell"))
