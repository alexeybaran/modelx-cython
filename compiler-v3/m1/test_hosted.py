"""The materialized plan and the loaded native image must agree."""
import gc
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from .cy_binding import load
from .cpu_build import DLL_SUFFIX, WINDOWS
from .fixture import make
from .hosted import evaluator, package
from .planner import prepare
from .runtime import bind


class Packaging(unittest.TestCase):
    def test_identity(self):
        model = make()
        callback_model = make("F2")
        self.addCleanup(callback_model.close)
        recursive = prepare(callback_model, "recursive")
        try:
            plan = prepare(model, "report")
            model.Derived.rate.formula = "lambda: 0.03"
            edited = prepare(model, "report")
        finally:
            model.close()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            lib = evaluator(plan, root / ("calc" + DLL_SUFFIX))
            package(plan, root / "forecast", "PY-CPP", evaluator=lib)
            command = [sys.executable, "-I", "-S", "-B", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from forecast import bind
rows = {('Derived', 7): (100, 2)}
host = bind(rows)
assert not hasattr(host, 'cell')
assert abs(host.report('fee_pv', list(rows))[0] - 3.988031920191553) < 1e-12
""", work]
            subprocess.run(command, cwd=work, check=True)
            with self.assertRaisesRegex(ValueError, "does not match"):
                package(edited, root / "wrong", "PY-CPP", evaluator=lib)
            self.assertFalse((root / "wrong").exists())
            callbacks, native = [], []
            backend = load(lib, "report", evidence=native)
            with self.assertRaisesRegex(ValueError, "native evaluator contract mismatch"):
                bind(recursive, {("Derived", 7): (100, 2)}, callback=callbacks.append, backend=backend)
            self.assertEqual((callbacks, native), ([], []))
            replacement = evaluator(edited, root / ("other" + DLL_SUFFIX))
            (root / "forecast" / ("evaluator" + DLL_SUFFIX)).write_bytes(replacement.read_bytes())
            rejected = subprocess.run(command, cwd=work, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("ValueError: installed evaluator does not match", rejected.stderr)
            plan["receivers"]["Derived"]["rate"] = "0.03"
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                package(plan, root / "stale", "PY-CPP", evaluator=lib)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                bind(plan, {})
            del backend
            if WINDOWS:
                gc.collect()


class PrefixProof(unittest.TestCase):
    def test_lifetimes_and_bounds(self):
        model = make()
        self.addCleanup(model.close)
        plan = prepare(model, "report")
        region = plan["regions"]["Base"]
        self.assertEqual(region["order"], ["balance", "fee"])
        self.assertEqual(region["history"], {"balance": 1, "fee": 0})
        self.assertEqual(region["carried"], ["balance"])
        self.assertEqual(region["handoff"], ["fee"])
        model.Base.fee.formula = "lambda t: (balance(t) - balance(t - 1)) * rate()"
        previous = prepare(model, "report")["regions"]["Base"]
        self.assertTrue(previous["dense"])
        self.assertFalse(previous["carried"])
        for expression in ("balance(t + 1) + balance(t)", "fee(t - 1) + balance(t)", "pv(t) + balance(t)"):
            model.Base.fee.formula = "lambda t: " + expression
            self.assertFalse(prepare(model, "report")["regions"]["Base"]["dense"])

    def test_partial_demand(self):
        model = make()
        self.addCleanup(model.close)
        model.Derived.fee.formula = "lambda t: balance(t) * rate() / (t - 1)"
        model.Derived.pv.formula = ("lambda t: 0 if t == H else "
                                    "(pv(t + 1) if t == 0 else fee(t + 1) + pv(t + 1))")
        self.assertEqual(model.Derived[7].pv(0), 2)
        rows = {("Derived", 7): (100, 2)}
        ordinary = bind(prepare(model, "report", schedule="ordinary"), rows)
        self.assertEqual(ordinary.report("fee_pv", list(rows)), (2,))
        for rate in ("0.02", "0.01 + 0.01"):
            model.Derived.rate.formula = "lambda: " + rate
            for mode in ("forward", "reverse"):
                with self.assertRaisesRegex(ValueError, "unused scheduled coordinate"):
                    prepare(model, "report", schedule=mode)

        # H=1 would read an invalid prior fee. H=3 is valid and still skips fee(1).
        model.Derived.pv.formula = ("lambda t: ((0 if t == 0 else fee(t) + fee(t - 1)) if t == H else "
                                    "(pv(t + 1) if t == 0 else fee(t + 1) + pv(t + 1)))")
        with self.assertRaisesRegex(ValueError, "unused scheduled coordinate at H=3"):
            prepare(model, "report")

        # The unused terminal fee itself reads past the horizon.
        model.Derived.pv.formula = ("lambda t: 0 if t == H else "
                                    "(pv(t + 1) if t == 0 else fee(t) + pv(t + 1))")
        for terminal in ("balance(t + 1)", "fee(t) + balance(t)"):
            model.Derived.fee.formula = f"lambda t: {terminal} if t == H else balance(t) * rate()"
            self.assertEqual(model.Derived[7].pv(0), 2)
            for mode in ("forward", "reverse"):
                with self.assertRaisesRegex(ValueError, "unused scheduled coordinate"):
                    prepare(model, "report", schedule=mode)

    def test_different_terminal_reads(self):
        model = make()
        self.addCleanup(model.close)
        rows = {("Base", 0): (100, 0), ("Derived", 7): (100, 0)}
        for terminal, expected in (("balance(t)", 100), ("rate()", 0.02)):
            model.Derived.pv.formula = f"lambda t: {terminal} if t == H else fee(t + 1) + pv(t + 1)"
            for mode in ("ordinary", "forward", "reverse"):
                host = bind(prepare(model, "report", schedule=mode), rows)
                self.assertEqual(host.report("fee_pv", list(rows)), (0, expected))

    def test_monthly_order(self):
        from .planner import monthly_order
        graph = {"sum": [("amount", 0)], "amount": [("sum", -1)]}
        plan = monthly_order(graph, iter(["sum"]), history={"amount": 13})
        self.assertEqual(plan["outputs"], ["sum"])
        self.assertEqual(plan["order"], ["amount", "sum"])
        self.assertEqual(plan["history"], {"amount": 13, "sum": 1})
        for bad in (("sum", 0), ("sum", 1), ("unknown", -1)):
            with self.assertRaises(ValueError):
                monthly_order(dict(graph, amount=[bad]), ["sum"])
