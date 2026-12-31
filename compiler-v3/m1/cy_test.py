"""Functional checks for CY and for the two bindings to each generated binary."""

from fractions import Fraction
from importlib import import_module, machinery
from itertools import product
from pathlib import Path
import argparse
import gc
import json
import subprocess
import sys
import tempfile
import unittest

from . import cy_binding, fixture, planner, runtime
from .cpu_build import DLL_SUFFIX, WINDOWS
from .hosted import evaluator, package
from .test_semantics import Expected


ROWS = {("Base", 0): (100, 2), ("Base", 7): (100, 2), ("Derived", 0): (100, 2),
        ("Derived", 7): (100, 2), ("Derived", 8): (100, 0)}


def expected_pv(opening, rate, growth=0):
    factor = (1 + growth) / Fraction(501, 500)
    return float(opening * rate * (factor + factor**2))


class ExecutionTests(Expected):
    def check_route(self, bind, backend, native, plan, variant):
        seen, methods = [], []

        def callback(value):
            seen.append(value)
            return value + 3

        host = bind(plan, ROWS, callback=callback, backend=backend, evidence=methods)
        self.assertEqual(plan["samples"], [0] if plan["profile"] else [])
        opening = 103 if variant == "F2" else 100
        pv = expected_pv(opening, Fraction(1, 50))
        self.assert_cell_overwrite_denied(host)
        if plan["contract"] == "recursive":
            self.assertAlmostEqual(host.cell("Derived", 7, "pv", 0), pv, places=11)
            self.assertEqual(seen, [100] if variant == "F2" else [])
            seen.clear()
            self.assertEqual(host.cell("Derived", 7, "audit", 2),
                             105 if variant in ("F1", "F2") else 102)
            self.assertEqual(seen, [102] if variant == "F1" else [100] if variant == "F2" else [])
            self.assertAlmostEqual(host.cell("Derived", 7, "fee", 1), opening / 50, places=11)
            self.assertEqual(host.cell("Base", 0, "rate"), 0.01)
            seen.clear()
            self.assertEqual(host.cell("Derived", 7, "rate"), 0.02)
            self.assertEqual(host.cell("Derived", 7, "pv", 2), 0.0)
            self.assertEqual(host.cell("Base", 7, "audit", 2), 102)
            self.assertEqual(host.cell("Base", 7, "fee", 1), 1.0)
            self.assertEqual(seen, [])
            with self.assertRaises(ValueError):
                host.cell("Derived", 7, "fee", 0)
            with self.assertRaises(ValueError):
                host.cell("Derived", -1, "pv", 0)
            with self.assertRaises(ValueError):
                host.cell("Derived", 7, "pv", 3)
            with self.assertRaises((KeyError, ValueError)):
                host.cell("Derived", 9, "pv", 0)
        else:
            requests = [("Derived", 7), ("Base", 0)]
            results = host.report("fee_pv", requests)
            self.assertAlmostEqual(results[0], pv, places=11)
            self.assertAlmostEqual(results[1], expected_pv(100, Fraction(1, 100)), places=11)
            self.assertEqual(seen, [100] if variant == "F2" else [])
            before = len(native)
            for name, rows in (("audit", requests), ("fee", requests),
                               ("fee_pv", [*requests, ("Base", 0, 1)])):
                with self.assertRaises(ValueError):
                    host.report(name, rows)
            with self.assertRaises(TypeError):
                host.report("fee_pv", requests, growth=0.01)
            with self.assertRaises((KeyError, ValueError)):
                host.report("fee_pv", [("Derived", 9)])
            self.assertEqual(len(native), before)
            self.assertEqual(host.report("fee_pv", list(reversed(requests))), results[::-1])
            self.assertEqual(host.report("fee_pv", [("Derived", 8)]), (0.0,))
            if backend is not None:
                self.assertEqual(native[0][:5], ("Derived", 7, "fee_pv", None, 0))
                self.assertEqual(native[-1][5][1:3], (0, 0))
                self.assertTrue(all(entry[6] == 2 for entry in native))
                if plan["schedule"] == "ordinary":
                    self.assertGreater(native[0][5][0], 0)
                    self.assertEqual(native[0][5][1:3], (0, 0))
                else:
                    self.assertEqual(native[0][5][1:3], (2, 2))
            elif plan["schedule"] != "ordinary":
                fee = [(kind, t) for kind, receiver, key, name, t in methods
                       if (receiver, key, name) == ("Derived", 7, "fee")][:4]
                reads = [1, 2] if plan["schedule"] == "forward" else [2, 1]
                self.assertEqual(fee, [("write", 1), ("write", 2), *(("read", t) for t in reads)])
                self.assertFalse(any(name == "fee" and key == 8 for _, _, key, name, _ in methods))
            seen.clear()
            self.assertAlmostEqual(host.report("fee_pv", [("Base", 7)])[0], results[1], places=11)
            self.assertEqual(seen, [])

        projection = (lambda target: target.cell("Derived", 7, "pv", 0)
                      if plan["contract"] == "recursive" else
                      target.report("fee_pv", [("Derived", 7)])[0])
        unavailable = "report" if plan["contract"] == "recursive" else "cell"
        for name in (unavailable, "precs", "preds", "precedents", "succs", "fee", "audit"):
            with self.assertRaises(AttributeError):
                getattr(host, name)
            self.assertAlmostEqual(projection(host), pv, places=11)
        with self.assertRaises(AttributeError):
            host.fee = 3.0
        self.assert_cell_overwrite_denied(host)
        if plan["contract"] == "recursive":
            self.assertAlmostEqual(host.cell("Derived", 7, "fee", 1), opening / 50, places=11)
        self.assertAlmostEqual(projection(host), pv, places=11)
        rebound = bind(plan, ROWS, growth=0.01, callback=callback, backend=backend)
        self.assertAlmostEqual(projection(rebound), expected_pv(opening, Fraction(1, 50),
                                                               Fraction(1, 100)), places=11)
        self.assertAlmostEqual(projection(host), pv, places=11)

        if variant == "F2":
            rebound = bind(plan, ROWS, callback=lambda value: value + 5, backend=backend)
            self.assertAlmostEqual(projection(rebound), expected_pv(105, Fraction(1, 50)), places=11)

            def raising_callback(value):
                raise ArithmeticError("fixture callback failed")

            invalid = bind(plan, ROWS, callback=raising_callback, backend=backend)
            before = len(native)
            with self.assertRaisesRegex(ArithmeticError, "fixture callback failed"):
                projection(invalid)
            self.assertEqual(len(native), before)
            self.assertAlmostEqual(projection(host), pv, places=11)
            empty = bind(plan, {**ROWS, ("Derived", 7): (100, 0)},
                         callback=raising_callback, backend=backend)
            self.assertEqual(projection(empty), 0.0)

    def test_hosted_matrix(self):
        cy = import_module("m1_cython")
        self.assertEqual(cy.bind.__module__, "m1_cython._runtime")
        generated = import_module(cy.bind.__module__)
        self.assertTrue(any(generated.__file__.endswith(suffix) for suffix in machinery.EXTENSION_SUFFIXES))
        for variant, profile, contract in product(("F0", "F1", "F2"), (False, True), ("recursive", "report")):
            schedules = ("forward", "ordinary", "reverse") if variant == "F0" and contract == "report" else ("forward",)
            model = fixture.make(variant)
            try:
                plans = [planner.prepare(model, contract, profile=profile, schedule=s) for s in schedules]
            finally:
                model.close()
            for plan in plans:
                with self.subTest(variant=variant, profile=profile, contract=contract, schedule=plan["schedule"]):
                    self.check_route(cy.bind, None, [], plan, variant)
                    if self.bindings:
                        self.check_bindings(cy, plan, variant)

    def check_bindings(self, cy, plan, variant):
        contract = plan["contract"]
        opposite = "report" if contract == "recursive" else "recursive"
        with tempfile.TemporaryDirectory(dir=self.package, prefix="abi-") as work:
            folder = Path(work)
            library = evaluator(plan, folder / ("evaluator" + DLL_SUFFIX))
            ledgers = []
            for bind, load in ((runtime.bind, cy_binding.load), (runtime.bind, cy.load_cpp),
                               (cy.bind, cy.load_cpp)):
                with self.assertRaises(OSError):
                    load(library, opposite)
                with self.assertRaises(OSError):
                    load(library.with_suffix(".missing"), contract)
                evidence = []
                self.check_route(bind, load(library, contract, evidence=evidence), evidence, plan, variant)
                ledgers.append(evidence)
            self.assertEqual(ledgers[0], ledgers[1])
            self.assertEqual(ledgers[0], ledgers[2])
            self.check_installed(plan, folder, library, variant)
            if WINDOWS:
                gc.collect()

    def check_installed(self, plan, folder, library, variant):
        script = """
from importlib import import_module, util
import sys
from unittest import TestCase

sys.path.insert(0, sys.argv[1])
contract, variant = sys.argv[2:]
for name in ('modelx', 'm1', 'Cython'):
    assert util.find_spec(name) is None, name
for name in ('PY', 'CY', 'PY_CPP', 'CY_CPP'):
    forecast = import_module(name)
    rows = {('Derived', 7): (100, 2)}
    host = forecast.bind(rows, callback=lambda value: value + 3)
    opening = 103 if variant == 'F2' else 100
    expected = opening / 50 * (1 / 1.002 + 1 / 1.002**2)
    for _ in range(2):
        with TestCase().assertRaises(TypeError):
            host['Derived', 7, 'fee', 1] = 3
        if contract == 'recursive':
            assert abs(host.cell('Derived', 7, 'fee', 1) - opening / 50) < 1e-10
            assert abs(host.cell('Derived', 7, 'pv', 0) - expected) < 1e-10
            assert not hasattr(host, 'report')
        else:
            assert abs(host.report('fee_pv', list(rows))[0] - expected) < 1e-10
            assert not hasattr(host, 'cell')
    for denied in ('precs', 'succs', 'fee'):
        assert not hasattr(host, denied), (name, denied)
"""
        for route in ("PY", "CY", "PY-CPP", "CY-CPP"):
            package(plan, folder / route.replace("-", "_"), route,
                    extensions=self.package, evaluator=library)
        subprocess.run([sys.executable, "-I", "-B", "-S", "-c", script, folder,
                        plan["contract"], variant], cwd=folder, check=True)

    def test_isolated_runtime_without_shared_evaluator(self):
        plans = []
        for variant in ("F0", "F1", "F2"):
            model = fixture.make(variant)
            try:
                plans.extend(planner.prepare(model, contract, profile=profile)
                             for contract, profile in product(("recursive", "report"), (False, True)))
            finally:
                model.close()
        script = """
import importlib.util
import json
from pathlib import Path
import sys

sys.path[:0] = sys.argv[1:3]
for name in ('modelx', 'm1', 'Cython'):
    assert importlib.util.find_spec(name) is None, name
from m1_cython import bind
from provider import adjust

for plan in json.loads(Path(sys.argv[3]).read_bytes()):
    host = bind(plan, {('Derived', 7): (100, 2)}, callback=adjust)
    opening = 103 if plan['callback'] == 'opening' else 100
    expected = opening / 50 * (1 / 1.002 + 1 / 1.002**2)
    if plan['contract'] == 'report':
        assert abs(host.report('fee_pv', [('Derived', 7)])[0] - expected) < 1e-10
        assert not hasattr(host, 'cell')
    else:
        assert abs(host.cell('Derived', 7, 'pv', 0) - expected) < 1e-10
        audit = 105 if plan['callback'] == 'audit' else opening + 2
        assert host.cell('Derived', 7, 'audit', 2) == audit
assert 'm1_cython._cpp' not in sys.modules
assert 'ctypes' not in sys.modules
"""
        with tempfile.TemporaryDirectory(dir=self.package, prefix="isolated-") as isolated:
            (Path(isolated) / "provider.py").write_text("def adjust(value):\n    return value + 3\n",
                                                        encoding="utf-8")
            prepared = Path(isolated) / "plans.json"
            prepared.write_text(json.dumps(plans), encoding="utf-8")
            subprocess.run([sys.executable, "-I", "-B", "-S", "-c", script,
                            str(self.package), isolated, prepared], cwd=isolated, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="directory containing the m1_cython package")
    parser.add_argument("--bindings", action="store_true", help="also build and verify the shared C++ libraries")
    args = parser.parse_args()
    ExecutionTests.package = args.package.resolve()
    ExecutionTests.bindings = args.bindings
    sys.path.insert(0, str(ExecutionTests.package))
    unittest.main(argv=[sys.argv[0]], verbosity=2)
