"""Independent arithmetic and access checks for the bounded M1 fixture."""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path


BASE = ("Base", 0)
BASE_SEVEN = ("Base", 7)
DERIVED = ("Derived", 7)
DERIVED_ZERO = ("Derived", 0)
UNBOUND = ("Derived", 8)
ORDER = [DERIVED, BASE]
ROWS = {BASE: (100, 2), DERIVED: (100, 2)}
MONTHS = {"balance": range(3), "fee": range(1, 3), "pv": range(3), "audit": range(3)}
VARIANTS = ("F0", "F1", "F2")
DISCOUNT = Fraction(500, 501)


def expected_cell(row, name, month=None, *, variant="F0", increment=3, growth=0, horizon=2):
    receiver, _ = row
    rate = Fraction(1 if receiver == "Base" else 2, 100)
    opening = 100 + (increment if variant == "F2" and row == DERIVED else 0)
    factor = 1 + Fraction(growth)
    if name == "rate":
        return rate
    if name == "balance":
        return opening * factor ** month
    if name == "fee":
        return rate * opening * factor ** month
    if name == "pv":
        return sum(opening * rate * factor ** j * DISCOUNT ** (j - month)
                   for j in range(month + 1, horizon + 1))
    if name == "audit":
        return opening + month + (increment if variant == "F1" and row == DERIVED else 0)
    raise AssertionError(name)


class Expected(unittest.TestCase):
    def assert_amount(self, actual, expected):
        reference = float(expected)
        self.assertTrue(math.isfinite(actual), actual)
        self.assertLessEqual(abs(actual - reference), 1e-12 + 1e-12 * abs(reference),
                             f"expected {reference:.17g}, got {actual:.17g}")

    def assert_report(self, actual, order=ORDER, **scenario):
        self.assertIsInstance(actual, tuple)
        self.assertEqual(len(actual), len(order))
        for got, row in zip(actual, order):
            self.assert_amount(got, expected_cell(row, "pv", 0, **scenario))

    def assert_all_cells(self, call, order=ORDER, **scenario):
        for row in order:
            self.assert_amount(call(*row, "rate"), expected_cell(row, "rate", **scenario))
            for name, months in MONTHS.items():
                for month in months:
                    self.assert_amount(call(*row, name, month),
                                       expected_cell(row, name, month, **scenario))

    def assert_denied(self, action, still_valid, error):
        with self.assertRaises(error):
            action()
        still_valid()

    def assert_cell_overwrite_denied(self, target, key=(*DERIVED, "fee", 1)):
        with self.assertRaises(TypeError):
            target[key] = 3

    def check_protected_instance(self, instance, still_valid):
        for method in ("precs", "preds", "precedents", "succs", "set_cell",
                       "debug", "fallback", "cache"):
            with self.subTest(denied=method):
                self.assert_denied(lambda: getattr(instance, method), still_valid, AttributeError)
        self.assert_denied(lambda: setattr(instance, "fee", 3), still_valid, AttributeError)
        self.assert_cell_overwrite_denied(instance)
        still_valid()

    def check_report_boundary(self, instance, *, variant="F0"):
        def report():
            self.assert_report(instance.report("fee_pv", ORDER), variant=variant)

        report()
        for name, month in (("fee", 1), ("audit", 2), ("pv", 0)):
            with self.subTest(denied_cell=name):
                self.assert_denied(lambda: instance.cell(*DERIVED, name, month), report,
                                   AttributeError)
        self.assert_denied(lambda: instance.report("audit", ORDER), report, ValueError)
        self.assert_denied(lambda: instance.report("fee_pv", ORDER, fields=["fee"]), report,
                           TypeError)
        self.assert_denied(lambda: instance.report("fee_pv", [("Derived", 7, "fee")]), report,
                           ValueError)
        self.check_protected_instance(instance, report)


def check_export(folder, variant, contract, profile):
    """Entry point for a clean child process, with only the export on sys.path."""
    import importlib.util

    assert importlib.util.find_spec("modelx") is None
    assert importlib.util.find_spec("m1") is None
    sys.path.insert(0, str(folder))

    case = Expected()
    if contract == "stock":
        from stock import mx_model

        point = mx_model.Derived[7]
        for _ in range(2):
            case.assert_cell_overwrite_denied(point.fee, 1)
            case.assert_amount(point.fee(1), expected_cell(DERIVED, "fee", 1))
            case.assert_amount(point.pv(0), expected_cell(DERIVED, "pv", 0))
        return

    import forecast

    calls = []

    def adjust(value):
        calls.append(value)
        return value + 3

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    case.assertEqual(manifest["contract"], contract)
    case.assertIs(manifest["profile"], profile)
    case.assertEqual(manifest["exports"], ["cell"] if contract == "recursive" else ["fee_pv"])
    case.assertEqual(manifest["inputs"], ["opening", "H", "g"])
    case.assertEqual(manifest["receivers"], ["Base", "Derived"])
    if contract == "recursive":
        case.assertEqual(manifest["cells"], {
            "rate": {"args": [], "minimum": None},
            "balance": {"args": ["t"], "minimum": 0},
            "fee": {"args": ["t"], "minimum": 1},
            "pv": {"args": ["t"], "minimum": 0},
            "audit": {"args": ["t"], "minimum": 0},
        })
        case.assertNotIn("report", manifest)
    else:
        case.assertEqual(manifest["report"]["name"], "fee_pv")
        case.assertEqual(manifest["report"]["parameters"], ["requests"])
        case.assertNotIn("cells", manifest)
    case.assertEqual(manifest["module_sha256"],
                     hashlib.sha256((folder / "forecast.py").read_bytes()).hexdigest())
    needs_callback = variant == "F2" or (variant == "F1" and contract == "recursive")
    callback_slot = {"F1": "audit", "F2": "opening"}.get(variant)
    case.assertEqual(manifest["callback"], callback_slot if needs_callback else None)
    rows = {**ROWS, DERIVED_ZERO: (100, 2)}
    instance = forecast.bind(rows, callback=adjust if needs_callback else None)
    growth = Fraction(1, 100)
    changed = forecast.bind(ROWS, growth=float(growth), callback=adjust if needs_callback else None)
    case.assert_cell_overwrite_denied(instance)
    if contract == "recursive":
        case.assert_all_cells(instance.cell, variant=variant)

        def valid():
            case.assert_amount(instance.cell(*DERIVED, "fee", 1),
                               expected_cell(DERIVED, "fee", 1, variant=variant))
            case.assert_amount(instance.cell(*DERIVED, "pv", 0),
                               expected_cell(DERIVED, "pv", 0, variant=variant))

        case.check_protected_instance(instance, valid)
        case.assert_denied(lambda: instance.cell(*DERIVED, "fee", 0), valid, ValueError)
        case.assert_denied(lambda: instance.cell("Missing", 7, "pv", 0), valid, ValueError)
        case.assert_denied(lambda: instance.cell(*UNBOUND, "pv", 0), valid, KeyError)
        case.assert_denied(lambda: instance.report("fee_pv", ORDER), valid, AttributeError)
        case.assert_all_cells(changed.cell, variant=variant, growth=growth)
        valid()
    else:
        case.check_report_boundary(instance, variant=variant)
        case.assert_denied(lambda: instance.report("fee_pv", [DERIVED, UNBOUND]),
                           lambda: case.assert_report(instance.report("fee_pv", ORDER),
                                                      variant=variant), KeyError)
        case.assert_report(changed.report("fee_pv", ORDER[::-1]), ORDER[::-1],
                           variant=variant, growth=growth)
        case.assert_report(instance.report("fee_pv", ORDER), variant=variant)
    if needs_callback:
        case.assertTrue(calls)
    else:
        case.assertEqual(calls, [])
    if variant in ("F1", "F2"):
        def unavailable(value):
            raise RuntimeError("callback invoked for Base key 7")

        base_only = forecast.bind({BASE_SEVEN: (100, 2)}, callback=unavailable)
        if contract == "recursive":
            case.assert_all_cells(base_only.cell, [BASE_SEVEN], variant=variant)
        else:
            case.assert_report(base_only.report("fee_pv", [BASE_SEVEN]), [BASE_SEVEN],
                               variant=variant)
    if variant == "F2":
        rebound = forecast.bind(ROWS, callback=lambda value: value + 5)
        if contract == "recursive":
            case.assert_all_cells(rebound.cell, variant=variant, increment=5)
            valid()
        else:
            case.assert_report(rebound.report("fee_pv", ORDER), variant=variant, increment=5)
            case.assert_report(instance.report("fee_pv", ORDER), variant=variant)
    case.assertFalse({"m1", "modelx"} & sys.modules.keys())


ISOLATED = """
import runpy
import sys
from pathlib import Path
checks, folder, variant, contract, profile = sys.argv[1:]
verify = runpy.run_path(checks)["check_export"]
verify(Path(folder), variant, contract, profile == "1")
"""


class SemanticChecks(Expected):
    def test_resolved_cells_live_traces_and_snapshot_isolation(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        for variant in VARIANTS:
            for profile in (False, True):
                with self.subTest(variant=variant, profile=profile):
                    model = make(variant)
                    try:
                        recursive = prepare(model, "recursive", profile=profile)
                        report = prepare(model, "report", profile=profile)
                        self.assertEqual(recursive["samples"], [0] if profile else [])
                        self.assertEqual(report["samples"], recursive["samples"])
                        live = {(receiver, key): model.spaces[receiver][key] for receiver, key in ORDER}
                        def lookup(receiver, key, name, *args):
                            return live[receiver, key].cells[name](*args)

                        self.assert_all_cells(lookup, variant=variant)

                        def callback(value):
                            return value + 3

                        snapshot = bind(recursive, ROWS, callback=callback)
                        batch = bind(report, ROWS, callback=callback)
                        self.assert_all_cells(snapshot.cell, variant=variant)
                        self.assert_report(batch.report("fee_pv", ORDER), variant=variant)
                        for row in ORDER:
                            for name, months in MONTHS.items():
                                for month in months:
                                    self.assert_amount(snapshot.cell(*row, name, month),
                                                       lookup(*row, name, month))
                            self.assert_amount(snapshot.cell(*row, "rate"), lookup(*row, "rate"))

                        fee, pv = live[DERIVED].fee, live[DERIVED].pv
                        for nodes in (pv.preds(0), pv.precedents(0)):
                            self.assertIn((fee, (1,)), [(node.obj, node.args) for node in nodes])
                        self.assertIn((pv, (0,)), [(node.obj, node.args) for node in fee.succs(1)])
                        before = expected_cell(DERIVED, "pv", 0, variant=variant)
                        fee[1] = 3
                        changed = 3 - expected_cell(DERIVED, "fee", 1, variant=variant)
                        self.assert_amount(pv(0), before + changed * DISCOUNT)
                        self.assert_amount(snapshot.cell(*DERIVED, "pv", 0), before)
                        self.assert_report(batch.report("fee_pv", ORDER), variant=variant)
                    finally:
                        model.close()
                    self.assert_amount(snapshot.cell(*DERIVED, "pv", 0), before)
                    self.assert_report(batch.report("fee_pv", ORDER), variant=variant)
                    self.assert_all_cells(bind(recursive, ROWS, callback=callback).cell, variant=variant)

    def test_recursive_boundary_and_failed_preparation(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        for profile in (False, True):
            with self.subTest(profile=profile):
                model = make()
                try:
                    recursive = prepare(model, "recursive", profile=profile)
                    del model.spec["domains"]["audit"]
                    with self.assertRaisesRegex(ValueError, "incomplete Cell coverage"):
                        prepare(model, "recursive", profile=profile)
                finally:
                    model.close()
                snapshot = bind(recursive, {DERIVED: (100, 2), DERIVED_ZERO: (100, 2)})

                def valid():
                    self.assert_amount(snapshot.cell(*DERIVED, "fee", 1),
                                       expected_cell(DERIVED, "fee", 1))
                    self.assert_amount(snapshot.cell(*DERIVED, "pv", 0),
                                       expected_cell(DERIVED, "pv", 0))

                self.assert_cell_overwrite_denied(snapshot)
                valid()
                self.assert_amount(snapshot.cell(*DERIVED_ZERO, "pv", 0),
                                   expected_cell(DERIVED_ZERO, "pv", 0))
                self.check_protected_instance(snapshot, valid)
                self.assert_denied(lambda: snapshot.report("fee_pv", ORDER), valid, AttributeError)
                for receiver, key in (BASE, UNBOUND):
                    self.assert_denied(lambda: snapshot.cell(receiver, key, "pv", 0), valid,
                                       KeyError)
                for arguments in (
                    ("Missing", 7, "pv", 0),
                    ("Derived", -1, "pv", 0), (*DERIVED, "missing", 0), (*DERIVED, "pv", -1),
                    (*DERIVED, "fee", 0), (*DERIVED, "fee", 3), (*DERIVED, "audit", 3),
                    (*DERIVED, "balance", 1.0), (*DERIVED, "balance", True),
                    (*DERIVED, "pv"), (*DERIVED, "rate", 0),
                ):
                    with self.subTest(arguments=arguments):
                        self.assert_denied(lambda: snapshot.cell(*arguments), valid, ValueError)

    def test_schedules_preserve_order_and_consume_completed_fees(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        for profile in (False, True):
            for schedule in ("ordinary", "forward", "reverse"):
                with self.subTest(profile=profile, schedule=schedule):
                    model = make()
                    try:
                        plan = prepare(model, "report", profile=profile, schedule=schedule)
                    finally:
                        model.close()
                    evidence = []
                    snapshot = bind(plan, ROWS, evidence=evidence)
                    self.assert_cell_overwrite_denied(snapshot)
                    first = snapshot.report("fee_pv", ORDER)
                    self.assert_report(first)
                    fee = [(action, month) for action, receiver, key, name, month in evidence
                           if (receiver, key) == DERIVED and name == "fee"]
                    if schedule == "ordinary":
                        self.assertEqual(fee, [("method", 1), ("method", 2)])
                    else:
                        reads = [1, 2] if schedule == "forward" else [2, 1]
                        self.assertEqual(fee, [("write", 1), ("write", 2)]
                                         + [("read", month) for month in reads])
                    self.assert_report(snapshot.report("fee_pv", ORDER[::-1]), ORDER[::-1])
                    repeated = [DERIVED, BASE, DERIVED]
                    self.assert_report(snapshot.report("fee_pv", repeated), repeated)
                    self.check_report_boundary(snapshot)
                    self.assertEqual(snapshot.report("fee_pv", []), ())

                    empty_evidence = []
                    zero = bind(plan, {DERIVED: (100, 0)}, evidence=empty_evidence)
                    self.assertEqual(zero.report("fee_pv", [DERIVED]), (0.0,))
                    self.assertFalse(any(event[3] == "fee" for event in empty_evidence))
                    growth = Fraction(1, 100)
                    rebound = bind(plan, ROWS, growth=float(growth))
                    self.assert_report(rebound.report("fee_pv", ORDER), growth=growth)
                    restored = bind(plan, ROWS)
                    self.assert_report(restored.report("fee_pv", ORDER))
                    self.assert_report(first)
                    self.assert_report(snapshot.report("fee_pv", ORDER))
                    self.assert_denied(lambda: bind(plan, {DERIVED: (100, 2, "fee")}),
                                       lambda: self.assert_report(snapshot.report("fee_pv", ORDER)),
                                       ValueError)

    def test_callback_closure_rebinding_and_failure(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        for variant in VARIANTS:
            for profile in (False, True):
                for contract in ("recursive", "report"):
                    with self.subTest(variant=variant, profile=profile, contract=contract):
                        model = make(variant)
                        try:
                            plan = prepare(model, contract, profile=profile)
                            needs_callback = variant == "F2" or (variant == "F1" and contract == "recursive")
                            if needs_callback:
                                source = "audit" if variant == "F1" else "balance"
                                chain = f"{source} -> adjust"
                                if contract == "report":
                                    chain = f"pv -> fee -> {chain}"
                                diagnostic = rf"(?:Base|Derived)\.{source} line [1-9]\d*.*{chain}"
                                with self.assertRaisesRegex(ValueError, diagnostic):
                                    prepare(model, contract, profile=profile, native=True)
                            else:
                                native = prepare(model, contract, profile=profile, native=True)
                                self.assertIsNone(native["callback"])
                        finally:
                            model.close()
                        calls = []

                        def adjust(value):
                            calls.append(value)
                            return value + 3

                        evidence = []
                        original = bind(plan, ROWS, callback=adjust, evidence=evidence)
                        name = "audit" if variant == "F1" and contract == "recursive" else "pv"
                        month = 2 if name == "audit" else 0

                        def evaluate(instance):
                            if contract == "report":
                                return instance.report("fee_pv", ORDER)[0]
                            return instance.cell(*DERIVED, name, month)

                        def expected(increment):
                            return expected_cell(DERIVED, name, month,
                                                 variant=variant, increment=increment)

                        expected_calls = ([102] if name == "audit" else [100]) if needs_callback else []

                        def check_projection(instance, *, cold=False):
                            calls.clear()
                            self.assert_amount(evaluate(instance), expected(3))
                            if cold:
                                self.assertEqual(calls, expected_calls)
                            else:
                                self.assertIn(calls, [[], expected_calls])

                        if contract == "report":
                            for requests, error in (
                                ([DERIVED, ("Missing", 9)], ValueError),
                                ([DERIVED, ("Derived", 7, "fee")], ValueError),
                                ([DERIVED, UNBOUND], KeyError),
                            ):
                                calls.clear()
                                evidence.clear()
                                rows = {**ROWS, DERIVED_ZERO: (100, 2)}
                                trial = bind(plan, rows, callback=adjust, evidence=evidence)
                                with self.assertRaises(error):
                                    trial.report("fee_pv", requests)
                                self.assertEqual(calls, [])
                                self.assertEqual(evidence, [])
                                check_projection(trial, cold=True)
                        check_projection(original, cold=True)
                        if not needs_callback:
                            continue

                        with self.assertRaisesRegex(ValueError, "unbound Python callback"):
                            bind(plan, ROWS)

                        def fail(value):
                            raise RuntimeError("callback interrupted calculation")

                        failed_evidence = []
                        failed = bind(plan, ROWS, callback=fail, evidence=failed_evidence)
                        with self.assertRaisesRegex(RuntimeError, "callback interrupted calculation"):
                            evaluate(failed)
                        self.assertEqual(failed_evidence, [])
                        check_projection(original)
                        rebound = bind(plan, ROWS, callback=lambda value: value + 5)
                        self.assert_amount(evaluate(rebound), expected(5))
                        if contract == "recursive":
                            self.assert_amount(rebound.cell(*BASE, "pv", 0),
                                               expected_cell(BASE, "pv", 0))
                        else:
                            self.assert_report(rebound.report("fee_pv", ORDER), variant=variant,
                                               increment=5)
                        check_projection(original)

    def test_callback_is_confined_to_derived_key_seven(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        def unavailable(value):
            raise RuntimeError("callback invoked for Base key 7")

        for variant in ("F1", "F2"):
            for profile in (False, True):
                with self.subTest(variant=variant, profile=profile):
                    model = make(variant)
                    try:
                        recursive = prepare(model, "recursive", profile=profile)
                        report = prepare(model, "report", profile=profile)

                        def live_cell(receiver, key, name, *args):
                            return model.spaces[receiver][key].cells[name](*args)

                        self.assert_all_cells(live_cell, [BASE_SEVEN], variant=variant)
                    finally:
                        model.close()
                    rows = {BASE_SEVEN: (100, 2)}
                    instance = bind(recursive, rows, callback=unavailable)
                    self.assert_all_cells(instance.cell, [BASE_SEVEN], variant=variant)
                    batch = bind(report, rows, callback=unavailable)
                    self.assert_report(batch.report("fee_pv", [BASE_SEVEN]), [BASE_SEVEN],
                                       variant=variant)

    def test_report_retry_after_later_row_callback_failure(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        for profile in (False, True):
            with self.subTest(profile=profile):
                model = make("F2")
                try:
                    plan = prepare(model, "report", profile=profile)
                finally:
                    model.close()
                prior = bind(plan, ROWS, callback=lambda value: value + 3)
                previous = prior.report("fee_pv", ORDER)
                calls = []
                evidence = []

                def adjust_after_retry(value):
                    calls.append(value)
                    if len(calls) == 1:
                        raise RuntimeError("later row failed")
                    return value + 5

                order = [BASE, DERIVED]
                retryable = bind(plan, ROWS, callback=adjust_after_retry, evidence=evidence)
                with self.assertRaisesRegex(RuntimeError, "later row failed"):
                    retryable.report("fee_pv", order)
                self.assertTrue(evidence)
                self.assertTrue(all((event[1], event[2]) == BASE for event in evidence))
                self.assertEqual(calls, [100])
                self.assert_report(previous, variant="F2")
                self.assert_report(retryable.report("fee_pv", order), order, variant="F2", increment=5)
                self.assertEqual(calls, [100, 100])
                self.assert_report(prior.report("fee_pv", ORDER), variant="F2")

    def test_inactive_opening_callback(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        calls = []

        def unavailable(value):
            calls.append(value)
            raise RuntimeError("opening was demanded")

        for profile in (False, True):
            with self.subTest(profile=profile):
                model = make("F2")
                try:
                    recursive = prepare(model, "recursive", profile=profile)
                    reports = {schedule: prepare(model, "report", profile=profile, schedule=schedule)
                               for schedule in ("ordinary", "forward", "reverse")}
                finally:
                    model.close()

                snapshot = bind(recursive, ROWS, callback=unavailable)
                self.assert_amount(snapshot.cell(*DERIVED, "rate"), expected_cell(DERIVED, "rate"))
                self.assertEqual(snapshot.cell(*DERIVED, "pv", 2), 0.0)
                self.assertEqual(calls, [])
                for schedule, plan in reports.items():
                    with self.subTest(schedule=schedule):
                        events = []
                        empty = bind(plan, {DERIVED: (100, 0)}, callback=unavailable,
                                     evidence=events)
                        self.assertEqual(empty.report("fee_pv", [DERIVED]), (0.0,))
                        self.assertEqual(calls, [])
                        self.assertFalse(any(event[3] in ("balance", "fee") for event in events))

    def test_invalid_schedule_coordinates(self):
        from m1.fixture import make
        from m1.planner import prepare
        from m1.runtime import bind

        for profile in (False, True):
            with self.subTest(profile=profile):
                model = make()
                try:
                    valid_plan = prepare(model, "report", profile=profile)
                    model.spec["report"]["forward"].append("fee")
                    with self.assertRaisesRegex(ValueError, "invalid scheduled region"):
                        prepare(model, "report", profile=profile)
                    model.spec["report"]["forward"] = ["fee", "balance"]
                    events = []
                    with self.assertRaisesRegex(ValueError, "scheduled coordinate read before completion"):
                        wrong_order = bind(prepare(model, "report", profile=profile), ROWS,
                                           evidence=events)
                        wrong_order.report("fee_pv", ORDER)
                finally:
                    model.close()
                self.assertFalse(any(event[3] == "fee" for event in events))
                self.assert_report(bind(valid_plan, ROWS).report("fee_pv", ORDER))

    def test_ordinary_export_denies_cell_overwrites(self):
        from m1.fixture import make

        with tempfile.TemporaryDirectory() as temp:
            model = make()
            try:
                del model.Base.adjust  # F0 needs no callback in the standalone export.
                model.export(Path(temp) / "stock")
            finally:
                model.close()
            child = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", ISOLATED,
                 str(Path(__file__).resolve()), temp, "F0", "stock", "0"],
                cwd=temp, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)

    def test_isolated_exports_after_closing_live_model(self):
        from m1.fixture import make
        from m1.planner import export, prepare

        for variant in VARIANTS:
            for profile in (False, True):
                for contract in ("recursive", "report"):
                    with self.subTest(variant=variant, profile=profile, contract=contract):
                        with tempfile.TemporaryDirectory() as temp:
                            folder = Path(temp) / "package"
                            model = make(variant)
                            try:
                                plan = prepare(model, contract, profile=profile)
                                export(plan, folder)
                            finally:
                                model.close()
                            relocated = folder.rename(Path(temp) / "relocated")
                            child = subprocess.run(
                                [sys.executable, "-I", "-S", "-B", "-c", ISOLATED,
                                 str(Path(__file__).resolve()), str(relocated), variant, contract,
                                 str(int(profile))],
                                cwd=temp, capture_output=True, text=True, timeout=30,
                            )
                            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)


if __name__ == "__main__":
    unittest.main()
