"""Execute scoped boundary reads through both prepared contracts."""

import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from .numeric import pack
from .portable import export
from .program import bind_row, resolve
from .test_numeric import bind, library
from .test_portable import load


ROOTS = ("pair", "safe", "left_first", "right_first", "finite")
MONTHS = tuple(range(4))
REPORTS = {name: (f"Sample.{name}",) for name in ROOTS}


def fixture(model):
    receiver = model.new_space("Sample")
    receiver.scale = 8.0
    receiver.channel = 4
    formulas = {
        "units": ("def units(at, kind):\n    if at >= 4 or kind != 4:\n"
                  "        raise IndexError('no input at that key')\n    return 3.0 * at"),
        "denominator": "def denominator(at):\n    return 0.0 if at == 1 else 1.0",
        "fixed": "def fixed():\n    at = 2\n    return units(at, channel)",
        "pair": "def pair(index):\n    return units(index, channel) - fixed()",
        "safe": ("def safe(index):\n    active = index >= 2\n"
                 "    return pair(index) if active else 10.0"),
        "left_first": ("def left_first(index):\n"
                       "    return 0.0 * (1.0 / denominator(index)) + units(index + 3, channel)"),
        "right_first": ("def right_first(index):\n"
                        "    return units(index + 3, channel) + 0.0 * (1.0 / denominator(index))"),
        "finite": "def finite(index):\n    return min(scale * 1e308, 2.0)",
    }
    for name, formula in formulas.items():
        receiver.new_cells(name, formula=formula)
    program = resolve(receiver, ROOTS, axis={"index": "int"},
                      cell_types=dict.fromkeys((*ROOTS, "fixed"), "float"),
                      input_types={"units": "float", "denominator": "float"})
    return receiver, program


def live_rows(receiver, program, events):
    names = {item["symbol"]: item["name"] for item in program["inputs"]}
    sites = {read["id"]: names[read["producer"]] for cell in program["cells"]
             for read in cell["occurrences"] if read["kind"] == "input"}
    rows = []
    for index in MONTHS:
        row = bind_row(program, receiver, {"index": index})

        def observed(site, *args, reader=row["read_input"]):
            events.append((sites[site], args))
            return reader(site, *args)

        rows.append(dict(row, read_input=observed))
    return rows


def check_portable(direct_path, report_path):
    import modelx as mx

    check = unittest.TestCase()
    model = mx.new_model()
    try:
        receiver, program = fixture(model)
        events = []
        rows = live_rows(receiver, program, events)
        direct, report = load(Path(direct_path)), load(Path(report_path))
        bound = direct.bind(rows)
        one = rows[1]["keys"]
        check.assertEqual(bound.cell("Sample.safe", one), 10.0)
        check.assertEqual(events, [])
        check.assertEqual(bound.cell("Sample.pair", one), -3.0)
        check.assertEqual(events, [("Sample.units", (1, 4)), ("Sample.units", (2, 4))])
        with check.assertRaises(KeyError):
            bound.cell("Sample.fixed", one)
        with check.assertRaises(ValueError):
            bound.cell("Sample.pair", {"index": 4})
        for root, exception, message, demand in (
            ("left_first", ZeroDivisionError, "zero", ("Sample.denominator", (1,))),
            ("right_first", Exception, "no input at that key", ("Sample.units", (4, 4))),
        ):
            events.clear()
            with check.assertRaisesRegex(exception, message):
                bound.cell(f"Sample.{root}", one)
            check.assertEqual(events, [demand])
            with check.assertRaisesRegex(exception, message):
                report.report(root, rows)
            check.assertEqual(events[-1], demand)
        check.assertEqual(bound.cell("Sample.left_first", rows[0]["keys"]), 9.0)
        check.assertEqual(bound.cell("Sample.finite", one), 2.0)
        check.assertEqual(report.report("pair", rows), ((-6.0,), (-3.0,), (0.0,), (3.0,)))
        check.assertFalse(hasattr(report, "bind"))
        with check.assertRaises(KeyError):
            report.report("Sample.fixed", rows)
        check.assertEqual(report.report("safe", rows), ((10.0,), (10.0,), (0.0,), (3.0,)))
        check.assertEqual(report.report("finite", rows), ((2.0,),) * 4)
    finally:
        model.close()


class Occurrences(unittest.TestCase):
    def setUp(self):
        import modelx as mx

        model = mx.new_model()
        self.addCleanup(model.close)
        self.receiver, self.program = fixture(model)

    def check_ports(self, cython):
        with tempfile.TemporaryDirectory() as folder:
            keys = {"index": MONTHS}
            direct = export(self.program, folder, keys, contract="recursive", cython=cython)
            report = export(self.program, folder, keys, contract="report", cython=cython,
                            reports=REPORTS)
            if cython:
                script = ("from m1.test_occurrences import check_portable\n"
                          f"check_portable({str(direct)!r}, {str(report)!r})")
                subprocess.run([sys.executable, "-B", "-c", script], check=True)
            else:
                check_portable(direct, report)

    def test_python(self):
        self.check_ports(False)

    @unittest.skipUnless(os.getenv("MX_PORTABLE_CYTHON"), "set MX_PORTABLE_CYTHON to build extensions")
    def test_cython(self):
        self.check_ports(True)

    @unittest.skipUnless(shutil.which("cl" if os.name == "nt" else "c++"), "requires a C++17 compiler")
    def test_cpp(self):
        outputs = tuple(members[0] for members in REPORTS.values())
        with tempfile.TemporaryDirectory() as folder:
            dense, dm = library(folder, "dense", resolved=self.program)
            report, rm = library(folder, "scheduled", outputs=outputs, resolved=self.program)
            refs = {item["symbol"]: {"Sample.scale": 8.0, "Sample.channel": 4}[item["name"]]
                    for item in self.program["refs"]}
            source = {item["name"]: item["symbol"] for item in self.program["inputs"]}
            events = []
            with self.assertRaisesRegex(ValueError, "materialized input"):
                pack(dm, live_rows(self.receiver, self.program, events))
            self.assertEqual(events, [])
            rows = [
                dict(program_identity=self.program["program_identity"], keys={"index": index},
                     values={**refs, source["Sample.units"]: 3.0 * index,
                             source["Sample.denominator"]: 0.0 if index == 1 else 1.0},
                     input_keys={source["Sample.units"]: 4})
                for index in MONTHS
            ]
            dr, rr, wrong = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
            try:
                self.assertEqual(bind(dense, *pack(dm, rows), dr), 0)
                self.assertEqual(bind(report, *pack(rm, rows), rr), 0)
                for name, key, status, expected in (
                    ("safe", 1, 0, 10.0), ("pair", 1, 0, -3.0), ("pair", 3, 0, 3.0),
                    ("left_first", 1, 2, 99.0), ("right_first", 1, 1, 99.0),
                    ("left_first", 0, 0, 9.0), ("finite", 1, 0, 2.0),
                ):
                    out = ct.c_double(99.0)
                    slot = dm["cells"].index(f"Sample.{name}")
                    self.assertEqual(dense.mxn_v1_cell(dr, slot, key, ct.byref(out)), status)
                    self.assertEqual(out.value, expected)
                self.assertNotIn("Sample.fixed", dm["cells"])
                self.assertFalse(hasattr(report, "mxn_v1_cell"))
                extent = len(MONTHS) * len(outputs)
                out = (ct.c_double * extent)(*([99.0] * extent))
                for selection, status in (("left_first", 2), ("right_first", 1)):
                    mask = 1 << ROOTS.index(selection)
                    self.assertEqual(report.mxn_v1_project(rr, out, extent, mask), status)
                    self.assertEqual(list(out), [99.0] * extent)
                self.assertEqual(report.mxn_v1_project(rr, out, extent, 1 << len(outputs)), 1)
                self.assertEqual(report.mxn_v1_project(rr, out, extent, 1 | 2 | 16), 0)
                self.assertEqual(list(out)[::len(outputs)], [-6.0, -3.0, 0.0, 3.0])
                self.assertEqual(list(out)[1::len(outputs)], [10.0, 10.0, 0.0, 3.0])
                self.assertEqual(list(out)[4::len(outputs)], [2.0] * 4)
                wrong_keys = [dict(row, input_keys={source["Sample.units"]: 5}) for row in rows]
                with self.assertRaisesRegex(ValueError, "missing fixed input selector"):
                    pack(dm, [dict(row, input_keys={}) for row in rows])
                with self.assertRaisesRegex(ValueError, "inconsistent fixed input selector"):
                    pack(dm, [rows[0], *wrong_keys[1:]])
                self.assertEqual(bind(dense, *pack(dm, wrong_keys), wrong), 0)
                value = ct.c_double(99.0)
                self.assertEqual(dense.mxn_v1_cell(wrong, ROOTS.index("safe"), 1, ct.byref(value)), 0)
                self.assertEqual(value.value, 10.0)
                self.assertEqual(dense.mxn_v1_cell(wrong, ROOTS.index("pair"), 1, ct.byref(value)), 1)
                self.assertEqual(value.value, 10.0)
            finally:
                dense.mxn_v1_close(dr)
                dense.mxn_v1_close(wrong)
                report.mxn_v1_close(rr)
                if os.name == "nt":
                    import _ctypes

                    _ctypes.FreeLibrary(dense._handle)
                    _ctypes.FreeLibrary(report._handle)
