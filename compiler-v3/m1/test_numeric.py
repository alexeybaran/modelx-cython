import ctypes as ct
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from .numeric import generate, pack
from .program import reseal, resolve


def program(*, roots=("net", "expense", "rate", "off_report"), overrides=None):
    import modelx as mx

    model = mx.new_model()
    try:
        receiver = model.new_space("P")
        receiver.math = math
        formulas = {
            "active": "def active(t):\n    return bool(t)",
            "denominator": "def denominator(t):\n    return 4.0 * t",
            "size": "def size(t):\n    return 2.0",
            "cap": "def cap():\n    return 5",
            "premium": "def premium(t):\n    return 10.0",
            "rate": "def rate(t):\n    return 12.0 / denominator(t)",
            "fee": "def fee(x: float):\n    return x * 0.25 if x > 0.0 else 1.0 / x",
            "expense": ("def expense(t):\n    if t < 0:\n        return 0.0\n"
                        "    return 0 if not active(t) else rate(t) + fee(size(t))"),
            "net": "def net(t):\n    return premium(t) - expense(t)",
            "off_report": "def off_report(tau):\n    return min(cap(), int(math.ceil(tau)))",
        }
        formulas.update(overrides or {})
        for name, formula in formulas.items():
            receiver.new_cells(name, formula=formula)
        return resolve(
            receiver, roots, axis={"t": "int", "tau": "float"},
            cell_types=dict(net="float", expense="float", rate="float", fee="float", off_report="int"),
            input_types=dict(active="bool", denominator="float", size="float", cap="int", premium="float"),
        )
    finally:
        model.close()


def rows(source=None):
    source = source or program()
    values = dict(active=lambda t: bool(t), denominator=lambda t: 4.0 * t,
                  size=lambda t: 2.0, cap=lambda t: 5, premium=lambda t: 10.0)
    return [
        dict(program_identity=source["program_identity"], keys={"t": t},
             values={item["symbol"]: values[item["name"].split(".")[-1]](t)
                     for item in source["inputs"]})
        for t in range(2)
    ]


def library(folder, mode, *, outputs=("P.expense", "P.net"), resolved=None):
    from sys import platform

    source, manifest = generate(resolved or program(), mode,
                                outputs=outputs if mode == "scheduled" else ())
    folder = Path(folder)
    (folder / f"{mode}.cpp").write_text(source, encoding="utf-8")
    if platform == "win32":
        dll = folder / f"{mode}.dll"
        command = ["cl", "/nologo", "/LD", "/std:c++17", "/EHsc", "/fp:strict", "/W4", "/WX",
                   f"{mode}.cpp", f"/Fe:{dll}"]
    else:
        dll = folder / f"{mode}.so"
        command = ["c++", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-Wall", "-Wextra",
                   "-Werror", f"{mode}.cpp", "-o", dll]
    built = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if built.returncode:
        raise AssertionError(built.stdout.decode(errors="replace"))
    native = ct.CDLL(str(dll))
    ptr, num, short, size = ct.c_void_p, ct.c_double, ct.c_uint32, ct.c_uint64
    native.mxn_v1_bind.argtypes = [short, ct.POINTER(num), short, ct.POINTER(num), size,
                                  ct.POINTER(ptr)]
    native.mxn_v1_close.argtypes = [ptr]
    native.mxn_v1_close.restype = None
    if mode == "dense":
        native.mxn_v1_cell.argtypes = [ptr, short, num, ct.POINTER(num)]
    else:
        native.mxn_v1_project.argtypes = [ptr, ct.POINTER(num), size, size]
    return native, manifest


def bind(native, months, tau, values, out):
    return native.mxn_v1_bind(months, (ct.c_double * len(tau))(*tau), len(tau),
                              (ct.c_double * len(values))(*values), len(values), ct.byref(out))


class NumericTest(unittest.TestCase):
    def test_private_dependency_is_not_a_bound_root(self):
        source = program(roots=("expense",))
        _, manifest = generate(source, "dense")
        self.assertEqual(manifest["cells"], ["P.expense"])
        with self.assertRaisesRegex(ValueError, "scheduled outputs"):
            generate(source, "scheduled", outputs=("P.rate",))

    def test_rejects_shift_and_impure_private_helper(self):
        with self.assertRaisesRegex(ValueError, "unsupported shifted key"):
            program(overrides={"net": "def net(t):\n    return expense(t + 1)"})
        with self.assertRaisesRegex(ValueError, "must be pure"):
            generate(program(overrides={"fee": "def fee(x: float):\n    return x * cap()"}), "dense")

    def test_bound_layout_checks(self):
        source = program()
        _, manifest = generate(source, "dense")
        with self.assertRaisesRegex(ValueError, "contiguous"):
            pack(manifest, rows()[::-1], tau=(1.5, 2.5))
        with self.assertRaisesRegex(ValueError, "invalid finite tau axis"):
            pack(manifest, rows(), tau=(1.5, 1.5))
        different = rows(source)
        cap = next(item["symbol"] for item in source["inputs"] if item["name"] == "P.cap")
        different[1]["values"][cap] = 6
        with self.assertRaisesRegex(ValueError, "inconsistent scalar"):
            pack(manifest, different, tau=(1.5, 2.5))

    def test_binding_identity_changes_with_boundary_argument(self):
        source = program()
        _, original = generate(source, "dense")
        rate = next(cell for cell in source["cells"] if cell["name"] == "P.rate")
        rate["body"] = rate["body"].replace("(t)", "(t - 1)")
        with self.assertRaisesRegex(ValueError, "program identity mismatch"):
            generate(source, "dense")
        _, changed = generate(reseal(source), "dense")
        self.assertNotEqual(original["binding_identity"], changed["binding_identity"])
        with self.assertRaisesRegex(ValueError, "row program identity"):
            pack(changed, rows(), tau=(1.5, 2.5))

    @unittest.skipUnless(shutil.which("cl" if os.name == "nt" else "c++"), "requires a C++17 compiler")
    def test_compiled_modes_and_guarded_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            dense, dm = library(folder, "dense")
            scheduled, sm = library(folder, "scheduled")
            self.assertEqual(sm["schedule"]["order"], ["cell_2", "cell_1", "cell_0"])
            self.assertEqual(sm["schedule"]["scheduler"], "isl")
            self.assertFalse(hasattr(scheduled, "mxn_v1_cell"))
            self.assertFalse(hasattr(dense, "mxn_v1_project"))
            self.assertNotIn("P.fee", dm["cells"])
            drow, srow = ct.c_void_p(), ct.c_void_p()
            month_count, tau, dvalues = pack(dm, rows(), tau=(2.5, 1.5))
            _, _, svalues = pack(sm, rows())
            try:
                self.assertEqual(bind(dense, month_count, tau, dvalues, drow), 0)
                self.assertEqual(bind(scheduled, month_count, (), svalues, srow), 0)
                self.assertEqual(bind(dense, month_count, (2.5, 2.5), dvalues, drow), 1)
                result = (ct.c_double * 4)(99, 99, 99, 99)
                self.assertEqual(scheduled.mxn_v1_project(srow, result, 3, 3), 1)
                self.assertEqual(list(result), [99] * 4)
                self.assertEqual(scheduled.mxn_v1_project(srow, result, 4, 3), 0)
                self.assertEqual(list(result), [0.0, 10.0, 3.5, 6.5])
                for name, key, expected in (("P.expense", 0, 0), ("P.net", 0, 10),
                                            ("P.expense", 1, 3.5), ("P.net", 1, 6.5),
                                            ("P.off_report", 1.5, 2), ("P.off_report", 2.5, 3)):
                    out = ct.c_double(-77)
                    for _ in range(2):
                        self.assertEqual(dense.mxn_v1_cell(drow, dm["cells"].index(name), key,
                                                           ct.byref(out)), 0)
                        self.assertEqual(out.value, expected)
                out = ct.c_double(-77)
                for name, key, status in (("P.off_report", 2, 1), ("P.expense", 2, 1),
                                          ("P.expense", 0.5, 1), ("P.expense", -1, 1),
                                          ("P.expense", float("nan"), 1), ("P.rate", 0, 2)):
                    self.assertEqual(dense.mxn_v1_cell(drow, dm["cells"].index(name), key,
                                                       ct.byref(out)), status)
                    self.assertEqual(out.value, -77)
                self.assertFalse(hasattr(scheduled, "mxn_v1_cell"))
            finally:
                dense.mxn_v1_close(drow)
                scheduled.mxn_v1_close(srow)
                if os.name == "nt":
                    import _ctypes
                    _ctypes.FreeLibrary(dense._handle)
                    _ctypes.FreeLibrary(scheduled._handle)

    @unittest.skipUnless(shutil.which("cl" if os.name == "nt" else "c++"), "requires a C++17 compiler")
    def test_unrequested_fault_does_not_block_a_report(self):
        with tempfile.TemporaryDirectory() as folder:
            scheduled, manifest = library(folder, "scheduled", outputs=("P.expense", "P.rate"))
            handle = ct.c_void_p()
            try:
                self.assertEqual(bind(scheduled, *pack(manifest, rows()), handle), 0)
                result = (ct.c_double * 4)(99, 99, 99, 99)
                self.assertEqual(scheduled.mxn_v1_project(handle, result, 4, 1), 0)
                self.assertEqual(list(result), [0.0, 99, 3.5, 99])
                self.assertEqual(scheduled.mxn_v1_project(handle, result, 4, 3), 2)
                self.assertEqual(scheduled.mxn_v1_project(handle, result, 4, 4), 1)
                self.assertEqual(list(result), [0.0, 99, 3.5, 99])
            finally:
                scheduled.mxn_v1_close(handle)
                if os.name == "nt":
                    import _ctypes
                    _ctypes.FreeLibrary(scheduled._handle)
