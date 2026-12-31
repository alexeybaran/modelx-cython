"""Independent active and inactive arithmetic fault controls for native CPU code."""

import ctypes as ct
import gc
from pathlib import Path
import tempfile
import unittest

from m1.cpp import emit
from m1.cpu_build import DLL_SUFFIX, WINDOWS, build_library
from m1.cy_binding import _open_library
from m1.fixture import make
from m1.planner import prepare
from m1.test_cpp import _call


class ArithmeticFaults(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        if WINDOWS:
            self.addCleanup(gc.collect)
        self.output = Path(temporary.name)
        self.model = make()
        self.addCleanup(self.model.close)

    def _build(self, contract, schedule="ordinary"):
        plan = prepare(self.model, contract, native=True, schedule=schedule)
        source = emit(plan, self.output / schedule, binding=True)
        library = source.with_name("libmx" + DLL_SUFFIX)
        build_library(source, library)
        image = _open_library(library)
        args = (ct.c_char_p, ct.c_int64, ct.c_double, ct.c_uint32, ct.c_double, ct.c_char_p)
        if contract == "recursive":
            query = image["mx_cell_v1"]
            args += (ct.c_int32,)
        else:
            query = image["mx_report_v1"]
        query.restype = ct.c_int
        query.argtypes = (*args, ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint32))
        return query

    def test_fault_order_and_inactive_guard(self):
        self.model.Base.audit.formula = "lambda t: 5.0 if t == H else (1.0 / (1.0 / (t - t))) + fee(t - 1)"
        self.model.Derived.audit.formula = "lambda t: 5.0 if t == H else fee(t - 1) + (1.0 / (1.0 / (t - t)))"
        cell = self._build("recursive")
        sentinel = (-42, (29, 30, 31, 32))
        self.assertEqual(_call(cell, b"Base", 7, 100, 2, 0, b"audit", 0), (4, *sentinel))
        self.assertEqual(_call(cell, b"Derived", 7, 100, 2, 0, b"audit", 0), (2, *sentinel))
        for receiver in (b"Base", b"Derived"):
            self.assertEqual(_call(cell, receiver, 7, 100, 2, 0, b"audit", 2), (0, 5, (1, 0, 0, 0)))

    def test_scheduled_masked_division(self):
        self.model.Derived.pv.formula = (
            "lambda t: 0.0 if t == H else (1.0 / (1.0 / (t - t))) + (fee(t + 1) + pv(t + 1)) / 1.002"
        )
        for schedule in ("ordinary", "forward", "reverse"):
            with self.subTest(schedule=schedule):
                report = self._build("report", schedule)
                self.assertEqual(_call(report, b"Derived", 7, 100, 2, 0, b"fee_pv"), (4, -42, (29, 30, 31, 32)))
                self.assertEqual(_call(report, b"Derived", 7, 100, 0, 0, b"fee_pv")[:2], (0, 0))


if __name__ == "__main__":
    unittest.main()
