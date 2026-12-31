"""Exercise both prepared contracts through standalone artifact imports."""

from importlib.util import module_from_spec, spec_from_file_location
from inspect import getsource
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest

from .portable import export
from .program import bind_row, resolve


def load(path):
    module_name = path.name.split(".")[0]
    spec = spec_from_file_location(module_name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Portable(unittest.TestCase):
    def setUp(self):
        import modelx as mx

        model = mx.new_model()
        self.addCleanup(model.close)
        item = model.new_space("Item")
        self.item = item
        for name, (arg, formula) in {
            "active": ("t", "t > 0"),
            "amount": ("t", "12.0 / t"),
            "fee": ("x: float", "x * 0.25"),
            "charge": ("t", "fee(36.0 / amount(t))"),
            "conditional": ("t", "charge(t) if t >= 2 else 0"),
            "audit": ("t", "(t - 5) // 2"),
            "duration": ("tau", "tau + 1.0"),
        }.items():
            item.new_cells(name, formula=f"def {name}({arg}):\n    return {formula}\n")
        item.new_cells("net", formula=(
            "def net(t):\n    if not active(t):\n        return 0.0\n    return 10 - charge(t)\n"
        ))
        self.program = resolve(
            item, ("net", "conditional", "audit", "duration"), axis={"t": "int", "tau": "float"},
            cell_types=dict(net="float", charge="float", conditional="float", fee="float",
                            audit="int", duration="float"),
            input_types=dict(active="bool", amount="float"),
        )
        # Standalone delivery uses literal input columns without a live reader.
        inputs = {item["name"]: item["symbol"] for item in self.program["inputs"]}
        self.rows = [
            dict(program_identity=self.program["program_identity"], keys={"t": t, "tau": 0.25},
                 values={inputs["Item.active"]: t > 0, inputs["Item.amount"]: amount})
            for t, amount in ((0, 0.0), (2, 6.0))
        ]
        self.domains = {"t": (0, 2, 3), "tau": (0.25, 0.75)}

    def check_values(self, direct_path, report_path):
        direct, report = load(direct_path), load(report_path)
        bound = direct.bind(self.rows)
        keys = self.rows[1]["keys"]
        self.assertEqual(bound.cache_info(), (0, 0))
        for _ in range(2):
            self.assertEqual(bound.cell("Item.net", keys), 8.5)
        self.assertEqual(bound.cache_info(), (1, 1))
        self.assertEqual(bound.cell("Item.audit", keys), -2)
        self.assertEqual(bound.cell("Item.duration", keys), 1.25)
        self.assertEqual(bound.cell("Item.net", self.rows[0]["keys"]), 0.0)
        inactive = bound.cell("Item.conditional", self.rows[0]["keys"])
        self.assertIs(type(inactive), float)
        self.assertEqual(inactive, 0.0)
        self.assertEqual(bound.cell("Item.conditional", keys), 1.5)
        for t in (-1, 1, 4, 2.0, True):
            with self.assertRaises(ValueError):
                bound.cell("Item.net", dict(keys, t=t))
        with self.assertRaises(KeyError):
            bound.cell("Item.net", dict(keys, t=3))
        with self.assertRaises(ValueError):
            bound.cell("Item.duration", dict(keys, tau=0.5))
        with self.assertRaises(ValueError):
            bound.cell("Item.duration", dict(keys, tau=Fraction(2**54 + 1, 2**56)))
        with self.assertRaises(KeyError):
            bound.cell("Item.fee", keys)
        for coordinate in self.rows:
            with self.assertRaises(KeyError):
                bound.cell("Item.charge", coordinate["keys"])
        with self.assertRaises(ValueError):
            direct.bind([self.rows[1]] * 2)
        fresh_rows = [dict(self.rows[1], values=dict(self.rows[1]["values"]))]
        amount = next(item["symbol"] for item in self.program["inputs"] if item["name"] == "Item.amount")
        fresh_rows[0]["values"][amount] = 4.5
        fresh = direct.bind(fresh_rows)
        fresh_rows[0]["values"][amount] = 0.0
        self.assertEqual(fresh.cell("Item.net", keys), 8.0)
        self.assertEqual(bound.cell("Item.net", keys), 8.5)
        wrong_program = dict(self.rows[1], program_identity="stale")
        with self.assertRaisesRegex(ValueError, "identity"):
            direct.bind([wrong_program])
        self.assertFalse(hasattr(direct, "report"))
        for _ in range(2):
            self.assertFalse(hasattr(report, "bind"))
            self.assertFalse(hasattr(report, "cell"))
            with self.assertRaises(KeyError):
                report.report("Item.audit", self.rows)
            self.assertEqual(report.report("net", self.rows), ((0.0,), (8.5,)))
            self.assertEqual(report.report("amounts", self.rows), ((0.0, -3), (8.5, -2)))
            self.assertEqual(report.report("conditional", self.rows), ((0.0,), (1.5,)))
            with self.assertRaises(ZeroDivisionError):
                bad = [dict(self.rows[1], values=dict(self.rows[1]["values"], **{amount: 0.0}))]
                report.report("amounts", bad)
            with self.assertRaisesRegex(ValueError, "identity"):
                report.report("amounts", [wrong_program])

    def check_delivery(self, folder, cython):
        direct_path = export(self.program, folder, self.domains, contract="recursive", cython=cython)
        report_path = export(self.program, folder, self.domains, contract="report", cython=cython,
                             reports={"amounts": ("Item.net", "Item.audit"), "net": ("Item.net",),
                                      "conditional": ("Item.conditional",)})
        with self.assertRaises(ValueError):
            export(self.program, folder, self.domains, contract="report",
                   reports={"private": ("Item.charge",)})
        script = f"""
from importlib.util import module_from_spec, spec_from_file_location
from fractions import Fraction
from pathlib import Path
import sys
import unittest

{getsource(load)}
{dedent(getsource(self.check_values))}
test = unittest.TestCase()
test.rows, test.program = {self.rows!r}, {self.program!r}
check_values(test, Path({str(direct_path)!r}), Path({str(report_path)!r}))
assert not any(name.partition('.')[0] in ('modelx', 'm1', 'Cython') for name in sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script], cwd=folder, check=True)

    def test_prepared_python(self):
        with tempfile.TemporaryDirectory() as folder:
            self.check_delivery(Path(folder), False)

    def test_report_uses_its_local_guard(self):
        self.item.new_cells("forward", formula=(
            "def forward(t):\n    at = t\n    if at < 1:\n"
            "        return 0\n    return audit(t)\n"
        ))
        program = resolve(self.item, ("forward",), axis={"t": "int"},
                          cell_types={"forward": "int", "audit": "int"}, input_types={})
        rows = [bind_row(program, self.item, {"t": t}) for t in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            report = load(export(program, folder, {"t": range(3)}, contract="report",
                                 reports={"forward": ("Item.forward",)}))
            self.assertEqual(report.report("forward", rows), ((0,), (-2,), (-2,)))

    def test_raw_input_cannot_alias_default_and_explicit_keys(self):
        self.item.new_cells("units", formula="def units(t=5):\n    return 3 * t")
        self.item.new_cells("total", formula="def total(t):\n    return units() + units(t)")
        program = resolve(self.item, ("total",), axis={"t": "int"},
                          cell_types={"total": "int"}, input_types={"units": "int"})
        row = bind_row(program, self.item, {"t": 1})
        raw = dict(program_identity=row["program_identity"], keys=row["keys"],
                   values={program["inputs"][0]["symbol"]: 3})
        with tempfile.TemporaryDirectory() as folder:
            direct = load(export(program, folder, {"t": range(2)}, contract="recursive"))
            self.assertEqual(direct.bind([row]).cell("Item.total", row["keys"]), 18)
            with self.assertRaisesRegex(ValueError, "inconsistent key shapes"):
                direct.bind([raw]).cell("Item.total", row["keys"])

    @unittest.skipUnless(os.getenv("MX_PORTABLE_CYTHON"), "set MX_PORTABLE_CYTHON to build extensions")
    def test_prepared_cython(self):
        with tempfile.TemporaryDirectory() as folder:
            self.check_delivery(Path(folder), True)


if __name__ == "__main__":
    unittest.main()
