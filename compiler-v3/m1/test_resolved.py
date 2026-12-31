"""Check the resolved slice against independent requests on live modelx."""

import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from .program import bind_row, identity, inventory, prepare_binding, reseal, resolve


AXIS = {"t": "int", "tau": "float"}
ROOTS = ("expenses", "net_cf", "mva_ref_term_years")
CELLS = {"expenses": "float", "inflation_factor": "float", "net_cf": "float",
         "mva_ref_term_years": "int"}
INPUTS = dict.fromkeys(("pols_new_biz", "pols_if", "premiums", "withdrawals", "claims",
                       "commissions", "premium_taxes"), "float")
INPUTS.update(is_active="bool", guar_period="int")


def _prepare(receiver, cells=CELLS, inputs=INPUTS, roots=ROOTS):
    artifact = resolve(receiver, roots, axis=AXIS, cell_types=cells, input_types=inputs)
    return json.loads(json.dumps(artifact, allow_nan=False))


def _run(program, row, roots=None):
    if identity(program) != row["program_identity"]:
        raise ValueError("row program identity mismatch")
    namespace = {"ceil": math.ceil}

    def operation(site):
        if site["kind"] == "cell":
            return namespace[site["producer"]]
        if site["kind"] == "ref":
            return lambda: row["values"][site["producer"]]
        return lambda *args: row["read_input"](site["id"], *args)

    for cell in program["cells"]:
        namespace.update({site["id"]: operation(site) for site in cell["occurrences"]})
        params = ", ".join(item["name"] for item in cell["params"])
        body = "\n".join("    " + line for line in cell["body"].splitlines())
        exec(f"def {cell['symbol']}({params}):\n{body}", namespace)
    return {
        cell["name"]: namespace[cell["symbol"]](
            *(row["keys"][p["name"]] for p in cell["params"])
        )
        for cell in program["cells"] if cell["name"] in (program["roots"] if roots is None else roots)
    }


class _Observed:
    def __init__(self, name, cell, calls):
        self.name, self.cell, self.calls = name, cell, calls
        self.formula, self.is_cached = cell.formula, cell.is_cached

    def __call__(self, *args):
        self.calls.append((self.name, args))
        return self.cell(*args)

    def node(self, *args):
        return self.cell.node(*args)


def _observe(receiver, definition, calls):
    return SimpleNamespace(fullname=definition.fullname, model=definition.model,
                           _impl=receiver._impl, refs=receiver.refs, spaces=receiver.spaces, cells={
                               name: _Observed(name, cell, calls)
                               for name, cell in receiver.cells.items()
                           })


class Resolved(unittest.TestCase):
    def setUp(self):
        stock = Path(__file__).resolve().parents[3] / (
            "lifelib/lifelib/libraries/uslib/products/fixed_deferred_annuity/MYGA_US_SEC"
        )
        source = Path(os.environ.get("M1_MYGA_SOURCE", stock))
        if not source.is_dir():
            self.skipTest("requires the stock model at M1_MYGA_SOURCE or sibling lifelib checkout")
        try:
            import modelx as mx
        except ImportError:
            self.skipTest("requires modelx")
        self.model = mx.read_model(source)
        self.addCleanup(self.model.close)

    def test_inventory_and_bound_values(self):
        source = inventory(self.model)
        self.assertEqual(source["spaces"]["Projection"]["refs"]["data"]["name"], "Data")
        self.assertEqual(source["spaces"]["Projection"]["formula"]["params"][0]["name"], "idx")
        for name, space in source["spaces"].items():
            live = self.model.spaces[name]
            self.assertEqual(set(space["cells"]), set(live.cells))
        for space, cell in (("Data", "model_point_table"), ("Projection", "claims")):
            authored = self.model.spaces[space].cells[cell].formula
            resolved = source["spaces"][space]["cells"][cell]
            self.assertEqual(resolved["source"], authored.source)
            self.assertEqual(resolved["signature"], str(authored.signature))
        self.assertEqual(source["spaces"]["Projection"]["cells"]["expenses"]["reads"]["pols_if"],
                         "cell")
        compiled = _prepare(self.model.Projection[1])
        for idx, t, tau in ((1, 0, 1.25), (1, 12, -2.5), (2, 24, 9.75), (13, 14, 0.0)):
            receiver = self.model.Projection[idx]
            row = bind_row(compiled, receiver, {"t": t, "tau": tau})
            expected = {"Projection.expenses": receiver.expenses(t),
                        "Projection.net_cf": receiver.net_cf(t),
                        "Projection.mva_ref_term_years": receiver.mva_ref_term_years(tau)}
            self.assertEqual(_run(compiled, row), expected)

    def test_binding_skips_guarded_edges_and_generated_cells(self):
        receiver = self.model.Projection[13]
        compiled = _prepare(receiver, roots=("expenses",))
        calls = []
        proxy = _observe(receiver, self.model.Projection, calls)
        row = bind_row(compiled, proxy, {"t": 14, "tau": 1.25})
        self.assertEqual(calls, [])
        self.assertEqual(_run(compiled, row), {"Projection.expenses": 0.0})
        self.assertEqual(calls, [("is_active", (14,))])
        calls.clear()
        row = bind_row(compiled, proxy, {"t": 15, "tau": 1.25})
        self.assertEqual(calls, [])
        observed = _run(compiled, row)
        self.assertEqual(calls, [("is_active", (15,)), ("pols_new_biz", (15,)), ("pols_if", (15,))])
        self.assertEqual(len(receiver.expenses), 0)
        self.assertEqual(len(receiver.inflation_factor), 0)
        self.assertEqual(observed, {"Projection.expenses": receiver.expenses(15)})

    def test_edited_helper_and_stale_program(self):
        base = self.model.Projection
        tree = ast.parse(base.expenses.formula.source)
        statement = tree.body[0].body[-1]
        statement.value = ast.BinOp(left=statement.value, op=ast.Add(),
                                    right=ast.parse("fee_by_amount(pols_if(t))", mode="eval").body)
        base.new_cells("fee_by_amount", formula="def fee_by_amount(x: float) -> float:\n    return 0.1875 * x")
        base.expenses.formula = ast.unparse(tree)
        types = dict(CELLS, fee_by_amount="float")
        keys = {"t": 15, "tau": 1.25}
        first = _prepare(base[13], types)
        before = _run(first, bind_row(first, base[13], keys))
        base.fee_by_amount.formula = "def fee_by_amount(x: float) -> float:\n    return 0.25 * x"
        with self.assertRaisesRegex(ValueError, "source changed.*fee_by_amount"):
            bind_row(first, base[13], keys)
        second = _prepare(base[13], types)
        after = _run(second, bind_row(second, base[13], keys))
        increment = (0.25 - 0.1875) * base[13].pols_if(15)
        self.assertAlmostEqual(after["Projection.expenses"] - before["Projection.expenses"], increment)
        self.assertAlmostEqual(before["Projection.net_cf"] - after["Projection.net_cf"], increment)
        self.assertEqual(after["Projection.net_cf"], base[13].net_cf(15))

    def test_denied_slice_and_key_requests(self):
        receiver = self.model.Projection[1]
        inputs = {k: v for k, v in INPUTS.items() if k != "pols_if"}
        with self.assertRaisesRegex(ValueError, "unsupported call pols_if"):
            _prepare(receiver, inputs=inputs)
        with self.assertRaisesRegex(ValueError, "cannot be a generated Cell"):
            _prepare(receiver, inputs=dict(INPUTS, expenses="float"))
        compiled = _prepare(receiver)
        for keys in ({"t": True, "tau": 2.0}, {"t": 0, "tau": float("nan")}, {"t": 0}):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                bind_row(compiled, receiver, keys)
        self.model.Projection.expenses.formula = "def expenses(t):\n    return inflation_factor(t - 1)"
        with self.assertRaisesRegex(ValueError, "shifted key"):
            _prepare(self.model.Projection[1])

    def test_defaults_and_changed_intrinsic_binding(self):
        base = self.model.Projection
        probe = base.new_cells("resolve_probe", formula="def resolve_probe(t=12):\n    return 2 * t")
        signature = inventory(self.model)["spaces"]["Projection"]["cells"][probe.name]
        self.assertEqual(signature["params"][0]["default"], {"kind": "value", "value": 12})
        compiled = _prepare(base[1], dict(CELLS, resolve_probe="int"), roots=("resolve_probe",))
        self.assertEqual(compiled["cells"][0]["params"][0]["default"], 12)
        compiled = _prepare(base[1], roots=("mva_ref_term_years",))
        base.math = SimpleNamespace(ceil=lambda value: 3)
        with self.assertRaisesRegex(ValueError, "binding changed for intrinsic math.ceil"):
            bind_row(compiled, base[1], {"t": 0, "tau": 1.25})


class GuardDemand(unittest.TestCase):
    def setUp(self):
        try:
            import modelx as mx
        except ImportError:
            self.skipTest("requires modelx")
        self.model = mx.new_model()
        self.addCleanup(self.model.close)
        self.space = self.model.new_space("S")
        self.space.new_cells("P", formula="def P(t):\n    return 8.25 + t")
        self.space.new_cells("amount", formula=(
            "def amount(t):\n    if t == 1:\n        return 2.0\n    return P(t)"
        ))

    def compile(self):
        return resolve(self.space, ["amount"], axis={"t": "int"},
                       cell_types={"amount": "float"}, input_types={"P": "float"})

    def test_serialized_guard_edit_refreshes_demand_and_identity(self):
        program = self.compile()
        issued = prepare_binding(program)
        calls = []
        receiver = _observe(self.space, self.space, calls)
        old_row = issued(receiver, {"t": 1})
        self.assertEqual(calls, [])
        self.assertEqual(_run(program, old_row), {"S.amount": 2.0})

        changed = json.loads(json.dumps(program))
        body = changed["cells"][0]["body"]
        self.assertIn("if t == 1:", body)
        changed["cells"][0]["body"] = body.replace("if t == 1:", "if t == 0:")
        with self.assertRaisesRegex(ValueError, "program identity mismatch"):
            bind_row(changed, receiver, {"t": 1})
        self.assertEqual(calls, [])

        edited = reseal(changed)
        self.assertNotEqual(identity(program), identity(edited))
        self.assertEqual(program["cells"][0]["source"], edited["cells"][0]["source"])
        with self.assertRaisesRegex(ValueError, "row program identity mismatch"):
            _run(edited, old_row)
        new_row = prepare_binding(edited)(receiver, {"t": 1})
        self.assertEqual(new_row["program_identity"], identity(edited))
        self.assertEqual(calls, [])
        self.assertEqual(_run(edited, new_row), {"S.amount": 9.25})
        self.assertEqual(calls, [("P", (1,))])
        self.assertEqual(_run(program, issued(receiver, {"t": 1})), {"S.amount": 2.0})
        self.assertEqual(calls, [("P", (1,))])

    def test_reject_uncached_cell_and_preserve_assigned_local_guard(self):
        program = self.compile()
        self.space.P.is_cached = False
        with self.assertRaisesRegex(ValueError, "cached boundary Cell"):
            self.compile()
        with self.assertRaisesRegex(ValueError, "cached Cell"):
            bind_row(program, self.space, {"t": 1})
        cell = program["cells"][0]
        read = cell["occurrences"][0]["id"]
        cell["body"] = f"if stop:\n    return 2.0\nstop = t == 0\nreturn {read}(t)"
        with self.assertRaisesRegex(ValueError, "unknown or unassigned value stop"):
            reseal(program)
        cell["body"] = f"stop = t == 0\nif stop:\n    return 2.0\nreturn {read}(t)"
        edited = reseal(program)
        self.assertEqual(edited["cells"][0]["occurrences"][0]["guards"], [["stop", False]])
        self.space.P.is_cached = True
        self.assertEqual(_run(edited, bind_row(edited, self.space, {"t": 0})), {"S.amount": 2.0})
        self.assertEqual(_run(edited, bind_row(edited, self.space, {"t": 1})), {"S.amount": 9.25})

    def test_digest_cannot_authorize_stale_demand(self):
        program = self.compile()
        program.pop("program_identity")
        program["cells"][0]["occurrences"][0]["guards"] = []
        payload = json.dumps([list(program["axis"].items()), program], sort_keys=True,
                             allow_nan=False, separators=(",", ":")).encode("utf-8")
        program["program_identity"] = hashlib.sha256(payload).hexdigest()
        with self.assertRaisesRegex(ValueError, "inconsistent program demand metadata"):
            identity(program)

    def test_guard_and_arms_reuse_a_dominated_boundary_read(self):
        self.space.new_cells("active", formula="def active(t):\n    return t != 0")
        self.space.P.formula = (
            "def P(t):\n    if t == 0:\n        raise ArithmeticError('inactive')\n"
            "    return 0.5 + t / 8"
        )
        self.space.new_cells("scale", formula="def scale(x: float):\n    return 10.0 * x")
        self.space.amount.formula = (
            "def amount(t):\n    if not active(t):\n        return 0.0\n"
            "    if P(t) >= 0.6875:\n        return scale(P(t))\n"
            "    return scale(2.0 * P(t))"
        )
        program = resolve(self.space, ["amount"], axis={"t": "int"},
                          cell_types={"amount": "float", "scale": "float"},
                          input_types={"P": "float", "active": "bool"})
        bind = prepare_binding(program)
        for t, expected in ((0, 0.0), (1, 12.5), (2, 7.5)):
            with self.subTest(t=t):
                calls = []
                row = bind(_observe(self.space, self.space, calls), {"t": t})
                self.assertEqual(calls, [])
                self.assertEqual(_run(program, row), {"S.amount": expected})
                self.assertEqual(calls, [("active", (t,))] + ([("P", (t,))] if t else []))

        cell = program["cells"][-1]
        read = [site["id"] for site in cell["occurrences"] if site["kind"] == "input"][-1]
        cell["body"] = cell["body"].replace(f"{read}(t)", f"{read}({read}(t))")
        with self.assertRaisesRegex(ValueError, "repeated occurrence"):
            reseal(program)

    def test_conditional_expression_binds_only_the_selected_branch(self):
        self.space.new_cells("active", formula="def active(t):\n    return t != 1")
        self.space.new_cells("left", formula=(
            "def left(t):\n    if t != 3:\n        raise ArithmeticError('left')\n    return 9.25"
        ))
        self.space.new_cells("right", formula=(
            "def right(t):\n    if t != 2:\n        raise ArithmeticError('right')\n    return 3.75"
        ))
        self.space.new_cells("external", formula="def external(value):\n    return value")
        for uses_external in (False, True):
            expr = "left(t) if t >= 3 else right(t)"
            if uses_external:
                expr = f"external({expr})"
            self.space.amount.formula = (
                f"def amount(t):\n    if not active(t):\n        return 0.0\n    return {expr}"
            )
            program = resolve(self.space, ["amount"], axis={"t": "int"},
                              cell_types={"amount": "float"},
                              input_types=dict(active="bool", left="float", right="float",
                                               external="float"))
            bind = prepare_binding(program)
            for t, branch, expected in ((1, None, 0.0), (2, "right", 3.75), (3, "left", 9.25)):
                with self.subTest(uses_external=uses_external, t=t):
                    calls = []
                    row = bind(_observe(self.space, self.space, calls), {"t": t})
                    self.assertEqual(calls, [])
                    reads = [("active", (t,))]
                    if branch is not None:
                        reads.append((branch, (t,)))
                        if uses_external:
                            reads.append(("external", (expected,)))
                    self.assertEqual(_run(program, row), {"S.amount": expected})
                    self.assertEqual(calls, reads)

    def test_helper_local_scopes_separate_occurrences_and_actual_keys(self):
        self.space.P.formula = "def P(t):\n    return t * 3.0"
        self.space.new_cells("second", formula="def second():\n    t = 3\n    return P(t)")
        self.space.new_cells("first", formula=(
            "def first():\n    t = 2\n    return P(t) + P(t) if t == 2 else 0.0"
        ))
        self.space.new_cells("poison", formula="def poison():\n    raise ArithmeticError('poison')")
        self.space.new_cells("other", formula="def other(index):\n    return poison()")
        self.space.amount.formula = "def amount(index):\n    return first() + second()"
        program = resolve(self.space, ["amount", "other"], axis={"index": "int"},
                          cell_types=dict(amount="float", other="float", first="float", second="float"),
                          input_types=dict(P="float", poison="float"))
        cells = {cell["name"]: cell for cell in program["cells"]}
        first, second = cells["S.first"]["occurrences"], cells["S.second"]["occurrences"]
        self.assertEqual(len({site["id"] for site in (*first, *second)}), 3)
        self.assertEqual(len({site["producer"] for site in (*first, *second)}), 1)
        self.assertEqual([site["axes"] for site in (*first, *second)], [[None]] * 3)
        self.assertEqual([site["guards"] for site in first], [[["t == 2", True]]] * 2)
        self.assertEqual(cells["S.amount"]["params"][0]["axis"], "index")

        for index in (1, 3):
            calls = []
            row = bind_row(program, _observe(self.space, self.space, calls), {"index": index})
            self.assertEqual(calls, [])
            self.assertEqual(_run(program, row, ["S.amount"]), {"S.amount": 21.0})
            self.assertEqual(calls, [("P", (2,)), ("P", (3,))])

    def test_reject_shifted_generated_key_with_the_same_local_name(self):
        self.space.new_cells("rate", formula="def rate(t):\n    return 2.0 * t")
        self.space.new_cells("helper", formula="def helper():\n    t = 2\n    return rate(t)")
        self.space.amount.formula = "def amount(t):\n    return helper()"
        with self.assertRaisesRegex(ValueError, "unsupported shifted key"):
            resolve(self.space, ["amount"], axis={"t": "int"},
                    cell_types=dict(amount="float", helper="float", rate="float"), input_types={})

    def test_lazy_read_rejects_a_boundary_changed_after_binding(self):
        program = self.compile()
        row = bind_row(program, self.space, {"t": 2})
        self.space.P.formula = "def P(t):\n    return 9.25 + t"
        with self.assertRaisesRegex(ValueError, "source changed for S.P"):
            _run(program, row)

    def test_live_row_rebinds_after_a_raw_or_hidden_reference_changes(self):
        self.space.x = 2.0
        self.space.P.formula = "def P(t):\n    return x * t"
        self.space.new_cells("Q", formula="def Q(t):\n    return x * t")
        self.space.new_cells("warm", formula="def warm(t):\n    return P(t)")
        self.space.amount.formula = "def amount(t):\n    return x + P(t)"
        program = self.compile()
        row = bind_row(program, self.space, {"t": 1})
        self.space.x = 4.0
        with self.assertRaisesRegex(ValueError, "live receiver namespace changed"):
            _run(program, row)
        self.assertEqual(_run(program, bind_row(program, self.space, {"t": 1})), {"S.amount": 8.0})

        self.space.amount.formula = "def amount(t):\n    return P(t) + Q(t)"
        program = resolve(self.space, ["warm", "amount"], axis={"t": "int"},
                          cell_types=dict(warm="float", amount="float"),
                          input_types=dict(P="float", Q="float"))
        self.assertEqual(program["refs"], [])
        row = bind_row(program, self.space, {"t": 1})
        self.assertEqual(_run(program, row, ["S.warm"]), {"S.warm": 4.0})
        self.space.x = 8.0
        with self.assertRaisesRegex(ValueError, "live receiver namespace changed"):
            _run(program, row, ["S.amount"])
        fresh = bind_row(program, self.space, {"t": 1})
        self.assertEqual(_run(program, fresh, ["S.amount"]), {"S.amount": 16.0})

    def test_live_row_detects_invalidated_reads_from_another_space(self):
        other = self.model.new_space("Other")
        other.x = 2.0
        other.new_cells("value", formula="def value(t):\n    return x * t")
        self.space.other = other
        self.space.P.formula = "def P(t):\n    return other.value(t)"
        self.space.new_cells("Q", formula="def Q(t):\n    return other.value(t)")
        self.space.new_cells("warm", formula="def warm(t):\n    return P(t)")
        self.space.amount.formula = "def amount(t):\n    return Q(t) + warm(t)"
        program = resolve(self.space, ["warm", "amount"], axis={"t": "int"},
                          cell_types=dict(warm="float", amount="float"),
                          input_types=dict(P="float", Q="float"))
        row = bind_row(program, self.space, {"t": 1})
        self.assertEqual(_run(program, row, ["S.warm"]), {"S.warm": 2.0})
        other.x = 4.0
        with self.assertRaisesRegex(ValueError, "live boundary value changed"):
            _run(program, row, ["S.amount"])
        fresh = bind_row(program, self.space, {"t": 1})
        self.assertEqual(_run(program, fresh, ["S.amount"]), {"S.amount": 8.0})

    def test_float_axis_rejects_key_that_rounds_to_a_different_value(self):
        self.space.amount.formula = "def amount(t):\n    return t"
        program = resolve(self.space, ["amount"], axis={"t": "float"},
                          cell_types={"amount": "float"}, input_types={})
        with self.assertRaisesRegex(ValueError, "row key cannot be represented exactly"):
            bind_row(program, self.space, {"t": Fraction(2**54 + 1, 2**56)})
        row = bind_row(program, self.space, {"t": Fraction(1, 4)})
        self.assertEqual(_run(program, row), {"S.amount": 0.25})

    def test_boundary_default_and_explicit_argument_share_the_live_key(self):
        self.space.P.formula = "def P(t=5):\n    return 3.0 * t"
        self.space.amount.formula = "def amount(t):\n    return P() + P(t)"
        program = self.compile()
        for t, expected, demands in ((1, 18.0, [(), (1,)]), (5, 30.0, [()])):
            with self.subTest(t=t):
                calls = []
                row = bind_row(program, _observe(self.space, self.space, calls), {"t": t})
                self.assertEqual(_run(program, row), {"S.amount": expected})
                self.assertEqual(calls, [("P", args) for args in demands])

    def test_reject_early_local_read_and_intrinsic_none_shadow(self):
        self.space.x = 8.0
        self.space.amount.formula = "def amount(t):\n    a = x\n    x = 2.0\n    return a + x"
        with self.assertRaisesRegex(ValueError, "unassigned local x"):
            self.compile()

        self.space.amount.formula = "def amount(t):\n    return min(t, 2.0)"
        program = self.compile()
        self.assertEqual(_run(program, bind_row(program, self.space, {"t": 1})), {"S.amount": 1})
        self.space.min = None
        with self.assertRaisesRegex(ValueError, "binding changed for intrinsic min"):
            bind_row(program, self.space, {"t": 1})
        with self.assertRaisesRegex(ValueError, "unsupported call min"):
            self.compile()

    def test_intrinsic_shadow_by_a_child_space(self):
        self.space.amount.formula = "def amount(t):\n    return min(t, 2.0)"
        program = self.compile()
        self.space.new_space("min")
        with self.assertRaisesRegex(ValueError, "binding changed for intrinsic min"):
            bind_row(program, self.space, {"t": 1})
        with self.assertRaisesRegex(ValueError, "unsupported call min"):
            self.compile()

    def test_intrinsic_shadow_by_a_model_reference(self):
        self.space.amount.formula = "def amount(t):\n    return min(t, 2.0)"
        program = self.compile()
        self.model.min = None
        with self.assertRaisesRegex(ValueError, "binding changed for intrinsic min"):
            bind_row(program, self.space, {"t": 1})
        with self.assertRaisesRegex(ValueError, "unsupported call min"):
            self.compile()


if __name__ == "__main__":
    unittest.main()
