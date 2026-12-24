# SPDX-License-Identifier: LGPL-3.0-only
"""Compare storage choices, live bindings and operation selection with modelx."""

from contextlib import closing
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython.loop_compiler.frontend import CompileError, Frontend
from modelx_cython.tests.test_generic_remediation import compile_report


@pytest.mark.parametrize("storage", ["full", "compact"])
def test_integer_decisions_and_owned_snapshots(compile_report, storage):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.np, book.shock = np, 3.
        for name, formula in {
            "reserve": "(100000001 + t)**2",
            "snapshot": "np.array([9007199254740993+t, 1, 2, 3, 4, 5, 6, 7])",
            "identifier": "snapshot(t)[0]",
            "payment": "100. if reserve(t) % 2 + identifier(t) % 2 == 2 else 0.",
            "mark": "shock * snapshot(t)[2]",
        }.items():
            book.new_cells(name, f"def {name}(t): return {formula}")
        outputs = {k: "Book." + k for k in ("reserve", "identifier", "payment", "mark")}
        opts = dict(axes={"t": 20}, inputs={"shock": dict(source="Book.shock", trial=True)},
                    outputs=outputs, storage=storage, check_slots=True)
        if storage == "compact":
            opts["workspace_budget_bytes"] = 1024
        report = compile_report(model, opts, "Snapshot" + storage)(model)
        plan = report.plan()
        for shock in (3., -2., 3.):
            book.shock = shock
            results = report.run(trial={"shock": shock})
            for key in outputs:
                np.testing.assert_array_equal(results[key], [book.cells[key](t) for t in range(20)])
            for key in ("reserve", "identifier"):
                assert results[key].dtype == np.int64
                assert plan["result_types"]["Book." + key] == "i64"
        stats = report.memory_stats()
        assert stats["workspace_bytes"] == plan["layouts"][plan["selected_layout"]]["workspace_upper_bytes"]
        if storage == "full":
            assert "Book.snapshot" in plan["trial_retained"]
            assert stats["workspace_bytes"] >= 20 * (book.snapshot(0).nbytes + len(outputs) * 8)
            assert stats["cached_output_bytes"] == 20 * 3 * 8
        else:
            assert plan["trial_cache"] == "recompute"
            assert not plan["trial_retained"] and not stats["cached_output_bytes"]
            assert book.snapshot(0).nbytes <= stats["workspace_bytes"] <= 1024
            explicit = compile_report(model, dict(opts, trial_cache="retain"), "RetainedSnapshot")
            with pytest.raises(MemoryError, match="workspace_budget_bytes=1024"):
                explicit(model)


def test_unproven_power_stays_boxed_until_publication(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.exponent = 1
        book.new_cells("key", "def key(t): return (100000001+t)**(t-t+2)")
        book.new_cells("pay", "def pay(t): return 50. if key(t) % 2 else 0.")
        book.new_cells("amount", "def amount(t): return (100000001+t)**exponent")
        report = compile_report(model, dict(
            axes={"t": 3}, inputs={"exponent": dict(source="Book.exponent", type="i64", trial=True)},
            outputs={"pay": "Book.pay", "value": "Book.amount"}), "UnknownPower")(model)
        assert "Book.key" in report.plan()["object_cells"]
        np.testing.assert_array_equal(report.run()["pay"], [book.pay(t) for t in range(3)])
        with pytest.raises(OverflowError, match="Book.amount.*i64"):
            report.run(trial={"exponent": 2})
        np.testing.assert_array_equal(report.run()["value"], [book.amount(t) for t in range(3)])


def test_result_inference_ignores_guards_outside_the_selected_domain():
    source = """
class _c_Book:
    def _f_vector(self, t):
        return self.table

    def _f_payment(self, t):
        if False:
            if self.vector(t)[0]:
                return 0.0
        return 100.0
"""
    options = dict(axes={"t": 3}, outputs={"value": "Book.payment"})
    def analyze(code):
        return Frontend([SimpleNamespace(fqname="Report._mx_classes", source=code)], options)
    assert set(analyze(source).cells) == {"Book.payment"}
    with pytest.raises(CompileError, match="fixed record"):
        analyze(source.replace("if False:", "if True:"))


@pytest.mark.parametrize("name", ["Book.balanc", "balanc"])
def test_misspelled_transaction_is_rejected_at_staging(name):
    unit = SimpleNamespace(fqname="Report._mx_classes", source="""
class _c_Book:
    def _f_balance(self, t): return 0.
    def _f_capital(self, t): return 100. - self.balance(t)
""")
    with pytest.raises(CompileError, match=f"{name}.*exported Cell or call"):
        Frontend([unit], dict(
            axes={"t": 3}, outputs={"capital": "Book.capital"},
            operations={name: dict(source="Book.factory", factory=True, writes=["cash"], axis="t")}))


def test_only_selected_operation_sites_bind_and_run(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.factory, book.charge, book.trade, book.quote = int, int, int, float
        book.new_cells("balance", "def balance(t): return 0.")
        book.new_cells("history", "def history(t): return trade(t)")
        book.new_cells("net", "def net(t): return (charge(t) if not t else 0.) + quote(t)")
        muted = dict(source="Book.factory", factory=True)
        cls = compile_report(model, dict(
            axes={"t": 3}, outputs={"value": dict(cell="Book.net", at={"t": 1})},
            operations={"Book.balance": dict(muted, writes=["cash"], axis="t"),
                        "trade": dict(muted, writes=["lots"], axis="t"),
                        "charge": muted, "quote": dict(source="Book.quote")}), "OperationSelection")
        book.factory = lambda: pytest.fail("unselected factory ran")
        report = cls(model)
        assert report.run()["value"] == book.net(1)
        sites = report.plan()["operation_sites"]
        assert sites["Book.balance"] == sites["trade"] == sites["charge"] == []
        assert [site["cell"] for site in sites["quote"]] == ["Book.net"]


def test_live_space_signature_covers_only_reachable_spaces(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        market = model.new_space("Scenario", formula="lambda s=0: None")
        other = model.new_space("Other", formula="lambda s=0: None")
        market.new_cells("pay", "def pay(t): return (s+1)*(t+1)*10")
        book.market = market
        book.new_cells("amount", "def amount(t): return market().pay(t)")
        cls = compile_report(model, dict(
            axes={"t": 2, "s": 2}, outputs={"value": "Book.amount"}), "ScenarioDefault")
        report = cls(model)
        assert set(report.plan()["space_signatures"]) == {"Book", "Scenario"}
        other.formula = "lambda s=1: None"
        report.rebind()
        assert not market.itemspaces
        for params in ("s=1", "s=False", "renamed=0", "s"):
            market.formula = f"lambda {params}: None"
            with pytest.raises(ValueError, match="Scenario.*Space parameters or defaults"):
                report.rebind()
            assert not market.itemspaces
            np.testing.assert_array_equal(report.run()["value"], [10, 20])


def test_replaced_cell_default_is_part_of_the_live_contract(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.factory = int
        book.new_cells("balance", "def balance(t=0): return 25*t")
        book.new_cells("capital", "def capital(): return 100. - balance()")
        cls = compile_report(model, dict(
            axes={"t": 3}, outputs={"value": "Book.capital"},
            operations={"Book.balance": dict(source="Book.factory", factory=True, type="i64",
                                               writes=["cash"], axis="t")}), "LedgerDefault")
        book.factory = lambda: lambda t: 25 * t
        report = cls(model)
        assert report.run()["value"] == book.capital() == 100.
        book.balance.formula = "def balance(t=1): return 25*t"
        assert book.capital() == 75.
        with pytest.raises(ValueError, match="Book.balance.*Regenerate"):
            report.rebind()
        assert report.run()["value"] == 100.


@pytest.mark.parametrize("storage,slots", [("full", 100), ("compact", 1)])
def test_owned_record_fields_count_against_budget(compile_report, storage, slots):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.source = tuple
        book.new_cells("trade", "def trade(t): return (t,)*256")
        book.new_cells("price", "def price(t): return trade(t)[0]")
        cls = compile_report(model, dict(
            axes={"t": 100}, outputs={"price": "Book.price"}, storage=storage,
            operations={"Book.trade": dict(source="Book.source", fields=["i64"] * 256)},
            workspace_budget_bytes=2000), "TradeRecord" + storage)
        required = (257 * np.dtype(object).itemsize + 8) * slots
        with pytest.raises(MemoryError, match=f"needs {required} bytes"):
            cls(model)


def test_absolute_value_of_python_and_numpy_booleans(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.flags = np.array([True, True])
        book.new_cells("increment", "def increment(t): return abs(t == 0)")
        book.new_cells("event", "def event(t): return abs(flags[t])")
        book.new_cells("capital", "def capital(t): return 100. if flags[t] + increment(t) >= 2 else 0.")
        book.new_cells("rider", "def rider(t): return 50. if flags[t] + event(t) >= 2 else 0.")
        report = compile_report(model, dict(
            axes={"t": 2}, inputs={"flags": dict(source="Book.flags", type="bool", shape=[2])},
            outputs={"capital": "Book.capital", "rider": "Book.rider"}), "BooleanAbs")(model)
        for flags in (book.flags, book.flags.tolist()):
            book.flags = flags
            report.rebind()
            for name, values in report.run().items():
                np.testing.assert_array_equal(values, [book.cells[name](t) for t in range(2)])


@pytest.mark.parametrize("expression", ["self.charge(self.duplicate(t)) + self.peek(t)",
                                        "self.peek(t) + self.charge(self.duplicate(t))"])
def test_whole_snapshot_cannot_escape_through_a_scalar_slot(expression):
    unit = SimpleNamespace(fqname="Report._mx_classes", source=f"""
class _c_Book:
    def _mx_assign_refs(self):
        self.np = _mx_sys.import_module('numpy')
    def _f_snapshot(self, t): return self.np.array([t, 1, 1])
    def _f_duplicate(self, t): return self.snapshot(t) + 1
    def _f_peek(self, t): return 1 if self.snapshot(t)[0] else 0
    def _f_capital(self, t): return {expression} + self.shock
""")
    with pytest.raises(CompileError, match=r"Book.duplicate:\d+: Book.snapshot requires a scalar projection"):
        Frontend([unit], dict(
            axes={"t": 100}, outputs={"capital": "Book.capital"},
            inputs={"shock": dict(source=0., trial=True)}, operations={"charge": dict(source="Book.charge")}))


@pytest.mark.parametrize("storage", ["compact", "full"])
def test_numeric_contract_precedes_arithmetic(compile_report, storage):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.base = 100000001
        book.new_cells("reserve", "lambda t: (base + t)**2")
        book.new_cells("payment", "lambda t: 100. if reserve(t) % 2 else 0.")
        book.new_cells("gate", "lambda t: 100. if base * base - 10000000200000000 else 0.")
        opts = dict(axes={"t": 3}, inputs={"base": "Book.base"}, storage=storage,
                    outputs={"payment": "Book.payment", "gate": "Book.gate"})
        prepared = compile_report(model, opts, "Floating" + storage)
        with pytest.raises(TypeError, match="Book.base.*i64"):
            prepared(model)
        book.base = float(book.base)
        floating = prepared(model)
        assert floating.run()["gate"][0] == book.gate(0) == 0.
        book.base = int(book.base)
        with pytest.raises(TypeError, match="Book.base.*i64"):
            floating.rebind()
        opts["inputs"]["base"] = dict(source="Book.base", type="i64")
        result = compile_report(model, opts, "Discrete" + storage)(model).run()
        assert book.gate(0) == 100.
        for key in opts["outputs"]:
            np.testing.assert_array_equal(result[key], [book.cells[key](t) for t in range(3)])
