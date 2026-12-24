# SPDX-License-Identifier: LGPL-3.0-only
"""Operation identity, receiver evaluation and guarded integer failures."""

from contextlib import closing
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython.loop_compiler.frontend import CompileError, Frontend
from modelx_cython.tests.test_generic_remediation import compile_report


def test_bound_operation_uses_target_partition_and_time(compile_report):
    with closing(mx.new_model()) as model:
        scenario = model.new_space("Scenario", formula="lambda s: None")
        scenario.new_cells("position", "def position(t=0): return (s+1)*(t+1)*(t+2)//2")
        book = model.new_space("Book")
        book.market, book.factory, book.scale = scenario, int, 1
        book.new_cells("receipts", """
def receipts(s, t):
    return scale * (market(1-s).position(2-t) + market(s).position())
""")
        prepared = compile_report(model, dict(
            axes={"s": 2, "t": 3},
            inputs={"scale": dict(source="Book.scale", type="i64", trial=True)},
            operations={"Scenario.position": dict(source="Book.factory", type="i64",
                                                  writes=["lots"], factory=True,
                                                  partition_by=["s"], axis="t")},
            outputs={"value": "Book.receipts", "holding": dict(cell="Scenario.position", at={"t": 1})},
        ), "PositionByScenario")
        calls = {}

        def factory(s):
            assert s not in calls
            dates = calls[s] = []
            total = 0

            def advance(t):
                nonlocal total
                dates.append(t)
                total += (s + 1) * (t + 1)
                return total

            return advance

        book.factory = factory
        report = prepared(model)
        for scale in (1, 2, 1):
            book.scale = scale
            calls.clear()
            result = report.run(trial={"scale": scale})
            expected = [[book.receipts(s, t) for t in range(3)] for s in range(2)]
            np.testing.assert_array_equal(result["value"], expected)
            np.testing.assert_array_equal(result["holding"], [3, 6])
            assert calls == {0: [0, 1, 2], 1: [0, 1, 2]}


def test_bound_ledger_demand_replays_only_the_required_prefix(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.factory = int
        book.new_cells("cash", "def cash(t): return (t+1)*(t+2)//2")
        book.new_cells("benefit", "def benefit(): return cash(3) - cash(1)")
        prepared = compile_report(model, dict(
            axes={"t": 12},
            operations={"cash": dict(source="Book.factory", type="i64", writes=["cash"],
                                     axis="t", factory=True)},
            outputs={"benefit": "Book.benefit"},
        ), "LedgerPrefix")
        dates = []

        def factory():
            total = 0

            def advance(t):
                nonlocal total
                dates.append(t)
                total += t + 1
                return total

            return advance

        book.factory = factory
        assert prepared(model).run()["benefit"] == book.benefit() == 7
        assert dates == [0, 1, 2, 3]


@pytest.mark.parametrize("expression,reason", [
    ("self.cash(self.date)", "runtime index"),
    ("self.cash(1) if self.date else 0", "runtime guard"),
    ("self.cash(4)", "leave its declared domain"),
])
def test_bound_ledger_rejects_unproven_effects(expression, reason):
    unit = SimpleNamespace(fqname="Report._mx_classes", source=f"""
class _c_Book:
    def _f_cash(self, t): return t
    def _f_benefit(self): return {expression}
""")
    with pytest.raises(CompileError, match=reason):
        Frontend([unit], dict(
            axes={"t": 4},
            inputs={"date": dict(source=1, type="i64", range=[0, 2])},
            operations={"cash": dict(source="Book.factory", type="i64", writes=["cash"],
                                     axis="t", factory=True)},
            outputs={"benefit": "Book.benefit"},
        ))


def test_bound_receivers_evaluate_on_the_selected_path(compile_report):
    with closing(mx.new_model()) as model:
        assumptions = model.new_space("Assumptions")
        assumptions.new_cells("fixed", "def fixed(): return 13")
        scenario = model.new_space("Scenario", formula="lambda s: None")
        scenario.new_cells("amount", "def amount(): return 10")
        scenario.rates, scenario.quote = [11], int
        scenario.fixed_ref = assumptions.fixed
        book = model.new_space("Book")
        book.market, book.mode = scenario, 0
        book.new_cells("cash", """
def cash(t):
    if mode == 1:
        return market(1//t).amount()
    if mode == 2:
        return market(1//t).rates[0]
    if mode == 3:
        return market(1//t).quote(12)
    if mode == 4:
        return market(1//t).fixed_ref()
    return 9
""")
        report = compile_report(model, dict(
            axes={"t": 2, "s": 2},
            inputs={"Scenario.amount": dict(source=10, type="i64"),
                    "Assumptions.fixed": dict(source=13, type="i64"),
                    "Scenario.rates": dict(source="Scenario.rates", type="i64", shape=[1]),
                    "mode": dict(source="Book.mode", type="i64", trial=True)},
            operations={"Scenario.quote": dict(source="Scenario.quote", type="i64")},
            outputs={"cash": "Book.cash"},
        ), "ReceiverArguments")(model)
        for mode in (1, 2, 3, 4):
            np.testing.assert_array_equal(report.run()["cash"], [9, 9])
            with pytest.raises(ZeroDivisionError):
                report.run(trial={"mode": mode})


def test_external_callback_uses_caller_timeline(compile_report):
    with closing(mx.new_model()) as model:
        scenario = model.new_space("Scenario", formula="lambda s: None")
        scenario.advance = int
        book = model.new_space("Book")
        book.market, book.advance = scenario, int
        book.new_cells("cash", "def cash(t): return advance(2-t)")
        book.new_cells("ambiguous", "def ambiguous(s, t): return market(1-s).advance(t)")
        declaration = dict(source="Book.advance", type="i64", writes=["cash"], axis="t", factory=True)
        with pytest.raises(CompileError, match="computed ItemSpace"):
            compile_report(model, dict(
                axes={"t": 3, "s": 2},
                operations={"Scenario.advance": dict(declaration, partition_by=["s"])},
                outputs={"value": "Book.ambiguous"},
            ), "ComputedReceiver")
        prepared = compile_report(model, dict(
            axes={"t": 3}, operations={"advance": declaration},
            outputs={"value": dict(cell="Book.cash", at={"t": 2})},
        ), "ExternalCallback")
        payloads = []

        def factory():
            def advance(payload):
                payloads.append(payload)
                return sum(payloads)

            return advance

        book.advance = factory
        assert prepared(model).run()["value"] == 3
        assert payloads == [2, 1, 0]


def test_skipped_checked_integer_overflows(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.base, book.mode = 2**62, 0
        book.new_cells("minimum", "def minimum(): return -9223372036854775808")
        book.new_cells("recognized", """
def recognized():
    return 1 if minimum() == -9223372036854775808 else 0
""")
        book.new_cells("product", "def product(): return base * 4")
        book.new_cells("intermediate", """
def intermediate():
    amount = base
    return (amount * 4) + 1.0
""")
        book.new_cells("addition", "def addition(): return base + base")
        book.new_cells("difference", "def difference(): return -base - (base + 1)")
        book.new_cells("benefit", """
def benefit():
    if mode == 1:
        return product()
    if mode == 2:
        return addition()
    if mode == 3:
        return difference()
    if mode == 4:
        return intermediate()
    return 123
""")
        report = compile_report(model, dict(
            inputs={"base": dict(source="Book.base", type="i64"),
                    "mode": dict(source="Book.mode", type="i64", trial=True)},
            outputs={"benefit": "Book.benefit", "minimum": "Book.minimum", "recognized": "Book.recognized"},
        ), "CheckedAmounts")(model)
        assert report.plan()["deferred"] == [
            "Book.addition", "Book.difference", "Book.intermediate", "Book.product"]
        result = report.run()
        assert result["minimum"].item() == book.minimum() == -(2**63)
        assert result["recognized"].item() == book.recognized() == 1
        for mode in (1, 2, 3, 4):
            assert report.run()["benefit"] == book.benefit() == 123
            with pytest.raises(OverflowError):
                report.run(trial={"mode": mode})


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1])
def test_unrepresentable_integer_literal_is_rejected(value):
    unit = SimpleNamespace(fqname="Report._mx_classes", source=f"""
class _c_Book:
    def _f_value(self): return {value}
""")
    with pytest.raises(CompileError, match="integer literal .* exceeds int64"):
        Frontend([unit], dict(outputs={"value": "Book.value"}))
