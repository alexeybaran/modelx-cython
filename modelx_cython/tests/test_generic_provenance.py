# SPDX-License-Identifier: LGPL-3.0-only
"""Regression cases for scalar provenance, trial identity and branch joins."""

from contextlib import closing
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython.loop_compiler.frontend import CompileError, Frontend
from modelx_cython.loop_compiler.runtime import bind_value, check_live_inputs, operation_value
from modelx_cython.loop_compiler.scheduling import schedule
from modelx_cython.tests.test_generic_remediation import compile_report


def test_predicate_values_and_forwarded_identifier(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.account = np.array([10., 10., 0.])
        book.premium = np.array([1., 0., 0.])
        book.keys = np.array([2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64)
        book.callback = float
        book.floor = 0.
        for name, calculation in {
            "adjusted": "account[t] + 1.0",
            "covered": "adjusted(t) > 1.0",
            "extended": "premium[t] > floor",
            "cashflow": "(covered(t) + extended(t)) * 100.0",
            "direct": "((account[t] > 0.0) + (premium[t] > floor)) * 100.0",
            "count": "(int(covered(t)) + int(extended(t))) * 100.0",
            "with_callback": "(covered(t) + (callback(t) > floor)) * 100.0",
            "reserve": "0.0 if t == 3 else cashflow(t) + reserve(t+1)",
            "policy_id": "keys[t]",
            "reported_id": "keys[t]",
            "forwarded": "policy_id(t)",
            "allocation": "400.0 if local_id(t) % 2 else 0.0",
        }.items():
            book.new_cells(name, f"def {name}(t): return {calculation}")
        book.new_cells("local_id", """
def local_id(t):
    key = forwarded(t)
    key += 0
    if t:
        key += 1
        key -= 1
    return key
""")
        outputs = ["cashflow", "direct", "count", "with_callback", "allocation", "local_id", "reported_id"]
        prepared = compile_report(model, dict(
            axes={"t": 3}, domains={"Book.reserve": {"t": 4}},
            inputs={"account": dict(source="Book.account", shape=[3]),
                    "premium": dict(source="Book.premium", shape=[3]),
                    "floor": dict(source="Book.floor", trial=True),
                    "keys": dict(source="Book.keys", type="i64", shape=[3])},
            operations={"callback": dict(source="Book.callback", type="f64")},
            outputs={**{key: "Book." + key for key in outputs}, "pv": dict(cell="Book.reserve", at={"t": 0})},
        ), "PredicatePV")
        book.callback = lambda t: book.premium[t]
        report = prepared(model)
        assert report.plan()["result_types"]["Book.forwarded"] == "i64"
        assert report.plan()["result_types"]["Book.local_id"] == "i64"
        assert "Book.covered" in report.plan()["object_cells"]
        # Arithmetic after forwarding must preserve the array's scalar type
        # (including narrow unsigned types after rebind). An independent
        # identifier-only projection still gets native signed slots.
        assert "Book.policy_id" in report.plan()["object_cells"]
        assert "Book.reported_id" not in report.plan()["object_cells"]
        assert set(report.plan()["trial_reads"]) == {"floor"}

        def check():
            for floor in (0., 1., 0.):
                book.floor = floor
                values = report.run(trial={"floor": floor})
                for name in outputs:
                    oracle = [book.cells[name](t) for t in range(3)]
                    np.testing.assert_array_equal(values[name], oracle, err_msg=name)
                assert values["pv"] == book.reserve(0)
                assert values["local_id"].dtype == np.dtype("int64")

        check()
        assert report.run()["pv"] == 200.
        book.account = book.account.tolist()
        book.premium = book.premium.tolist()
        report.rebind()
        check()
        assert report.run()["pv"] == 300.
        book.cashflow[1] = 135.
        with pytest.raises(ValueError, match="live point input"):
            report.rebind()
        assert book.cashflow(1) == 135.
        assert report.run()["pv"] == 300.
        book.cashflow.clear_at(1)
        book.account = np.array(book.account, dtype=np.float32)
        with pytest.raises(TypeError, match="float32"):
            report.rebind()
        assert report.run()["pv"] == 300.


def unit(body):
    return SimpleNamespace(fqname="Projection._mx_classes", source="class _c_Book:\n" + body)


def test_sequential_guard_count_is_linear():
    n = 24
    source = "    def _f_benefit(self, t):\n        value = 0.0\n"
    for i in range(n):
        source += f"        if self.shocks[t, {i}] > 0.0:\n            value += {i}.0\n"
    source += "        return value\n"
    graph = Frontend([unit(source)], dict(
        axes={"t": 12}, inputs={"shocks": dict(source="Book.shocks", shape=[12, n])},
        outputs={"benefit": "Book.benefit"},
    ))
    assert len(graph.cells["Book.benefit"].native) <= 3*n + 2
    assert len(graph.accesses) == n
    assert graph.accesses[0]["binding"] == "shocks"
    assert graph.accesses[0]["expression"] == "self.shocks[t, 0]"
    assert not graph.accesses[0]["envelope"]
    assert not graph.object_cells


def test_partial_local_cannot_be_resolved_as_report_input():
    formulas = unit("""
    def _f_payment(self, t):
        if self.allow:
            cash = 100.
        return cash
""")
    opts = dict(axes={"t": 1}, inputs={"allow": dict(source=True, type="bool"), "cash": dict(source=17.)},
                outputs={"payment": "Book.payment"})
    with pytest.raises(CompileError, match="Local 'cash' may be unassigned"):
        Frontend([formulas], opts)


def test_joined_index_proof_and_runtime_exit(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.skip = True
        book.new_cells("price", "def price(t): return 1.0 + t")
        book.new_cells("cost", """
def cost(t):
    if t == 0:
        date = t
    else:
        date = t - 1
    value = price(date)
    if skip:
        if t == 0:
            return value
    value += ratio(t)
    return value
""")
        book.new_cells("ratio", "def ratio(t): return 100.0 / t")
        report = compile_report(model, dict(
            axes={"t": 5}, inputs={"skip": dict(type="bool", source="Book.skip", trial=True)},
            outputs={"cost": "Book.cost"},
        ), "BranchJoin")(model)
        assert report.plan()["deferred"] == ["Book.ratio"]
        np.testing.assert_array_equal(report.run()["cost"], [book.cost(t) for t in range(5)])
        with pytest.raises(ZeroDivisionError):
            report.run(trial={"skip": False})
        np.testing.assert_array_equal(report.run()["cost"], [book.cost(t) for t in range(5)])


@pytest.mark.parametrize("parameter", ["valuation", "calendar"])
def test_parameter_cannot_shadow_a_trial(parameter):
    spec = dict(
        parameters={parameter: "Book.valuation"},
        inputs={"Book.valuation": dict(source="Book.valuation", type="i64", trial=True)},
        outputs={"pv": "Book.pv"})
    with pytest.raises(CompileError, match="integer parameter"):
        Frontend([unit("    def _f_pv(self): return 100.0 - 20.0 * self.valuation")], spec)


def test_trial_only_affects_unselected_month():
    spec = dict(
        axes={"t": 2}, inputs={"shift": dict(source="Book.shift", trial=True)},
        outputs={"pv": dict(cell="Book.pv", at={"t": 0})})
    graph = Frontend([unit("    def _f_pv(self, t): return self.shift if t else 100.0")], spec)
    with pytest.raises(CompileError, match="Trial input 'shift' has no reads"):
        schedule(graph)


def test_timing_literal_proves_the_valid_domain():
    formulas = unit("""
    def _f_amount(self, t): return self.value(t, self.OPENING)
    def _f_value(self, t, when):
        if when == 1:
            return t + 50.
        return t + 100.
""")
    options = dict(axes={"t": 3, "when": 2}, outputs={"value": "Book.amount"})
    graph = Frontend([formulas], dict(options, parameters={"OPENING": 1}))
    assert len(graph.accesses) == 1
    assert schedule(graph)["control"]
    with pytest.raises(CompileError, match="declared domain"):
        Frontend([formulas], dict(options, parameters={"OPENING": 2}))
    with pytest.raises(CompileError, match="declared domain"):
        Frontend([formulas], dict(options, parameters={"OPENING": "Book.OPENING"}))


def test_live_overrides_in_nested_itemspaces_do_not_create_items():
    with closing(mx.new_model()) as model:
        book = model.new_space("Book", formula="lambda p: None")
        reserve = book.new_space("Valuation", formula="lambda m: None")
        reserve.new_cells("discount", "def discount(t, s): return t + s")
        reserve.new_cells("opening", "def opening(): return 100.")
        point = book[5].Valuation[2]
        point.discount(1, 0)
        names = ["Book.Valuation.discount", "Book.Valuation.opening"]
        check_live_inputs(model, names)
        point.opening[()] = 150.
        with pytest.raises(ValueError, match="opening.*live point input"):
            check_live_inputs(model, names)
        point.discount[1, 0] = 15.
        with pytest.raises(ValueError, match="discount.*live point input"):
            check_live_inputs(model, names)
        assert tuple(book.itemspaces) == (5,)
        assert tuple(book[5].Valuation.itemspaces) == (2,)


def test_narrow_numeric_inputs_require_explicit_conversion():
    with pytest.raises(TypeError, match="i64"):
        bind_value([100000001, 1.], "gates", (2,), "float64")
    with pytest.raises(TypeError, match="i64"):
        operation_value(100000001, "strike", "f64")
    value = np.float32(.1)
    with pytest.raises(TypeError, match="float32"):
        bind_value(value, "strike", (), "float64")
    with pytest.raises(TypeError, match="float32"):
        operation_value(value, "quote", "f64")
    with pytest.raises(OverflowError):
        operation_value(2**53 + 1, "identifier", "f64")
    assert bind_value(float(value), "strike", (), "float64")[0] == float(value)
