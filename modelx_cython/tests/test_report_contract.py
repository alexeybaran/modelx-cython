# SPDX-License-Identifier: LGPL-3.0-only
"""Cross-boundary regression cases for the report contracts."""

from contextlib import closing
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pandas as pd
import pytest

from modelx_cython._numeric import monthly_array
from modelx_cython.config import TransSpec, cashflow_report
from modelx_cython.loop_compiler.frontend import CompileError, Frontend
from modelx_cython.loop_compiler.runtime import bind_value
from modelx_cython.tests.test_generic_remediation import compile_report


@pytest.mark.parametrize("error", [
    {"binding_versions": {"Book.edition()": "v2"}}, {"binding_versions": {"Book.edition": ""}},
    {"engine": "demand"}, {"row_key": "id"}, {"input_version": "version"},
    {"workspace_budget_byte": 0}, {"version": 2},
    {"outputs": {"cash": {"cell": "Book.cash", "aat": {"t": 0}}}},
    {"inputs": {"price": {"source": "Book.price", "trial": "yes"}}},
    {"operations": {"buy": {"source": "Book.buy", "writes": "cash"}}},
])
def test_invalid_declarations_never_reach_codegen(error):
    options = dict(kind="generic", axes={"t": 3}, outputs={"cash": "Book.cash"})
    options.update(error)
    with pytest.raises(ValueError):
        TransSpec(dict(prepared_loop=dict(planner=options)))
    with pytest.raises(CompileError):
        Frontend([], options)


def test_monthly_declarations_are_closed():
    with pytest.raises(ValueError, match="input_verison"):
        cashflow_report("Book.report", input_verison="vintage")
    with pytest.raises(ValueError, match="workspace_budget_byte"):
        TransSpec({"prepared_loop": {"space": "Book", "planner": {"workspace_budget_byte": 100}}})


@pytest.mark.parametrize("index", [[0, 0], [1, 2], [-1, 0], ["1", "0"], [True, False]])
def test_label_mapping_rejects_ambiguous_axes(index):
    column = pd.Series([150., 100.], index=index)
    for convert in (lambda: monthly_array(column, "premium"),
                    lambda: bind_value(column, "premium", (2,), "float64")):
        with pytest.raises(ValueError, match="premium"):
            convert()


def test_backward_reserve_uses_labels_and_checks_bound_code(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.amount = pd.Series([50., 100.], index=[1, 0])
        book.curve = pd.Series([.036, .024, .012, 0., .048], index=[3, 2, 1, 0, 4])
        book.term = [2, 5]
        book.new_cells("payment", "def payment(p,t): return amount[p] if t < term[p] else 0.")
        book.new_cells("reserve", """
def reserve(p,t):
    return (payment(p,t) + (0. if t == 4 else reserve(p,t+1))) / (1. + curve[t]/12.)
""")
        options = dict(axes={"p": 2, "t": 5}, inputs={
            "curve": dict(source="Book.curve", shape=[5]),
            "term": dict(source="Book.term", shape=[2], type="i64"),
            "amount": dict(source="Book.amount", shape=[2])}, outputs={"pv": "Book.reserve"})
        cls = compile_report(model, options, "LabelledReserve")
        expected = [[book.reserve(p,t) for t in range(5)] for p in range(2)]
        report = cls(model)
        for source in (book.amount, book.amount.sort_index()):
            book.amount = source
            report.rebind()
            np.testing.assert_array_equal(report.run()["pv"], expected)
        book.amount = pd.Series([100., 50.], index=[0, 0])
        with pytest.raises(ValueError, match="amount"):
            report.rebind()
        np.testing.assert_array_equal(report.run()["pv"], expected)
        book.amount = pd.Series([100., 50.])
        book.payment.formula = "def payment(p,t): return 2*amount[p] if t < term[p] else 0."
        with pytest.raises(ValueError, match="Regenerate"):
            report.rebind()
        with pytest.raises(ValueError, match="Regenerate"):
            cls(model)


def test_projected_absolute_alias_preserves_receiver(compile_report):
    with closing(mx.new_model()) as model:
        a = model.new_space("Assumptions")
        a.new_cells("snapshot", "def snapshot(t=0): return (100. + t, 99.)")
        s = model.new_space("Scenario", formula="lambda s: None")
        s.alias = a.snapshot
        b = model.new_space("Book")
        b.market, b.advance, b.mode = s, int, 0
        b.edition = "curves-v1"
        b.new_cells("cash", "def cash(t): return market(advance(t)).alias(t)[0]")
        b.new_cells("pv", "def pv(t): return market(1//t).alias()[0] if mode else 7")
        cls = compile_report(model, dict(
            axes={"t": 3, "s": 3}, binding_versions={"Book.edition": "curves-v1"},
            inputs={"mode": dict(source="Book.mode", type="i64", trial=True)},
            operations={"advance": dict(source="Book.advance", type="i64", axis="t",
                                        writes=["ledger"], factory=True)},
            outputs={"pv": "Book.pv", "cash": "Book.cash"}), "AliasFields")
        calls = []
        b.advance = lambda: lambda t: calls.append(t) or t
        r = cls(model)
        np.testing.assert_array_equal(r.run()["cash"], [100., 101., 102.])
        assert calls == [0, 1, 2]
        assert [c["evaluated_prefix"] for c in r.plan()["calls"]] == [1, 1]
        with pytest.raises(ZeroDivisionError):
            r.run(trial={"mode": 1})
        assert r.plan()["reference_targets"]["Scenario.alias"] == "Assumptions.snapshot"
        b.edition = "curves-v2"
        with pytest.raises(ValueError, match="binding version"):
            r.rebind()
        b.edition = "curves-v1"
        s.alias = b.cash
        with pytest.raises(ValueError, match="live reference"):
            r.rebind()
        np.testing.assert_array_equal(r.run()["cash"], [100., 101., 102.])


def test_transaction_records_and_batched_prices(compile_report):
    with closing(mx.new_model()) as model:
        b = model.new_space("Book")
        b.N = 8
        b.price_source = b.factory = int
        b.new_cells("quotes", "def quotes(t): return [100. + p + t for p in range(N)]")
        b.new_cells("ledger", "def ledger(t): return (100. - t, t)")
        b.new_cells("asset", "def asset(t,p): return quotes(t)[p] + ledger(t)[0]")
        b.new_cells("lots", "def lots(t): return ledger(t)[1]")
        options = dict(axes={"t": 4, "p": "N"}, parameters={"N": "Book.N"},
                       constraints=["N > 0", "N <= 128"],
                       operations={"Book.ledger": dict(source="Book.factory", fields=["f64", "i64"],
                                                       factory=True, axis="t", writes=["cash", "lots"]),
                                   "Book.quotes": dict(source="Book.price_source", batch="N")},
                       outputs={"asset": "Book.asset", "lots": "Book.lots"})
        cls = compile_report(model, options, "BatchedQuotes")
        calls, events = [], []
        scratch = np.empty(b.N)

        def quotes(t):
            calls.append(t)
            scratch[:] = np.arange(b.N) + t + 100.
            return scratch

        def factory():
            events.append([])
            def step(t):
                events[-1].append(t)
                return 100. - t, t
            return step
        b.price_source, b.factory = quotes, factory
        report = cls(model)
        for _ in range(2):
            calls.clear()
            actual = report.run()
            assert report.plan()["result_types"]["Book.lots"] == "i64"
            assert actual["lots"].dtype == np.dtype("int64")
            np.testing.assert_array_equal(actual["lots"], np.arange(4))
            np.testing.assert_array_equal(actual["asset"], [[b.asset(t,p) for p in range(b.N)] for t in range(4)])
            assert sorted(calls) == list(range(4))
            assert events[-1] == list(range(4))
        assert len(events) == 2
        assert report.memory_stats()["workspace_bytes"] >= b.N * 8
        b.price_source = lambda t: np.ones(b.N - 1)
        report.rebind()
        with pytest.raises(TypeError, match="shape"):
            report.run()
        b.price_source = quotes
        report.rebind()
        np.testing.assert_array_equal(report.run()["lots"], np.arange(4))
        assert events[-1] == list(range(4))


def test_out_of_range_batch_refused():
    unit = SimpleNamespace(fqname="M._mx_classes", source="""
class _c_Book:
    def _f_quotes(self,t): return (1.,2.)
    def _f_value(self,t,p): return self.quotes(t)[p+1]
""")
    with pytest.raises(CompileError, match="batch index"):
        Frontend([unit], dict(axes={"p": 2, "t": 3}, outputs={"pv": "Book.value"},
                              operations={"Book.quotes": dict(source="Book.op", batch=2)}))
