"""Financial regressions for the generic prepared report compiler."""

from contextlib import closing
import importlib
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pyximport
import pytest

from modelx_cython.loop_compiler.compiler import stage_generic_report
from modelx_cython.loop_compiler.frontend import CompileError


@pytest.fixture
def compile_report(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    hooks = pyximport.install(build_dir=str(tmp_path / "build"), language_level=3)

    def stage(model, options, name):
        path = tmp_path / name
        model.export(path)
        units = [
            SimpleNamespace(fqname=".".join(file.relative_to(tmp_path).with_suffix("").parts),
                            source=file.read_text(encoding="utf-8"))
            for file in sorted(path.rglob("_mx_classes.py"))
        ]
        stage_generic_report(path, units, options)
        module = "audit_" + name
        (path / "_mx_prepared_loop.pyx").rename(tmp_path / (module + ".pyx"))
        # Match the CLI's strict floating-point build on architectures with FMA.
        (tmp_path / (module + ".pyxbld")).write_text(
            "import sys\n"
            "from setuptools import Extension\n"
            "def make_ext(name, source):\n"
            "    flags = ['/fp:strict'] if sys.platform == 'win32' else "
            "['-fno-fast-math', '-ffp-contract=off']\n"
            "    return Extension(name, [source], extra_compile_args=flags)\n",
            encoding="utf-8",
        )
        return importlib.import_module(module).PreparedReport

    yield stage
    pyximport.uninstall(*hooks)


def test_signed_boolean_cashflows(compile_report):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        space.new_cells("event", "def event(t): return t == 0")
        space.new_cells("debit", "def debit(t): return -(t == 0)")
        space.new_cells("credit", "def credit(t): return +(t == 1) + (t == 1)")
        space.new_cells("count", "def count(t): return 9007199254740993 if t else (t == 0)")
        space.new_cells("balance", """
def balance(t):
    return 100.0 if t == 0 else balance(t-1) + debit(t-1) + credit(t-1)
""")
        names = ["event", "debit", "credit", "balance", "count"]
        report = compile_report(model, dict(
            axes={"t": 3}, outputs={name: "Projection." + name for name in names},
        ), "Cashflow")(model)
        results = report.run()
        for name in names:
            expected = np.array([space.cells[name](t) for t in range(3)])
            np.testing.assert_array_equal(results[name], expected)
            assert results[name].dtype == expected.dtype


def test_bound_date_and_runtime_override(compile_report):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        space.new_cells("date", "def date(): return 0")
        space.new_cells("mode", "def mode(): return 0")
        space.new_cells("benefit", "def benefit(t): return 100.0 + t")
        space.new_cells("pv", "def pv(): return benefit(date()) if date() == 0 else 75.0")
        space.new_cells("gather", "def gather(): return benefit(date())")
        space.new_cells("option", "def option(): return 50.0 if mode() == 0 else 17.0")
        space.mode_override = int
        report_type = compile_report(model, dict(
            axes={"t": 2},
            inputs={"Projection.date": dict(source="Projection.date()", type="i64",
                                            trial=True, range=[0, 1])},
            operations={"mode": dict(source="Projection.mode_override", type="i64")},
            outputs={"pv": "Projection.pv", "gather": "Projection.gather", "option": "Projection.option"},
        ), "Valuation")
        space.mode_override = lambda: 1
        report = report_type(model)
        assert report.run()["pv"] == space.pv() == 100
        assert report.run()["option"] == 17
        at_one = report.run(trial={"Projection.date": 1})
        assert report.run()["pv"] == 100
        space.date[()] = 1
        report.rebind()
        for results in (at_one, report.run()):
            assert results["pv"] == space.pv() == 75
            assert results["gather"] == space.gather() == 101


@pytest.mark.parametrize("operation", [False, True])
def test_dynamic_period_rejects_speculative_reads(compile_report, operation):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        calls = []

        def trade(t):
            calls.append(t)
            return 100.0 / t

        space.period = 2
        space.trade = float
        formula = "trade(t)" if operation else "100.0 / t"
        space.new_cells("ratio", f"def ratio(t): return {formula}")
        space.new_cells("amount", "def amount(t): return ratio(t)")
        space.new_cells("selected", "def selected(): return amount(period)")
        options = dict(
            axes={"t": 3},
            inputs={"period": dict(source="Projection.period", type="i64", range=[0, 2])},
            outputs={"selected": "Projection.selected"},
        )
        if operation:
            options["operations"] = {"trade": {"source": "Projection.trade"}}
        with pytest.raises(CompileError, match=r"Projection.selected:.*runtime index.*Projection.amount"):
            compile_report(model, options, "Unsafe")
        assert calls == []

        # A checked singleton selects exactly one producer.
        options["inputs"]["period"]["range"] = [2, 2]
        report_type = compile_report(model, options, "Selected" + str(operation))
        space.trade = trade
        report = report_type(model)
        assert report.run()["selected"] == space.selected() == 50
        if operation:
            assert calls == [2, 2]


def test_trial_storage_budget_and_recomputation(compile_report):
    with closing(mx.new_model()) as model:
        p = model.new_space("Projection")
        p.P, p.T, p.factor = 3, 12, 0.125
        p.new_cells("balance", """
def balance(p, t):
    return p + 100.0 if t == 0 else balance(p, t-1) * 0.99
""")
        p.new_cells("pv", """
def pv(p, t):
    return 0.0 if t == T else balance(p, t) * factor + pv(p, t+1) * 0.98
""")
        options = dict(
            parameters={"P": "Projection.P", "T": "Projection.T"}, axes={"p": "P", "t": "T"},
            domains={"Projection.pv": {"t": "T+1"}},
            inputs={"factor": dict(source="Projection.factor", trial=True)},
            outputs={"value": dict(cell="Projection.pv", at={"t": 0}),
                     "opening": dict(cell="Projection.balance", at={"t": 0})},
        )
        retain_type = compile_report(model, dict(options, workspace_budget_bytes=320), "Retain")
        recompute_type = compile_report(
            model, dict(options, workspace_budget_bytes=104, trial_cache="recompute"), "Recompute")
        retain, recompute = retain_type(model), recompute_type(model)
        for factor in (0.125, 0.25, 0.0):
            p.factor = factor
            expected = [p.pv(i, 0) for i in range(p.P)]
            for report in (retain, recompute):
                np.testing.assert_array_equal(report.run(trial={"factor": factor})["value"], expected)
        assert retain.memory_stats()["workspace_bytes"] == 296
        assert retain.memory_stats()["cached_output_bytes"] == 24
        assert recompute.memory_stats()["workspace_bytes"] == 104
        assert recompute.memory_stats()["cached_output_bytes"] == 0

        last_bound_result = retain.run()["value"]
        p.P, p.factor = 30, 0.25
        with pytest.raises(MemoryError, match="workspace_budget_bytes=320"):
            retain.rebind()
        np.testing.assert_array_equal(retain.run()["value"], last_bound_result)
        recompute.rebind()
        np.testing.assert_array_equal(recompute.run()["value"], [p.pv(i, 0) for i in range(p.P)])
        assert recompute.memory_stats()["workspace_bytes"] == 104


def test_partitioned_trading_in_nested_scenarios(compile_report):
    with closing(mx.new_model()) as model:
        data = model.new_space("Data")
        data.trade = float
        outer = model.new_space("Market", formula="lambda s: None")
        book = outer.new_space("Book", formula="lambda b: None")
        book.trade = float
        book.new_cells("orders", "def orders(t): return 10 * s + b + t")
        book.new_cells("positions", "def positions(t): return trade(s, b, t, orders(t))")
        book.new_cells("capital", "def capital(t): return positions(t) + (capital(t-1) if t else 0.0)")
        options = dict(
            axes={"s": {"start": -1, "stop": 2}, "b": 2, "t": 4},
            operations={"trade": dict(source="Data.trade", factory=True, writes=["positions"],
                                       axis="t", partition_by=["s", "b"])},
            outputs={"capital": dict(cell="Market.Book.capital", at={"t": 3})},
        )
        unpartitioned = dict(options, operations={
            "trade": dict(options["operations"]["trade"], partition_by=["s"]),
        })
        with pytest.raises(CompileError, match="partition_by covering all other coordinates"):
            compile_report(model, unpartitioned, "MissingBook")
        report_type = compile_report(model, options, "Trading")
        calls = {}
        fail = False

        def factory(s, b):
            dates = calls[s, b] = []
            stock = 0

            def trade(scenario, book_index, t, volume):
                nonlocal stock
                assert (scenario, book_index) == (s, b)
                dates.append(t)
                if fail and (s, b, t) == (0, 1, 2):
                    raise ValueError("trade failed")
                stock += volume
                return float(stock)

            return trade

        data.trade = factory
        report = report_type(model)
        reference_trades = {(s, b): factory(s, b) for s in range(-1, 2) for b in range(2)}
        book.trade = lambda s, b, t, volume: reference_trades[s, b](s, b, t, volume)
        expected = []
        for s in range(-1, 2):
            expected.append([])
            for b in range(2):
                item = outer[s].Book[b]
                for t in range(4):
                    item.capital(t)
                expected[-1].append(item.capital(3))
        for _ in range(2):
            calls.clear()
            np.testing.assert_array_equal(report.run()["capital"], expected)
            assert calls == {(s, b): list(range(4)) for s in range(-1, 2) for b in range(2)}

        fail = True
        with pytest.raises(ValueError, match="trade failed"):
            report.run()
        fail = False
        calls.clear()
        np.testing.assert_array_equal(report.run()["capital"], expected)
        assert calls == {(s, b): list(range(4)) for s in range(-1, 2) for b in range(2)}
