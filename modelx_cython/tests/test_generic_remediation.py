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
from modelx_cython.loop_compiler.runtime import bind_value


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


@pytest.mark.parametrize("cache", ["retain", "recompute"])
def test_canonical_trial_binding_through_space_references(compile_report, cache):
    with closing(mx.new_model()) as model:
        assumptions = model.new_space("Assumptions")
        assumptions.new_cells("date", "def date(): return 0")
        assumptions.new_cells("local_amount", "def local_amount(): return 100.0 - 20.0 * date()")
        other = model.new_space("Other")
        other.new_cells("date", "def date(): return 5")
        book = model.new_space("Book")
        book.assumptions = assumptions
        book.date_ref = assumptions.date
        book.new_cells("via_cell_ref", "def via_cell_ref(): return date_ref()")
        book.new_cells("aliased", "def aliased(): return 100.0 - 20.0 * assumptions.date()")
        book.new_cells("direct", "def direct(): return _space._parent.Assumptions.date()")
        book.new_cells("bucket", "def bucket(t): return 50.0 + 10.0 * t")
        book.new_cells("gather", "def gather(): return bucket(assumptions.date())")
        market = model.new_space("Market", formula="lambda s: None")
        curve = market.new_space("Curve")
        curve.new_cells("rate", "def rate(): return 0.05 + s / 100")
        value = market.new_space("Value")
        value.relref(curve=curve)
        value.date_ref = assumptions.date
        value.new_cells("factor", "def factor(): return 1.0")
        value.new_cells("discounted", """
def discounted(b):
    return (100.0 + b - date_ref()) / (1 + factor() * curve.rate())
""")
        key = "Assumptions.date" if cache == "retain" else "Book.date_ref"
        options = dict(
            axes={"t": 2, "s": 2, "b": 2}, trial_cache=cache,
            inputs={key: dict(source="Assumptions.date()", type="i64", trial=True, range=[0, 1]),
                    "date": dict(source=7, type="i64"), "Market.Value.factor": dict(source=2.0)},
            outputs={"date": "Assumptions.date", "local": "Assumptions.local_amount",
                     "alias": "Book.aliased", "direct": "Book.direct", "gather": "Book.gather",
                     "date_alias": "Book.date_ref", "via_cell_ref": "Book.via_cell_ref",
                     "discounted": "Market.Value.discounted", "other_date": "Other.date",
                     "factors": "Market.Value.factor"},
        )
        report = compile_report(model, options, "Canonical" + cache)(model)
        other.date[()] = 7
        for s in range(2):
            market[s].Value.factor[()] = 2.0

        def expected():
            return dict(date=assumptions.date(), local=assumptions.local_amount(),
                        alias=book.aliased(), direct=book.direct(), gather=book.gather(),
                        date_alias=book.date_ref(), via_cell_ref=book.via_cell_ref(),
                        other_date=other.date(), factors=[market[s].Value.factor() for s in range(2)],
                        discounted=[[market[s].Value.discounted(b) for b in range(2)] for s in range(2)])

        for date in (1, 0, 1, 0):
            assumptions.date[()] = date
            actual = report.run(trial={key: date})
            for output, oracle in expected().items():
                np.testing.assert_array_equal(actual[output], oracle)
        assumptions.date[()] = 1
        report.rebind()
        actual = report.run()
        for output, oracle in expected().items():
            np.testing.assert_array_equal(actual[output], oracle)


def test_legacy_boolean_snapshot_format():
    np.testing.assert_array_equal(bind_value(np.array([False, True]), "mask", (2,), "uint8"), [0, 1])


def test_numpy_boolean_operands_preserve_scalar_semantics(compile_report):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        space.covered = np.array([True, True, False])
        space.extended = np.array([True, False, False])
        space.subtract = False
        space.extension = bool
        space.new_cells("callback_payment", "def callback_payment(t): return (flag(t) + extension(t)) * 100.0")
        space.new_cells("coverage", "def coverage(): return covered")
        space.new_cells("flag", "def flag(t): return coverage()[t]")
        space.new_cells("eligible", "def eligible(t): return flag(t) + extended[t]")
        space.new_cells("payment", "def payment(t): return eligible(t) * 100.0")
        space.new_cells("count", "def count(t): return int(flag(t)) + int(extended[t])")
        space.new_cells("both", "def both(t): return (flag(t) * extended[t]) + extended[t]")
        space.new_cells("delta", "def delta(t): return flag(t) - extended[t]")
        space.new_cells("difference", "def difference(): return delta(1) if subtract else 0.0")
        space.new_cells("reserve", """
def reserve(t):
    return 0.0 if t == 3 else payment(t) + reserve(t+1)
""")
        report_type = compile_report(model, dict(
            axes={"t": 3}, domains={"Projection.reserve": {"t": 4}},
            inputs={"Projection.coverage": dict(source="Projection.coverage()", type="bool", shape=[3]),
                    "extended": dict(source="Projection.extended", type="bool", shape=[3]),
                    "subtract": dict(source="Projection.subtract", type="bool", trial=True)},
            operations={"extension": dict(source="Projection.extension", type="bool")},
            outputs=dict(payment="Projection.payment", count="Projection.count", both="Projection.both",
                         callback_payment="Projection.callback_payment", difference="Projection.difference",
                         pv=dict(cell="Projection.reserve", at={"t": 0})),
        ), "Eligibility")
        space.extension = lambda t: space.extended[t]
        report = report_type(model)

        def check():
            result = report.run()
            for name in ("payment", "count", "both", "callback_payment"):
                np.testing.assert_array_equal(result[name], [space.cells[name](t) for t in range(3)])
            assert result["pv"] == space.reserve(0)
            return result["pv"].item()

        assert check() == 200.
        with pytest.raises(TypeError, match="boolean subtract"):
            report.run(trial={"subtract": True})
        assert report.run()["difference"] == 0.
        space.covered = space.covered.tolist()
        space.extended = space.extended.tolist()
        report.rebind()
        assert check() == 300.
        assert report.run(trial={"subtract": True})["difference"] == 1.


def test_runtime_index_defers_fallible_producer_chain(compile_report):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        space.period = 2
        space.allow = False
        space.new_cells("ratio", "def ratio(t): return 100.0 / t")
        space.new_cells("amount", "def amount(t): return ratio(t)")
        space.new_cells("selected", "def selected(): return amount(period)")
        space.new_cells("guarded", "def guarded(): return amount(0) if allow else 9.0")
        options = dict(
            axes={"t": 3},
            inputs={"period": dict(source="Projection.period", type="i64", trial=True, range=[0, 2]),
                    "allow": dict(source="Projection.allow", type="bool", trial=True)},
            outputs={"selected": "Projection.selected", "guarded": "Projection.guarded"},
        )
        report = compile_report(model, options, "Selected")(model)
        assert report.plan()["deferred"] == ["Projection.amount", "Projection.ratio"]
        assert report.run()["selected"] == space.selected() == 50
        assert report.run(trial={"period": 1})["selected"] == 100
        with pytest.raises(ZeroDivisionError):
            report.run(trial={"period": 0})
        assert report.run()["selected"] == 50
        assert report.run()["guarded"] == space.guarded() == 9
        with pytest.raises(ZeroDivisionError):
            report.run(trial={"allow": True})
        assert report.run()["guarded"] == 9


def test_dynamic_period_rejects_speculative_operations(compile_report):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        calls = []

        def trade(t):
            calls.append(t)
            return 100.0 / t

        space.period = 2
        space.trade = float
        space.new_cells("ratio", "def ratio(t): return trade(t)")
        space.new_cells("amount", "def amount(t): return ratio(t)")
        space.new_cells("selected", "def selected(): return amount(period)")
        options = dict(
            axes={"t": 3},
            inputs={"period": dict(source="Projection.period", type="i64", range=[0, 2])},
            outputs={"selected": "Projection.selected"},
            operations={"trade": {"source": "Projection.trade"}},
        )
        with pytest.raises(CompileError, match=r"Projection.selected:.*runtime index.*external operation"):
            compile_report(model, options, "Unsafe")
        assert calls == []

        # A checked singleton selects exactly one producer.
        options["inputs"]["period"]["range"] = [2, 2]
        report_type = compile_report(model, options, "SelectedOperation")
        space.trade = trade
        report = report_type(model)
        assert report.run()["selected"] == space.selected() == 50
        assert calls == [2, 2]


def test_dynamic_index_rejects_a_fallible_recurrence(compile_report):
    with closing(mx.new_model()) as model:
        space = model.new_space("Projection")
        space.period = 2
        space.new_cells("amount", "def amount(t): return amount(t-2) if t >= 2 else 100.0 / (t-1)")
        space.new_cells("selected", "def selected(): return amount(period)")
        with pytest.raises(CompileError, match=r"runtime index.*recursive dependency"):
            compile_report(model, dict(
                axes={"t": 3},
                inputs={"period": dict(source="Projection.period", type="i64", range=[0, 2])},
                outputs={"selected": "Projection.selected"},
            ), "UnsafeRecurrence")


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


def test_multi_currency_liquidity_and_capital_paths(compile_report):
    """The host owns the lots. Scheduled insurance cash flows react to free cash."""
    from itertools import product
    from modelx_cython.report_validation import PathRegistry, PathResult

    with closing(mx.new_model()) as model:
        book = model.new_space('Book')
        book.advance = float
        book.stress = 0.0
        book.new_cells('gross', """
def gross(s, e, c, t):
    recourse = 2.0 if t > 0 and free(s, e, c, t-1) < 0 else 0.0
    return 7.0 + s + 2.0 * e + c + recourse + stress
""")
        book.new_cells('net', """
def net(s, e, c, t):
    recovery = 0.25 * gross(s, e, c, t-1) if t else 0.0
    return gross(s, e, c, t) - recovery
""")
        book.new_cells('free', """
def free(s, e, c, t):
    return advance(s, e, c, t, net(s, e, c, t))
""")
        book.new_cells('value', """
def value(s, e, c, t):
    return free(s, e, c, t) * (1.25 if c else 1.0)
""")
        opts = dict(axes=dict(s=2, e=2, c=2, t=6),
                    inputs=dict(stress=dict(source='Book.stress', trial=True)),
                    operations=dict(advance=dict(source='Book.advance', factory=True, writes=['lots', 'cash'],
                                                 axis='t', partition_by=['s', 'e', 'c'])),
                    outputs=dict(free='Book.free', net='Book.net', value='Book.value'))
        report_type = compile_report(model, opts, 'Liquidity')
        paths = tuple(product(range(2), repeat=3))
        registry = PathRegistry('opening-book-v1', paths)
        records = {}

        def factory(s, e, c):
            proceeds, collateral = 0., 0.
            cash = 18. + e + c
            lots = [(0, 12.), (1, 16.), (2, 20.)]
            log = records[s, e, c] = []

            def advance(scenario, entity, currency, date, claims):
                nonlocal proceeds, collateral, cash
                assert (scenario, entity, currency) == (s, e, c) and date == len(log)
                cash += proceeds - claims
                proceeds = 0.
                collateral = 3. * s if date in (1, 2) else 0.
                lot = None
                if cash - collateral < 4. and lots and date < 5:
                    lot, face = lots.pop(0)
                    proceeds = face - (2. * s if lot == 1 else 0.)
                log.append((cash, collateral, lot, proceeds))
                return cash - collateral

            return advance

        book.advance = factory
        report = report_type(model)
        reference = {}
        for shock in (0., 4., 0.):
            records.clear()
            result = report.run(trial={'stress': shock})
            assert set(records) == set(paths)
            observations = []
            for key in paths:
                s, e, c = key
                payments, sales, gross, liquid = [], [], [], 0.
                for t in range(6):
                    gross.append(7. + s + 2*e + c + shock + (2. if liquid < 0 else 0.))
                    payment = gross[t] - (gross[t-1] / 4. if t else 0.)
                    payments.append(payment)
                    # Independently reconstruct from all settled sales. The
                    # sale on this date remains unsettled until the next date.
                    cash = 18. + e + c - sum(payments) + sum(sales)
                    margin = 3. * s if t in (1, 2) else 0.
                    liquid = cash - margin
                    sale = len(sales) if liquid < 4. and len(sales) < 3 and t < 5 else None
                    amount = 0.
                    if sale is not None:
                        amount = (12., 16. - 2*s, 20.)[sale]
                        sales.append(amount)
                    assert records[key][t] == (cash, margin, sale, amount)
                    assert result['free'][key][t] == liquid
                    assert result['net'][key][t] == payment
                    assert result['value'][key][t] == liquid * (1.25 if c else 1.)
                observations.append(PathResult(registry.version, key, result['value'][key][-1]))
            values = registry.validate(reversed(observations))
            # Floor the net deficit only after aggregation within a scenario.
            capital = max(max(0., -sum(v for k, v in values.items() if k[0] == s)) for s in range(2))
            assert capital == reference.setdefault(shock, capital)
            with pytest.raises(ValueError, match='Missing'):
                registry.validate(observations[:-1])
        assert reference[4.] > reference[0.]
