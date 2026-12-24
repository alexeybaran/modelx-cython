"""Reproduce the audited financial behavior through the report interfaces."""

import importlib
import json
from contextlib import closing
import subprocess
import sys
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython.cli import create_setup
from modelx_cython.config import cashflow_report
from modelx_cython.report_export import export_for_reports, stage_exported_report
from modelx_cython.tests.test_generic_remediation import compile_report


@pytest.mark.parametrize("engine", ["isl", "demand"])
def test_monthly_carry_and_exact_calendar(tmp_path, monkeypatch, engine):
    name = "Carry_" + engine
    package = tmp_path / name
    monkeypatch.syspath_prepend(str(tmp_path))
    with closing(mx.new_model()) as model:
        data = model.new_space("Data")
        data.new_cells("model_point_table", "lambda: [0, 1]")
        data.new_cells("factors", "lambda: [1.0, 4.0]")
        book = model.new_space("Book", formula="lambda idx: None")
        book.data = data
        book.new_cells("proj_len", "lambda: 4")
        book.new_cells("benefit", """def benefit(t):
    current = 100
    previous = 0
    for j in range(t):
        previous = current
        current = 100.25
        if j == 0:
            continue
        break
    return 1000.0 if previous > 100 else 0.0
""")
        book.new_cells("curve", """def curve(t):
    if t >= 6:
        raise ValueError()
    return 0.03125 * t * data.factors()[idx]
""")
        book.new_cells("window", "def window(t): return curve(t+1) + curve(t+2)")
        book.new_cells("fractional", "lambda: 3.75")
        book.new_cells("result_cf", """def result_cf():
    months = list(range(proj_len()))
    return pd.DataFrame({'benefit': [benefit(t) for t in months],
                         'window': [window(t) for t in months]},
                        index=pd.Index(months, name="t"))
""")
        import pandas as pd
        book.pd = pd
        expected = [book[i].result_cf().to_numpy().T for i in range(2)]
        model.export(package)
    host = importlib.import_module(name + "._mx_model").mx_model
    invalid = dict(space="Book", planner=dict(engine=engine, months=4, horizon_cell="fractional",
                                              quantities=dict(benefit="benefit")))
    with pytest.raises(ValueError, match="fractional.*coordinate must be an integer"):
        stage_exported_report(package, host, dict(prepared_loop=invalid))
    reuse = {"reuse_budget_bytes": 1024} if engine == "isl" else {}
    sources = stage_exported_report(package, host, dict(prepared_loop=cashflow_report(
        "Book.result_cf", engine=engine, months=4, **reuse)))
    if reuse:
        plan = json.loads((package / "_mx_prepared_plan.json").read_bytes())
        assert plan["report"]["date_histories"] == {"curve": 2}
    create_setup(name, sources, tmp_path / "setup.py")
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=tmp_path, check=True)
    cls = importlib.import_module(name + "._mx_prepared_loop").PreparedLoop
    np.testing.assert_array_equal(cls(host.Book).shipped(), expected)
    np.testing.assert_array_equal(expected[0][0], [0, 0, 1000, 1000])


def test_live_dynamic_space_checks_initial_and_rebind(compile_report):
    with closing(mx.new_model()) as model:
        low = model.new_space("Low")
        low.new_cells("rate", "lambda: 1.0")
        high = model.new_space("High")
        high.new_cells("rate", "lambda: 2.0")
        scenario = model.new_space("Scenario", formula="lambda s: None")
        scenario.market, scenario.stress = low, high
        scenario.new_cells("value", "def value(): return 100 * market.rate()")
        options = dict(axes={"s": 2}, outputs={"value": "Scenario.value"})
        cls = compile_report(model, options, "StaticScenario")
        report = cls(model)
        dynamic = "lambda s: {'refs': {'market': stress if s else market}}"
        scenario.formula = dynamic
        assert not scenario.itemspaces
        with pytest.raises(ValueError, match="Scenario.*dynamic Space"):
            report.rebind()
        assert not scenario.itemspaces
        np.testing.assert_array_equal(report.run()["value"], [100, 100])
        initial = compile_report(model, options, "DynamicScenario")
        with pytest.raises(ValueError, match="Scenario.*dynamic Space"):
            initial(model)
        assert [scenario[s].value() for s in range(2)] == [100, 200]


def test_version_change_during_input_copy_keeps_previous_workspace(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.benefit, book.discount = 100.0, 0.9
        book.new_cells("pv", "def pv(t): return benefit * discount")
        cls = compile_report(model, dict(
            axes={"t": 1}, binding_versions={"Book.revision": "Q1"},
            inputs={"benefit": "Book.benefit()", "discount": "Book.discount()"},
            outputs={"value": "Book.pv"}), "VersionedReport")
        data = SimpleNamespace(revision="Q1", benefit=lambda: 100.0, discount=lambda: 0.9)
        report = cls(SimpleNamespace(Book=data))

        def advancing_source():
            data.revision = "Q2"
            data.discount = lambda: 0.8
            return 100.0

        data.benefit = advancing_source
        with pytest.raises(ValueError, match="Book.revision.*Q2"):
            report.rebind()
        assert report.run()["value"].item() == 90.0


def test_generic_standalone_checks_export_evidence(tmp_path, monkeypatch):
    name = "VerifiedExport"
    monkeypatch.syspath_prepend(str(tmp_path))
    with closing(mx.new_model()) as model:
        scenario = model.new_space("Scenario", formula="lambda s: None")
        scenario.new_cells("value", "def value(): return 100.0 * (1 + s)")
        package = export_for_reports(model, tmp_path / name)
        scenario.formula = "lambda s: {'refs': {'other': s}}"
        export_for_reports(model, tmp_path / "DynamicExport")
    options = dict(prepared_loop=dict(planner=dict(
        kind="generic", axes={"s": 2}, outputs={"value": "Scenario.value"})))
    dynamic = importlib.import_module("DynamicExport._mx_model").mx_model
    with pytest.raises(ValueError, match="Scenario.*dynamic Space"):
        stage_exported_report(tmp_path / "DynamicExport", dynamic, options)
    host = importlib.import_module(name + "._mx_model").mx_model
    source = package / "_mx_classes.py"
    original = source.read_bytes()
    source.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="evidence is stale"):
        stage_exported_report(package, host, options)
    source.write_bytes(original)
    sources = stage_exported_report(package, host, options)
    create_setup(name, sources, tmp_path / "setup.py")
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=tmp_path, check=True)
    cls = importlib.import_module(name + "._mx_prepared_loop").PreparedReport
    np.testing.assert_array_equal(cls(host).run()["value"], [100, 200])
