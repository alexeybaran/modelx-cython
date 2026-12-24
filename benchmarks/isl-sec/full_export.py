"""Compile a full SEC export. All economic hints stay in the integration layer."""
import ast
import importlib
import shutil
import sys

from modelx_cython.cli import create_setup
from modelx_cython.config import cashflow_report
from modelx_cython.report_export import stage_exported_report


def stage(source, work, name, engine, options, months, scan=None):
    for path in source.glob("*.csv"):
        shutil.copyfile(path, work / path.name)
    package = name + "_nomx"
    dest = work / package
    shutil.copytree(source / package, dest, ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd"))
    sys.path.insert(0, str(work))
    model = importlib.import_module(package + "._mx_model").mx_model
    settings = ast.literal_eval((source / "spec_sec.py").read_text(encoding="utf-8"))
    settings["prepared_loop"] = cashflow_report("Projection.result_cf", months=months, engine=engine, **options)
    (work / "spec.py").write_text(repr(settings), encoding="utf-8")
    sources = stage_exported_report(dest, model, settings, threshold=scan)
    create_setup(package, sources, work / "setup.py")
    return type(model), dest
