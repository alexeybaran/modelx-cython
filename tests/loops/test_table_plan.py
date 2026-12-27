"""Check generic tabular discovery and ISL proof on a renamed export."""

import modelx as mx
import pytest

from modelx_cython.loops._ir import Unsupported
from modelx_cython.loops._plan import plan


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    pytest.importorskip("islpy")
    pd = pytest.importorskip("pandas")
    model = mx.new_model("TablePlanSource")
    path = tmp_path_factory.mktemp("table-plan") / "TablePlanSource"
    try:
        data = model.new_space("Items")
        data.pd = pd
        data.new_cells(formula="def roster():\n    return pd.DataFrame({'value': [1.0, 2.0]})\n")
        roll = model.new_space("Engine", formula="def item(physical):\n    return None\n")
        roll.pd = pd
        roll.owner = data
        for code in (
            "def model_item():\n    return owner.roster().iloc[physical]\n",
            "def extent():\n    return 5\n",
            "def width(month):\n    return min(4, month + 1)\n",
            "def cohort(month, age):\n"
            "    if month == 0 or age == 1:\n        return 2.0\n"
            "    return cohort(month - 1, age - 1) * 0.5\n",
            "def sum_count(month):\n"
            "    value = 0.0\n"
            "    for age in range(1, width(month) + 1):\n"
            "        amount = cohort(month, age)\n"
            "        if amount != 0.0:\n            value = value + amount\n"
            "    return value\n",
            "def reserve(month):\n"
            "    if month == 0:\n        return sum_count(month)\n"
            "    return reserve(month - 1) + sum_count(month)\n",
            "def results():\n"
            "    coords = list(range(extent()))\n"
            "    return pd.DataFrame(\n"
            "        {'Stock': [sum_count(month) for month in coords],\n"
            "         'Cumulative': [reserve(month) for month in coords]},\n"
            "        index=pd.Index(coords, name='month index'))\n",
        ):
            roll.new_cells(formula=code)
        model.export(path)
        return (path / "_mx_classes.py").read_text(encoding="utf-8")
    finally:
        model.close()


def _plan(source, *, width=5, months=5):
    specs = {"spaces": {"Engine": {"cells_param_size": {"month": months, ("month", "age"): (months, width)}}}}
    return plan({"TablePlanSource._mx_classes": source}, ("Engine.results",), specs)


def test_renamed_export_has_two_native_walks_and_ordered_columns(source):
    result = _plan(source)
    assert result.report.space == ("Engine",)
    assert result.report.parameter == "physical"
    assert result.report.row_table == ("owner", "roster")
    assert result.report.index_name == "month index"
    assert result.report.max_rows == 5
    assert [o.label for o in result.outputs] == ["Stock", "Cumulative"]
    assert [s.tag for s in result.control] == ["let", "range", "range"]
    assert {cell.site.cell for cell in result.cells if cell.walk is not None} == {"cohort", "reserve"}
    assert [value.path for value in result.thunks] == [("extent",)]


def test_report_rejects_bad_axis_extent(source):
    with pytest.raises(Unsupported) as err:
        _plan(source, width=4)
    assert err.value.reason in ("unproven_report_history_band", "report_load_outside_bounds")
    assert err.value.site.cell in ("sum_count", "cohort")


def test_report_rejects_lost_temporal_progress(source):
    source = source.replace("_self.cohort(month - 1, age - 1)", "_self.cohort(month, age - 1)")
    with pytest.raises(Unsupported) as err:
        _plan(source)
    assert err.value.reason == "nonmonotone_report_dependency"
    assert err.value.site.cell == "cohort"


def test_chain_only_demands_its_reached_operands(source):
    start = "if month == 0 or age == 1:"
    safe = source.replace(start, "if month < 0 < _self.width(month - 1):\n            return 0.0\n        " + start)
    assert _plan(safe).report.max_rows == 5
    unsafe = safe.replace("month < 0 < _self.width", "month >= 0 < _self.width")
    with pytest.raises(Unsupported) as err:
        _plan(unsafe)
    assert err.value.reason == "report_load_outside_bounds"


def test_empty_report_still_has_the_source_columns(source):
    empty = source.replace("def _f_extent(_self):\n        return 5", "def _f_extent(_self):\n        return 0")
    assert empty != source
    result = _plan(empty)
    assert [o.label for o in result.outputs] == ["Stock", "Cumulative"]
    assert not any(guard.kind == "warm_read" for guard in result.guards)
