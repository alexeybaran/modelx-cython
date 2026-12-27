"""Check generic tabular discovery and ISL proof on a renamed export."""

import modelx as mx
import pytest

from modelx_cython.loops._ir import Unsupported
from modelx_cython.loops._plan import plan
from modelx_cython.loops._table_plan import _tree


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    pytest.importorskip("islpy")
    pd = pytest.importorskip("pandas")
    model = mx.new_model("TablePlanSource")
    path = tmp_path_factory.mktemp("table-plan") / "TablePlanSource"
    try:
        data = model.new_space("Items")
        data.pd = pd
        data.note = "input table"
        data.new_cells(formula="def roster():\n    return pd.DataFrame({'value': [1.0, 2.0]})\n")
        for code in (
            "def grid():\n    return [[1.0, 2.0, 3.0, 4.0, 5.0]]\n",
            "def row():\n    return [1.0, 2.0, 3.0, 4.0, 5.0]\n",
            "def age_bound():\n    return int(10 ** 30)\n",
        ):
            data.new_cells(formula=code)
        roll = model.new_space("Engine", formula="def item(physical):\n    return None\n")
        roll.pd = pd
        roll.owner = data
        for code in (
            "def model_item():\n    return owner.roster().iloc[physical]\n",
            "def extent():\n    return 5\n",
            "def width(month):\n    return min(4, month + 1)\n",
            "def indexed(month):\n"
            "    y = min(month, owner.age_bound())\n"
            "    if not (0 <= y < owner.age_bound()):\n"
            "        raise ValueError(f'{owner.note}: {owner.age_bound()} at {y}')\n"
            "    return float(owner.grid()[0, y]) + float(owner.row()[y])\n",
            "def powered(month):\n"
            "    base = 2.0\n"
            "    exponent = month\n"
            "    try:\n"
            "        result = base ** exponent\n"
            "        if result - result != 0.0 and base - base == 0.0:\n"
            "            raise float.__pow__(base, exponent)\n"
            "    except OverflowError:\n"
            "        raise ValueError(f'{owner.note}: {month}') from None\n"
            "    return result\n",
            "def decay(month):\n"
            "    return (1.0 - min(indexed(month), 1.0)) ** 0.5\n",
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


def _activate(source, name):
    return source.replace("value = 0.0\n        for age", f"value = _self.{name}(month)\n        for age")


def test_report_lowers_external_tables_and_preserves_wide_integers(source):
    result = _plan(_activate(source, "decay"))
    thunks = {item.path: item for item in result.thunks}
    for path, kind in (
        (("owner", "grid"), "array2"), (("owner", "row"), "array1"), (("owner", "age_bound"), "pyint")
    ):
        thunk = thunks[path]
        assert (thunk.type, thunk.axes, thunk.shape) == (kind, (), ())

    nodes = {cell.site.cell: tuple(_tree(cell.body)) for cell in result.cells}
    lookups = [n for n in nodes["indexed"] if n.tag == "lookup"]
    assert [n.args[0] for n in lookups] == [thunks["owner", "grid"].id, thunks["owner", "row"].id]
    assert [[key.type for key in n.args[1]] for n in lookups] == [["i64", "pyint"], ["pyint"]]
    assert [n.args for n in nodes["indexed"] if n.tag == "attribute"] == [(("owner", "note"),)]
    assert any(n.tag == "op" and n.args[0] == "**" for n in nodes["decay"])


def test_report_keeps_opaque_index_shape_and_unproved_real_power(source):
    source = _activate(source, "decay")
    tuple_index = source.replace("_self.owner.row()[y]", "_self.owner.row()[y,]")
    assert tuple_index != source
    result = _plan(tuple_index)
    assert [thunk.path for thunk in result.thunks if thunk.axes] == [("indexed",)]

    negative = source.replace("1.0 - min(_self.indexed(month), 1.0)", "0.0 - _self.indexed(month)")
    assert negative != source
    result = _plan(negative)
    assert [thunk.path for thunk in result.thunks if thunk.axes] == [("decay",)]


def test_report_recognizes_exact_checked_power_and_keeps_exception_lazy(source):
    source = _activate(source, "powered")
    result = _plan(source)
    powered = next(cell for cell in result.cells if cell.site.cell == "powered")
    checked, = [stmt for stmt in powered.body if stmt.tag == "checked_power"]
    local, value, message = checked.args
    assert local == "result"
    assert (value.tag, value.type, value.args[0]) == ("op", "f64", "**")
    assert any(n.tag == "attribute" for n in _tree(message))

    changed = source.replace("raise float.__pow__(base, exponent)", "raise float.__pow__(base, exponent + 1)")
    assert changed != source
    result = _plan(changed)
    assert [thunk.path for thunk in result.thunks if thunk.axes] == [("powered",)]


def test_lookup_indices_are_checked_as_native_demands(source):
    source = source.replace("value = 0.0\n        for age",
                            "value = float(_self.owner.row()[_self.width(month - 1)])\n        for age")
    with pytest.raises(Unsupported) as err:
        _plan(source)
    assert err.value.reason == "report_load_outside_bounds"
