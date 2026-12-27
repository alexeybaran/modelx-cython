"""Check generic tabular discovery and ISL proof on a renamed export."""

import modelx as mx
import pytest

from modelx_cython.loops._ir import Unsupported
from modelx_cython.loops._plan import plan
from modelx_cython.loops._table_plan import _tree


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return _export_source(tmp_path_factory)


def _export_source(tmp_path_factory, *, decay=None, initial=None, dense=False):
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
        roll.balance = 2 ** 80
        if dense:
            roll.new_cells(formula="def weight(age):\n    return 0.5\n")
            roll.new_cells(formula="def other_weight(age):\n    return 0.25\n")
            roll.new_cells(formula=
                           "def weighted(month):\n"
                           "    value = 0.0\n"
                           "    for age in range(1, width(month) + 1):\n"
                           "        amount = cohort(month, age)\n"
                           "        if amount != 0.0:\n"
                           "            value = value + amount * weight(age)\n"
                           "    return value\n")
            roll.new_cells(formula=
                           "def adjusted(month):\n"
                           "    total = 0.0\n"
                           "    correction = 0.0\n"
                           "    for age in range(1, width(month) + 1):\n"
                           "        position = cohort(month, age)\n"
                           "        if position != 0.0:\n"
                           "            part = position * other_weight(age)\n"
                           "            step = total + part\n"
                           "            correction = correction + ((total - step) + part)\n"
                           "            total = step\n"
                           "    return total + correction\n")
        for code in (
            "def model_item():\n    return owner.roster().iloc[physical]\n",
            "def extent():\n    return 5\n",
            "def seed():\n    return 0.0\n",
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
            if decay is not None and code.startswith("def decay("):
                code = code.replace("return (1.0 - min(indexed(month), 1.0)) ** 0.5", decay)
            if initial is not None and code.startswith("def sum_count("):
                code = code.replace("value = 0.0", f"value = {initial}")
            if dense and code.startswith("def cohort("):
                code = code.replace("month == 0", "month < entry()")
                code = code.replace("* 0.5", "* weight(age - 1)")
                roll.new_cells(formula="def entry():\n    return 1\n")
            if dense and code.startswith("def results("):
                code = code.replace("'Cumulative':", "'Weighted': [weighted(month) for month in coords],\n"
                                    "         'Adjusted': [adjusted(month) for month in coords],\n"
                                    "         'Cumulative':")
            roll.new_cells(formula=code)
        model.export(path)
        return (path / "_mx_classes.py").read_text(encoding="utf-8")
    finally:
        model.close()


def _plan(source, *, width=5, months=5):
    sizes = {"month": months, "age": width, ("month", "age"): (months, width)}
    specs = {"spaces": {"Engine": {"cells_param_size": sizes}}}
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


@pytest.fixture(scope="module")
def dense_source(tmp_path_factory):
    return _export_source(tmp_path_factory, dense=True)


def test_dense_fold_shares_first_column_history(dense_source):
    result = _plan(dense_source)
    names = {cell.id: cell.site.cell for cell in result.cells}
    walk, = [guard for guard in result.guards if guard.kind == "dense_walk"]
    walk_id, weight_id, shift, prefix = walk.args
    assert (names[walk_id], names[weight_id], shift) == ("cohort", "weight", -1)
    assert [(names[read.args[0]], read.args[1]) for read in prefix] == [("entry", ())]
    folds = [guard.args for guard in result.guards if guard.kind == "dense_fold"]
    assert [(names[consumer], walk_id == producer, phase, tuple(names[i] for i, _ in weights))
            for consumer, producer, phase, _, weights in folds] == [
        ("sum_count", True, "build", ()), ("weighted", True, "ready", ("weight",)),
        ("adjusted", True, "ready", ("other_weight",)),
    ]


def test_shared_folds_keep_independent_state_and_lazy_weights(dense_source):
    result = _plan(dense_source)
    names = {cell.id: cell.site.cell for cell in result.cells}
    guard, = [guard for guard in result.guards if guard.kind == "shared_folds"]
    builder, members = guard.args
    assert names[builder] == "sum_count"
    assert [(names[consumer], site.cell, state, names[weight.args[0]], predicate.args[1].args[0])
            for consumer, site, state, weight, predicate in members] == [
        ("weighted", "weighted", ("value",), "weight", "amount"),
        ("adjusted", "adjusted", ("total", "correction"), "other_weight", "position"),
    ]


@pytest.mark.parametrize(("before", "after"), [
    ("part = position * _self.other_weight(age)",
     "part = position * _self.other_weight(age) + _self.seed()"),
    ("range(1, _self.width(month) + 1):\n            position",
     "range(2, _self.width(month) + 1):\n            position"),
])
def test_shared_folds_refuse_a_different_demand_or_additional_call(dense_source, before, after):
    modified = dense_source.replace(before, after)
    assert modified != dense_source
    result = _plan(modified)
    guard, = [guard for guard in result.guards if guard.kind == "shared_folds"]
    assert [member[1].cell for member in guard.args[1]] == ["weighted"]
    assert any(g.kind == "dense_fold" and g.site.cell == "adjusted" for g in result.guards)


@pytest.mark.parametrize(("before", "after"), [
    ("or age == 1:", "or age == 1 or age == 3:"),
    ("or age == 1:", "or (age == 2 and month < _self.entry()) or age == 1:"),
    ("_self.weight(age - 1)", "_self.weight(age)"),
])
def test_unproved_dense_walk_keeps_original_schedule(dense_source, before, after):
    modified = dense_source.replace(before, after)
    assert modified != dense_source
    assert not any(guard.kind.startswith("dense_") for guard in _plan(modified).guards)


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


def _activate(source, name, argument="month"):
    return source.replace("value = 0.0\n        for age", f"value = _self.{name}({argument})\n        for age")


def _refusal(source, reason, cell):
    with pytest.raises(Unsupported) as err:
        _plan(source)
    assert err.value.reason == reason
    assert err.value.site.cell == cell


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
    assert [[key.type for key in n.args[1]] for n in lookups] == [["i64", "i64"], ["i64"]]
    assert all(n.args[1][-1].tag == "narrow" for n in lookups)
    assert [n.args for n in nodes["indexed"] if n.tag == "attribute"] == [(("owner", "note"),)]
    assert any(n.tag == "op" and n.args[0] == "**" for n in nodes["decay"])


def test_report_refuses_unsafe_opaque_lookup_and_real_power(source):
    source = _activate(source, "decay")
    tuple_index = source.replace("_self.owner.row()[y]", "_self.owner.row()[y,]")
    assert tuple_index != source
    _refusal(tuple_index, "unsupported_report_lookup", "indexed")

    negative = source.replace("1.0 - min(_self.indexed(month), 1.0)", "0.0 - _self.indexed(month)")
    assert negative != source
    _refusal(negative, "unproven_report_cell_type", "decay")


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
    _refusal(changed, "unsupported_report_checked_power", "powered")

    exact = _plan(changed.replace("return result", "return float(result)"))
    assert [(thunk.path, thunk.type) for thunk in exact.thunks if thunk.axes] == [(("powered",), "f64")]


def test_lookup_indices_are_checked_as_native_demands(source):
    source = source.replace("value = 0.0\n        for age",
                            "value = float(_self.owner.row()[_self.width(month - 1)])\n        for age")
    with pytest.raises(Unsupported) as err:
        _plan(source)
    assert err.value.reason == "report_load_outside_bounds"


@pytest.mark.parametrize(("decay", "initial"), [
    ("return 2 ** (month - 1)", "0.0 + abs(decay(month))"),
    ("return (0.0 - float(month)) ** 0.5", "abs(decay(month))"),
    ("while False:\n        pass\n    return (0.0 - float(month)) ** 0.5", "abs(decay(month))"),
])
def test_ambiguous_power_is_refused_on_real_export(tmp_path_factory, decay, initial):
    source = _export_source(tmp_path_factory, decay=decay, initial=initial)
    _refusal(source, "unproven_report_cell_type", "decay")


@pytest.mark.parametrize("condition", ["month < 0", "month == 0"])
def test_exact_outer_float_keeps_original_lazy_power(tmp_path_factory, condition):
    decay = f"return float((0.0 ** (-1)) if {condition} else (2 ** (month - 1)))"
    source = _export_source(tmp_path_factory, decay=decay, initial="abs(decay(month))")
    result = _plan(source)
    assert [(thunk.path, thunk.type) for thunk in result.thunks if thunk.axes] == [(("decay",), "f64")]


@pytest.mark.parametrize("body", [
    "try:\n            if False:\n                return 1.0\n        except ValueError:\n            pass",
    "while False:\n            pass\n        if False:\n            return result\n        result = float(1)\n"
    "        return result",
    "result = float(1)\n        while False:\n            pass\n        if True:\n            import math as result\n"
    "        return result",
    "if False:\n            yield 1.0\n        while False:\n            pass\n        return 1.0",
])
def test_zero_axis_thunks_require_a_complete_dominating_type_proof(source, body):
    unsafe = source.replace("def _f_seed(_self):\n        return 0.0", f"def _f_seed(_self):\n        {body}")
    assert unsafe != source
    _refusal(_activate(unsafe, "seed", ""), "unproven_report_thunk_type", "seed")


def test_cold_return_proof_ignores_nested_function_returns(source):
    source = source.replace("def _f_seed(_self):\n        return 0.0",
                            "def _f_seed(_self):\n        while False:\n            pass\n"
                            "        def nested():\n            return 'inside another scope'\n"
                            "        if False:\n            return float(2)\n        return 1.0")
    result = _plan(_activate(source, "seed", ""))
    assert [(thunk.path, thunk.type) for thunk in result.thunks] == [(("extent",), "i64"), (("seed",), "f64")]


def test_owner_scalar_refuses_implicit_none(source):
    source = _activate(source, "indexed")
    source = source.replace("return int(10 ** 30)", "if False:\n            return int(10 ** 30)")
    _refusal(source, "unproven_report_owner_type", "indexed")


def test_horizon_requires_exact_integer_on_all_exits(source):
    prefix = "def _f_extent(_self):\n        "
    exact = source.replace(prefix + "return 5", prefix + "width = int(3)\n        return 2 * width - 1")
    result = _plan(exact)
    assert [(thunk.path, thunk.type) for thunk in result.thunks] == [(("extent",), "i64")]

    implicit = source.replace(prefix + "return 5", prefix + "if False:\n            return 5")
    _refusal(implicit, "unproven_report_thunk_type", "extent")

    guessed = source.replace(prefix + "return 5", prefix + "return 2 ** (-1)")
    _refusal(guessed, "unproven_report_cell_type", "extent")


def test_precision_sensitive_integer_true_division_refuses_before_sample(tmp_path_factory):
    source = _export_source(tmp_path_factory, decay="return 9007199254740991 + month + 2",
                            initial="10.0 if decay(month) / 3 == 3002399751580331.0 else 0.0")
    _refusal(source, "unproven_integer_division", "sum_count")


@pytest.mark.parametrize(("decay", "initial", "operator"), [
    ("return 4611686018427387904 + month", "float(decay(month) + decay(month))", "+"),
    ("return month - 4611686018427387904 - 4611686018427387904", "float(abs(decay(month)))", "abs"),
    ("return month - 9223372036854775808", "float(decay(month) // -1)", "//"),
    ("return month", "float(decay(month) // 0)", "//"),
    ("return month", "float(decay(month) % 0)", "%"),
    ("return 4611686018427387904 + month", "float(decay(month) * 3)", "*"),
])
def test_unsafe_intermediate_integer_ops_are_boxed(tmp_path_factory, decay, initial, operator):
    source = _export_source(tmp_path_factory, decay=decay, initial=initial)
    result = _plan(source)
    cell = next(c for c in result.cells if c.site.cell == "sum_count")
    assert any(n.tag == "op" and n.args[0] == operator and n.type == "pyint" for n in _tree(cell.body))


def test_exact_intermediate_narrows_only_after_cancellation(tmp_path_factory):
    source = _export_source(tmp_path_factory,
                            decay="return (9223372036854775807 + month + 2) - 9223372036854775807",
                            initial="float(decay(month))")
    result = _plan(source)
    cell = next(c for c in result.cells if c.site.cell == "decay")
    assert cell.type == "i64"
    value, = cell.body[-1].args
    assert (value.tag, value.type, value.args[0].tag, value.args[0].type) == ("narrow", "i64", "op", "pyint")


def test_wide_inputs_and_zero_axis_host_thunks_are_boxed(source):
    source = source.replace("def _f_seed(_self):\n        return 0.0",
                            "def _f_seed(_self):\n        return int(10 ** 30)")
    source = source.replace("value = 0.0\n        for age",
                            "value = float(_self.seed() + _self.balance)\n        for age")
    result = _plan(source)
    assert (("seed",), "pyint") in [(thunk.path, thunk.type) for thunk in result.thunks]
    assert [(item.path, item.dtype) for item in result.inputs] == [(("balance",), "pyint")]


def test_unbounded_indexed_thunk_and_public_integer_output_refuse(tmp_path_factory):
    source = _export_source(tmp_path_factory, decay="return int(10 ** 30)", initial="float(decay(month))")
    _refusal(source, "unproved_report_indexed_integer", "decay")

    source = _export_source(tmp_path_factory, decay="return 9223372036854775808 + month")
    exposed = source.replace("'Stock': [_self.sum_count(month)", "'Stock': [_self.decay(month)")
    exposed = exposed.replace("'Cumulative': [_self.reserve(month)", "'Cumulative': [_self.decay(month)")
    assert exposed != source
    _refusal(exposed, "unproved_report_integer_output", "decay")


def test_range_checks_signed_endpoints_only_when_nonempty(source):
    preamble = "value = 0.0\n        for probe in range({}, {}):\n            value = value + 1.0\n        for age"
    empty = source.replace("value = 0.0\n        for age", preamble.format(1, -(10 ** 30)))
    cell = next(c for c in _plan(empty).cells if c.site.cell == "sum_count")
    first_range = next(stmt for stmt in cell.body if stmt.tag == "range")
    assert first_range.args[2].type == "pyint"

    nonempty = source.replace("value = 0.0\n        for age", preamble.format(10 ** 30, 10 ** 30 + 1))
    _refusal(nonempty, "unproved_report_range_width", "sum_count")


def test_predecessor_uses_a_native_key_after_wide_intermediate(source):
    source = source.replace("_self.cohort(month - 1, age - 1)",
                            "_self.cohort(9223372036854775808 + month - 9223372036854775808 - 1, age - 1)")
    cell = next(c for c in _plan(source).cells if c.site.cell == "cohort")
    coordinate = next(stmt for stmt in cell.body if stmt.tag == "recur").args[0][0]
    assert coordinate.type == "i64"
    assert any(n.tag == "narrow" for n in _tree(coordinate))
    assert any(n.tag == "op" and n.type == "pyint" for n in _tree(coordinate))
