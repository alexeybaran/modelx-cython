"""Adapt an exported model and its sample to the packaged monthly planner."""

import ast
from copy import deepcopy
import math
from pathlib import Path
import sys

from modelx_cython.consts import MX_SELF, SPACE_PARAMS
from .report_contract import THRESHOLD_OPERATORS
from ._numeric import reference_key


def _names(options, key, description):
    names = options.get(key, ())
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) for n in names):
        raise ValueError(f"planner.{key} must list {description}")
    if len(set(names)) != len(names):
        raise ValueError(f"planner.{key} must list distinct names")
    return names


def _instances(cells):
    """Specialized instances retain the original Cell names."""
    for cell in cells:
        yield cell["source"], cell


class _Unbind(ast.NodeTransformer):
    """Translate the exported receiver-qualified names into planner names."""

    def __init__(self, formula, data_ref):
        self.formula = formula.name
        self.data_ref = data_ref
        self.locals = {node.id for node in ast.walk(formula) if isinstance(node, ast.Name)
                       and isinstance(node.ctx, ast.Store)}
        self.locals.update(node.arg for node in ast.walk(formula.args) if isinstance(node, ast.arg))

    def visit_Attribute(self, node):
        if not (isinstance(node.value, ast.Name) and node.value.id == MX_SELF):
            return self.generic_visit(node)
        name = "data" if node.attr == self.data_ref else node.attr
        if name in self.locals or (name == "data" and node.attr != self.data_ref):
            raise ValueError(f"{self.formula}: planner name {name!r} is shadowed")
        if not isinstance(node.ctx, ast.Load):
            raise ValueError(f"{self.formula}: monthly formulas cannot assign to {name!r}")
        return ast.copy_location(ast.Name(id=name, ctx=node.ctx), node)

    def visit_Name(self, node):
        if node.id == MX_SELF:
            raise ValueError(f"{self.formula}: the space is used as a value")
        return node


def _extract(nodes, roots, data_ref):
    pending = list(roots)
    formulas, data_names = {}, set()
    while pending:
        name = pending.pop()
        if name in formulas:
            continue
        if name not in nodes:
            raise ValueError(f"Monthly report references unknown Cell {name!r}")
        node = deepcopy(nodes[name])
        args = node.args
        if (node.decorator_list or args.posonlyargs or args.kwonlyargs or args.vararg
                or args.kwarg or not args.args or args.args[0].arg != MX_SELF):
            raise ValueError(f"{name}: unsupported exported Cell signature for the monthly planner")
        args.args.pop(0)
        node.name = name
        node = _Unbind(node, data_ref).visit(node)
        formulas[name] = ast.unparse(node) + "\n"
        # A raise carries a Cell error code in the schedule. Its diagnostic
        # expression is never evaluated by the native kernel.
        diagnostic = {id(child) for stmt in ast.walk(node) if isinstance(stmt, ast.Raise)
                      for child in ast.walk(stmt)}
        for child in ast.walk(node):
            if (id(child) not in diagnostic and isinstance(child, ast.Attribute)
                    and isinstance(child.value, ast.Name) and child.value.id == "data"):
                data_names.add(child.attr)
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                    and child.func.id in nodes):
                pending.append(child.func.id)
    return {name: formulas[name] for name in nodes if name in formulas}, data_names


def _sample_inputs(data, names):
    from ._numeric import is_series, monthly_array, scalar_origin

    metadata, attributes = {}, []
    for name in sorted(names):
        value = getattr(data, name)
        if callable(value):
            value = value()
        else:
            attributes.append(name)
        array = monthly_array(value, name)
        if array.dtype.kind in "biu":
            dtype = "int64"
        elif array.dtype.kind == "f":
            dtype = "float64"
        else:
            raise ValueError(f"Monthly planner input {name!r} has unsupported dtype {array.dtype}")
        if not array.ndim:
            metadata[name] = {"kind": "scalar", "value": array.item()}
        else:
            metadata[name] = {"kind": "array", "dtype": dtype, "shape": list(array.shape)}
        if array.dtype.kind == "b":
            metadata[name]["boolean"] = True
        if is_series(value):
            metadata[name]["label_lookup"] = True
        metadata[name]["scalar_origin"] = scalar_origin(value)
    return metadata, attributes


def _fold_input_counts(formulas, metadata, attributes, names):
    """Specialize side-effect-free integer counts from the bound Data space."""
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) for n in names):
        raise ValueError("planner.input_counts must list integer Data inputs")
    bindings = {}
    for name in names:
        field = metadata.get(name, {})
        if field.get('kind') != 'scalar' or type(field.get('value')) is not int:
            raise ValueError(f"Input count {name!r} must be a scalar integer")
        bindings[name] = field['value']
    if not bindings:
        return formulas, bindings

    class Counts(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if ast.unparse(node.value) == 'data' and node.attr in bindings and node.attr in attributes:
                return ast.copy_location(ast.Constant(bindings[node.attr]), node)
            return self.generic_visit(node)

        def visit_Call(self, call):
            f = call.func
            if not call.args and not call.keywords:
                if (isinstance(f, ast.Attribute) and ast.unparse(f.value) == 'data'
                        and f.attr in bindings and f.attr not in attributes):
                    return ast.copy_location(ast.Constant(bindings[f.attr]), call)
                if isinstance(f, ast.Name) and f.id in folded:
                    return ast.copy_location(ast.Constant(folded[f.id]), call)
            call = self.generic_visit(call)
            if (isinstance(f, ast.Name) and f.id == 'int' and len(call.args) == 1 and not call.keywords
                    and isinstance(call.args[0], ast.Constant) and type(call.args[0].value) is int):
                return ast.copy_location(call.args[0], call)
            return call

    folded = {}
    trees = {name: ast.parse(source) for name, source in formulas.items()}
    while True:
        size = len(folded)
        for name, tree in trees.items():
            function, = Counts().visit(tree).body
            body = function.body[1:] if ast.get_docstring(function) else function.body
            if (not function.args.args and len(body) == 1 and isinstance(body[0], ast.Return)
                    and isinstance(body[0].value, ast.Constant) and type(body[0].value.value) is int):
                folded[name] = body[0].value.value
        if len(folded) == size:
            break
    return {name: ast.unparse(tree)+'\n' for name, tree in trees.items()}, bindings


def _report(options):
    quantities = options.get("quantities")
    if not isinstance(quantities, dict):
        raise ValueError("planner.quantities must map report names to Cell calls")
    calls = {name: [call] if isinstance(call, str) else call for name, call in quantities.items()}
    names = list(calls)
    months = options.get("months")
    if type(months) is not int or not 0 < months <= sys.maxsize or not names:
        raise ValueError("Monthly planner requires a positive horizon and at least one report quantity")
    if any(not isinstance(call, (tuple, list)) or not call or not isinstance(call[0], str)
           for call in calls.values()):
        raise ValueError("Each report call must name a Cell and may supply extra arguments")
    return {"T": months, "quantities": names, "calls": calls}


def _check_report_cells(results, formulas, axis, horizon):
    if horizon not in formulas or len(formulas[horizon].args.args) != 1:
        raise ValueError(f"Monthly planner horizon {horizon!r} must be a parameterless Cell")
    for quantity, call in results["calls"].items():
        cell = formulas.get(call[0])
        args = cell.args.args[1:] if cell is not None else []
        if not args or args[0].arg != axis or len(args) != len(call):
            raise ValueError(f"Report quantity {quantity!r} must call a monthly Cell with its extra arguments")


def make_plan(request):
    from modelx_cython._monthly.planner import export_report
    engine = request.get("engine", "isl")
    if engine not in ("isl", "demand"):
        raise ValueError(f"Unknown monthly planner engine {engine!r}")
    try:
        plan = export_report(request, fixed=engine == "isl")
    except (ValueError, TypeError) as exc:
        if engine == "isl":
            raise ValueError(f"Fixed ISL report unavailable: {exc}") from exc
        raise
    if (plan.get("format"), plan.get("version")) != ("modelx-monthly", 1):
        raise ValueError("Incompatible monthly plan version")
    return plan


def _bind_policy_cells(nodes, data_ref, parameter, options, horizon):
    bind_horizon = options.get('bind_horizon', False)
    if type(bind_horizon) is not bool:
        raise ValueError('planner.bind_horizon must be a Boolean')
    bound_cells = _names(options, "bind_policy_cells", "parameterless Cells")
    bound_fields = {}
    for cell in (*bound_cells, *((horizon,) if bind_horizon else ())):
        if cell not in nodes or len(nodes[cell].args.args) != 1:
            raise ValueError(f'Bound policy Cell {cell!r} must have no parameters')
        field = f'_mx_bound_{cell}'
        bound_fields[field] = cell
        formula = deepcopy(nodes[cell])
        formula.body = ast.parse(
            f'return {MX_SELF}.{data_ref}.{field}()[{MX_SELF}.{parameter}]'
        ).body
        nodes[cell] = formula
    return bound_fields


def _sized_monthly_domains(sizes_by_params, nodes, axis):
    domains = {}
    for cell, node in nodes.items():
        names = tuple(p.arg for p in node.args.args[1:])
        if (len(names) == 2 and names[0] == axis
                and (sizes := sizes_by_params.get(names)) and sizes[1] > 0):
            domains[cell] = dict(name=names[1], width=sizes[1])
    return domains


def _dense_phases(options, domains, nodes, axis, input_counts):
    dense_phases = {}
    triangular = _names(options, "triangular_phases", "Cells keyed from zero to the current month")
    for name in (*_names(options, "dense_phases", "Cells with a dense integer key"), *triangular):
        if name not in domains:
            raise ValueError(f"Dense phase {name!r} requires a month and one sized integer key")
        dense_phases[name] = dict(domains[name])
        if name in triangular:
            dense_phases[name]["triangular"] = True
    # A two- or higher-dimensional Cell may have a dense first key plus
    # finite timing labels. Require a verified width from a bound Data input.
    axes = options.get("dense_input_axes", {})
    if not isinstance(axes, dict) or not all(isinstance(v, str) for v in axes.values()):
        raise ValueError("dense_input_axes must map Cell names to bound count names")
    for name, count in axes.items():
        args = nodes[name].args.args[1:] if name in nodes else []
        if (len(args) < 2 or args[0].arg != axis or count not in input_counts
                or input_counts[count] <= 0):
            raise ValueError(f"Invalid dense input axis for {name!r}")
        dense_phases[name] = dict(name=args[1].arg, width=input_counts[count])
    if set(axes).intersection(triangular):
        raise ValueError("Triangular keys cannot also have a bound dense input axis")
    return dense_phases, triangular


def _apply_reuse(plan, cls, nodes, options):
    memoized = _names(options, "memoized_keys", "Cells with dense integer keys")
    monthly = set(_names(options, "bind_monthly_inputs", "independent monthly Cells"))
    bound = set()
    for source, cell in _instances(plan["pure_functions"]):
        if source in memoized:
            original = tuple(arg.arg for arg in nodes[source].args.args[1:])
            sizes = cls.cells_arg_sizes.get(original)
            keys = cell["params"][1:]
            if not keys or sizes:
                cell["memo_shape"] = [sizes[original.index(key)] for key in keys]
        if source in monthly and len(cell["params"]) == 1:
            cell["bind_monthly"] = True
            bound.add(source)
    # Prefer pure instances. Bind *all* matching phases for remaining names.
    phase_inputs = monthly - bound
    for source, cell in _instances(plan["month"]["cells"]):
        if source in phase_inputs:
            cell["bind_monthly"] = True
            bound.add(source)
    if missing := monthly - bound:
        raise ValueError(f'Monthly inputs require independent scalar Cells: {", ".join(sorted(missing))}')
    keyed = set(_names(options, "bind_keyed_inputs", "independent integer-keyed Cells"))
    bound = set()
    for source, cell in _instances(plan["keyed_functions"]):
        if source not in memoized and source not in keyed:
            continue
        sizes = cls.cells_arg_sizes.get(tuple(cell["params"]))
        if sizes and source in memoized and cell["abi"] and all(kind == "i64" for kind in cell["abi"]):
            cell["memo_shape"] = list(sizes)
        if sizes and source in keyed and cell["abi"] == ["i64"]:
            cell["bind_keys"] = sizes[0]
            bound.add(source)
    if missing := keyed - bound:
        raise ValueError(f'Keyed inputs require a sized integer key: {", ".join(sorted(missing))}')
    from modelx_cython._monthly.materialize import choose_reuse
    choose_reuse(plan, cls.cells_arg_sizes, memoized, options.get("reuse_budget_bytes", 0))


def _configure(plan, options, bound_fields, dense_phases, opening, budget, engine):
    if engine == "demand":
        from modelx_cython.demand_loops import DEFAULT_LIMITS
        plan["demand_limits"] = dict(DEFAULT_LIMITS, **options.get("demand_limits", {}))
        plan["errors"]["flags"].update(CYCLE=128, KEYS=65536, DEPTH=131072, RETRIES=262144, BYTES=524288)
    if dense_phases:
        scheduled = {source for source, cell in _instances(plan["month"]["cells"])
                     if cell.get("dense")}
        if missing := dense_phases.keys() - scheduled:
            raise ValueError(f"Unused or unspecialized dense phases: {sorted(missing)}")
    for option in ("binding_scope", "binding_budget_bytes", "fuse_reductions"):
        if option in options:
            plan[option] = options[option]
    if opening:
        plan["month"]["start"]["opening_months"] = opening
    if budget is not None:
        plan["workspace_budget_bytes"] = budget
    for key in ("bound_override", *THRESHOLD_OPERATORS):
        if key in options:
            value = options[key]
            if not isinstance(value, str) or engine != "isl":
                raise ValueError(f"planner.{key} requires a name and the fixed ISL engine")
            if key == "bound_override" and value not in bound_fields.values():
                raise ValueError("planner.bound_override must name a bound policy Cell")
            if key in THRESHOLD_OPERATORS and [q["name"] for q in plan["quantities"]] != [value]:
                raise ValueError(f"planner.{key} must select the single requested quantity")
            plan[key] = value


def _describe(plan, report, results, engine, limit_source, parameter, bound_fields, spec, data_values):
    if [q["name"] for q in plan["quantities"]] != list(report.columns):
        raise ValueError(f"{report.output}: the plan changed the requested report columns")
    shape = [results["points"], len(report.columns), results["T"]]
    fields = plan["inputs"]["fields"]
    input_bytes = sum(8 * math.prod(f["shape"]) for f in fields if f["role"] != "scalar")
    description = report.describe()
    for quantity in plan["quantities"]:
        description["columns"][quantity["name"]]["root"] = quantity["cell"]
    plan["report"] = dict(description, engine=engine, shape=shape, input_array_bytes=input_bytes,
                          output_bytes=8 * math.prod(shape), capacity_source=limit_source,
                          item_parameter=parameter, bound_policy_cells=list(bound_fields.values()),
                          row_count_cell=spec.get("row_count_cell", "model_point_table"),
                          input_fields=sorted(data_values))


def create_plan(spec, unit, space_class, model):
    """Plan a report from the authored Cells and the sampled Data space."""
    if "output" in spec:
        # Direct staging callers may pass a literal spec without using TransSpec.
        from modelx_cython.config import _report_spec

        spec = _report_spec(spec)
    else:
        from modelx_cython.report_contract import validate_report
        validate_report(spec)
    options = spec["planner"]
    space = model._mx_spaces[spec["space"]]
    params = getattr(sys.modules[type(space).__module__], f"{SPACE_PARAMS}_{spec['space']}", ())
    if len(params) != 1:
        raise ValueError("The monthly planner requires one item parameter")
    data_ref = spec.get("data_ref", "data")
    cls = unit.module_info.classes[space_class]
    methods = unit.module_info.cell_formulas[space_class]
    nodes = {name: methods[name] for name in cls.cells if name in methods}
    report = None
    if "output" in spec:
        from modelx_cython.report_discovery import discover_report

        report = discover_report(spec["output"], nodes, space, cls.refs, spec.get("columns"))
        for key, value in (("axis", report.axis), ("horizon_cell", report.horizon)):
            if key in options and options[key] != value:
                raise ValueError(f"{report.output}: planner.{key} conflicts with {value!r}")
        space_spec = unit.module_info.spec.get_spec(cls.fqname)
        months, limit_source = report.month_limit(options, nodes, space_spec)
        options = dict(options, axis=report.axis, horizon_cell=report.horizon, months=months,
                       quantities=report.quantities(nodes, cls.refs))
    results = _report(options)
    axis = options.get("axis", "t")
    horizon = options.get("horizon_cell", "proj_len")
    _check_report_cells(results, nodes, axis, horizon)
    bound_fields = _bind_policy_cells(nodes, data_ref, params[0], options, horizon)
    roots = [horizon, *(call[0] for call in results["calls"].values())]
    first = options.get("start_cell")
    if first is not None:
        if not isinstance(first, str) or first not in nodes or len(nodes[first].args.args) != 1:
            raise ValueError("start_cell must name a parameterless Cell")
        roots.append(first)
    opening = options.get("opening_months", 0)
    if type(opening) is not int or not 0 <= opening < 2**31 or (opening and first is None):
        raise ValueError("opening_months requires a start_cell and a nonnegative integer limit")
    budget = options.get("workspace_budget_bytes")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("workspace_budget_bytes must be a nonnegative integer")
    formulas, data_names = _extract(nodes, roots, data_ref)
    if report is not None:
        for name in formulas:
            if name in cls.cells and not cls.cells[name].has_formula_def:
                raise ValueError(f"{report.output}: uncached Cell {name!r} cannot be shared by a scheduled report")
    unused = set(bound_fields) - data_names
    if unused:
        names = sorted(bound_fields[name] for name in unused)
        raise ValueError(f"Unused bound policy Cells outside the report: {names}")
    data = getattr(space, data_ref)
    results["points"] = len(getattr(data, spec.get("row_count_cell", "model_point_table"))())
    data_values, attributes = _sample_inputs(data, data_names - bound_fields.keys())
    for field in bound_fields.keys() & data_names:
        data_values[field] = dict(kind='array', dtype='int64', shape=[results['points']])
    formulas, input_counts = _fold_input_counts(formulas, data_values, attributes, options.get('input_counts', ()))
    cache_domains = _sized_monthly_domains(cls.cells_arg_sizes, nodes, axis)
    declared_domains = {name: domain for name, domain in
                        _sized_monthly_domains(cls.declared_cells_arg_sizes, nodes, axis).items()
                        if domain == cache_domains.get(name)}
    dense_phases, triangular = _dense_phases(options, cache_domains, nodes, axis, input_counts)
    refs, ref_specs, math_refs = {}, {}, []
    for name in cls.refs:
        if name in (data_ref, params[0]):
            continue
        value = getattr(space, name)
        if value is math:
            math_refs.append(name)
        encoded = reference_key(value)
        if encoded is not None:
            refs[name] = encoded
            ref_specs[name] = dict(kind=encoded[0], value=encoded[1])
    request = dict(space=spec["space"], item_param=params[0],
                   time_param=axis, horizon_cell=horizon, start_cell=first, formulas=formulas, refs=ref_specs,
                   data=data_values, results=results, math_refs=math_refs, dense_phases=dense_phases,
                   sized_monthly_domains=declared_domains)
    limits = options.get("policy_bounds", {})
    if not isinstance(limits, dict):
        raise ValueError("planner.policy_bounds must map integer Cells to inclusive bounds")
    request["policy_bounds"] = limits
    request["capture_events"] = options.get("capture_events", False)
    engine = options.get("engine", "isl")
    if engine == "demand" and (first is not None or limits or triangular or budget is not None):
        raise ValueError("start_cell and policy domain contracts require the ISL report engine")
    request["engine"] = engine
    try:
        plan = make_plan(request)
    except (ValueError, TypeError) as exc:
        target = spec.get("output", spec["space"])
        raise ValueError(f"Monthly planner failed for {target}: {exc}") from exc
    _configure(plan, options, bound_fields, dense_phases, opening, budget, engine)
    _apply_reuse(plan, cls, nodes, options)
    if report is not None:
        _describe(plan, report, results, engine, limit_source, params[0], bound_fields, spec, data_values)
    arithmetic = Path(__file__).with_name("_monthly") / "pyrt.h"
    bind_math = plan.get("mode") == "demand" or plan.get("structured_control")
    return plan, dict(spec, refs=refs, attribute_inputs=attributes,
                      math_refs=math_refs if bind_math else (), input_counts=input_counts,
                      bound_cells=bound_fields), arithmetic
