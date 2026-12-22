"""Adapt an exported model and its sample to the pinned monthly planner."""

import ast
from copy import deepcopy
import hashlib
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from modelx_cython.consts import MX_SELF, SPACE_PARAMS


_logger = logging.getLogger(__name__)


# Identify the planner by the sources it loads, including uncommitted patches.
_ISL_SOURCES = (
    "authoring-trial/lower.py",
    "authoring-trial/py/model.py",
    "end-to-end-trial/py/compiler.py",
    "end-to-end-trial/py/models.py",
    "gpu-pilot/backends/cpp/gen.py",
    "gpu-pilot/backends/cpp/pyrt.h",
    "gpu-pilot/backends/reference/precision.py",
    "gpu-pilot/looptool/__init__.py",
    "gpu-pilot/looptool/absint.py",
    "gpu-pilot/looptool/emit_cs.py",
    "gpu-pilot/looptool/emit_cuda.py",
    "gpu-pilot/looptool/emit_ilgpu.py",
    "gpu-pilot/looptool/export_schedule.py",
    "gpu-pilot/looptool/model.py",
    "gpu-pilot/looptool/schedule.py",
    "gpu-pilot/looptool/stable_forms.py",
    "next/acceptance.py",
    "next/regression.py",
    "verified/derive.py",
    "verified/experiment.py",
    "verified/oracle.py",
    "verified/strict/check.py",
)
_ISL_DIGEST = "05707f69cd4c0b018acd40381b586ac2d245568a6c7c8700a0769b186ac686ae"


def _checkout(spec_dir, options):
    study = (spec_dir / options["reference_checkout"]).resolve() / "devnotes/platform-study"
    digest = hashlib.sha256()
    for name in _ISL_SOURCES:
        path = study / name
        if not path.is_file():
            raise ValueError(f"Missing monthly planner input {path}")
        digest.update(path.read_text(encoding="utf-8").encode())
    if digest.hexdigest() != _ISL_DIGEST:
        raise ValueError(f"Expected the pinned ISL planner sources in {study}")
    return study


def _names(options, key, description):
    names = options.get(key, ())
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) for n in names):
        raise ValueError(f"planner.{key} must list {description}")
    return names


def _instances(cells):
    """Specialized instances retain the original formula and parameter names."""
    for cell in cells:
        yield cell["formula"].partition("(")[0].removeprefix("def "), cell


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


def _reference_value(value):
    if type(value) is float:
        return {"kind": "float", "value": value.hex()}
    if type(value) in (bool, int):
        return {"kind": type(value).__name__, "value": value}
    if isinstance(value, tuple) and all(type(item) is int for item in value):
        return {"kind": "inttuple", "value": value}
    return None


def _sample_inputs(data, names):
    metadata, attributes = {}, []
    for name in sorted(names):
        value = getattr(data, name)
        if callable(value):
            value = value()
        else:
            attributes.append(name)
        array = np.asarray(value)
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
    if type(months) is not int or months <= 0 or not names:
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


def create_plan(spec_dir, spec, unit, space_class, model):
    """Plan a report from the authored Cells and the sampled Data space."""
    options = spec["planner"]
    if not isinstance(options, dict) or "reference_checkout" not in options:
        raise ValueError("prepared_loop.planner requires a reference_checkout")
    if "profile" in options:
        raise ValueError("Apply model-specific formula changes before export and specify planner.months and planner.quantities")
    if sys.version_info < (3, 9):
        raise ValueError("The monthly planner needs Python 3.9 or later")
    study = _checkout(spec_dir, options)
    results = _report(options)
    space = model._mx_spaces[spec["space"]]
    params = getattr(sys.modules[type(space).__module__], f"{SPACE_PARAMS}_{spec['space']}", ())
    if len(params) != 1:
        raise ValueError("The monthly planner requires one item parameter")
    data_ref = spec.get("data_ref", "data")
    axis = options.get("axis", "t")
    horizon = options.get("horizon_cell", "proj_len")
    cls = unit.module_info.classes[space_class]
    methods = unit.module_info.cell_formulas[space_class]
    nodes = {name: methods[name] for name in cls.cells if name in methods}
    _check_report_cells(results, nodes, axis, horizon)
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
            f'return {MX_SELF}.{data_ref}.{field}()[{MX_SELF}.{params[0]}]'
        ).body
        nodes[cell] = formula
    dense_phases = {}
    for name in _names(options, "dense_phases", "Cells with a dense integer key"):
        names = tuple(p.arg for p in nodes[name].args.args[1:]) if name in nodes else ()
        sizes = cls.cells_arg_sizes.get(names)
        if len(names) != 2 or names[0] != axis or not sizes or sizes[1] < 1:
            raise ValueError(f"Dense phase {name!r} requires a month and one sized integer key")
        dense_phases[name] = dict(name=names[1], width=sizes[1])
    script = Path(__file__).with_name("_reference_planner.py")
    roots = [horizon, *(call[0] for call in results["calls"].values())]
    first = options.get("start_cell")
    if first is not None:
        if not isinstance(first, str) or first not in nodes or len(nodes[first].args.args) != 1:
            raise ValueError("start_cell must name a parameterless Cell")
        roots.append(first)
    formulas, data_names = _extract(nodes, roots, data_ref)
    data = getattr(space, data_ref)
    results["points"] = len(getattr(data, spec.get("row_count_cell", "model_point_table"))())
    data_values, attributes = _sample_inputs(data, data_names - bound_fields.keys())
    for field in bound_fields.keys() & data_names:
        data_values[field] = dict(kind='array', dtype='int64', shape=[results['points']])
    formulas, input_counts = _fold_input_counts(formulas, data_values, attributes, options.get('input_counts', ()))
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
    refs, ref_specs, math_refs = {}, {}, []
    for name in cls.refs:
        if name in (data_ref, params[0]):
            continue
        value = getattr(space, name)
        if value is math:
            math_refs.append(name)
        encoded = _reference_value(value)
        if encoded is not None:
            refs[name], ref_specs[name] = value, encoded
    request = dict(study=str(study), space=spec["space"], item_param=params[0],
                   time_param=axis, horizon_cell=horizon, start_cell=first, formulas=formulas, refs=ref_specs,
                   data=data_values, results=results, math_refs=math_refs, dense_phases=dense_phases)
    with TemporaryDirectory(prefix="mx2cy-monthly-") as work:
        result = subprocess.run([sys.executable, "-I", str(script), work],
                                input=json.dumps(request), capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Monthly planner failed for {spec['space']}:\n{result.stderr.strip()}")
        plan = json.loads((Path(work) / "schedule/model.json").read_text(encoding="utf-8"))
    if plan.get("mode") == "demand":
        if options.get("require_isl") or first is not None:
            raise ValueError(f"Fixed ISL report unavailable: {plan.get('fallback_reason')}")
        _logger.info("Planned %d runtime-keyed Cells for %s", len(plan["demand_cells"]), spec["space"])
    else:
        _logger.info("Planned %d monthly phases for %s", len(plan["month"]["cells"]), spec["space"])
    arithmetic = study / "gpu-pilot/backends/cpp/pyrt.h"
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
    bind_math = plan.get("mode") == "demand" or plan.get("structured_control")
    return plan, dict(spec, refs=refs, attribute_inputs=attributes,
                      math_refs=math_refs if bind_math else (), input_counts=input_counts,
                      bound_cells=bound_fields), arithmetic
