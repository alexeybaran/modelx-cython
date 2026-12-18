"""Adapt an exported model and its sample to the pinned monthly planner."""

import ast
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from modelx_cython.consts import MX_SELF, SPACE_PARAMS


_REFERENCE = "04ed423a047a0e8154727513223024a58da04fbe"
_logger = logging.getLogger(__name__)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checkout(spec_dir, options):
    root = (spec_dir / options["reference_checkout"]).resolve()
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot read the monthly planner checkout at {root}") from exc
    if head != _REFERENCE:
        raise ValueError(f"The monthly planner expects lifelib {_REFERENCE}, found {head}")
    return root / "devnotes/platform-study"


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
    bound_cells = options.get('bind_policy_cells', ())
    if not isinstance(bound_cells, (list, tuple)) or any(not isinstance(n, str) for n in bound_cells):
        raise ValueError('planner.bind_policy_cells must list parameterless Cells')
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
    dense_cells = options.get("dense_phases", ())
    if not isinstance(dense_cells, (list, tuple)) or any(not isinstance(n, str) for n in dense_cells):
        raise ValueError("planner.dense_phases must list Cells with a dense integer key")
    for name in dense_cells:
        names = tuple(p.arg for p in nodes[name].args.args[1:]) if name in nodes else ()
        sizes = cls.cells_arg_sizes.get(names)
        if len(names) != 2 or names[0] != axis or not sizes or sizes[1] < 1:
            raise ValueError(f"Dense phase {name!r} requires a month and one sized integer key")
        dense_phases[name] = dict(name=names[1], width=sizes[1])
    script = Path(__file__).with_name("_reference_planner.py")
    roots = [horizon, *(call[0] for call in results["calls"].values())]
    formulas, data_names = _extract(nodes, roots, data_ref)
    data = getattr(space, data_ref)
    results["points"] = len(getattr(data, spec.get("row_count_cell", "model_point_table"))())
    data_values, attributes = _sample_inputs(data, data_names - bound_fields.keys())
    for field in bound_fields.keys() & data_names:
        data_values[field] = dict(kind='array', dtype='int64', shape=[results['points']])
    formulas, input_counts = _fold_input_counts(formulas, data_values, attributes, options.get('input_counts', ()))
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
                   time_param=axis, horizon_cell=horizon, formulas=formulas, refs=ref_specs,
                   data=data_values, results=results, math_refs=math_refs, dense_phases=dense_phases)
    with TemporaryDirectory(prefix="mx2cy-monthly-") as work:
        result = subprocess.run([sys.executable, "-I", str(script), work],
                                input=json.dumps(request), capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Monthly planner failed for {spec['space']}:\n{result.stderr.strip()}")
        plan = _read(Path(work) / "schedule/model.json")
    if plan.get("mode") == "demand":
        _logger.info("Planned %d runtime-keyed Cells for %s", len(plan["demand_cells"]), spec["space"])
    else:
        _logger.info("Planned %d monthly phases for %s", len(plan["month"]["cells"]), spec["space"])
    arithmetic = study / "gpu-pilot/backends/cpp/pyrt.h"
    memoized = options.get('memoized_keys', ())
    if not isinstance(memoized, (list, tuple)) or any(not isinstance(n, str) for n in memoized):
        raise ValueError('planner.memoized_keys must list Cells with dense integer keys')
    for cell in plan['keyed_functions']:
        # A specialized instance keeps the original parameter names and
        # shares their normal Cell cache bounds.
        source = cell['formula'].partition('(')[0].removeprefix('def ')
        if source in memoized and cell['abi'] and all(kind == 'i64' for kind in cell['abi']):
            sizes = cls.cells_arg_sizes.get(tuple(cell['params']))
            if sizes:
                cell['memo_shape'] = list(sizes)
    for cell in plan['pure_functions']:
        source = cell['formula'].partition('(')[0].removeprefix('def ')
        if source in memoized:
            original_params = tuple(arg.arg for arg in nodes[source].args.args[1:])
            sizes = cls.cells_arg_sizes.get(original_params)
            if not cell['params'][1:] or sizes:
                cell['memo_shape'] = [sizes[original_params.index(param)] for param in cell['params'][1:]]
    assumptions = options.get('bind_monthly_inputs', ())
    if not isinstance(assumptions, (list, tuple)) or any(not isinstance(n, str) for n in assumptions):
        raise ValueError('planner.bind_monthly_inputs must list independent monthly Cells')
    found = set()
    for cell in plan['pure_functions']:
        source = cell['formula'].partition('(')[0].removeprefix('def ')
        if source in assumptions and len(cell['params']) == 1:
            cell['bind_monthly'] = True
            found.add(source)
    phase_inputs = set(assumptions) - found
    for cell in plan['month']['cells']:
        source = cell['formula'].partition('(')[0].removeprefix('def ')
        if source in phase_inputs:
            cell['bind_monthly'] = True
            found.add(source)
    if missing := set(assumptions) - found:
        raise ValueError(f'Monthly inputs require independent scalar Cells: {", ".join(sorted(missing))}')
    keyed_inputs = options.get('bind_keyed_inputs', ())
    if not isinstance(keyed_inputs, (list, tuple)) or any(not isinstance(n, str) for n in keyed_inputs):
        raise ValueError('planner.bind_keyed_inputs must list independent integer-keyed Cells')
    found = set()
    for cell in plan['keyed_functions']:
        source = cell['formula'].partition('(')[0].removeprefix('def ')
        if source in keyed_inputs and cell['abi'] == ['i64']:
            sizes = cls.cells_arg_sizes.get(tuple(cell['params']))
            if sizes:
                cell['bind_keys'] = sizes[0]
                found.add(source)
    if missing := set(keyed_inputs) - found:
        raise ValueError(f'Keyed inputs require a sized integer key: {", ".join(sorted(missing))}')
    bind_math = plan.get("mode") == "demand" or plan.get("structured_control")
    return plan, dict(spec, refs=refs, attribute_inputs=attributes,
                      math_refs=math_refs if bind_math else (), input_counts=input_counts,
                      bound_cells=bound_fields), arithmetic
