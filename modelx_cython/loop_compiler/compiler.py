# SPDX-License-Identifier: LGPL-3.0-only
"""Stage a native prepared report using the shared ISL control renderer."""

import ast
import hashlib
import json
import re
import sys
from textwrap import indent

from modelx_cython import __version__
from modelx_cython.report_contract import VERSION
from modelx_cython._isl import LOOP_PREFIX, iterators, render

from .frontend import CompileError, Frontend
from .ir import Cell
from .scheduling import schedule
from .runtime import formula_signature, runtime_identity, space_signature
from .symbolic import extent


_TYPES = {"f64": ("double", "float64"), "i64": ("long long", "int64"), "bool": ("unsigned char", "uint8")}

_SCALAR_OPERATIONS = {
    "pow_float_int": '''cdef extern from *:
    """
    #include <math.h>
    /* A constant exponent must still use libm. Under -fno-math-errno,
       a compiler can replace pow(x, 2) with a differently rounded x*x. */
    static double (*volatile _mx_report_libm_pow)(double, double) = &pow;
    """
    double _mx_report_libm_pow(double, double) noexcept nogil

cdef inline double _native_pow_float_int(double base, double exponent) except? -1:
    if base == 0.0 and exponent < 0:
        raise ZeroDivisionError("0.0 cannot be raised to a negative power")
    cdef double value = _mx_report_libm_pow(base, exponent)
    if _isinf(value) and _isfinite(base):
        raise OverflowError("Numerical result out of range")
    return value
''',
    "f64_float": "cdef inline double _native_f64_float(double a) noexcept: return a",
    "f64_abs": "cdef inline double _native_f64_abs(double a) noexcept: return _fabs(a)",
    "f64_min": "cdef inline double _native_f64_min(double a, double b) noexcept: return b if b < a else a",
    "f64_max": "cdef inline double _native_f64_max(double a, double b) noexcept: return b if b > a else a",
}


def _tuple(items):
    return "(" + "".join(f"{item}, " for item in items) + ")"


def _interior(lines, depth=1):
    return indent("\n".join(lines or ["pass"]), "    " * depth)


def _exception_spec(kind):
    # Check Python's error indicator only on the sentinel path. A reserve
    # of -1 is a legitimate amount, so the sentinel must be conditional.
    if kind == "object":
        return ""
    return " except? 255" if kind == "unsigned char" else " except? -1"


class Emitter:
    def __init__(self, graph, plan):
        self.graph = graph
        self.plan = plan
        self.cells = list(graph.cells.values())
        self.stored = [cell for cell in self.cells if cell.name not in graph.deferred]
        self.operations = [graph.operations[name] for name, sites in plan["operation_sites"].items() if sites]
        self.inputs = list(graph.inputs.values())
        self.input_ranges = {graph.inputs[name].identifier: limits
                             for name, limits in graph.input_ranges.items()}
        self.trial_inputs = {name: graph.inputs[name] for name in sorted(graph.trial_inputs)}
        self.slots = plan["storage"]
        self.reusable = set(plan["trial_invariants"])
        self.cached_outputs = [output for output in graph.outputs if output.cell.name in self.reusable]
        self.output_ids = {}
        self.selections = {}
        # A projected record may supply an original NumPy scalar even if
        # its declared field type is f64. Keep that scalar's operators.
        fields = {call["reader"] for call in graph.calls if call["field"] is not None}
        self.boxed = graph.object_cells | graph.scalar_readers | graph.operation_cells | fields
        self.scalar_operations = set()
        for i, out in enumerate(graph.outputs):
            key = f"_out{i}"
            self.output_ids[out.name] = key
            self.selections[key] = {axis: extent(value, graph.symbols) for axis, value in out.at.items()}

    def params(self, text):
        return re.sub(r"\b_n[0-9]+\b", lambda m: "self." + m[0], text)

    def storage_type(self, cell):
        if cell.name in self.graph.object_cells:
            return "object", "object"
        return _TYPES[cell.dtype]

    def result_type(self, cell):
        return self.storage_type(cell)[0]

    def accessor(self, name, reader, tensor):
        is_cell = isinstance(tensor, Cell)
        # A diagnostic output can require the original NumPy/Python scalar.
        # It must not change the Cython promotions or checked overflow at
        # independent uses of the same input or intermediate.
        if is_cell and (tensor.dtype is None or tensor.name in self.graph.records
                        or tensor.name in self.graph.array_records):
            # Projection of a component happens after loading the record.
            ctype = "object"
        elif is_cell:
            ctype = (self.result_type(tensor) if reader.name in self.graph.object_cells or reader.name in self.graph.scalar_readers
                     else _TYPES[tensor.dtype][0])
        else:
            ctype = (self.input_type(tensor) if reader.name in self.graph.scalar_readers
                     else _TYPES[tensor.dtype][0])
        if tensor.dtype == "bool" and ctype != "object":
            ctype = "bint" if is_cell else "object"
        args = [f"i{i}" for i in range(len(tensor.bounds))]
        signature = ", ".join(["self"] + [f"Py_ssize_t {arg}" for arg in args])
        if is_cell and tensor.name in self.graph.deferred:
            value = f"self._eval_{tensor.identifier}({', '.join(args)})"
        else:
            offset = self.params(tensor.offset(args, self.slots.get(tensor.identifier)))
            value = f"self._value_{tensor.identifier}[{offset}]"
            if tensor.dtype == "bool" and not is_cell:
                value = f"_boolean_scalar({value})"
        checks = []
        if self.graph.check_slots and is_cell and tensor.name not in self.graph.deferred:
            # Verify both ring occupancy and logical identity, including
            # one-slot projections and sparse full-storage diagnostics.
            ident = tensor.identifier
            for arg, start, bound in zip(args, tensor.starts, tensor.bounds):
                checks.extend([f"if not {self.params(start)} <= {arg} < {self.params(bound)}:",
                               f"    raise IndexError('Read outside {tensor.name} domain')"])
            checks.append(f"slot = {offset}")
            predicates = [f"self._keys_{ident}[slot, 0] == 0"] + [
                f"self._keys_{ident}[slot, {i}] != {arg}" for i, arg in enumerate(args, 1)]
            checks.extend(["if " + " or ".join(predicates) + ":",
                           f"    raise RuntimeError('Unwritten or overwritten slot for {tensor.name}', "
                           f"{_tuple(args)})"])
        return (f"    cdef inline {ctype} {name}({signature}){_exception_spec(ctype)}:\n"
                + _interior(checks + [f"return {value}"], 2))

    def input_type(self, tensor):
        return "object" if tensor.identifier in self.graph.scalar_inputs else _TYPES[tensor.dtype][0]

    def provenance(self, tensor):
        key = self.graph.input_keys[tensor.identifier]
        return (f"boolean_provenance={tensor.dtype == 'bool'}, "
                f"numeric_provenance={tensor.identifier in self.graph.scalar_inputs}, "
                f"key_range={self.graph.key_requirements.get(key)!r}")

    def operation(self, call):
        cell = self.by_id[call["name"]]
        args = call["args"]
        kind = self.result_type(cell)
        result = f"_result_{kind.replace(' ', '_')}"
        ident = cell.identifier
        yield f"{result} = self._eval_{ident}({', '.join(args)})"
        if cell.name not in self.graph.deferred:
            address = self.params(cell.offset(args, self.slots[ident]))
            yield f"self._value_{ident}[{address}] = {result}"
            if self.graph.check_slots:
                yield f"self._keys_{ident}[{address}, 0] = 1"
                for axis, arg in enumerate(args, 1):
                    yield f"self._keys_{ident}[{address}, {axis}] = {arg}"
        for out in self.graph.outputs:
            if out.cell is not cell:
                continue
            key = self.output_ids[out.name]
            coordinates = [f"({value}) - ({self.params(start)})" if start != "0" else value
                           for axis, value, start in zip(cell.args, args, cell.starts) if axis not in out.at]
            checks = [f"({value}) == self._select{key}_{i}" for i, (axis, value) in enumerate(
                (pair for pair in zip(cell.args, args) if pair[0] in out.at))]
            offset = "0"
            for value, bound in zip(coordinates, out.shape):
                offset = f"({offset} * {self.params(bound)} + ({value}))"
            if checks:
                yield f"if {' and '.join(checks)}:"
            value = f"bool({result})" if out.cell.dtype == "bool" and kind == "object" else result
            if kind == "object" and out.cell.dtype in (None, "f64"):
                value = f"_checked_float({result}, {cell.name!r})"
            yield ("    " if checks else "") + f"{key}[{offset}] = {value}"

    def workspace(self):
        return "\n".join(self._declarations() + self._binding() + self._evaluators()
                         + self._run() + self._projection())

    def _declarations(self):
        graph = self.graph
        lines = ["@cython.final", "cdef class _Workspace:",
                 "    cdef public object input_bytes, workspace_bytes, cache_bytes"]
        if self.reusable:
            lines += ["    cdef bint _cached", "    cdef dict _cached_outputs"]
        lines.extend(f"    cdef Py_ssize_t {symbol}" for symbol in graph.symbols.values())
        for out in graph.outputs:
            key = self.output_ids[out.name]
            lines.extend(f"    cdef Py_ssize_t _select{key}_{i}" for i in range(len(out.at)))
        lines.extend(f"    cdef object {name}" for name, _ in graph.operations.values())
        lines.extend(f"    cdef object {name}_factory"
                     for name, spec in graph.operations.values() if spec.get("factory"))
        lines.extend(f"    cdef object _default_{tensor.identifier}"
                     for tensor in self.trial_inputs.values())
        for tensor in self.inputs:
            kind = self.input_type(tensor)
            declaration = "object" if kind == "object" else f"const {kind}[::1]"
            lines.append(f"    cdef {declaration} _value_{tensor.identifier}")
        for cell in self.stored:
            kind, _ = self.storage_type(cell)
            lines.append(f"    cdef {kind}[::1] _value_{cell.identifier}")
            if graph.check_slots:
                lines.append(f"    cdef long long[:, ::1] _keys_{cell.identifier}")
        return lines

    def _binding(self):
        graph = self.graph
        # Replaced Cells still supply the parameters and defaults of a call.
        formulas = sorted({graph.formula_origins.get(cell.name, cell.name) for cell in self.cells}
                          - graph.cell_inputs.keys())
        signatures = {name: formula_signature(graph.formulas[name][1], exported=True)
                      for name in formulas}
        self.plan["formula_signatures"] = signatures
        scopes = {scope[:i] for scope in graph.reachable_spaces for i in range(1, len(scope) + 1)}
        spaces = {}
        for scope in sorted(scopes):
            name = ".".join(scope)
            try:
                defaults = map(ast.literal_eval, graph.space_defaults[scope])
                spaces[name] = space_signature(graph.spaces[scope], defaults, scope in graph.item_spaces)
            except (TypeError, ValueError) as exc:
                raise CompileError(f"{name}: cannot validate exported Space defaults") from exc
        self.plan["space_signatures"] = spaces
        evidence = self.plan["space_export_evidence"]
        init = [f"_check_binding_versions(model, {graph.binding_versions!r})",
                f"_check_live_inputs(model, {signatures!r}, {graph.alias_targets!r}, "
                f"{spaces!r}, {evidence!r}, __package__)",
                "self.input_bytes = 0",
                "self.workspace_bytes = 0", "self.cache_bytes = 0"]
        if self.reusable:
            init += ["self._cached = False", "self._cached_outputs = {}"]
        for symbol, source in graph.parameters.values():
            init.append(f"self.{symbol} = _parameter(model, {source!r})")
        for condition in graph.preconditions:
            init += [f"if not ({self.params(condition)}):",
                     f"    raise ValueError({('Report parameter constraint failed: ' + condition)!r})"]
        for cell in self.stored:
            shape = self.params(_tuple(cell.allocation_widths(self.slots[cell.identifier])))
            init.append(f"_length_{cell.identifier} = _size({shape})")
            fixed, count, stride = self.plan["slot_layout"][cell.identifier]
            init.append(f"self.workspace_bytes += _slot_bytes(_length_{cell.identifier}, "
                        f"{fixed}, {graph.batch_width(count)}, {stride})")
        reserved_cache = []
        for out in self.cached_outputs:
            shape = self.params(_tuple(out.shape))
            itemsize = 1 if out.cell.dtype == "bool" else 8
            reserved_cache.append(f"{itemsize} * _size({shape})")
        required = " + ".join(["self.workspace_bytes"] + reserved_cache)
        init.append(f"_check_workspace_budget({graph.workspace_budget!r}, {required})")
        for symbol, spec in self.operations:
            binding = symbol + "_factory" if spec.get("factory") else symbol
            init.append(f"self.{binding} = _resolve(model, {spec['source']!r})")
            init.extend([f"if not callable(self.{binding}):",
                         f"    raise TypeError('Expected callable for {binding}')"])
        for tensor in self.inputs:
            _, dtype = _TYPES[tensor.dtype]
            shape = self.params(_tuple(tensor.bounds))
            limits = self.input_ranges.get(tensor.identifier)
            init.append(f"owner = _bind(model, {tensor.source!r}, {shape}, {dtype!r}, {limits!r}, "
                        f"{self.provenance(tensor)})")
            init.append(f"self._value_{tensor.identifier} = owner")
            init.append("self.input_bytes += owner.nbytes")
            if tensor in self.trial_inputs.values():
                init.append(f"self._default_{tensor.identifier} = owner")
        for cell in self.stored:
            _, dtype = self.storage_type(cell)
            init.append(f"owner = np.empty(_length_{cell.identifier}, dtype={dtype!r})")
            init.append(f"self._value_{cell.identifier} = owner")
            if graph.check_slots:
                init.append(f"self._keys_{cell.identifier} = np.empty((_length_{cell.identifier}, "
                            f"{1 + len(cell.args)}), dtype=np.int64)")
        for out in graph.outputs:
            key = self.output_ids[out.name]
            selections = self.selections[key]
            selected = ((axis, bound, start) for axis, bound, start in zip(out.cell.args, out.cell.bounds, out.cell.starts)
                        if axis in selections)
            for i, (axis, bound, start) in enumerate(selected):
                init.append(f"self._select{key}_{i} = _selection({self.params(selections[axis])}, "
                            f"{self.params(bound)}, {self.params(start)})")
        init.append(f"_check_binding_versions(model, {graph.binding_versions!r})")
        return ["    def __init__(self, model):", _interior(init, 2)]

    def _evaluators(self):
        graph = self.graph
        lines = [self.accessor(name, reader, source) for name, (reader, source) in graph.load_sites.items()]
        for cell in self.cells:
            kind = self.result_type(cell)
            args = ", ".join(["self"] + [f"Py_ssize_t v_{arg}" for arg in cell.args])
            lines.append(f"    cdef inline {kind} _eval_{cell.identifier}({args}){_exception_spec(kind)}:")
            locals_ = []
            for name in sorted(cell.locals):
                local_type = cell.local_types.get(name)
                ctype = _TYPES[local_type][0] if local_type in ("f64", "i64") else "object"
                locals_.append(f"cdef {ctype} v_{name}")
            native = cell.native or ["return 0"]
            if cell.name not in graph.object_cells and cell.name not in graph.scalar_readers:
                # Native integer expressions already use Cython overflowcheck.
                native = [line.replace("_checked_integer(", "(") for line in native]
            def operation(match):
                name = match[1]
                boxed = cell.name in self.boxed
                self.scalar_operations.add((name, boxed))
                return ("_boxed_" if boxed else "_native_") + name + "("

            native = [re.sub(r"_mx_(pow_float_int|f64_(?:float|abs|min|max))\(", operation, line)
                      for line in native]
            if cell.dtype == "bool" and kind != "object":
                native = [line.replace("return ", "return bool(", 1) + ")"
                          if line.lstrip().startswith("return ") else line for line in native]
            lines.append(_interior(locals_ + native, 2))
        return lines

    def _run(self):
        graph = self.graph
        begin = []
        cleanup = []
        supported = tuple(self.trial_inputs)
        begin += [f"if set(trial).difference({supported!r}):",
                  "    raise ValueError('Unknown trial input')"]
        for name, tensor in self.trial_inputs.items():
            ident = tensor.identifier
            _, dtype = _TYPES[tensor.dtype]
            limits = self.input_ranges.get(ident)
            begin.extend([f"if {name!r} in trial:",
                          f"    self._value_{ident} = _bind_value(trial[{name!r}], {name!r}, (), {dtype!r}, {limits!r}, "
                          f"{self.provenance(tensor)})"])
            cleanup.append(f"self._value_{ident} = self._default_{ident}")
        for name, spec in self.operations:
            if spec.get("factory"):
                if spec.get("partition_by"):
                    begin.append(f"self.{name} = {{}}")
                else:
                    begin.extend([f"self.{name} = self.{name}_factory()",
                                  f"if not callable(self.{name}):",
                                  f"    raise TypeError('Operation factory {name} must return a callable')"])
                cleanup.append(f"self.{name} = None")
        for cell in self.stored:
            if graph.check_slots:
                clear = f"np.asarray(self._keys_{cell.identifier})[:, 0].fill(0)"
                if cell.name in self.reusable:
                    begin += ["if not self._cached:", "    " + clear]
                else:
                    begin.append(clear)
            if (cell.name in graph.records or
                    (cell.name in graph.array_records and cell.name not in self.plan["trial_retained"])):
                cleanup.append(f"np.asarray(self._value_{cell.identifier}).fill(None)")
        body = begin + ["return self._project()"]
        if cleanup:
            body = ["try:"] + ["    " + line for line in body] + ["finally:"] + ["    " + line for line in cleanup]
        return ["    def run(self, trial):", _interior(body, 2)]

    def _projection(self):
        graph = self.graph
        iterator_names = set(iterators(self.plan["control"]))
        if self.plan["trial_control"] is not None:
            iterator_names.update(iterators(self.plan["trial_control"]))
        run = [f"cdef Py_ssize_t {iterator}" for iterator in sorted(iterator_names)]
        run.extend(f"cdef Py_ssize_t {LOOP_PREFIX}{symbol}" for symbol in graph.symbols.values())
        run.extend(f"cdef {kind} _result_{kind.replace(' ', '_')}" for kind, _ in _TYPES.values())
        if graph.object_cells:
            run.append("cdef object _result_object")
        run.extend(f"{LOOP_PREFIX}{symbol} = self.{symbol}" for symbol in graph.symbols.values())
        returns = []
        for out in graph.outputs:
            key = self.output_ids[out.name]
            kind, dtype = _TYPES[out.cell.dtype or "f64"]
            shape = self.params(_tuple(out.shape))
            allocation = f"np.empty({shape}, dtype={dtype!r})"
            if out in self.cached_outputs:
                allocation = f"self._cached_outputs[{out.name!r}].copy() if self._cached else {allocation}"
            run.extend([f"{key}_owner = {allocation}",
                        f"cdef {kind}[::1] {key} = {key}_owner.reshape(-1)"])
            conversion = ".view(np.bool_)" if out.cell.dtype == "bool" else ""
            returns.append(f"{out.name!r}: {key}_owner{conversion}")
        self.by_id = {cell.identifier: cell for cell in self.cells}
        if self.reusable:
            run.append("if self._cached:")
            run += list(render(self.plan["trial_control"], self.operation))
            run.append("else:")
            run += list(render(self.plan["control"], self.operation))
            entries = ", ".join(f"{out.name!r}: {self.output_ids[out.name]}_owner.copy()"
                                for out in self.cached_outputs)
            run.extend(["    self._cached_outputs = {" + entries + "}",
                        "    self.cache_bytes = sum([array.nbytes for array in self._cached_outputs.values()])",
                        "    self._cached = True"])
        else:
            run += list(render(self.plan["control"], self.operation, ""))
        run.append("return {" + ", ".join(returns) + "}")
        return ["    cdef object _project(self):", _interior(run, 2)]

    def source(self):
        workspace = self.workspace()
        operations = []
        if any(not boxed for _, boxed in self.scalar_operations):
            operations.append("from libc.math cimport fabs as _fabs, isinf as _isinf, isfinite as _isfinite")
        for name, boxed in sorted(self.scalar_operations):
            if not boxed:
                operations.append(_SCALAR_OPERATIONS[name])
            elif name == "pow_float_int":
                operations.append("cdef inline object _boxed_pow_float_int(object a, object b): return a ** b")
            else:
                builtin = name.removeprefix("f64_")
                args = "a, b" if builtin in ("min", "max") else "a"
                parameters = ", ".join("object " + arg for arg in args.split(", "))
                operations.append(f"cdef inline object _boxed_{name}({parameters}): return {builtin}({args})")
        for kind, predicate in (("boxed", True), ("native", False)):
            self.plan[f"{kind}_power_sites"] = [
                dict(cell=name, line=line, column=column)
                for (name, line, column), native in sorted(self.graph.power_sites.items())
                if (not native or name in self.boxed) == predicate
            ]
        return """# cython: language_level=3, overflowcheck=True, cdivision=False
# Generated by modelx-cython.
cimport cython
import json
from threading import RLock
import numpy as np

from modelx_cython.loop_compiler.runtime import (
    bind as _bind, bind_value as _bind_value, boolean_scalar as _boolean_scalar,
    check_binding_versions as _check_binding_versions, check_live_inputs as _check_live_inputs,
    check_workspace_budget as _check_workspace_budget,
    checked_integer as _checked_integer, check_runtime as _check_runtime, checked_float as _checked_float,
    slot_bytes as _slot_bytes, snapshot as _snapshot,
    operation_batch as _operation_batch, operation_record as _operation_record,
    operation_instance as _operation_instance, operation_value as _operation_value,
    parameter as _parameter, resolve as _resolve, selection as _selection, size as _size,
)

""" + f"_check_runtime({self.plan['runtime_sha256']!r})\n" + "\n".join(operations) + "\n" + workspace + "\n\n" + f"_PLAN = {json.dumps(self.plan, sort_keys=True)!r}\n" + """

class PreparedReport:
    def __init__(self, model):
        self._model = model
        self._lock = RLock()
        self._workspace = None
        self._output_bytes = 0
        self._running = False
        self.rebind()

    def rebind(self):
        with self._lock:
            if self._running:
                raise RuntimeError("The prepared report is running")
            if self._model is None:
                raise RuntimeError("The prepared report is closed")
            replacement = _Workspace(self._model)
            self._workspace = replacement
            self._output_bytes = 0

    def close(self):
        with self._lock:
            if self._running:
                raise RuntimeError("The prepared report is running")
            self._workspace = None
            self._model = None
            self._output_bytes = 0

    def run(self, *, trial=None):
        with self._lock:
            if self._workspace is None:
                raise RuntimeError("The prepared report is closed")
            if self._running:
                raise RuntimeError("The prepared report is running")
            self._running = True
            try:
                result = self._workspace.run({} if trial is None else dict(trial))
            finally:
                self._running = False
            self._output_bytes = sum(array.nbytes for array in result.values())
            return result

    def memory_stats(self):
        with self._lock:
            ws = self._workspace
            return {"input_bytes": ws.input_bytes if ws is not None else 0,
                    "workspace_bytes": ws.workspace_bytes if ws is not None else 0,
                    "cached_output_bytes": ws.cache_bytes if ws is not None else 0,
                    "output_bytes": self._output_bytes}

    def plan(self):
        return json.loads(_PLAN)
"""


def stage_generic_report(model_path, units, options):
    if sys.version_info < (3, 9):
        raise ValueError("The generic prepared report compiler requires Python 3.9 or later")
    graph = Frontend(units, options)
    from modelx_cython._export_evidence import verified_spaces

    scopes = {".".join(space[:i]) for space in graph.reachable_spaces for i in range(1, len(space) + 1)}
    evidence = verified_spaces(model_path, sorted(scopes))
    plan = schedule(graph)
    plan.update(format="modelx-generic-loop", version=2, contract_version=VERSION, scheduler="isl",
                compiler_version=__version__, binding_versions=graph.binding_versions,
                space_export_evidence=evidence,
                runtime_sha256=runtime_identity(), coordinate_arithmetic=graph.key_requirements,
                storage_mode=graph.storage, check_slots=graph.check_slots,
                reference_targets=graph.alias_targets,
                workspace_budget_bytes=graph.workspace_budget,
                statements={cell.identifier: cell.name for cell in graph.cells.values()},
                sources={cell.identifier: cell.location for cell in graph.cells.values()},
                source_sha256={unit.fqname: hashlib.sha256(unit.source.encode()).hexdigest() for unit in units},
                calls=graph.calls, accesses=graph.accesses, object_cells=sorted(graph.object_cells),
                scalar_inputs=sorted(name for name, item in graph.inputs.items()
                                     if item.identifier in graph.scalar_inputs),
                result_types={cell.name: ("ndarray" if cell.name in graph.array_records else
                                          "batch" if "batch" in graph.records.get(cell.name, {}) else
                                          "record" if cell.name in graph.records else cell.dtype or "scalar")
                              for cell in graph.cells.values()},
                outputs=[dict(name=out.name, cell=out.cell.name, at=out.at) for out in graph.outputs],
                inputs={name: dict(source=tensor.source, type=tensor.dtype, shape=tensor.bounds,
                                   range=graph.input_ranges.get(name), trial=name in graph.trial_inputs)
                        for name, tensor in graph.inputs.items()},
                context=str(graph.context), parameters=graph.parameters,
                operations={name: spec for name, (_, spec) in graph.operations.items()})
    emitter = Emitter(graph, plan)
    filename = "_mx_prepared_loop.pyx"
    (model_path / filename).write_text(emitter.source(), encoding="utf-8")
    (model_path / "_mx_prepared_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return model_path.relative_to(model_path.parent) / filename
