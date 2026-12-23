# SPDX-License-Identifier: LGPL-3.0-only
"""Stage a native prepared report using the shared ISL control renderer."""

import hashlib
import json
import re
import sys
from textwrap import indent

from modelx_cython._isl import LOOP_PREFIX, iterators, render

from .frontend import Frontend
from .ir import Cell
from .scheduling import schedule
from .symbolic import extent


_TYPES = {"f64": ("double", "float64"), "i64": ("long long", "int64"), "bool": ("unsigned char", "uint8")}


def _tuple(items):
    return "(" + "".join(f"{item}, " for item in items) + ")"


def _interior(lines, depth=1):
    return indent("\n".join(lines or ["pass"]), "    " * depth)


class Emitter:
    def __init__(self, graph, plan):
        self.graph = graph
        self.plan = plan
        self.cells = list(graph.cells.values())
        self.inputs = list(graph.inputs.values())
        self.input_ranges = {graph.inputs[name].identifier: limits
                             for name, limits in graph.input_ranges.items()}
        self.trial_inputs = {name: graph.inputs[name] for name in sorted(graph.trial_inputs)}
        self.slots = plan["storage"]
        self.reusable = set(plan["trial_invariants"])
        self.cached_outputs = [output for output in graph.outputs if output.cell.name in self.reusable]
        self.shapes = {}
        self.output_ids = {}
        self.selections = {}
        for i, out in enumerate(graph.outputs):
            key = f"_out{i}"
            self.output_ids[out.name] = key
            self.shapes[key] = tuple(bound if start == "0" else f"({bound} - {start})"
                                     for arg, bound, start in zip(out.cell.args, out.cell.bounds, out.cell.starts)
                                     if arg not in out.at)
            self.selections[key] = {axis: extent(value, graph.symbols) for axis, value in out.at.items()}

    def params(self, text):
        return re.sub(r"\b_n[0-9]+\b", lambda m: "self." + m[0], text)

    def storage_type(self, cell):
        if cell.name in self.graph.object_cells:
            return "object", "object"
        return _TYPES[cell.dtype]

    def result_type(self, cell):
        return self.storage_type(cell)[0]

    def accessor(self, tensor, slots=None):
        is_cell = isinstance(tensor, Cell)
        ctype = self.result_type(tensor) if is_cell else _TYPES[tensor.dtype][0]
        if tensor.dtype == "bool" and ctype != "object":
            ctype = "bint" if is_cell else "object"
        args = [f"i{i}" for i in range(len(tensor.bounds))]
        signature = ", ".join(["self"] + [f"Py_ssize_t {arg}" for arg in args])
        if is_cell and tensor.name in self.graph.deferred:
            value = f"self._eval_{tensor.identifier}({', '.join(args)})"
        else:
            offset = self.params(tensor.offset(args, slots))
            value = f"self._value_{tensor.identifier}[{offset}]"
            if tensor.dtype == "bool" and not is_cell:
                value = f"_boolean_scalar({value})"
        return f"    cdef {ctype} _read_{tensor.identifier}({signature}) except *:\n        return {value}"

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
        for out in self.graph.outputs:
            if out.cell is not cell:
                continue
            key = self.output_ids[out.name]
            coordinates = [f"({value}) - ({self.params(start)})" if start != "0" else value
                           for axis, value, start in zip(cell.args, args, cell.starts) if axis not in out.at]
            checks = [f"({value}) == self._select{key}_{i}" for i, (axis, value) in enumerate(
                (pair for pair in zip(cell.args, args) if pair[0] in out.at))]
            offset = "0"
            for value, bound in zip(coordinates, self.shapes[key]):
                offset = f"({offset} * {self.params(bound)} + ({value}))"
            if checks:
                yield f"if {' and '.join(checks)}:"
            value = f"bool({result})" if out.cell.dtype == "bool" and kind == "object" else result
            yield ("    " if checks else "") + f"{key}[{offset}] = {value}"

    def workspace(self):
        graph = self.graph
        stored = [cell for cell in self.cells if cell.name not in graph.deferred]
        lines = ["cdef class _Workspace:", "    cdef public object input_bytes, workspace_bytes, cache_bytes"]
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
            kind, _ = _TYPES[tensor.dtype]
            lines.append(f"    cdef const {kind}[::1] _value_{tensor.identifier}")
        for cell in stored:
            kind, _ = self.storage_type(cell)
            lines.append(f"    cdef {kind}[::1] _value_{cell.identifier}")
        lines.append("    def __init__(self, model):")
        init = ["self.input_bytes = 0", "self.workspace_bytes = 0", "self.cache_bytes = 0"]
        if self.reusable:
            init += ["self._cached = False", "self._cached_outputs = {}"]
        for symbol, source in graph.parameters.values():
            init.append(f"self.{symbol} = _parameter(model, {source!r})")
        for condition in graph.preconditions:
            init += [f"if not ({self.params(condition)}):",
                     f"    raise ValueError({('Report parameter constraint failed: ' + condition)!r})"]
        for cell in stored:
            shape = self.params(_tuple(cell.allocation_widths(self.slots[cell.identifier])))
            init.append(f"_length_{cell.identifier} = _size({shape})")
            kind, _ = self.storage_type(cell)
            itemsize = "np.dtype(object).itemsize" if kind == "object" else (1 if cell.dtype == "bool" else 8)
            init.append(f"self.workspace_bytes += {itemsize} * _length_{cell.identifier}")
        reserved_cache = []
        for out in self.cached_outputs:
            shape = self.params(_tuple(self.shapes[self.output_ids[out.name]]))
            itemsize = 1 if out.cell.dtype == "bool" else 8
            reserved_cache.append(f"{itemsize} * _size({shape})")
        required = " + ".join(["self.workspace_bytes"] + reserved_cache)
        init.append(f"_check_workspace_budget({graph.workspace_budget!r}, {required})")
        for symbol, spec in graph.operations.values():
            binding = symbol + "_factory" if spec.get("factory") else symbol
            init.append(f"self.{binding} = _resolve(model, {spec['source']!r})")
            init.extend([f"if not callable(self.{binding}):",
                         f"    raise TypeError('Expected callable for {binding}')"])
        for tensor in self.inputs:
            _, dtype = _TYPES[tensor.dtype]
            shape = self.params(_tuple(tensor.bounds))
            limits = self.input_ranges.get(tensor.identifier)
            init.append(f"owner = _bind(model, {tensor.source!r}, {shape}, {dtype!r}, {limits!r}, "
                        f"boolean_provenance={tensor.dtype == 'bool'})")
            init.append(f"self._value_{tensor.identifier} = owner")
            init.append("self.input_bytes += owner.nbytes")
            if tensor in self.trial_inputs.values():
                init.append(f"self._default_{tensor.identifier} = owner")
        for cell in stored:
            _, dtype = self.storage_type(cell)
            init.append(f"owner = np.empty(_length_{cell.identifier}, dtype={dtype!r})")
            init.append(f"self._value_{cell.identifier} = owner")
        for out in graph.outputs:
            key = self.output_ids[out.name]
            selections = self.selections[key]
            selected = ((axis, bound, start) for axis, bound, start in zip(out.cell.args, out.cell.bounds, out.cell.starts)
                        if axis in selections)
            for i, (axis, bound, start) in enumerate(selected):
                init.append(f"self._select{key}_{i} = _selection({self.params(selections[axis])}, "
                            f"{self.params(bound)}, {self.params(start)})")
        lines.append(_interior(init, 2))
        for tensor in self.inputs:
            lines.append(self.accessor(tensor))
        for cell in self.cells:
            lines.append(self.accessor(cell, self.slots.get(cell.identifier)))
            kind = self.result_type(cell)
            args = ", ".join(["self"] + [f"Py_ssize_t v_{arg}" for arg in cell.args])
            lines.append(f"    cdef {kind} _eval_{cell.identifier}({args}) except *:")
            locals_ = [f"cdef object v_{name}" for name in sorted(cell.locals)]
            native = cell.native or ["return 0"]
            if cell.dtype == "bool" and kind != "object":
                native = [line.replace("return ", "return bool(", 1) + ")"
                          if line.lstrip().startswith("return ") else line for line in native]
            lines.append(_interior(locals_ + native, 2))
        lines.append("    def run(self, trial):")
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
                          f"boolean_provenance={tensor.dtype == 'bool'})"])
            cleanup.append(f"self._value_{ident} = self._default_{ident}")
        for name, spec in graph.operations.values():
            if spec.get("factory"):
                if spec.get("partition_by"):
                    begin.append(f"self.{name} = {{}}")
                else:
                    begin.extend([f"self.{name} = self.{name}_factory()",
                                  f"if not callable(self.{name}):",
                                  f"    raise TypeError('Operation factory {name} must return a callable')"])
                cleanup.append(f"self.{name} = None")
        if cleanup:
            lines.append(_interior(["try:"] + ["    " + item for item in begin + ["return self._project()"]]
                                   + ["finally:"] + ["    " + item for item in cleanup], 2))
        else:
            lines.append(_interior(begin + ["return self._project()"], 2))
        lines.append("    cdef object _project(self):")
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
            kind, dtype = _TYPES[out.cell.dtype]
            shape = self.params(_tuple(self.shapes[key]))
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
        lines.append(_interior(run, 2))
        return "\n".join(lines)

    def source(self):
        return """# cython: language_level=3, overflowcheck=True, cdivision=False
# Generated by modelx-cython.
import json
from threading import RLock
import numpy as np

from modelx_cython.loop_compiler.runtime import (
    bind as _bind, bind_value as _bind_value, boolean_scalar as _boolean_scalar,
    check_workspace_budget as _check_workspace_budget,
    operation_instance as _operation_instance, operation_value as _operation_value,
    parameter as _parameter, resolve as _resolve, selection as _selection, size as _size,
)

""" + self.workspace() + "\n\n" + f"_PLAN = {json.dumps(self.plan, sort_keys=True)!r}\n" + """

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
    plan = schedule(graph)
    plan.update(format="modelx-generic-loop", version=1, scheduler="isl",
                trial_cache=graph.trial_cache, workspace_budget_bytes=graph.workspace_budget,
                statements={cell.identifier: cell.name for cell in graph.cells.values()},
                sources={cell.identifier: cell.location for cell in graph.cells.values()},
                source_sha256={unit.fqname: hashlib.sha256(unit.source.encode()).hexdigest() for unit in units},
                accesses=graph.accesses, object_cells=sorted(graph.object_cells),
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
