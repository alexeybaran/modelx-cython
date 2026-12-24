# SPDX-License-Identifier: LGPL-3.0-only
"""Read exported Space and Cell formulas and recover their integer accesses."""

import ast
from copy import copy, deepcopy

import islpy as isl

from modelx_cython._isl import FiniteRelation
from modelx_cython._formula_semantics import (
    ResolvedCall, analyze_flow, fresh_name, local_bindings, truth_contexts, validate_flow,
)
from modelx_cython.consts import FORMULA_PREF, MX_SPACE_MOD, MX_SYS_MOD, SPACE_PARAMS, SPACE_PREF
from modelx_cython.export_compat import report_tree

from .ir import Cell, Input, Output
from .key_contract import CoordinateProof
from .symbolic import IntegerAnalysis, extent


# C interprets the positive magnitude of -9223372036854775808LL as unsigned.
# The cast keeps Cython from folding this back into that out-of-range literal.
_SIGNED_MIN = "((<long long>-9223372036854775807) - 1)"


class CompileError(ValueError):
    """The selected report cannot be lowered without changing its semantics."""


def _identifier(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise CompileError(f"Expected an identifier, got {name!r}")
    return name


def _attribute_path(node, *, binding=False):
    """Only bound data paths may contain a zero-argument call or string key."""
    parts = []
    while not isinstance(node, ast.Name):
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif binding and isinstance(node, ast.Call) and not node.args and not node.keywords:
            node = node.func
        elif (binding and isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
              and isinstance(node.slice.value, str)):
            parts.append(node.slice.value)
            node = node.value
        else:
            return []
    return [node.id, *reversed(parts)]


def _body(formula):
    body = formula.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        return body[1:]
    return body


def _arguments(node):
    if node.posonlyargs or node.kwonlyargs or node.vararg or node.kwarg:
        raise CompileError("Only positional parameters are supported in prepared Cells")
    return tuple(arg.arg for arg in node.args)


# Bottom of the inference lattice. No return from this recursive edge has
# been seen yet. None instead means an actual value of undetermined type.
_PENDING = object()


def _common_type(kinds):
    if _PENDING in kinds:
        kinds = kinds - {_PENDING}
        if not kinds:
            return _PENDING
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds and kinds <= {"bool", "i64"}:
        return "i64"
    return None


def _check_integer_literals(tree, source):
    """Keep integer literals representable in generated signed arithmetic."""
    negatives = {node.operand for node in ast.walk(tree)
                 if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = -node.value if node in negatives else node.value
            if not -(2**63) <= value < 2**63:
                raise CompileError(f"{source}:{node.lineno}: integer literal {value} exceeds int64")


def _expression_kind(node, resolve):
    """Scalar operator types shared by source inference and lowered reads."""
    if isinstance(node, ast.Constant):
        return {bool: "bool", int: "i64", float: "f64"}.get(type(node.value))
    if isinstance(node, ast.Compare) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
        return "bool"
    if isinstance(node, ast.IfExp):
        return _common_type({resolve(node.body), resolve(node.orelse)})
    if isinstance(node, ast.BoolOp):
        return _common_type({resolve(value) for value in node.values})
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        kind = resolve(node.operand)
        return "i64" if kind == "bool" else kind
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            return "f64"
        if isinstance(node.op, ast.Pow):
            base = resolve(node.left)
            if isinstance(node.right, ast.Constant) and type(node.right.value) is int:
                if node.right.value >= 0:
                    return "i64" if base == "bool" else base
            return "f64" if base == "f64" else None
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
            kinds = {resolve(node.left), resolve(node.right)}
            if "f64" in kinds:
                return "f64"
            if _PENDING in kinds:
                return _PENDING
            return "i64" if kinds <= {"i64", "bool"} else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("abs", "min", "max"):
            kind = _common_type({resolve(arg) for arg in node.args})
            # abs(True) is an int. NumPy Boolean paths keep object dispatch.
            return "i64" if node.func.id == "abs" and kind == "bool" else kind
        return {"int": "i64", "float": "f64", "bool": "bool"}.get(node.func.id)
    return None


class Frontend:
    def __init__(self, units, options):
        from modelx_cython.report_contract import validate_planner
        try:
            validate_planner(options, "generic")
        except ValueError as exc:
            raise CompileError(str(exc)) from exc
        self.options = deepcopy(options)
        self.binding_versions = options.get("binding_versions", {})
        self._configure_domains(options)
        self._collect_export(units)
        self._bind_inputs(options.get("inputs", {}))
        self._bind_operations(options.get("operations", {}))
        self._check_bindings()
        self._analyze_outputs(options.get("outputs", {}))
        self._check_operations()
        self._prove_storage()

    def _configure_domains(self, options):
        self.ctx = isl.Context()
        self.storage = options.get("storage", "compact")
        self.check_slots = options.get("check_slots", False)
        if self.storage not in ("compact", "full") or type(self.check_slots) is not bool:
            raise CompileError("storage must be 'compact' or 'full' and check_slots must be a Boolean")
        self.key_requirements = {}
        self.trial_cache = options.get("trial_cache", "retain")
        if self.trial_cache not in ("retain", "recompute"):
            raise CompileError("trial_cache must be 'retain' or 'recompute'")
        self.workspace_budget = options.get("workspace_budget_bytes")
        if self.workspace_budget is not None and (
                type(self.workspace_budget) is not int or self.workspace_budget < 0):
            raise CompileError("workspace_budget_bytes must be a nonnegative integer")
        self.axes = options.get("axes", {})
        self.parameters = {
            _identifier(name): (f"_n{i}", value)
            for i, (name, value) in enumerate(options.get("parameters", {}).items())
        }
        if self.axes.keys() & self.parameters.keys():
            raise CompileError("An axis and integer parameter cannot share a name")
        self.symbols = {name: symbol for name, (symbol, _) in self.parameters.items()}
        self.prefix = "[" + ", ".join(self.symbols.values()) + "] -> "
        self.constraints = " and ".join(f"0 <= {p} <= 2147483647" for p in self.symbols.values())
        self.context = isl.Set(self.prefix + "{ : " + (self.constraints or "1 = 1") + " }", self.ctx)
        # A literal binding cannot vary on rebind. Its exact value often
        # proves a timing code or a terminal boundary without author hints.
        for i, (name, (_, source)) in enumerate(self.parameters.items()):
            if not isinstance(source, str):
                if type(source) is not int or not 0 <= source < 2**31:
                    raise CompileError(f"Invalid report integer parameter {name!r}")
                self.context = self.context.fix_val(isl.dim_type.param, i, source)
        self.preconditions = []
        context_space = isl.LocalSpace.from_space(self.context.get_space())
        parameters = {name: isl.Aff.var_on_domain(context_space, isl.dim_type.param, i).to_pw_aff()
                      for i, name in enumerate(self.parameters)}
        analysis = IntegerAnalysis(self.context.get_space(), parameters)
        for text in options.get("constraints", ()):
            condition = ast.parse(text, mode="eval").body
            _check_integer_literals(condition, "Report constraint")
            yes, no = analysis.split(condition, self.context, {})
            if not yes.is_disjoint(no):
                raise CompileError(f"Unresolved parameter constraint {text!r}")
            if any(not isinstance(node, (ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare,
                                         ast.Name, ast.Constant, ast.Load, ast.operator,
                                         ast.boolop, ast.unaryop, ast.cmpop))
                   or (isinstance(node, ast.Name) and node.id not in self.symbols)
                   for node in ast.walk(condition)):
                raise CompileError(f"Unsupported parameter constraint {text!r}")
            for node in ast.walk(condition):
                if isinstance(node, ast.Name):
                    node.id = self.symbols[node.id]
            self.preconditions.append(ast.unparse(condition).replace(str(-(2**63)), _SIGNED_MIN))
            self.context = yes
        if self.context.is_empty():
            raise CompileError("Report parameter constraints have no solution")

    def _collect_export(self, units):
        self.formulas = {}
        self.synthetic = {}
        self.array_records = {}
        self.numpy_refs = set()
        self.formula_origins = {}
        self.spaces = {}
        self.space_refs = {}
        self.alias_targets = {}
        self.reachable_spaces = set()
        self.relative_refs = set()
        self.space_defaults = {}
        self.item_spaces = set()
        for unit in units:
            *package, module = unit.fqname.split(".")
            if module != MX_SPACE_MOD:
                continue
            ancestors = tuple(name[3:] for name in package[1:])
            tree = report_tree(unit.source)
            params = {}
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                    key = stmt.targets[0].id
                    if key.startswith(SPACE_PARAMS + "_"):
                        params[key[len(SPACE_PARAMS) + 1:]] = tuple(ast.literal_eval(stmt.value))
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name.startswith(SPACE_PREF):
                    self._collect_space(ancestors, stmt, params)

    def _collect_space(self, ancestors, stmt, params):
        name = stmt.name[len(SPACE_PREF):]
        scope = ancestors + (name,)
        self.spaces[scope] = params.get(name, ())
        enter = next((fn for fn in stmt.body if isinstance(fn, ast.FunctionDef)
                      and fn.name == "__call__"), None)
        if enter is not None:
            self.item_spaces.add(scope)
        self.space_defaults[scope] = tuple(enter.args.defaults) if enter is not None else ()
        for fn in stmt.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name not in (
                    "_mx_assign_refs", "_mx_copy_refs"):
                continue
            for assignment in fn.body:
                if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
                    continue
                target = _attribute_path(assignment.targets[0])
                if len(target) != 2 or target[0] != "self":
                    continue
                key = scope, target[1]
                if fn.name == "_mx_assign_refs":
                    if _attribute_path(assignment.value)[:1] == ["self"]:
                        self.space_refs[key] = assignment.value
                    rhs = assignment.value
                    if (isinstance(rhs, ast.Call) and len(rhs.args) == 1
                            and _attribute_path(rhs.func) == [MX_SYS_MOD, "import_module"]
                            and isinstance(rhs.args[0], ast.Constant)
                            and rhs.args[0].value == "numpy"):
                        self.numpy_refs.add(key)
                elif isinstance(assignment.value, ast.IfExp):
                    self.relative_refs.add(key)
        self.formulas.update({
            ".".join(scope + (fn.name[len(FORMULA_PREF):],)): (scope, fn)
            for fn in stmt.body
            if isinstance(fn, ast.FunctionDef) and fn.name.startswith(FORMULA_PREF)
        })

    def _bind_inputs(self, inputs):
        self.inputs = {}
        self.input_keys = {}
        self.trial_inputs = set()
        self.input_ranges = {}
        for i, (name, spec) in enumerate(inputs.items()):
            spec = {"source": spec} if isinstance(spec, str) else spec
            bounds = tuple(extent(v, self.symbols) for v in spec.get("shape", ()))
            if spec.get("trial"):
                if bounds:
                    raise CompileError(f"Trial input {name!r} must be a scalar")
                self.trial_inputs.add(name)
            kind = self.dtype(spec.get("type", "f64"))
            if "range" in spec:
                values = spec["range"]
                if (kind != "i64" or len(values) != 2 or any(type(v) is not int for v in values)
                        or values[0] > values[1] or any(abs(v) > 2**31 - 1 for v in values)):
                    raise CompileError(f"Invalid integer input range for {name}")
                self.input_ranges[name] = tuple(values)
            ident = f"I{i}"
            self.input_keys[ident] = name
            self.inputs[name] = Input(ident, bounds, kind,
                                      self.domain(ident, bounds), spec["source"])
        self.cell_inputs = self.canonical_bindings(self.inputs)

    def _bind_operations(self, operations):
        self.operations = {}
        for i, (name, specification) in enumerate(operations.items()):
            spec = dict(specification)
            if spec.get("writes") and not spec.get("factory"):
                raise CompileError(f"Mutable operation {name!r} needs a factory for fresh state")
            if "partition_by" in spec:
                axes = spec["partition_by"]
                if (not spec.get("writes") or not isinstance(axes, (list, tuple)) or not axes
                        or any(not isinstance(axis, str) for axis in axes)
                        or len(set(axes)) != len(axes)):
                    raise CompileError(f"{name}: partition_by requires mutable state and distinct axes")
            if "fields" in spec:
                fields = spec["fields"]
                if ("type" in spec or "batch" in spec or not isinstance(fields, (tuple, list))
                        or not fields):
                    raise CompileError(f"{name}: fields requires a nonempty list of scalar types only")
                spec["fields"] = tuple(self.dtype(kind) for kind in fields)
            if "batch" in spec:
                count = spec["batch"]
                if not ((type(count) is int and 0 < count <= 2**31 - 1) or
                        (isinstance(count, str) and count in self.parameters)):
                    raise CompileError(f"{name}: batch requires an extent or integer parameter")
            spec["type"] = self.dtype(spec.get("type", "f64"))
            self.operations[name] = (f"_operation{i}", spec)
        self.cell_operations = self.canonical_bindings(self.operations)
        self.records = {}
        self.record_calls = {}
        for key, (_, spec) in self.operations.items():
            if "fields" in spec or "batch" in spec:
                names = [name for name, binding in self.cell_operations.items() if binding == key]
                if "owner" in spec:
                    # A direct return can feed trial inputs or scheduled observations
                    # into a transaction, without replacing its argument expressions.
                    owner = self.qualified_member(spec["owner"])
                    if (names or owner not in self.formulas or owner in self.cell_inputs
                            or owner in self.cell_operations or owner in self.records):
                        raise CompileError(f"{key}: ambiguous record owner {owner!r}")
                    body = _body(self.formulas[owner][1])
                    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call):
                        raise CompileError(f"{owner}: return a single operation call for the record")
                    self.record_calls[owner] = body[0].value
                    names = [owner]
                if len(names) != 1:
                    raise CompileError(f"{key}: a record or batch requires one owning Cell")
                self.records[names[0]] = spec

    def _check_bindings(self):
        conflicts = ((self.cell_inputs.keys() & self.cell_operations.keys())
                     | (self.inputs.keys() & self.operations.keys()))
        if conflicts:
            raise CompileError(f"Cells bound as both input and operation: {', '.join(sorted(conflicts))}")
        for name, key in self.cell_inputs.items():
            if not self.inputs[key].bounds:
                _, formula = self.formulas[name]
                if len(_arguments(formula.args)) != 1:
                    raise CompileError(f"{name}: a scalar binding requires a Cell with no explicit arguments")
        # A bare self.X is resolved as a parameter before an input read.
        # A trial must never silently mutate a buffer for a frozen parameter.
        for key in sorted(self.inputs.keys() | self.operations.keys()):
            if key.rsplit(".", 1)[-1] in self.parameters:
                raise CompileError(f"{key}: conflicting integer parameter and input or operation")
        frozen = {self.qualified_member(source.removesuffix("()")): key
                  for key, (_, source) in self.parameters.items() if isinstance(source, str)}
        for key in sorted(self.trial_inputs):
            source = self.inputs[key].source
            if isinstance(source, str):
                parameter = frozen.get(self.qualified_member(source.removesuffix("()")))
                if parameter is not None:
                    raise CompileError(f"{key}: trial source also bound as integer parameter {parameter}")

    def _analyze_outputs(self, outputs):
        self.cells = {}
        self.reserved = set(self.formulas)
        self.components = {}
        self._kind_cache = {}
        self.edges = isl.UnionMap(self.prefix + "{}", self.ctx)
        self.accesses = []
        self.load_sites = {}
        self.calls = []
        self.boolean_readers = set()
        self.numeric_readers = {}
        self.value_comparisons = set()
        self.guard_comparisons = set()
        self.integral_arithmetic = set()
        self.array_divisions = set()
        self.mixed_values = set()
        self.trial_reads = {}
        self.boolean_arithmetic_risks = set()
        self.operation_cells = set()
        self.operation_sites = {}
        self.runtime_cells = set()
        self.power_sites = {}
        self.optional_accesses = []
        self.may_fail = set()
        self.pending = []
        self.outputs = []
        for name, spec in outputs.items():
            spec = {"cell": spec} if isinstance(spec, str) else spec
            cell = self.cell(self.qualified_member(spec["cell"]))
            at = spec.get("at", {})
            if set(at) - set(cell.args):
                raise CompileError(f"Unknown output coordinates for {cell.name}")
            requested = cell.domain
            for key, value in at.items():
                axis = cell.args.index(key)
                where = extent(value, self.symbols)
                extra = self.domain(cell.identifier, cell.bounds, f"x{axis} = {where}", cell.starts)
                requested = requested.intersect(extra)
            self.outputs.append(Output(cell, name, at, requested))
        if not self.outputs:
            raise CompileError("A generic prepared report requires at least one output")
        for cell in self.pending:
            _check_integer_literals(cell.formula, cell.name)
            analyzer = Reads(self, cell)
            cell.native, missing = analyzer.block(cell.formula.body, cell.domain, {})
            if not missing.is_empty():
                raise analyzer.error(cell.formula, "Formula may return without a numeric result")
            validate_flow(cell.formula, cell.name, error=CompileError, check_return=False)

    def input_name(self, node, base, locals_):
        if isinstance(node, ast.Call) and not node.args and not node.keywords:
            node = node.func
        if isinstance(node, ast.Name) and node.id in locals_:
            return None
        target, _ = self.member_reference(node, base)
        if target in self.cell_inputs:
            return self.cell_inputs[target]
        if target in self.inputs:
            return target
        path = _attribute_path(node, binding=True)
        if path[:1] == ["self"] and len(path) > 1:
            scoped = ".".join(base[0] + tuple(path[1:]))
            if scoped in self.inputs:
                return scoped
            path = path[1:]
        name = ".".join(path)
        return name if name in self.inputs else None

    def operation_name(self, func, target):
        if target in self.cell_operations:
            return self.cell_operations[target]
        if target in self.operations:
            return target
        if target in self.formulas:
            return None
        path = _attribute_path(func)
        name = ".".join(path[1:]) if path[:1] == ["self"] else ""
        return name if name in self.operations else None

    def _check_operations(self):
        # A binding can belong to a different report. Resolve unused direct
        # calls too, without adding their aliases to this report's contract.
        missing = self.operations.keys() - set(self.cell_operations.values()) - self.operation_sites.keys()
        if missing:
            catalog = copy(self)
            catalog.alias_targets, catalog.reachable_spaces = {}, set()
            for name, (scope, formula) in self.formulas.items():
                if name in self.cell_operations or name in self.cell_inputs:
                    continue
                for node in ast.walk(formula):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        target, _ = catalog.member_reference(node.func, catalog.scope_context(scope))
                        key = catalog.operation_name(node.func, target)
                        if key in missing and ("owner" not in self.operations[key][1]
                                               or self.record_calls.get(name) is node):
                            missing.remove(key)
                if not missing:
                    break
        if missing:
            raise CompileError(f"Operation {min(missing)!r} does not resolve to an exported Cell or call")
        self.add_effect_order()

    def _prove_storage(self):
        # Type inference can inspect an array inside an unreachable branch.
        self.array_records = {k: v for k, v in self.array_records.items() if k in self.cells}
        # A later projection may be the first use that identifies an array.
        for call in self.calls:
            if call["target"] in self.array_records and call["field"] is None:
                raise CompileError(f"{call['reader']}:{call['line']}: "
                                   f"{call['target']} requires a scalar projection")
        self.dependencies = FiniteRelation(
            self.cells, ((a["source"], a["reader"]) for a in self.accesses if a["kind"] == "cell"))
        self.preserve_scalar_kinds()
        for output in self.outputs:
            name = output.cell.name
            if name in self.records or name in self.array_records:
                raise CompileError(f"{name}: select scalar components of records as report outputs")
        self.object_cells.update(self.records.keys() & self.cells.keys())
        for name in self.object_cells | self.operation_cells | self.scalar_readers:
            # Boxed paths may carry values with different scalar kinds across
            # rebinds, even for an otherwise unambiguous declared return type.
            self.cells[name].local_types.clear()
        self.may_fail.update(self.object_cells & self.boolean_arithmetic_risks)
        self.defer_speculative_reads()

    def preserve_scalar_kinds(self):
        """Preserve scalar origins up to observable conversion boundaries."""
        readers = set().union(*self.numeric_readers.values())
        # The numeric declaration describes the report buffer, not the
        # arithmetic of the source array. E.g., uint8 + 1 can wrap and
        # uint64 - int64 can promote to float64. Division by a NumPy zero
        # also differs from division by a Python zero.
        integers = set()
        for tensor in self.inputs.values():
            if tensor.dtype == "i64":
                integers.update(self.numeric_readers.get(tensor.identifier, ()))
        # A declared call validates the scalar kind but does not change
        # NumPy dispatch. Projected fields and batch members behave like
        # ordinary values, including across intervening forwarding Cells.
        for ident, spec in self.operations.values():
            kinds = spec.get("fields", (spec["type"],))
            if "i64" in kinds:
                integers.update(self.numeric_readers.get(ident, ()))
            if "bool" in kinds:
                self.boolean_readers.update(self.numeric_readers.get(ident, ()))
        # A callback can inspect its arguments. Array construction promotes
        # every member together. An integer equality against a floating
        # threshold must preserve the original comparison (including >2**53).
        sensitive = (self.operation_cells | self.value_comparisons | self.guard_comparisons
                     | self.array_records.keys())

        def between(sources, sinks):
            if not sources or not sinks:
                return set()
            return self.dependencies.reachable(sinks, reverse=True) & self.dependencies.reachable(sources)

        paths = between(readers, sensitive) | between(integers, self.integral_arithmetic)
        division_paths = between(readers, self.array_divisions)
        # The divisor needs its source scalar kind up to the division.
        # If this scalar is not observed again, the result can still use
        # the ordinary native buffer (important for trial valuations).
        self.scalar_readers = paths | division_paths
        self.scalar_inputs = {tensor.identifier for tensor in self.inputs.values()
                              if self.numeric_readers.get(tensor.identifier, set()) & self.scalar_readers}
        paths |= division_paths - self.array_divisions
        if division_paths:
            # A quotient may itself feed another potentially zero division.
            paths.update(a["source"] for a in self.accesses if a["kind"] == "cell"
                         and a["reader"] in division_paths and a["source"] in division_paths)
        # Propagate observable scalar results through helper Cells.
        origins = (self.boolean_readers | self.array_records.keys() | self.mixed_values
                   | (paths & self.value_comparisons))
        self.object_cells = paths | self.dependencies.reachable(origins)

    def batch_width(self, count):
        return str(count) if type(count) is int else "self." + self.symbols[count]

    def qualified_member(self, name):
        parts = name.split(".")
        if not all(part.isidentifier() for part in parts):
            return name
        node = ast.Name(id="self")
        for part in parts:
            node = ast.Attribute(value=node, attr=part)
        target, _ = self.member_reference(node, ((), [], False))
        return target if target in self.formulas else name

    def canonical_bindings(self, bindings):
        result = {}
        # Qualified declarations take precedence over shared short names.
        for key in bindings:
            if "." not in key:
                continue
            target = self.qualified_member(key)
            if target in self.formulas:
                if target in result:
                    raise CompileError(f"{target}: multiple qualified bindings for one Cell")
                result[target] = key
        for name in self.formulas:
            short = name.rsplit(".", 1)[-1]
            if short in bindings:
                result.setdefault(name, short)
        return result

    def domain(self, identifier, bounds, extra=None, starts=None):
        dims = [f"x{i}" for i in range(len(bounds))]
        starts = ("0",) * len(bounds) if starts is None else starts
        guard = [f"{start} <= {dim} < {end}" for start, dim, end in zip(starts, dims, bounds)]
        guard.extend(cond for cond in (self.constraints, extra) if cond)
        condition = " : " + " and ".join(guard) if guard else ""
        return isl.Set(
            f"{self.prefix}{{ {identifier}[{', '.join(dims)}]{condition} }}", self.ctx
        ).intersect_params(self.context)

    @staticmethod
    def dtype(kind):
        if kind not in ("f64", "i64", "bool"):
            raise CompileError(f"Unsupported numeric type {kind!r}")
        return kind

    def scope_args(self, scope):
        return tuple(arg for i in range(len(scope)) for arg in self.spaces[scope[:i + 1]])

    def scope_context(self, scope):
        args = [ast.Name(id=arg) for arg in self.scope_args(scope)]
        return scope, args, bool(self.spaces.get(scope))

    def reference_context(self, owner, key):
        scope, args, _ = owner
        # The export initializes references on templates. Relative copies
        # preserve coordinates shared by the owner and the target subtree.
        args = args if key in self.relative_refs else []
        return scope, args, bool(self.spaces.get(scope)) and len(args) == len(self.scope_args(scope))

    def space_reference(self, node, base, aliases=frozenset(), template=False):
        """Resolve a Space expression with its bound ItemSpace arguments."""
        if isinstance(node, ast.Name) and node.id == "self":
            return base
        if isinstance(node, ast.Attribute):
            scope, args, item = self.space_reference(node.value, base, aliases, template)
            if node.attr == "_space":
                return scope, args, item
            if node.attr == "_model":
                return (), [], False
            if node.attr == "_parent":
                if item and not template:
                    return scope, args[:len(self.scope_args(scope[:-1]))], False
                scope = scope[:-1]
                args = args[:len(self.scope_args(scope))]
                return scope, args, bool(self.spaces.get(scope)) and len(args) == len(self.scope_args(scope))
            child = scope + (node.attr,)
            if child in self.spaces:
                return child, args, False
            key = scope, node.attr
            target = self.space_refs.get(key)
            if target is not None and key not in aliases:
                context = self.reference_context((scope, args, item), key)
                resolved = self.space_reference(target, context, aliases | {key}, template=True)
                self.alias_targets[".".join(child)] = ".".join(resolved[0])
                return resolved
        if isinstance(node, (ast.Subscript, ast.Call)):
            receiver = node.value if isinstance(node, ast.Subscript) else node.func
            scope, args, item = self.space_reference(receiver, base, aliases, template)
            if isinstance(node, ast.Subscript):
                index = node.slice
                values = index.elts if isinstance(index, ast.Tuple) else [index]
            else:
                if node.keywords:
                    raise CompileError("Keyword ItemSpace arguments are unsupported")
                values = node.args
            if item or scope not in self.spaces or len(args) != len(self.scope_args(scope[:-1])):
                raise CompileError("Invalid nested ItemSpace reference")
            values = self.fill_defaults(values, len(self.spaces[scope]), self.space_defaults[scope])
            self.reachable_spaces.add(scope)
            return scope, args + values, True
        raise CompileError("Could not resolve exported Space")

    @staticmethod
    def fill_defaults(values, count, defaults):
        missing = count - len(values)
        if missing < 0 or missing > len(defaults):
            raise CompileError("Arguments do not match exported parameters")
        suffix = defaults[-missing:] if missing else ()
        for arg in suffix:
            try:
                valid = type(ast.literal_eval(arg)) is int
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise CompileError("Only integer defaults are supported")
        return list(values) + list(suffix)

    def member_reference(self, node, base, aliases=frozenset(), template=False):
        """Resolve a direct or aliased member to its exported identity."""
        if not isinstance(node, ast.Attribute):
            return None, []
        try:
            owner = self.space_reference(node.value, base, aliases, template)
        except CompileError:
            return None, []
        scope, args, _ = owner
        key = scope, node.attr
        target = self.space_refs.get(key)
        if target is not None and key not in aliases:
            resolved, coordinates = self.member_reference(
                target, self.reference_context(owner, key), aliases | {key}, template=True)
            if resolved is not None:
                if resolved in self.formulas or tuple(resolved.split(".")) in self.spaces:
                    self.alias_targets[".".join(scope + (node.attr,))] = resolved
                return resolved, coordinates
        return ".".join(scope + (node.attr,)), args

    def axis_bounds(self, spec):
        if not isinstance(spec, dict):
            return "0", extent(spec, self.symbols)
        start = extent(spec.get("start", 0), self.symbols)
        if set(spec) <= {"start", "stop"} and "stop" in spec:
            return start, extent(spec["stop"], self.symbols)
        if set(spec) <= {"start", "extent"} and "extent" in spec:
            count = extent(spec["extent"], self.symbols)
            return start, count if start == "0" else f"({start} + {count})"
        raise CompileError(f"An axis mapping requires either a stop or an extent: {spec!r}")

    def _known_kind(self, name):
        declared = self.options.get("types", {}).get(name)
        if declared is not None:
            return self.dtype(declared)
        if name in self.cell_inputs:
            return self.inputs[self.cell_inputs[name]].dtype
        if name in self.cell_operations:
            return self.operations[self.cell_operations[name]][1]["type"]
        if name not in self.formulas:
            return None
        return self._kind_cache.get(name, _PENDING)

    def inferred_kind(self, name):
        """Propagate scalar kinds through forwarding and recursive calls."""
        known = self._known_kind(name)
        if known is not _PENDING:
            return known
        # Propagate a recurrence's initial kinds around the cycle before
        # choosing storage. Include only the reachable formula closure and
        # cache only a fixed point, independent of the selected output order.
        kinds = {name: _PENDING}
        users = {}
        pending = {name}

        def lookup(key):
            fixed = self._known_kind(key)
            if fixed is not _PENDING:
                return fixed
            users.setdefault(key, set()).add(current)
            if key not in kinds:
                kinds[key] = _PENDING
                pending.add(key)
            return kinds[key]

        while pending:
            current = pending.pop()
            inferred = self.result_type(current, lookup)
            joined = _common_type({kinds[current], inferred})
            if kinds[current] != joined:
                kinds[current] = joined
                pending.update(users.get(current, ()))
        self._kind_cache.update({key: kind if kind is not _PENDING else None for key, kind in kinds.items()})
        return self._kind_cache[name]

    def result_type(self, current, lookup):
        """Infer scalar result types for source expressions with a fixed kind."""
        scope, formula = self.formulas[current]
        args = self.scope_args(scope) + _arguments(formula.args)[1:]
        bindings = dict.fromkeys(args + tuple(self.parameters), "i64")
        base = self.scope_context(scope)

        def terminal(node, locals_):
            if isinstance(node, ast.Name):
                return locals_.get(node.id, bindings.get(node.id))
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
                target, _ = self.member_reference(node.value.func, base)
                record = self.records.get(target)
                if record:
                    if "batch" in record:
                        return record["type"]
                    if (isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
                            and 0 <= node.slice.value < len(record["fields"])):
                        return record["fields"][node.slice.value]
                    return None  # The call resolver reports the invalid projection.
                if (target in self.formulas and target not in self.cell_inputs
                        and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int):
                    # Infer the projected field *before* any caller's return
                    # storage is chosen. Resolve through the same synthetic
                    # formula as lowering, including recursive fixed points.
                    member = self.component_name(target, node.slice.value)
                    return lookup(member)
            if (isinstance(node, (ast.Constant, ast.Compare, ast.IfExp, ast.UnaryOp, ast.BinOp, ast.BoolOp))
                    or (isinstance(node, ast.Call) and isinstance(node.func, ast.Name))):
                return _expression_kind(node, lambda operand: terminal(operand, locals_))
            if isinstance(node, ast.Call):
                if node is self.array_records.get(current):
                    # An ndarray has a common scalar kind, unlike a tuple.
                    # The constructor still performs the actual promotion.
                    kinds = {terminal(item, locals_) for item in node.args[0].elts}
                    if "f64" in kinds and kinds <= {"bool", "i64", "f64"}:
                        return "f64"
                    return _common_type(kinds)
                name, _ = self.member_reference(node.func, base)
                if name in self.formulas:
                    return lookup(name)
                operation = self.operation_name(node.func, name)
                if operation:
                    return self.operations[operation][1]["type"]
            leaf = node
            while isinstance(leaf, ast.Subscript) and not (
                    isinstance(leaf.slice, ast.Constant) and isinstance(leaf.slice.value, str)):
                leaf = leaf.value
            path = _attribute_path(leaf)
            if len(path) == 2 and path[0] == "self" and path[1] in bindings:
                return bindings[path[1]]
            source = self.input_name(leaf, base, locals_)
            return self.inputs[source].dtype if source else None

        kinds = set()

        def record_return(stmt, locals_):
            kinds.add(terminal(stmt.value, locals_))

        # Infer value kinds here. The access analyzer handles guards over
        # the reachable ISL domain, including unsupported dead branches.
        analyze_flow(formula.body, {}, terminal, lambda *paths: _common_type(set(paths)),
                     record_return, "i64", observe=lambda *_: None)
        return _common_type(kinds)

    def cell(self, name):
        if name in self.cells:
            return self.cells[name]
        if name not in self.formulas:
            raise CompileError(f"Exported Cell {name!r} could not be resolved")
        scope, formula = self.formulas[name]
        explicit = _arguments(formula.args)[1:]
        override = self.cell_inputs.get(name)
        operation = self.cell_operations.get(name)
        if override is not None and self.inputs[override].bounds:
            raise CompileError(f"{name}: read the bound array through an indexed formula")
        if override is not None or operation is not None:
            # Selected outputs use the same binding as references in formulas.
            formula = deepcopy(formula)
            call = f"self.{name.rsplit('.', 1)[-1]}({', '.join(explicit)})"
            wrapper = ast.parse(f"return {call}").body[0]
            formula.body = [ast.increment_lineno(wrapper, formula.body[0].lineno - 1)]
        args = self.scope_args(scope) + explicit
        if len(set(args)) != len(args) or set(args) & self.parameters.keys():
            raise CompileError(f"{name}: ambiguous inherited parameter")
        overrides = self.synthetic.get(name, self.options.get("domains", {}).get(name, {}))
        if set(overrides) - set(args):
            raise CompileError(f"{name}: unknown domain coordinates")
        try:
            specs = tuple(overrides[arg] if arg in overrides else self.axes[arg] for arg in args)
        except KeyError as exc:
            raise CompileError(f"{name}: supply an extent for axis {exc.args[0]!r}") from exc
        extents = [self.axis_bounds(spec) for spec in specs]
        starts, bounds = map(tuple, zip(*extents)) if extents else ((), ())
        identifier = f"S{len(self.cells)}"
        kind = self.inferred_kind(name)
        if kind is None:
            # Keep the original value through every consumer. Only the
            # numeric output boundary may attempt a checked conversion.
            self.mixed_values.add(name)
        domain = self.domain(identifier, bounds, starts=starts)
        result = Cell(identifier, bounds, kind, domain,
                      name, args, scope, formula, f"{'.'.join(scope)}:{formula.lineno}", starts)
        self.cells[name] = result
        self.reachable_spaces.add(scope)
        self.pending.append(result)
        self.lift_reduction(result, overrides)
        return result

    def component_name(self, name, index):
        """Scalarize a literal component of an exported snapshot record."""
        if name not in self.formulas:
            raise CompileError(f"Unknown snapshot Cell {name!r}")
        scope, source = self.formulas[name]
        body = _body(source)
        value = body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None
        path = _attribute_path(value.func) if isinstance(value, ast.Call) else []
        constructor = (len(path) == 3 and path[0] == "self" and path[2] == "array"
                       and (scope, path[1]) in self.numpy_refs and len(value.args) == 1 and not value.keywords)
        if constructor:
            value = value.args[0]
        if not isinstance(value, (ast.List, ast.Tuple)) or not 0 <= index < len(value.elts):
            raise CompileError(f"{name}: snapshot must return a fixed record with component {index}")
        if constructor:
            # One scheduled construction per coordinate, shared by every
            # component. Only NumPy knows the promoted dtype at binding time.
            self.array_records[name] = body[0].value
            return name
        if (name, index) not in self.components:
            component = fresh_name(f"{name}__component_{index}", self.reserved)
            self.components[name, index] = component
            # Preserve the source record's eager evaluation of every member.
            function = deepcopy(source)
            names = [f"_snapshot_member_{i}" for i in range(len(value.elts))]
            reserved = set(_arguments(source.args)) | set(self.scope_args(scope)) | self.parameters.keys()
            while reserved.intersection(names):
                names = ["_" + item for item in names]
            function.body = [
                ast.copy_location(ast.Assign(targets=[ast.Name(id=key, ctx=ast.Store())], value=member), body[0])
                for key, member in zip(names, value.elts)
            ] + [ast.copy_location(ast.Return(value=ast.copy_location(ast.Name(id=names[index], ctx=ast.Load()), body[0])),
                                   body[0])]
            self.formulas[component] = scope, function
            self.synthetic[component] = self.options.get("domains", {}).get(name, {})
            self.formula_origins[component] = name
        return self.components[name, index]

    def lift_reduction(self, cell, overrides):
        """Convert an ordered source accumulation to an ordinary recurrence."""
        body = _body(cell.formula)
        if len(body) != 3:
            return
        initial, loop, final = body
        if (not isinstance(initial, ast.Assign) or len(initial.targets) != 1
                or not isinstance(initial.targets[0], ast.Name) or not isinstance(loop, ast.For)
                or not isinstance(loop.target, ast.Name) or not isinstance(final, ast.Return)
                or not isinstance(final.value, ast.Name) or loop.orelse or len(loop.body) != 1):
            return
        accumulator = initial.targets[0].id
        if final.value.id != accumulator or accumulator in cell.args:
            return
        iterator = loop.iter
        if (not isinstance(iterator, ast.Call) or not isinstance(iterator.func, ast.Name)
                or iterator.func.id != "range" or iterator.keywords or len(iterator.args) != 1):
            return
        update = loop.body[0]
        operation = None
        if (isinstance(update, ast.AugAssign) and isinstance(update.target, ast.Name)
                and update.target.id == accumulator and isinstance(update.op, ast.Add)):
            term = update.value
            operation = "{prior} + ({term})"
        elif (isinstance(update, ast.Assign) and len(update.targets) == 1
              and isinstance(update.targets[0], ast.Name) and update.targets[0].id == accumulator):
            value = update.value
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id in ("min", "max") and len(value.args) == 2 and not value.keywords
                    and isinstance(value.args[0], ast.Name) and value.args[0].id == accumulator):
                term = value.args[1]
                operation = value.func.id + "({prior}, {term})"
            elif (isinstance(value, ast.BoolOp) and len(value.values) == 2
                  and isinstance(value.values[0], ast.Name) and value.values[0].id == accumulator):
                term = value.values[1]
                operation = "{prior} and ({term})" if isinstance(value.op, ast.And) else "{prior} or ({term})"
        if operation is None:
            return
        position = loop.target.id
        if (position == accumulator or position in cell.args or position in self.parameters
                or any(isinstance(node, ast.Name) and node.id in (position, accumulator)
                       for node in ast.walk(initial.value))):
            return
        limit = iterator.args[0]
        limit_source = ast.unparse(limit)
        if isinstance(limit, ast.Attribute) and _attribute_path(limit) == ["self", limit.attr]:
            limit_source = limit.attr
        elif not isinstance(limit, (ast.Name, ast.Constant)):
            return
        extent(limit_source, self.symbols)
        helper = f"_reduce_{cell.identifier}"
        name = fresh_name(".".join(cell.scope + (helper,)), self.reserved)
        helper = name.rsplit(".", 1)[-1]
        explicit = _arguments(cell.formula.args)[1:]
        coordinate = f"_position_{cell.identifier}"
        while coordinate in cell.args or coordinate == position or coordinate in self.parameters:
            coordinate += "_"
        call = ", ".join(explicit + (coordinate + " - 1",))
        header = ", ".join(("self",) + explicit + (coordinate,))
        calculation = operation.format(prior=f"self.{helper}({call})", term=ast.unparse(term))
        initial_source = ast.unparse(initial.value)
        source = (f"def _f_{helper}({header}):\n"
                  f"    if {coordinate} == 0:\n"
                  f"        return {initial_source}\n"
                  f"    {position} = {coordinate} - 1\n"
                  f"    return {calculation}\n")
        if any(isinstance(node, ast.Name) and node.id == accumulator for node in ast.walk(term)):
            raise CompileError(f"{cell.name}:{update.lineno}: accumulation term reads its accumulator")
        formula = ast.parse(source).body[0]
        ast.increment_lineno(formula, loop.lineno - 1)
        self.formulas[name] = cell.scope, formula
        self.synthetic[name] = dict(overrides, **{coordinate: f"{limit_source} + 1"})
        self.formula_origins[name] = cell.name
        # The accumulator has the same numerical type as the source output.
        self.options.setdefault("types", {})[name] = cell.dtype
        arguments = ", ".join(explicit + (ast.unparse(limit),))
        cell.formula = deepcopy(cell.formula)
        replacement = ast.parse(f"return self.{helper}({arguments})").body[0]
        ast.increment_lineno(replacement, final.lineno - 1)
        cell.formula.body = [replacement]

    def record(self, reader, producer, relation, node, guarded):
        if relation.is_empty():
            return
        if isinstance(producer, Cell):
            self.edges = self.edges.add_map(relation.reverse())
            key = producer.name
        else:
            key = self.input_keys[producer.identifier]
            if producer.dtype == "bool":
                self.boolean_readers.add(reader.name)
            else:
                self.numeric_readers.setdefault(producer.identifier, set()).add(reader.name)
            if key in self.trial_inputs:
                self.trial_reads.setdefault(key, []).append(relation.domain())
                self.runtime_cells.add(reader.name)
        self.accesses.append({
            "reader": reader.name, "source": producer.name if isinstance(producer, Cell) else producer.source,
            "kind": "cell" if isinstance(producer, Cell) else "input",
            "binding": key,
            "type": producer.dtype, "line": node.lineno, "expression": ast.unparse(node),
            "guarded": guarded, "envelope": not relation.is_single_valued(), "relation": str(relation),
        })

    def trial_invariants(self):
        if not self.trial_inputs or self.trial_cache == "recompute":
            return set(), set()
        variable = self.dependencies.reachable(self.runtime_cells)
        invariant = self.cells.keys() - variable - self.deferred if variable else set()
        retained = {a["source"] for a in self.accesses if a["kind"] == "cell"
                    and a["reader"] in variable and a["source"] in invariant}
        return invariant, retained

    def defer_speculative_reads(self):
        # The schedule can materialize safe producer envelopes. A potentially
        # failing read needs its original runtime index or branch condition.
        self.deferred = set()
        self.unscheduled = set()
        if not self.optional_accesses or not self.may_fail:
            return
        may_fail = self.dependencies.reachable(self.may_fail)
        sources = {source for _, source, _, _ in self.optional_accesses if source in may_fail}
        if not sources:
            return
        self.deferred = self.dependencies.reachable(sources, reverse=True)
        outputs = {output.cell.name for output in self.outputs}
        # Check for residual recursion only among the helpers that could be
        # called on demand. An unrelated scheduled recurrence is harmless.
        calls = self.deferred & self.operation_cells
        cycles = set()
        if not calls:
            edges = ((a["source"], a["reader"]) for a in self.accesses
                     if a["kind"] == "cell" and a["reader"] in self.deferred)
            cycles = FiniteRelation(sorted(self.deferred), edges).cyclic()
        if calls or cycles:
            culprit = min(calls or cycles)
            cause = ("invokes an external operation" if calls else "has a recursive dependency")
            affected = self.dependencies.reachable([culprit])
            reader, source, line, reason = next(
                item for item in self.optional_accesses if item[1] in sources and item[1] in affected)
            raise CompileError(f"{reader}:{line}: {reason} may skip a potentially failing read "
                               f"of {source}. Deferred evaluation is unavailable because {culprit} {cause}")
        # A deferred output still gets evaluated by the output schedule. The
        # other deferred Cells have no scheduled instances or workspace slots.
        self.unscheduled = self.deferred - outputs

    def add_effect_order(self):
        # One statement owns each mutable resource. Chaining its consecutive
        # instances keeps external mutations in the declared order.
        owners = {}
        for name, sites in self.operation_sites.items():
            _, spec = self.operations[name]
            reads, writes = set(spec.get("reads", ())), set(spec.get("writes", ()))
            if not reads and not writes:
                continue
            cell, line, domain = sites[0]
            if len(sites) != 1:
                raise CompileError(f"{cell.name}:{line}: A stateful operation must have a single call site")
            for resource in reads | writes:
                if resource in owners and (resource in writes or owners[resource]):
                    raise CompileError(f"External resource {resource!r} is shared by multiple operations")
                owners[resource] = resource in writes
            if not writes:
                continue
            axis = spec.get("axis")
            partitions = set(spec.get("partition_by", ()))
            if (axis not in cell.args or partitions != set(cell.args) - {axis}
                    or not domain.is_equal(cell.domain)):
                raise CompileError(f"{cell.name}: a mutable operation requires a complete domain "
                                   "with an ordering axis and partition_by covering all other coordinates")
            coordinates = [f"i{i}" for i in range(len(cell.args))]
            predecessor = ", ".join(coordinates)
            coordinates[cell.args.index(axis)] += " + 1"
            successor = ", ".join(coordinates)
            relation = isl.Map(
                self.prefix + f"{{ {cell.identifier}[{predecessor}] -> {cell.identifier}[{successor}] }}",
                self.ctx)
            self.edges = self.edges.add_map(relation.intersect_domain(domain).intersect_range(domain))


class Reads:
    def __init__(self, graph, cell):
        self.graph = graph
        self.cell = cell
        self.base = graph.scope_context(cell.scope)
        space = cell.domain.get_space()
        local = isl.LocalSpace.from_space(space)
        args = {arg: isl.Aff.var_on_domain(local, isl.dim_type.set, i).to_pw_aff()
                for i, arg in enumerate(cell.args)}
        self.names = dict(args)
        self.names.update(("self." + key, args[key]) for key in graph.scope_args(cell.scope))
        for i, key in enumerate(graph.parameters):
            value = isl.Aff.var_on_domain(local, isl.dim_type.param, i).to_pw_aff()
            self.names[key] = self.names["self." + key] = value
        self.inline = set()
        self.read_kinds = {}
        self.return_kinds = set()
        self.integer = IntegerAnalysis(space, self.names, call=self.affine_call)
        self.optional = isl.Set.empty(space)
        self.tests = {node for node in truth_contexts(cell.formula) if isinstance(node, ast.Compare)}
        self.local_names = local_bindings(cell.formula) - {"self"}

    def affine_call(self, node, locals_):
        if (node.keywords or not isinstance(node.func, ast.Attribute)
                or _attribute_path(node.func) != ["self", node.func.attr]):
            return None
        # Use the same precedence as native lowering. An input may shadow a
        # zero-argument Cell and can differ at bind time or on a later trial.
        name, _ = self.call_target(node.func)
        if self.graph.operation_name(node.func, name) or self.scalar_input_call(node, name):
            return None
        if (name != ".".join(self.cell.scope + (node.func.attr,))
                or name in self.inline or name not in self.graph.formulas):
            return None
        scope, callee = self.graph.formulas[name]
        args = _arguments(callee.args)[1:]
        kind = self.graph.inferred_kind(name)
        if kind != "i64":
            return None
        if len(node.args) != len(args) or len(callee.body) != 1 or not isinstance(callee.body[0], ast.Return):
            return None
        values = {arg: self.integer.affine(value, locals_) for arg, value in zip(args, node.args)}
        if any(value is None for value in values.values()):
            return None
        # The proof substitutes arguments into a simple numeric helper.
        # Ordinary expression lowering still records and evaluates the helper.
        result = callee.body[0].value
        if result is None or any(isinstance(expr, ast.Name) and expr.id not in values
                                 and expr.id not in ("self", "min", "max")
                                 for expr in ast.walk(result)):
            return None
        self.inline.add(name)
        try:
            return self.integer.affine(result, values)
        finally:
            self.inline.remove(name)

    def error(self, node, message):
        return CompileError(f"{self.cell.name}:{node.lineno}: {message}")

    def index(self, node, source, args, domain, locals_):
        self.read_kinds[node] = source.dtype
        if len(args) != len(source.bounds):
            raise self.error(node, "Wrong number of coordinates")
        affine = [self.integer.affine(arg, locals_) for arg in args]
        if all(value is not None for value in affine):
            space = self.cell.domain.get_space().map_from_domain_and_range(source.domain.get_space())
            relation = isl.MultiPwAff.from_pw_aff_list(space, self.affine_list(affine)).as_map()
        else:
            intervals = []
            for arg in args:
                proof = CoordinateProof()
                interval = self.interval(arg, locals_, proof)
                if interval is None:
                    raise self.error(node, "Index is outside the supported affine integer subset")
                try:
                    proof.record(self.graph.key_requirements, domain)
                except ValueError as exc:
                    raise self.error(node, str(exc)) from exc
                intervals.append(interval)
            coordinates = [value for interval in intervals for value in interval]
            bounds = [f"b{i}" for i in range(len(coordinates))]
            dims = [f"y{i}" for i in range(len(args))]
            inequalities = " and ".join(f"b{2*i} <= {dim} <= b{2*i+1}" for i, dim in enumerate(dims))
            projection = isl.Map(
                self.graph.prefix + "{ [" + ", ".join(bounds) + "] -> "
                + source.identifier + "[" + ", ".join(dims) + "] : " + inequalities + " }",
                self.graph.ctx)
            space = self.cell.domain.get_space().map_from_domain_and_range(projection.domain().get_space())
            envelope = isl.MultiPwAff.from_pw_aff_list(space, self.affine_list(coordinates)).as_map()
            relation = envelope.apply_range(projection)
        relation = relation.intersect_domain(domain)
        if not domain.is_subset(relation.domain()) or not relation.range().is_subset(source.domain):
            raise self.error(node, f"Access to {source.identifier} can leave its declared domain")
        guarded = not domain.is_disjoint(self.optional)
        self.graph.record(self.cell, source, relation, node, guarded)
        if isinstance(source, Cell):
            if not relation.is_single_valued():
                reason = "runtime index"
            elif guarded:
                reason = "runtime guard"
            else:
                reason = None
            if reason:
                self.graph.optional_accesses.append((self.cell.name, source.name, node.lineno, reason))
        indices = [self.expr(arg, domain, locals_) for arg in args]
        # The consumer determines whether this load needs a scalar origin.
        # Distinct readers of one binding may require different contracts.
        accessor = f"_read_{source.identifier}_{self.cell.identifier}"
        self.graph.load_sites[accessor] = self.cell, source
        return f"self.{accessor}({', '.join(indices)})"

    def interval(self, node, locals_, proof=None):
        exact = self.integer.affine(node, locals_)
        if exact is not None:
            return exact, exact
        for candidate in (node, node.value if isinstance(node, ast.Subscript) else None):
            if candidate is not None:
                if isinstance(candidate, ast.Call):
                    target, _ = self.call_target(candidate.func)
                    name = (None if self.graph.operation_name(candidate.func, target)
                            else self.scalar_input_call(candidate, target))
                elif isinstance(candidate, ast.Name) and candidate.id in locals_:
                    name = None
                else:
                    name = self.input_name(candidate)
                if name in self.graph.input_ranges:
                    if proof is not None:
                        proof.sources.add(name)
                    return tuple(self.integer.constant(v) for v in self.graph.input_ranges[name])
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left = self.interval(node.left, locals_, proof)
            right = self.interval(node.right, locals_, proof)
            if left is not None and right is not None:
                if isinstance(node.op, ast.Add):
                    result = left[0] + right[0], left[1] + right[1]
                else:
                    result = left[0] - right[1], left[1] - right[0]
                if proof is not None:
                    proof.bounds.extend((left, right, result))
                return result
        return None

    def affine_list(self, expressions):
        result = isl.PwAffList.alloc(self.graph.ctx, len(expressions))
        for value in expressions:
            result = result.add(value)
        return result

    def input_name(self, node):
        return self.graph.input_name(node, self.base, self.local_names)

    def call_target(self, func):
        return self.graph.member_reference(func, self.base)

    def scalar_input_call(self, node, target):
        if node.args or node.keywords:
            return None
        name = (self.graph.cell_inputs.get(target) if target in self.graph.formulas
                else self.input_name(node.func))
        if name is not None and not self.graph.inputs[name].bounds:
            return name
        return None

    def receiver_arguments(self, member):
        """Recover source arguments before an absolute alias discards them."""
        if isinstance(member, ast.Call):
            member = member.func
        receiver = member.value if isinstance(member, ast.Attribute) else None
        arguments = []
        while isinstance(receiver, (ast.Attribute, ast.Call, ast.Subscript)):
            if isinstance(receiver, ast.Call):
                if receiver.keywords:
                    raise self.error(receiver, "Keyword ItemSpace arguments are unsupported")
                arguments[:0] = receiver.args
                receiver = receiver.func
            else:
                if isinstance(receiver, ast.Subscript):
                    index = receiver.slice
                    arguments[:0] = index.elts if isinstance(index, ast.Tuple) else [index]
                receiver = receiver.value
        return arguments

    def receiver_values(self, member, domain, locals_):
        """Evaluate explicit ItemSpace arguments even for a global binding."""
        arguments = self.receiver_arguments(member)
        if not arguments:
            return []
        if isinstance(member, ast.Call):
            member = member.func
        target, coordinates = self.call_target(member)
        scope = tuple(target.split(".")[:-1]) if target else ()
        axes = dict(zip(coordinates, self.graph.scope_args(scope)))
        return [self.expr(arg, domain, locals_) for arg in arguments
                if not (isinstance(arg, ast.Name) and arg.id == axes.get(arg) and arg.id in self.cell.args)]

    @staticmethod
    def after_receiver(coordinates, value):
        # Evaluate the receiver first, on the same short-circuit path as the
        # read. Hoisting its arguments would expose skipped failures or effects.
        if coordinates:
            return f"({', '.join(coordinates)}, {value})[{len(coordinates)}]"
        return value

    def bound_input(self, node, member, name, args, domain, locals_):
        coordinates = self.receiver_values(member, domain, locals_)
        value = self.index(node, self.graph.inputs[name], args, domain, locals_)
        return self.after_receiver(coordinates, value)

    def numeric_kind(self, node):
        """Return the scalar kind of an already lowered operand, if known."""
        if node in self.read_kinds:
            return self.read_kinds[node]
        if isinstance(node, ast.Name):
            return "i64" if node.id in self.names else self.cell.local_types.get(node.id)
        if isinstance(node, ast.Attribute) and "self." + node.attr in self.names:
            return "i64"
        return _expression_kind(node, self.numeric_kind)

    def real_scalar_kind(self, node):
        # A floating power may return a complex intermediate without a
        # storage boundary, even when the expected report dtype is f64.
        if any(isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow)
               and self.numeric_kind(expr.right) != "i64" for expr in ast.walk(node)):
            return None
        return self.numeric_kind(node)

    def check_arithmetic(self, node, domain, locals_):
        """Return whether operands have a proven bounded integer result."""
        # Native signed arithmetic is checked. Speculation across a runtime
        # guard or index therefore needs a proof that the result fits.
        kind = self.numeric_kind(node)
        if kind == "f64" or (kind is None and self.cell.dtype != "i64"):
            return False
        bounds = self.interval(node, locals_)
        if bounds is not None:
            low, high = bounds
            fits = low.ge_set(self.integer.constant(-(2**63))).intersect(
                high.le_set(self.integer.constant(2**63 - 1)))
            if domain.is_subset(fits):
                return True
        self.graph.may_fail.add(self.cell.name)
        return False

    def under_guard(self, callback, nodes, domain, locals_, optional):
        previous = self.optional
        self.optional = previous.union(optional)
        try:
            return callback(nodes, domain, locals_)
        finally:
            self.optional = previous

    def expr(self, node, domain, locals_):
        if domain.is_empty():
            return "0"
        if isinstance(node, ast.Constant) and type(node.value) in (float, int, bool):
            if type(node.value) is float and not (-float("inf") < node.value < float("inf")):
                raise self.error(node, "Non-finite numeric literals are unsupported")
            return repr(node.value)
        if isinstance(node, ast.Name) and (node.id in self.cell.args or node.id in locals_):
            if locals_.get(node.id) is not None:
                self.read_kinds[node] = "i64"
            return "v_" + node.id
        if isinstance(node, ast.Name) and node.id in self.local_names:
            raise self.error(node, f"Local {node.id!r} may be unassigned on a continuing branch")
        if isinstance(node, ast.Attribute) and _attribute_path(node) == ["self", node.attr]:
            if node.attr in self.graph.scope_args(self.cell.scope):
                return "v_" + node.attr
        path = _attribute_path(node)
        if path[:1] == ["self"]:
            path = path[1:]
        if len(path) == 1 and path[0] in self.graph.parameters:
            return "self." + self.graph.symbols[path[0]]
        if not isinstance(node, ast.Call):
            name = self.input_name(node)
            if name is not None and not self.graph.inputs[name].bounds:
                return self.bound_input(node, node, name, [], domain, locals_)
        if isinstance(node, ast.Subscript):
            base, args = node, []
            while isinstance(base, ast.Subscript):
                index = base.slice
                if isinstance(index, ast.Constant) and isinstance(index.value, str):
                    break
                args[:0] = index.elts if isinstance(index, ast.Tuple) else [index]
                base = base.value
            name = self.input_name(base)
            if name is not None:
                return self.bound_input(node, base, name, args, domain, locals_)
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                target, _ = self.call_target(node.value.func)
                if "batch" in self.graph.records.get(target, {}):
                    return self.cell_read(node, node.value, domain, locals_, node.slice)
                if isinstance(node.slice, ast.Constant) and type(node.slice.value) is int:
                    return self.cell_read(node, node.value, domain, locals_, node.slice.value)
        if isinstance(node, ast.IfExp):
            test = self.expr(node.test, domain, locals_)
            yes, no = self.integer.split(node.test, domain, locals_)
            optional = yes.intersect(no)
            body = self.under_guard(self.expr, node.body, yes, locals_, optional)
            alternative = self.under_guard(self.expr, node.orelse, no, locals_, optional)
            # Cython would join the two branches numerically before the
            # consumer (even a modulo or comparison) can see the value.
            if self.numeric_kind(node.body) != self.numeric_kind(node.orelse):
                body, alternative = f"<object>({body})", f"<object>({alternative})"
                self.graph.mixed_values.add(self.cell.name)
            return f"({body} if {test} else {alternative})"
        if isinstance(node, ast.UnaryOp):
            if (isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
                    and type(node.operand.value) is int and node.operand.value == 2**63):
                return _SIGNED_MIN
            tokens = {ast.Not: "not ", ast.UAdd: "+", ast.USub: "-"}
            if type(node.op) in tokens:
                operand = self.expr(node.operand, domain, locals_)
                if not isinstance(node.op, ast.Not) and self.integer.affine(node, locals_) is None:
                    self.graph.integral_arithmetic.add(self.cell.name)
                if isinstance(node.op, ast.UAdd) or (isinstance(node.op, ast.USub)
                                                     and not self.check_arithmetic(node, domain, locals_)):
                    self.graph.boolean_arithmetic_risks.add(self.cell.name)
                return f"({tokens[type(node.op)]}{operand})"
        if isinstance(node, ast.BinOp):
            tokens = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
                      ast.FloorDiv: "//", ast.Mod: "%"}
            a = self.expr(node.left, domain, locals_)
            b = self.expr(node.right, domain, locals_)
            kinds = {self.numeric_kind(node.left), self.numeric_kind(node.right)}
            if "f64" not in kinds and self.integer.affine(node, locals_) is None:
                self.graph.integral_arithmetic.add(self.cell.name)
            if isinstance(node.op, ast.Div) and "f64" not in kinds:
                # Python rounds the exact integer quotient once. C division
                # rounds the numerator and denominator independently first.
                a, b = f"<object>({a})", f"<object>({b})"
            if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                bounded = self.check_arithmetic(node, domain, locals_)
                if isinstance(node.op, ast.Sub) and not bounded:
                    self.graph.boolean_arithmetic_risks.add(self.cell.name)
            if isinstance(node.op, (ast.Pow, ast.Div, ast.FloorDiv, ast.Mod)):
                divisor = self.integer.affine(node.right, locals_)
                if isinstance(node.op, ast.Pow) or divisor is None or not domain.is_disjoint(
                        divisor.eq_set(self.integer.constant(0))):
                    self.graph.may_fail.add(self.cell.name)
                    if not isinstance(node.op, ast.Pow):
                        self.graph.array_divisions.add(self.cell.name)
                elif isinstance(node.op, (ast.FloorDiv, ast.Mod)) and not domain.is_disjoint(
                        divisor.eq_set(self.integer.constant(-1))):
                    self.check_arithmetic(node, domain, locals_)
            if isinstance(node.op, ast.Pow):
                native = self.real_scalar_kind(node.left) == "f64" and self.real_scalar_kind(node.right) == "i64"
                self.graph.power_sites[self.cell.name, node.lineno, node.col_offset] = native
                if native:
                    return f"_mx_pow_float_int({a}, {b})"
                return f"((<object>({a})) ** (<object>({b})))"
            if type(node.op) in tokens:
                value = f"({a} {tokens[type(node.op)]} {b})"
                if (isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)) and not bounded
                        and self.numeric_kind(node) == "i64"):
                    # Boxed Python integer paths have the same overflow
                    # contract as their checked native counterparts.
                    return f"_checked_integer({value})"
                return value
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            values = []
            optional = isl.Set.empty(domain.get_space())
            for value in node.values:
                values.append(self.under_guard(self.expr, value, domain, locals_, optional))
                yes, no = self.integer.split(value, domain, locals_)
                optional = optional.union(yes.intersect(no))
                domain = yes if is_and else no
            if len({self.numeric_kind(value) for value in node.values}) > 1:
                values = [f"<object>({value})" for value in values]
                self.graph.mixed_values.add(self.cell.name)
            return "(" + (" and " if is_and else " or ").join(values) + ")"
        if isinstance(node, ast.Compare):
            if node not in self.tests:
                self.graph.value_comparisons.add(self.cell.name)
            tokens = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
            if all(type(op) in tokens for op in node.ops):
                left = node.left
                parts = [self.expr(left, domain, locals_)]
                optional = isl.Set.empty(domain.get_space())
                for op, right in zip(node.ops, node.comparators):
                    expr = self.under_guard(self.expr, right, domain, locals_, optional)
                    parts.extend([tokens[type(op)], expr])
                    comparison = ast.Compare(left=left, ops=[op], comparators=[right])
                    domain, no = self.integer.split(comparison, domain, locals_)
                    optional = optional.union(domain.intersect(no))
                    if node in self.tests:
                        kinds = {self.numeric_kind(left), self.numeric_kind(right)}
                        if None in kinds or len(kinds) > 1:
                            self.graph.guard_comparisons.add(self.cell.name)
                    left = right
                kinds = {self.numeric_kind(value) for value in [node.left] + node.comparators}
                if "i64" in kinds and ("f64" in kinds or None in kinds):
                    # A computed integer can exceed 2**53 even when no
                    # bound input contributes to the comparison.
                    parts[::2] = [f"<object>({part})" for part in parts[::2]]
                return "(" + " ".join(parts) + ")"
        if isinstance(node, ast.Call) and not node.keywords:
            return self.call(node, domain, locals_)
        raise self.error(node, f"Unsupported expression {ast.dump(node, include_attributes=False)}")

    def call(self, node, domain, locals_):
        if node is self.graph.array_records.get(self.cell.name):
            self.graph.may_fail.add(self.cell.name)
            members = [self.expr(item, domain, locals_) for item in node.args[0].elts]
            return f"_snapshot([{', '.join(members)}], {self.cell.name!r})"
        if isinstance(node.func, ast.Name) and node.func.id in ("min", "max", "abs", "float", "int", "bool"):
            lengths = (2,) if node.func.id in ("min", "max") else (1,)
            if len(node.args) in lengths:
                if node.func.id == "int" and self.integer.affine(node.args[0], locals_) is None:
                    self.graph.may_fail.add(self.cell.name)
                args = [self.expr(arg, domain, locals_) for arg in node.args]
                kinds = {self.numeric_kind(arg) for arg in node.args}
                if len(kinds) > 1:
                    self.graph.mixed_values.add(self.cell.name)
                if (kinds == {"f64"} and node.func.id in ("float", "min", "max", "abs")
                        and all(self.real_scalar_kind(arg) == "f64" for arg in node.args)):
                    return f"_mx_f64_{node.func.id}({', '.join(args)})"
                # Using Python for these primitives preserves their edge-case semantics.
                return f"{node.func.id}({', '.join(f'<object>({a})' for a in args)})"
        if isinstance(node.func, ast.Attribute):
            target, args = self.call_target(node.func)
            name = self.graph.operation_name(node.func, target)
            # A bound Cell owns its state, partition and chronological order.
            # Only its generated wrapper may invoke the callback. Other Cells
            # read it via the ordinary ISL access relation, including aliases,
            # transformed coordinates, repeated reads and integer defaults.
            if target in self.graph.cell_operations and target != self.cell.name:
                name = None
            owner_call = self.graph.record_calls.get(self.cell.name)
            if name is None and owner_call is node:
                raise self.error(node, "Record operation does not match its declared owner")
            if name is not None:
                ident, spec = self.graph.operations[name]
                if (("owner" in spec and owner_call is not node) or
                        (owner_call is node and self.graph.records[self.cell.name] is not spec)):
                    raise self.error(node, "Record operation does not match its declared owner")
                self.read_kinds[node] = spec["type"]
                # An external callable without a bound Cell takes arbitrary
                # payload arguments. Its enclosing formula owns the timeline.
                # A transformed receiver would make partition ownership unclear.
                coordinates = self.receiver_values(node.func, domain, locals_)
                if spec.get("writes") and coordinates:
                    raise self.error(node, "A mutable operation on a computed ItemSpace "
                                     "requires a bound Cell with declared coordinates")
                self.graph.runtime_cells.add(self.cell.name)
                self.graph.operation_cells.add(self.cell.name)
                self.graph.operation_sites.setdefault(name, []).append((self.cell, node.lineno, domain))
                self.graph.may_fail.add(self.cell.name)
                preserve_bool = spec["type"] == "bool"
                if preserve_bool:
                    self.graph.boolean_readers.add(self.cell.name)
                else:
                    self.graph.numeric_readers.setdefault(ident, set()).add(self.cell.name)
                if (spec.get("writes") or spec.get("reads")) and not domain.is_disjoint(self.optional):
                    raise self.error(node, "A runtime guard cannot conditionally mutate report state")
                args = [self.expr(arg, domain, locals_) for arg in node.args]
                operation = f"self.{ident}"
                if spec.get("partition_by"):
                    if not set(spec["partition_by"]) <= set(self.cell.args):
                        raise self.error(node, "Operation partitions must be Cell coordinates")
                    key = ", ".join(f"v_{axis}" for axis in spec["partition_by"])
                    operation = f"_operation_instance({operation}, self.{ident}_factory, ({key},), {name!r})"
                invoke = f"{operation}({', '.join(args)})"
                if "fields" in spec:
                    value = f"_operation_record({invoke}, {name!r}, {spec['fields']!r})"
                elif "batch" in spec:
                    width = self.graph.batch_width(spec["batch"])
                    value = f"_operation_batch({invoke}, {name!r}, {spec['type']!r}, {width})"
                else:
                    value = (f"_operation_value({invoke}, {name!r}, {spec['type']!r}, "
                             f"boolean_provenance={preserve_bool}, numeric_provenance={not preserve_bool})")
                return self.after_receiver(coordinates, value)
            name = self.scalar_input_call(node, target)
            if name is not None:
                return self.bound_input(node, node.func, name, [], domain, locals_)
            return self.cell_read(node, node, domain, locals_)
        raise self.error(node, "Unsupported call in a prepared Cell")

    def cell_read(self, site, node, domain, locals_, field=None):
        """Use one resolution and argument-evaluation path for scalar and projected reads."""
        target, coordinates = self.call_target(node.func)
        if target is None:
            raise self.error(site, "Could not resolve exported Space")
        if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
            raise self.error(site, "Only positional Cell arguments are supported")
        record = self.graph.records.get(target)
        if record:
            if field is None:
                raise self.error(site, "A record or batch requires a scalar projection")
            if "batch" in record:
                size = record["batch"]
                end = self.integer.constant(size) if type(size) is int else self.names[size]
                position = self.integer.affine(field, locals_)
                if (position is None or not domain.is_subset(position.ge_set(self.integer.constant(0)))
                        or not domain.is_subset(position.lt_set(end))):
                    raise self.error(site, "Cannot prove the batch index is in bounds")
            elif not 0 <= field < len(record["fields"]):
                raise self.error(site, "Operation field index out of range")
        elif field is not None and (target in self.graph.cell_inputs or self.graph.operation_name(node.func, target)):
            raise self.error(site, "A bound scalar Cell or operation cannot be a snapshot")
        producer = (self.graph.cell(target) if record or field is None
                    else self.graph.cell(self.graph.component_name(target, field)))
        if len(coordinates) != len(self.graph.scope_args(producer.scope)):
            raise self.error(site, f"{target} requires its ItemSpace coordinates")
        try:
            args = self.graph.fill_defaults(node.args, len(producer.args) - len(coordinates),
                                            producer.formula.args.defaults)
            call = ResolvedCall(target, tuple(self.receiver_arguments(node.func)),
                                tuple(coordinates), tuple(args), field)
            prefix = call.receiver_prefix()
        except ValueError as exc:
            raise self.error(site, str(exc)) from exc
        self.graph.calls.append(dict(reader=self.cell.name, target=target, line=node.lineno,
                                     column=node.col_offset, field=ast.unparse(field) if isinstance(field, ast.AST) else field,
                                     receiver=[ast.unparse(x) for x in call.receiver],
                                     evaluated_prefix=len(prefix),
                                     coordinates=[ast.unparse(x) for x in call.coordinates + call.arguments]))
        before = [self.expr(arg, domain, locals_) for arg in prefix]
        value = self.index(site, producer, call.coordinates + call.arguments, domain, locals_)
        if record:
            if "batch" in record:
                self.read_kinds[site] = record["type"]
                index = self.expr(field, domain, locals_)
                value = f"{value}[{index}]"
            else:
                self.read_kinds[site] = record["fields"][field]
                value = f"{value}[{field}]"
        elif producer.name in self.graph.array_records and field is not None:
            value = f"{value}[{field}]"
        return self.after_receiver(before, value)

    @staticmethod
    def merge_locals(first, second, yes, no):
        """Join only definitely assigned locals on continuing paths."""
        if yes.is_empty():
            return second
        if no.is_empty():
            return first
        merged = {}
        overlap = yes.intersect(no)
        for key in first.keys() & second.keys():
            left, right = first[key], second[key]
            if left is None or right is None or not overlap.is_subset(left.eq_set(right)):
                # An unknown runtime choice cannot prove an index.
                merged[key] = None
            elif left.plain_is_equal(right):
                merged[key] = left
            else:
                merged[key] = left.intersect_domain(yes).union_add(right.intersect_domain(no.subtract(yes)))
        return merged

    def block(self, statements, domain, locals_):
        lines, missing, _, _ = self.sequence(statements, domain, locals_)
        return lines, missing

    def sequence(self, statements, domain, locals_):
        """Emit a shared continuation once, preserving all possible exits.

        With a runtime guard, a coordinate can both return and fall through.
        Its continuation remains optional for effect and failure checks.
        """
        lines = []
        locals_ = dict(locals_)
        returned = isl.Set.empty(domain.get_space())
        for stmt in statements:
            if domain.is_empty():
                break
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                code = self.under_guard(self.expr, stmt.value, domain, locals_, returned)
                self.return_kinds.add(self.numeric_kind(stmt.value))
                if len(self.return_kinds) > 1:
                    self.graph.mixed_values.add(self.cell.name)
                lines.append(f"return {code}")
                returned = returned.union(domain)
                domain = isl.Set.empty(domain.get_space())
                break
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                if stmt.target.id not in locals_:
                    raise self.error(stmt, "Augmented assignment requires an initialized scalar local")
                value = ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value)
                stmt = ast.fix_missing_locations(ast.copy_location(
                    ast.Assign(targets=[stmt.target], value=value), stmt))
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if name in self.cell.args or name in self.graph.parameters:
                    raise self.error(stmt, "Assignment shadows an axis or integer parameter")
                self.cell.locals.add(name)
                code = self.under_guard(self.expr, stmt.value, domain, locals_, returned)
                # All assignments, including both sides of a branch, must
                # agree. An unknown write permanently disables specialization.
                kind = self.numeric_kind(stmt.value)
                if self.cell.local_types.setdefault(name, kind) != kind:
                    self.cell.local_types[name] = None
                    self.graph.mixed_values.add(self.cell.name)
                locals_[name] = self.integer.affine(stmt.value, locals_)
                lines.append(f"v_{name} = {code}")
                continue
            if isinstance(stmt, ast.If):
                test = self.under_guard(self.expr, stmt.test, domain, locals_, returned)
                yes, no = self.integer.split(stmt.test, domain, locals_)
                optional = returned.union(yes.intersect(no))
                first, left, after_yes, ret_yes = self.under_guard(
                    self.sequence, stmt.body, yes, locals_, optional)
                second, right, after_no, ret_no = self.under_guard(
                    self.sequence, stmt.orelse, no, locals_, optional)
                lines.append(f"if {test}:")
                lines.extend("    " + line for line in first or ["pass"])
                if second:
                    lines.append("else:")
                    lines.extend("    " + line for line in second)
                locals_ = self.merge_locals(after_yes, after_no, left, right)
                domain = left.union(right).coalesce()
                returned = returned.union(ret_yes).union(ret_no).coalesce()
                continue
            raise self.error(stmt, f"Unsupported statement {type(stmt).__name__}")
        return lines, domain, locals_, returned
