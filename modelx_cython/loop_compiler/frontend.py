# SPDX-License-Identifier: LGPL-3.0-only
"""Read exported Space and Cell formulas and recover their integer accesses."""

import ast
from copy import deepcopy

import islpy as isl

from modelx_cython.consts import FORMULA_PREF, MX_SPACE_MOD, SPACE_PARAMS, SPACE_PREF

from .ir import Cell, Input, Output
from .symbolic import IntegerAnalysis, extent


class CompileError(ValueError):
    """The selected report cannot be lowered without changing its semantics."""


def _identifier(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise CompileError(f"Expected an identifier, got {name!r}")
    return name


def _attribute_path(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = _attribute_path(node.value)
        if base:
            return base + [node.attr]
    return []


def _binding_path(node):
    if isinstance(node, ast.Call) and not node.args and not node.keywords:
        return _binding_path(node.func)
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        if isinstance(node.slice.value, str):
            base = _binding_path(node.value)
            return base + [node.slice.value] if base else []
    if isinstance(node, ast.Attribute):
        base = _binding_path(node.value)
        return base + [node.attr] if base else []
    return _attribute_path(node)


def _arguments(node):
    if node.posonlyargs or node.kwonlyargs or node.vararg or node.kwarg:
        raise CompileError("Only positional parameters are supported in prepared Cells")
    return tuple(arg.arg for arg in node.args)


class Frontend:
    def __init__(self, units, options):
        self.ctx = isl.Context()
        self.options = deepcopy(options)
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
        self.preconditions = []
        context_space = isl.LocalSpace.from_space(self.context.get_space())
        parameters = {name: isl.Aff.var_on_domain(context_space, isl.dim_type.param, i).to_pw_aff()
                      for i, name in enumerate(self.parameters)}
        analysis = IntegerAnalysis(self.context.get_space(), parameters)
        for text in options.get("constraints", ()):
            condition = ast.parse(text, mode="eval").body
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
            self.preconditions.append(ast.unparse(condition))
            self.context = yes
        if self.context.is_empty():
            raise CompileError("Report parameter constraints have no solution")
        self.formulas = {}
        self.synthetic = {}
        self.spaces = {}
        self.space_refs = {}
        self.relative_refs = set()
        self.space_defaults = {}
        for unit in units:
            *package, module = unit.fqname.split(".")
            if module != MX_SPACE_MOD:
                continue
            ancestors = tuple(name[3:] for name in package[1:])
            tree = ast.parse(unit.source)
            params = {}
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                    key = stmt.targets[0].id
                    if key.startswith(SPACE_PARAMS + "_"):
                        params[key[len(SPACE_PARAMS) + 1:]] = tuple(ast.literal_eval(stmt.value))
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name.startswith(SPACE_PREF):
                    name = stmt.name[len(SPACE_PREF):]
                    scope = ancestors + (name,)
                    self.spaces[scope] = params.get(name, ())
                    enter = next((fn for fn in stmt.body if isinstance(fn, ast.FunctionDef)
                                  and fn.name == "__call__"), None)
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
                            elif isinstance(assignment.value, ast.IfExp):
                                self.relative_refs.add(key)
                    self.formulas.update({
                        ".".join(scope + (fn.name[len(FORMULA_PREF):],)): (scope, fn)
                        for fn in stmt.body
                        if isinstance(fn, ast.FunctionDef) and fn.name.startswith(FORMULA_PREF)
                    })
        self.cells = {}
        self.inputs = {}
        self.trial_inputs = set()
        self.input_ranges = {}
        for i, (name, spec) in enumerate(options.get("inputs", {}).items()):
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
            self.inputs[name] = Input(ident, bounds, kind,
                                      self.domain(ident, bounds), spec["source"])
        self.operations = {}
        for i, (name, specification) in enumerate(options.get("operations", {}).items()):
            spec = dict(specification)
            if set(spec) - {"source", "reads", "writes", "axis", "type", "factory", "partition_by"}:
                raise CompileError(f"Unknown operation fields for {name}")
            if spec.get("writes") and not spec.get("factory"):
                raise CompileError(f"Mutable operation {name!r} needs a factory for fresh state")
            if "partition_by" in spec:
                axes = spec["partition_by"]
                if (not spec.get("writes") or not isinstance(axes, (list, tuple)) or not axes
                        or any(not isinstance(axis, str) for axis in axes)
                        or len(set(axes)) != len(axes)):
                    raise CompileError(f"{name}: partition_by requires mutable state and distinct axes")
            spec["type"] = self.dtype(spec.get("type", "f64"))
            self.operations[name] = (f"_operation{i}", spec)
        self.cell_inputs = self.canonical_bindings(self.inputs)
        self.cell_operations = self.canonical_bindings(self.operations)
        conflicts = self.cell_inputs.keys() & self.cell_operations.keys()
        if conflicts:
            raise CompileError(f"Cells bound as both input and operation: {', '.join(sorted(conflicts))}")
        for name, key in self.cell_inputs.items():
            if not self.inputs[key].bounds:
                _, formula = self.formulas[name]
                if len(_arguments(formula.args)) != 1:
                    raise CompileError(f"{name}: a scalar binding requires a Cell with no explicit arguments")
        self.effect_sites = {}
        self.edges = isl.UnionMap(self.prefix + "{}", self.ctx)
        self.accesses = []
        self.producers = {}
        self.boolean_readers = set()
        self.boolean_arithmetic_risks = set()
        self.operation_cells = set()
        self.runtime_cells = set()
        self.optional_accesses = []
        self.may_fail = set()
        self.pending = []
        self.outputs = []
        for name, spec in options.get("outputs", {}).items():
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
            analyzer = Reads(self, cell)
            cell.native, missing = analyzer.block(cell.formula.body, cell.domain, {})
            if not missing.is_empty():
                raise analyzer.error(cell.formula, "Formula may return without a numeric result")
        self.add_effect_order()
        self.object_cells = self.dependents(self.boolean_readers)
        self.may_fail.update(self.object_cells & self.boolean_arithmetic_risks)
        self.defer_speculative_reads()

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
                return self.space_reference(target, context, aliases | {key}, template=True)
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

    def result_type(self, formula, scope, args):
        """Infer scalar result types for source expressions with a fixed kind."""
        bindings = dict.fromkeys(args, "i64")
        bindings.update(dict.fromkeys(self.parameters, "i64"))
        base = self.scope_context(scope)

        def common_type(kinds):
            if len(kinds) == 1:
                return next(iter(kinds))
            if kinds and kinds <= {"bool", "i64"}:
                return "i64"
            return None

        def terminal(node):
            if isinstance(node, ast.Constant):
                return {bool: "bool", int: "i64", float: "f64"}.get(type(node.value))
            if isinstance(node, ast.Name):
                return bindings.get(node.id)
            if isinstance(node, ast.Compare) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
                return "bool"
            if isinstance(node, ast.IfExp):
                return common_type({terminal(node.body), terminal(node.orelse)})
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                kind = terminal(node.operand)
                return "i64" if kind == "bool" else kind
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult,
                                                                     ast.FloorDiv, ast.Mod)):
                left, right = terminal(node.left), terminal(node.right)
                return "i64" if {left, right} <= {"i64", "bool"} else None
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    return {"int": "i64", "float": "f64", "bool": "bool"}.get(node.func.id)
                name, _ = self.member_reference(node.func, base)
                if name in self.cell_inputs:
                    return self.inputs[self.cell_inputs[name]].dtype
                if name in self.cell_operations:
                    return self.operations[self.cell_operations[name]][1]["type"]
            leaf = node
            while isinstance(leaf, ast.Subscript) and not (
                    isinstance(leaf.slice, ast.Constant) and isinstance(leaf.slice.value, str)):
                leaf = leaf.value
            path = _binding_path(leaf)
            if path[:1] == ["self"] and len(path) > 1:
                if len(path) == 2 and path[1] in bindings:
                    return bindings[path[1]]
                qualified = ".".join(scope + tuple(path[1:]))
                name = ".".join(path[1:])
                canonical, _ = self.member_reference(leaf, base)
                source = self.inputs.get(canonical, self.inputs.get(qualified, self.inputs.get(name)))
                if source is not None:
                    return source.dtype
            return None

        kinds = {terminal(stmt.value) for stmt in ast.walk(formula) if isinstance(stmt, ast.Return)}
        return common_type(kinds) or "f64"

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
            formula.body = [ast.copy_location(ast.parse(f"return {call}").body[0], formula.body[0])]
            ast.fix_missing_locations(formula)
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
        if override is not None:
            inferred = self.inputs[override].dtype
        elif operation is not None:
            inferred = self.operations[operation][1]["type"]
        else:
            inferred = self.result_type(formula, scope, args)
        kind = self.dtype(self.options.get("types", {}).get(name, inferred))
        domain = self.domain(identifier, bounds, starts=starts)
        result = Cell(identifier, bounds, kind, domain,
                      name, args, scope, formula, f"{'.'.join(scope)}:{formula.lineno}", starts)
        self.cells[name] = result
        self.pending.append(result)
        self.lift_reduction(result, overrides)
        return result

    def component(self, name, index):
        """Scalarize a literal component of an exported snapshot record."""
        if name not in self.formulas:
            raise CompileError(f"Unknown snapshot Cell {name!r}")
        scope, source = self.formulas[name]
        body = source.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        value = body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None
        if (isinstance(value, ast.Call) and len(value.args) == 1 and not value.keywords
                and _attribute_path(value.func) in (["self", "np", "array"], ["np", "array"])):
            value = value.args[0]
        if not isinstance(value, (ast.List, ast.Tuple)) or not 0 <= index < len(value.elts):
            raise CompileError(f"{name}: snapshot must return a fixed record with component {index}")
        component = f"{name}__component_{index}"
        if component not in self.synthetic:
            if component in self.formulas:
                raise CompileError(f"Generated snapshot component conflicts with {component}")
            # Preserve the source record's eager evaluation of every member.
            function = deepcopy(source)
            names = [f"_snapshot_member_{i}" for i in range(len(value.elts))]
            reserved = set(_arguments(source.args)) | set(self.scope_args(scope)) | self.parameters.keys()
            while reserved.intersection(names):
                names = ["_" + item for item in names]
            function.body = [
                ast.copy_location(ast.Assign(targets=[ast.Name(id=key)], value=member), body[0])
                for key, member in zip(names, value.elts)
            ] + [ast.copy_location(ast.Return(value=ast.copy_location(ast.Name(id=names[index]), body[0])),
                                   body[0])]
            self.formulas[component] = scope, function
            self.synthetic[component] = self.options.get("domains", {}).get(name, {})
        return self.cell(component)

    def lift_reduction(self, cell, overrides):
        """Convert an ordered source accumulation to an ordinary recurrence."""
        body = cell.formula.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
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
        name = ".".join(cell.scope + (helper,))
        if name in self.formulas:
            raise CompileError(f"Generated reduction conflicts with Cell {name}")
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
        # The accumulator has the same numerical type as the source output.
        self.options.setdefault("types", {})[name] = cell.dtype
        arguments = ", ".join(explicit + (ast.unparse(limit),))
        cell.formula = deepcopy(cell.formula)
        replacement = ast.parse(f"return self.{helper}({arguments})").body[0]
        ast.increment_lineno(replacement, final.lineno - 1)
        cell.formula.body = [replacement]

    def record(self, reader, producer, relation, node):
        if relation.is_empty():
            return
        if isinstance(producer, Cell):
            self.edges = self.edges.add_map(relation.reverse())
            self.producers.setdefault(reader.name, set()).add(producer.name)
        else:
            if producer.dtype == "bool":
                self.boolean_readers.add(reader.name)
            if any(producer is self.inputs[name] for name in self.trial_inputs):
                self.runtime_cells.add(reader.name)
        self.accesses.append({
            "reader": reader.name, "source": producer.name if isinstance(producer, Cell) else producer.source,
            "line": node.lineno, "relation": str(relation),
        })

    def dependents(self, roots):
        closure = set(roots)
        while True:
            readers = {reader for reader, sources in self.producers.items() if sources & closure}
            if readers <= closure:
                return closure
            closure.update(readers)

    def trial_invariants(self):
        if not self.trial_inputs or self.trial_cache == "recompute":
            return set(), set()
        variable = self.dependents(self.runtime_cells)
        invariant = self.cells.keys() - variable - self.deferred if variable else set()
        retained = {source for reader in variable for source in self.producers.get(reader, ()) if source in invariant}
        return invariant, retained

    def defer_speculative_reads(self):
        # The schedule can materialize safe producer envelopes. A potentially
        # failing read needs its original runtime index or branch condition.
        may_fail = self.dependents(self.may_fail)
        self.deferred = set()
        outputs = {output.cell.name for output in self.outputs}
        visiting = set()

        def defer(name):
            if name in self.deferred:
                return
            if name in self.operation_cells:
                raise CompileError(f"{name} invokes an external operation")
            if name in visiting:
                raise CompileError(f"{name} has a recursive dependency")
            visiting.add(name)
            for source in sorted(self.producers.get(name, ())):
                defer(source)
            visiting.remove(name)
            self.deferred.add(name)

        for reader, source, line, reason in self.optional_accesses:
            if source in may_fail:
                try:
                    defer(source)
                except CompileError as exc:
                    raise CompileError(f"{reader}:{line}: {reason} may skip a potentially failing read "
                                       f"of {source}. Deferred evaluation is unavailable because {exc}") from exc
        # A deferred output still gets evaluated by the output schedule. The
        # other deferred Cells have no scheduled instances or workspace slots.
        self.unscheduled = self.deferred - outputs

    def add_effect_order(self):
        # One statement owns each mutable resource. Chaining its consecutive
        # instances keeps external mutations in the declared order.
        owners = {}
        for name, (cell, domain) in self.effect_sites.items():
            _, spec = self.operations[name]
            reads, writes = set(spec.get("reads", ())), set(spec.get("writes", ()))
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
        self.integer = IntegerAnalysis(space, self.names, call=self.affine_call)
        self.optional = isl.Set.empty(space)

    def affine_call(self, node, locals_):
        if (node.keywords or not isinstance(node.func, ast.Attribute)
                or _attribute_path(node.func) != ["self", node.func.attr]):
            return None
        # Use the same precedence as native lowering. An input may shadow a
        # zero-argument Cell and can differ at bind time or on a later trial.
        name, _ = self.call_target(node.func)
        if self.operation_name(node.func, name) or self.scalar_input_call(node, name):
            return None
        if (name != ".".join(self.cell.scope + (node.func.attr,))
                or name in self.inline or name not in self.graph.formulas):
            return None
        scope, callee = self.graph.formulas[name]
        args = _arguments(callee.args)[1:]
        kind = self.graph.options.get("types", {}).get(
            name, self.graph.result_type(callee, scope, self.graph.scope_args(scope) + args))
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
        if len(args) != len(source.bounds):
            raise self.error(node, "Wrong number of coordinates")
        affine = [self.integer.affine(arg, locals_) for arg in args]
        if all(value is not None for value in affine):
            space = self.cell.domain.get_space().map_from_domain_and_range(source.domain.get_space())
            relation = isl.MultiPwAff.from_pw_aff_list(space, self.affine_list(affine)).as_map()
        else:
            intervals = [self.interval(arg, locals_) for arg in args]
            if any(interval is None for interval in intervals):
                raise self.error(node, "Index is outside the supported affine integer subset")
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
        self.graph.record(self.cell, source, relation, node)
        if isinstance(source, Cell):
            if not relation.is_single_valued():
                reason = "runtime index"
            elif not domain.is_disjoint(self.optional):
                reason = "runtime guard"
            else:
                reason = None
            if reason:
                self.graph.optional_accesses.append((self.cell.name, source.name, node.lineno, reason))
        indices = [self.expr(arg, domain, locals_) for arg in args]
        return f"self._read_{source.identifier}({', '.join(indices)})"

    def interval(self, node, locals_):
        exact = self.integer.affine(node, locals_)
        if exact is not None:
            return exact, exact
        for candidate in (node, node.value if isinstance(node, ast.Subscript) else None):
            if candidate is not None:
                if isinstance(candidate, ast.Call):
                    target, _ = self.call_target(candidate.func)
                    name = (None if self.operation_name(candidate.func, target)
                            else self.scalar_input_call(candidate, target))
                elif isinstance(candidate, ast.Name) and candidate.id in locals_:
                    name = None
                else:
                    name = self.input_name(candidate)
                if name in self.graph.input_ranges:
                    return tuple(self.integer.constant(v) for v in self.graph.input_ranges[name])
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left = self.interval(node.left, locals_)
            right = self.interval(node.right, locals_)
            if left is not None and right is not None:
                if isinstance(node.op, ast.Add):
                    return left[0] + right[0], left[1] + right[1]
                return left[0] - right[1], left[1] - right[0]
        return None

    def affine_list(self, expressions):
        result = isl.PwAffList.alloc(self.graph.ctx, len(expressions))
        for value in expressions:
            result = result.add(value)
        return result

    def input_name(self, node):
        if isinstance(node, ast.Call) and not node.args and not node.keywords:
            node = node.func
        target, _ = self.call_target(node)
        if target in self.graph.cell_inputs:
            return self.graph.cell_inputs[target]
        if target in self.graph.inputs:
            return target
        path = _binding_path(node)
        if path[:1] == ["self"] and len(path) > 1:
            scoped = ".".join(self.cell.scope + tuple(path[1:]))
            if scoped in self.graph.inputs:
                return scoped
            path = path[1:]
        name = ".".join(path)
        return name if name in self.graph.inputs else None

    def call_target(self, func):
        return self.graph.member_reference(func, self.graph.scope_context(self.cell.scope))

    def operation_name(self, func, target):
        if target in self.graph.cell_operations:
            return self.graph.cell_operations[target]
        if target in self.graph.operations:
            return target
        if target in self.graph.formulas:
            return None
        path = _attribute_path(func)
        name = ".".join(path[1:]) if path[:1] == ["self"] else ""
        return name if name in self.graph.operations else None

    def scalar_input_call(self, node, target):
        if node.args or node.keywords:
            return None
        name = (self.graph.cell_inputs.get(target) if target in self.graph.formulas
                else self.input_name(node.func))
        if name is not None and not self.graph.inputs[name].bounds:
            return name
        return None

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
            return "v_" + node.id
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
                return self.index(node, self.graph.inputs[name], [], domain, locals_)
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
                return self.index(node, self.graph.inputs[name], args, domain, locals_)
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                    and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int):
                call = node.value
                name, args = self.call_target(call.func)
                if name in self.graph.cell_inputs or self.operation_name(call.func, name):
                    raise self.error(node, "A bound scalar Cell or operation cannot be a snapshot")
                producer = self.graph.component(name, node.slice.value)
                return self.index(node, producer, args + call.args, domain, locals_)
        if isinstance(node, ast.IfExp):
            test = self.expr(node.test, domain, locals_)
            yes, no = self.integer.split(node.test, domain, locals_)
            optional = yes.intersect(no)
            body = self.under_guard(self.expr, node.body, yes, locals_, optional)
            alternative = self.under_guard(self.expr, node.orelse, no, locals_, optional)
            return f"({body} if {test} else {alternative})"
        if isinstance(node, ast.UnaryOp):
            tokens = {ast.Not: "not ", ast.UAdd: "+", ast.USub: "-"}
            if type(node.op) in tokens:
                if isinstance(node.op, (ast.UAdd, ast.USub)):
                    self.graph.boolean_arithmetic_risks.add(self.cell.name)
                return f"({tokens[type(node.op)]}{self.expr(node.operand, domain, locals_)})"
        if isinstance(node, ast.BinOp):
            tokens = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
                      ast.FloorDiv: "//", ast.Mod: "%"}
            a = self.expr(node.left, domain, locals_)
            b = self.expr(node.right, domain, locals_)
            if isinstance(node.op, (ast.Pow, ast.Div, ast.FloorDiv, ast.Mod)):
                divisor = self.integer.affine(node.right, locals_)
                if isinstance(node.op, ast.Pow) or divisor is None or not domain.is_disjoint(
                        divisor.eq_set(self.integer.constant(0))):
                    self.graph.may_fail.add(self.cell.name)
            if isinstance(node.op, ast.Sub):
                self.graph.boolean_arithmetic_risks.add(self.cell.name)
            if isinstance(node.op, ast.Pow):
                return f"((<object>({a})) ** (<object>({b})))"
            if type(node.op) in tokens:
                return f"({a} {tokens[type(node.op)]} {b})"
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            values = []
            optional = isl.Set.empty(domain.get_space())
            for value in node.values:
                values.append(self.under_guard(self.expr, value, domain, locals_, optional))
                yes, no = self.integer.split(value, domain, locals_)
                optional = optional.union(yes.intersect(no))
                domain = yes if is_and else no
            return "(" + (" and " if is_and else " or ").join(values) + ")"
        if isinstance(node, ast.Compare):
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
                    left = right
                return "(" + " ".join(parts) + ")"
        if isinstance(node, ast.Call) and not node.keywords:
            return self.call(node, domain, locals_)
        raise self.error(node, f"Unsupported expression {ast.dump(node, include_attributes=False)}")

    def call(self, node, domain, locals_):
        if isinstance(node.func, ast.Name) and node.func.id in ("min", "max", "abs", "float", "int", "bool"):
            lengths = (2,) if node.func.id in ("min", "max") else (1,)
            if len(node.args) in lengths:
                if node.func.id == "int" and self.integer.affine(node.args[0], locals_) is None:
                    self.graph.may_fail.add(self.cell.name)
                args = [self.expr(arg, domain, locals_) for arg in node.args]
                # Using Python for these primitives preserves their edge-case semantics.
                return f"{node.func.id}({', '.join(f'<object>({a})' for a in args)})"
        if isinstance(node.func, ast.Attribute):
            target, args = self.call_target(node.func)
            name = self.operation_name(node.func, target)
            if name is not None:
                ident, spec = self.graph.operations[name]
                self.graph.runtime_cells.add(self.cell.name)
                self.graph.operation_cells.add(self.cell.name)
                self.graph.may_fail.add(self.cell.name)
                preserve_bool = spec["type"] == "bool"
                if preserve_bool:
                    self.graph.boolean_readers.add(self.cell.name)
                if spec.get("writes") or spec.get("reads"):
                    if not domain.is_disjoint(self.optional):
                        raise self.error(node, "A runtime guard cannot conditionally mutate report state")
                    if name in self.graph.effect_sites:
                        raise self.error(node, "A stateful operation must have a single call site")
                    self.graph.effect_sites[name] = self.cell, domain
                args = [self.expr(arg, domain, locals_) for arg in node.args]
                operation = f"self.{ident}"
                if spec.get("partition_by"):
                    if not set(spec["partition_by"]) <= set(self.cell.args):
                        raise self.error(node, "Operation partitions must be Cell coordinates")
                    key = ", ".join(f"v_{axis}" for axis in spec["partition_by"])
                    operation = f"_operation_instance({operation}, self.{ident}_factory, ({key},), {name!r})"
                return (f"_operation_value({operation}({', '.join(args)}), {name!r}, {spec['type']!r}, "
                        f"boolean_provenance={preserve_bool})")
            name = self.scalar_input_call(node, target)
            if name is not None:
                return self.index(node, self.graph.inputs[name], [], domain, locals_)
            if target is None:
                raise self.error(node, "Could not resolve exported Space")
            producer = self.graph.cell(target)
            scope = producer.scope
            if len(args) != len(self.graph.scope_args(scope)):
                raise self.error(node, f"{target} requires its ItemSpace coordinates")
            try:
                values = self.graph.fill_defaults(node.args, len(producer.args) - len(args),
                                                  producer.formula.args.defaults)
            except CompileError as exc:
                raise self.error(node, str(exc)) from exc
            return self.index(node, producer, args + values, domain, locals_)
        raise self.error(node, "Unsupported call in a prepared Cell")

    def block(self, statements, domain, locals_):
        if not statements or domain.is_empty():
            return [], domain
        stmt, *rest = statements
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return self.block(rest, domain, locals_)
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            code = self.expr(stmt.value, domain, locals_)
            return [f"return {code}"], isl.Set.empty(domain.get_space())
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in self.cell.args or name in self.graph.parameters:
                raise self.error(stmt, "Assignment shadows an axis or integer parameter")
            self.cell.locals.add(name)
            code = self.expr(stmt.value, domain, locals_)
            after = dict(locals_)
            after[name] = self.integer.affine(stmt.value, locals_)
            following, missing = self.block(rest, domain, after)
            return [f"v_{name} = {code}"] + following, missing
        if isinstance(stmt, ast.If):
            test = self.expr(stmt.test, domain, locals_)
            yes, no = self.integer.split(stmt.test, domain, locals_)
            optional = yes.intersect(no)
            first, miss_first = self.under_guard(self.block, stmt.body + rest, yes, locals_, optional)
            second, miss_second = self.under_guard(self.block, stmt.orelse + rest, no, locals_, optional)
            def indent(lines):
                return ["    " + line for line in (lines or ["pass"])]
            code = [f"if {test}:"] + indent(first) + ["else:"] + indent(second)
            return code, miss_first.union(miss_second)
        raise self.error(stmt, f"Unsupported statement {type(stmt).__name__}")
