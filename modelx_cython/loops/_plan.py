"""Read a conservative affine slice of a generated modelx package."""

import ast
import math
from dataclasses import dataclass, replace

from ._ir import Cell, Expr, Input, Output, Plan, Root, Site, Stmt, Storage, Unsupported


_TYPES = {"bool": "bool", "int": "i64", "float": "f64"}
_CONSTANTS = {bool: "bool", int: "i64", float: "f64"}
_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_COMPARE = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
}
_MAX_HORIZON = 2 ** 31 - 1
_I64_MIN = -(2 ** 63)
_I64_MAX = 2 ** 63 - 1


def _constant(node):
    """Return a literal integer bound, leaving runtime expressions alone."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _constant(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = _constant(node.left), _constant(node.right)
        if left is not None and right is not None:
            return left + right if isinstance(node.op, ast.Add) else left - right
    return None


def _params(fn):
    args = fn.args
    if (fn.decorator_list or args.posonlyargs or args.kwonlyargs or args.vararg
            or args.kwarg or args.defaults or len(args.args) not in (1, 2)):
        return None
    if any(arg.annotation for arg in args.args):
        return None
    return tuple(arg.arg for arg in args.args)


def _cached_wrapper(method, formula, name):
    """Check the exported wrapper that the generated loop can bypass."""
    sig = _params(formula)
    if sig is None or _params(method) != sig:
        return False
    self_name = sig[0]
    if len(sig) == 1:
        template = f"""def {name}({self_name}):
    if {self_name}._has_{name}:
        return {self_name}._v_{name}
    else:
        _mx_val = {self_name}._v_{name} = {self_name}._f_{name}()
        {self_name}._has_{name} = True
        return _mx_val
"""
    else:
        arg = sig[1]
        template = f"""def {name}({self_name}, {arg}):
    if {arg} in {self_name}._v_{name}:
        return {self_name}._v_{name}[{arg}]
    else:
        _mx_val = {self_name}._f_{name}({arg})
        {self_name}._v_{name}[{arg}] = _mx_val
        return _mx_val
"""
    return ast.dump(method) == ast.dump(ast.parse(template).body[0])


def _assigned(node, name):
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == name:
            return node.value
    return None


@dataclass(frozen=True)
class _Definition:
    id: int
    name: str
    node: ast.FunctionDef
    params: tuple
    type: str


class _Export:
    def __init__(self, sources, target, spec):
        self.target = target
        self.inputs = {}
        self.definitions = {}
        parts = target.split(".")
        if len(parts) != 2 or not all(p.isidentifier() for p in parts):
            raise Unsupported("no_qualified_kernel", target)
        self.space, self.root = parts
        self.cls = f"_c_{self.space}"
        candidates = []
        for module, source in sources.items():
            if not module.endswith("._mx_classes") or "._m_" in module:
                continue
            tree = ast.parse(source, filename=module)
            classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == self.cls]
            candidates.extend((module, tree, cls) for cls in classes)
        if len(candidates) != 1:
            raise Unsupported("no_qualified_kernel", target)
        self.module, tree, cls = candidates[0]
        self.spec = spec.get("spaces", {}).get(self.space, {})
        self.methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
        self.module_bindings = self._module_bindings(tree)
        space_params = [
            v for n in tree.body
            for v in [_assigned(n, f"_v_space_params_{self.space}")] if v is not None
        ]
        if (len(space_params) != 1 or not isinstance(space_params[0], ast.List)
                or space_params[0].elts or cls.decorator_list or cls.keywords
                or len(cls.bases) != 1 or not self._attr(cls.bases[0], "_mx_sys", "BaseSpace")
                or len(self.methods) != sum(isinstance(n, ast.FunctionDef) for n in cls.body)
                or any(not isinstance(n, ast.FunctionDef) and _assigned(n, "__slots__") is None
                       for n in cls.body)
                or any(name in self.methods for name in (
                    "__call__", "__getattr__", "__getattribute__", "__setattr__",
                ))):
            self.fail("unsupported_space", self.root, cls)
        slots = next((v for n in cls.body for v in [_assigned(n, "__slots__")] if v is not None), None)
        self.slots = {
            n.value for n in slots.elts if isinstance(n, ast.Constant) and isinstance(n.value, str)
        } if isinstance(slots, ast.Tuple) else set()
        self.refs = self._refs()

    def _module_bindings(self, tree):
        names = set()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update(a.asname or a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.Assign):
                if not all(isinstance(t, ast.Name) for t in node.targets):
                    self.fail("unsupported_module", self.root, node)
                names.update(t.id for t in node.targets)
                try:
                    ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    self.fail("unsupported_module", self.root, node)
            elif isinstance(node, ast.ClassDef):
                names.add(node.name)
            elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                self.fail("unsupported_module", self.root, node)
        return names

    @staticmethod
    def _attr(node, receiver, attr):
        return (isinstance(node, ast.Attribute) and node.attr == attr
                and isinstance(node.value, ast.Name) and node.value.id == receiver)

    def _refs(self):
        fn = self.methods.get("_mx_assign_refs")
        if fn is None or len(fn.args.args) != 3:
            return set()
        receiver, _, pickle_name = (p.arg for p in fn.args.args)
        refs = set()
        for stmt in fn.body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            lhs, rhs = stmt.targets[0], stmt.value
            if (isinstance(lhs, ast.Attribute) and lhs.attr in self.slots
                    and self._attr(lhs, receiver, lhs.attr) and isinstance(rhs, ast.Subscript)
                    and isinstance(rhs.value, ast.Name) and rhs.value.id == pickle_name
                    and isinstance(rhs.slice, ast.Constant) and type(rhs.slice.value) is int):
                refs.add(lhs.attr)
        return refs

    def site(self, name, node):
        return Site(self.module, self.cls, name, (), node.lineno, getattr(node, "col_offset", 0))

    def fail(self, reason, name, node):
        raise Unsupported(reason, self.target, (), self.site(name, node))

    def definition(self, name, call=None, caller=None):
        if name in self.definitions:
            return self.definitions[name]
        formula = self.methods.get(f"_f_{name}")
        method = self.methods.get(name)
        if formula is None or method is None or not _cached_wrapper(method, formula, name):
            if call is None:
                raise Unsupported("no_qualified_kernel", self.target)
            self.fail("unsupported_cell_call", caller, call)
        params = _params(formula)[1:]
        if not params and call is not None or params and call is None:
            self.fail("no_qualified_kernel" if call is None else "unsupported_cell_axes", name, formula)
        cell_spec = self.spec.get("cells", {}).get(name, {})
        dtype = _TYPES.get(cell_spec.get("return_type"))
        if dtype is None:
            self.fail("no_qualified_kernel" if call is None else "unproven_cell_type", name, formula)
        definition = _Definition(len(self.definitions), name, formula, params, dtype)
        self.definitions[name] = definition
        return definition


class _Body:
    def __init__(self, export, definition):
        self.export = export
        self.definition = definition
        fn = definition.node
        self.receiver = fn.args.args[0].arg
        self.parameters = definition.params
        self.local_types = {}
        self.bound_names = {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        } | set(self.parameters) | {self.receiver}

    def site(self, node):
        return self.export.site(self.definition.name, node)

    def fail(self, reason, node):
        self.export.fail(reason, self.definition.name, node)

    def builtin(self, node, name):
        if not isinstance(node, ast.Name) or node.id != name:
            return False
        if (name in self.bound_names or name in self.export.module_bindings
                or "*" in self.export.module_bindings):
            self.fail("shadowed_builtin", node)
        return True

    def expr(self, node, locals_):
        site = self.site(node)
        if isinstance(node, ast.Constant):
            value = node.value
            dtype = _CONSTANTS.get(type(value))
            if (dtype is None or dtype == "i64" and not _I64_MIN <= value <= _I64_MAX
                    or dtype == "f64" and not math.isfinite(value)):
                self.fail("unsupported_constant", node)
            return Expr("const", dtype, (value,), site)
        if isinstance(node, ast.Name):
            if node.id in locals_:
                return Expr("local", locals_[node.id], (node.id,), site)
            if node.id in self.parameters:
                return Expr("param", "i64", (self.parameters.index(node.id),), site)
            self.fail("unbound_local_or_global", node)
        if isinstance(node, ast.Call) and not node.keywords:
            callee = node.func
            if self.builtin(callee, "float") and len(node.args) == 1:
                value = self.expr(node.args[0], locals_)
                if value.type not in ("i64", "f64"):
                    self.fail("unsupported_cast", node)
                return Expr("op", "f64", ("float", value), site)
            if (isinstance(callee, ast.Attribute) and callee.attr.isidentifier()
                    and not callee.attr.startswith("_")
                    and self.export._attr(callee, self.receiver, callee.attr)):
                callee = self.export.definition(callee.attr, node, self.definition.name)
                if len(node.args) != 1 or len(callee.params) != 1:
                    self.fail("unsupported_cell_axes", node)
                index = self.expr(node.args[0], locals_)
                if index.type != "i64":
                    self.fail("unsupported_cell_key", node)
                tag = "cur" if index.tag == "param" else "hist"
                return Expr(tag, callee.type, (callee.id, (index,)), site)
            self.fail("unsupported_call", node)
        if isinstance(node, ast.Subscript):
            attr = node.value
            if (not isinstance(attr, ast.Attribute) or attr.attr not in self.export.refs
                    or not self.export._attr(attr, self.receiver, attr.attr)):
                self.fail("unsupported_input_owner", node)
            index = self.expr(node.slice, locals_)
            if index.type != "i64":
                self.fail("unsupported_input_index", node)
            ident = self.export.inputs.setdefault(attr.attr, len(self.export.inputs))
            return Expr("index", "f64", (ident, (index,)), site)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = self.expr(node.left, locals_), self.expr(node.right, locals_)
            return self.binary(node, _BINARY[type(node.op)], left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
            value = self.expr(node.operand, locals_)
            if isinstance(node.op, ast.Not) and value.type == "bool":
                return Expr("op", "bool", ("not", value), site)
            if isinstance(node.op, ast.USub) and value.type in ("i64", "f64") and value.tag != "index":
                return Expr("op", value.type, ("-", value), site)
        if isinstance(node, ast.BoolOp):
            values = tuple(self.expr(value, locals_) for value in node.values)
            if all(value.type == "bool" for value in values):
                op = "and" if isinstance(node.op, ast.And) else "or"
                return Expr("op", "bool", (op,) + values, site)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            values = (self.expr(node.left, locals_), self.expr(node.comparators[0], locals_))
            if values[0].type == values[1].type and all(v.tag != "index" for v in values):
                return Expr("op", "bool", (_COMPARE[type(node.ops[0])],) + values, site)
        if isinstance(node, ast.IfExp):
            test = self.test(node.test, locals_)
            yes, no = self.expr(node.body, locals_), self.expr(node.orelse, locals_)
            if yes.type == no.type and yes.tag != "index" and no.tag != "index":
                return Expr("select", yes.type, (test, yes, no), site)
        self.fail("unsupported_expression", node)

    @staticmethod
    def numeric(values):
        return all(v.type in ("i64", "f64") and v.tag != "index" for v in values)

    def binary(self, node, op, left, right):
        if not self.numeric((left, right)):
            self.fail("unsupported_numeric_operands", node)
        if op == "/" and left.type == right.type == "i64":
            self.fail("unproven_integer_division", node)
        dtype = "f64" if "f64" in (left.type, right.type) or op == "/" else "i64"
        return Expr("op", dtype, (op, left, right), self.site(node))

    def test(self, node, locals_):
        test = self.expr(node, locals_)
        if test.type != "bool":
            self.fail("unsupported_condition", node)
        return test

    def block(self, nodes, locals_):
        body = []
        for node in nodes:
            site = self.site(node)
            if isinstance(node, ast.Return) and node.value is not None:
                value = self.expr(node.value, locals_)
                if value.type != self.definition.type:
                    self.fail("cell_return_type_mismatch", node)
                body.append(Stmt("return", (value,), site))
                return tuple(body), None
            if isinstance(node, ast.If):
                test = self.test(node.test, locals_)
                yes, after_yes = self.block(node.body, locals_.copy())
                no, after_no = self.block(node.orelse, locals_.copy())
                body.append(Stmt("if", (test, yes, no), site))
                if after_yes is None and after_no is None:
                    return tuple(body), None
                if after_yes is None or after_no is None:
                    locals_ = after_no if after_yes is None else after_yes
                else:
                    locals_ = {
                        name: dtype for name, dtype in after_yes.items() if after_no.get(name) == dtype
                    }
                continue
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                name = node.targets[0].id
                if name in self.parameters or name == self.receiver:
                    self.fail("rebound_parameter", node)
                value = self.expr(node.value, locals_)
                if value.tag == "index":
                    self.fail("unconverted_array_scalar", node)
                if self.local_types.setdefault(name, value.type) != value.type:
                    self.fail("inconsistent_local_type", node)
                locals_[name] = value.type
                body.append(Stmt("let", (name, value), site))
                continue
            self.fail("unsupported_statement", node)
        return tuple(body), locals_

    def cell(self):
        definition = self.definition
        body, after = self.block(definition.node.body, {})
        if after is not None:
            self.fail("missing_return", definition.node)
        return Cell(definition.id, definition.params, definition.type, body, Storage("history", 0),
                    self.site(definition.node))

    def root(self):
        """Recognize a scalar read or an explicit ordered sum in source order."""
        fn = self.definition.node
        site = self.site(fn)
        if len(fn.body) == 1 and isinstance(fn.body[0], ast.Return):
            result = self.cell()
            read = result.body[0].args[0]
            if read.tag not in ("cur", "hist"):
                self.fail("no_qualified_kernel", fn)
            index = _constant(fn.body[0].value.args[0])
            if index is None:
                self.fail("unsupported_root_key", fn.body[0])
            return replace(result, storage=Storage("scalar", 1)), read, (index, index + 1, 1), "value"
        if len(fn.body) != 3:
            self.fail("no_qualified_kernel", fn)
        init, loop, ret = fn.body
        if not (isinstance(init, ast.Assign) and len(init.targets) == 1
                and isinstance(init.targets[0], ast.Name) and isinstance(init.value, ast.Constant)
                and isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                and not loop.orelse and len(loop.body) == 1 and isinstance(ret, ast.Return)
                and isinstance(ret.value, ast.Name) and ret.value.id == init.targets[0].id):
            self.fail("no_qualified_kernel", fn)
        name, iterator, update = init.targets[0].id, loop.target.id, loop.body[0]
        if not (isinstance(update, ast.AugAssign) and isinstance(update.op, ast.Add)
                and isinstance(update.target, ast.Name) and update.target.id == name
                and iterator != name and self.receiver not in (name, iterator)):
            self.fail("unsupported_reduction", loop)
        call = loop.iter
        if not (isinstance(call, ast.Call) and not call.keywords and 1 <= len(call.args) <= 3
                and self.builtin(call.func, "range")):
            self.fail("unproven_horizon", loop)
        literals = tuple(_constant(n) for n in call.args)
        if any(v is None or not -1 <= v <= _MAX_HORIZON for v in literals):
            self.fail("unproven_horizon", loop)
        bounds = (0, literals[0], 1) if len(literals) == 1 else (
            literals + (1,) if len(literals) == 2 else literals)
        if bounds[2] not in (-1, 1):
            self.fail("unsupported_root_step", loop)
        initial = self.expr(init.value, {})
        locals_ = {name: initial.type, iterator: "i64"}
        read = self.expr(update.value, locals_)
        if (read.tag not in ("cur", "hist") or read.args[1][0].tag != "local"
                or read.args[1][0].args != (iterator,)):
            self.fail("unsupported_root_read", update)
        acc = self.expr(update.target, locals_)
        value = self.binary(update, "+", acc, read)
        if value.type != initial.type or value.type != self.definition.type:
            self.fail("reduction_type_mismatch", update)
        if value.type == "i64":
            self.fail("unproven_integer_reduction", update)
        bounds_expr = tuple(Expr("const", "i64", (n,), self.site(loop)) for n in bounds)
        body = (
            Stmt("let", (name, initial), self.site(init)),
            Stmt("range", (iterator,) + bounds_expr + (
                (Stmt("let", (name, value), self.site(update)),),
            ), self.site(loop)),
            Stmt("return", (Expr("local", value.type, (name,), self.site(ret)),), self.site(ret)),
        )
        root = Cell(self.definition.id, (), value.type, body, Storage("scalar", 1), site)
        return root, read, bounds, "ordered_sum"


def plan(sources, targets, spec):
    """Prove and lower a single query without executing Python model code."""
    if len(targets) != 1:
        raise Unsupported("no_qualified_kernel", targets[0] if targets else "")
    try:
        export = _Export(sources, targets[0], spec)
        initial = export.definition(export.root)
        root, read, bounds, reduction = _Body(export, initial).root()
    except Unsupported as exc:
        if exc.reason in ("no_qualified_kernel", "unsupported_space"):
            from ._table_plan import try_plan

            report = try_plan(sources, targets[0], spec)
            if report is not None:
                return report
        raise
    cells = [root]
    while len(cells) < len(export.definitions):
        definition = tuple(export.definitions.values())[len(cells)]
        cells.append(_Body(export, definition).cell())
    sizes = export.spec.get("cells_param_size", {})
    limits = []
    for cell in cells[1:]:
        size = sizes.get(cell.axes[0])
        if type(size) is not int or not 1 <= size <= _MAX_HORIZON:
            raise Unsupported("unproven_cell_size", export.target, (), cell.site)
        limits.append(size)
    try:
        from ._schedule import lower
    except ModuleNotFoundError as exc:
        if exc.name != "islpy":
            raise
        raise Unsupported("missing_islpy", export.target, (), root.site) from exc
    cells, control, guards, lengths = lower(tuple(cells), limits, read, bounds, export.target)
    inputs = tuple(Input(i, "array", "f64", (lengths.get(i, 0),), name) for name, i in export.inputs.items())
    return Plan((Root(export.target, root.id),), inputs, cells, control, guards,
                (Output(root.id, read, (), (), reduction),))
