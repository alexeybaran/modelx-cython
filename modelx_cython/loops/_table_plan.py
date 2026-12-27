"""Lower an exported, ordered report into the shared loop plan."""

import ast
import math
from dataclasses import replace
from math import prod

from ._ir import Cell, Expr, Guard, Input, Output, Plan, Report, Root, Site, Stmt, Storage, Thunk, Unsupported, Walk, _tree


_TYPES = {bool: "bool", int: "i64", float: "f64", str: "str"}
_BUILTINS = {"abs", "bool", "float", "int", "list", "max", "min", "range", "zip", "OverflowError", "ValueError"}
_CASTS = {"bool": "bool", "int": "i64", "float": "f64"}
_DYNAMIC_BINDINGS = {"globals", "locals", "exec", "eval", "setattr", "delattr", "__builtins__"}
_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**"}
_CMP = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


def _body(fn):
    return fn.body[1:] if ast.get_docstring(fn) is not None else fn.body


def _path(node, receiver):
    if isinstance(node, ast.Name) and node.id == receiver:
        return ()
    if isinstance(node, ast.Attribute):
        parent = _path(node.value, receiver)
        if parent is not None:
            return parent + (node.attr,)
    return None


def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def _call(node, name, size):
    return (isinstance(node, ast.Call) and not node.keywords and len(node.args) == size
            and _is_name(node.func, name))


def _single_name(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id
    return None


def _local_value(fn, name, before):
    """Find a unique assignment that executes before this use."""
    if sum(bound == name for bound in _bindings(fn)) != 1:
        return None
    for stmt in fn.body:
        if stmt.lineno >= before.lineno:
            break
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, = stmt.targets
            if _is_name(target, name):
                return stmt.value
            if (isinstance(target, ast.Tuple) and isinstance(stmt.value, ast.Tuple)
                    and len(target.elts) == len(stmt.value.elts)):
                for slot, value in zip(target.elts, stmt.value.elts):
                    if _is_name(slot, name):
                        return value
    return None


def _bindings(fn):
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.id
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler)):
            yield node.name
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.split(".")[0]
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            yield from node.names
        elif type(node).__name__ in ("MatchAs", "MatchStar"):
            yield node.name
        elif type(node).__name__ == "MatchMapping":
            yield node.rest


def _returns(fn):
    pending = list(fn.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return):
            yield node
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _cast_return(fn, resolve=None):
    """Prove the Python type at every successful exit of an opaque cell."""
    if (not isinstance(fn.body[-1], ast.Return) or _CASTS.keys() & set(_bindings(fn))
            or any(isinstance(n, (ast.Yield, ast.YieldFrom))
                   or isinstance(n, ast.Name) and n.id in _DYNAMIC_BINDINGS for n in ast.walk(fn))):
        return None

    def dtype(node):
        if isinstance(node, ast.Name):
            return dtype(_local_value(fn, node.id, node))
        if isinstance(node, ast.Constant):
            return _TYPES.get(type(node.value))
        if isinstance(node, ast.IfExp):
            yes, no = dtype(node.body), dtype(node.orelse)
            return yes if yes == no else None
        if resolve is not None:
            if isinstance(node, ast.Call) and (result := resolve(node)) is not None:
                return result
            if (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv))
                    and dtype(node.left) == dtype(node.right) == "i64"):
                return "i64"
        return next((kind for name, kind in _CASTS.items() if _call(node, name, 1)), None)

    returns = {dtype(n.value) for n in _returns(fn)}
    if len(returns) == 1:
        result, = returns
        if result in _CASTS.values():
            return result
    return None


def _export_wrapper(fn, wrapper, receiver):
    if wrapper is None or wrapper.decorator_list or fn.decorator_list:
        return False
    args = [p.arg for p in fn.args.args][1:]
    name = fn.name[3:]
    form = ', '.join([receiver] + args)
    call = f"{receiver}.{fn.name}({', '.join(args)})"
    value = f"{receiver}._v_{name}"
    if not args:
        flag = f"{receiver}._has_{name}"
        code = f'''def {name}({form}):
    if {flag}:
        return {value}
    else:
        _mx_val = {value} = {call}
        {flag} = True
        return _mx_val
'''
    else:
        key = args[0] if len(args) == 1 else f"({', '.join(args)})"
        code = f'''def {name}({form}):
    if {key} in {value}:
        return {value}[{key}]
    else:
        _mx_val = {call}
        {value}[{key}] = _mx_val
        return _mx_val
'''
    return ast.dump(wrapper) == ast.dump(ast.parse(code).body[0])


def _shape_pattern(fn):
    """The outer report has one saved range and an explicit ordered constructor."""
    body = _body(fn)
    if len(body) != 2 or not isinstance(body[1], ast.Return):
        return False
    axis = _single_name(body[0])
    return (axis is not None and _call(body[0].value, "list", 1)
            and _call(body[0].value.args[0], "range", 1)
            and isinstance(body[1].value, ast.Call)
            and isinstance(body[1].value.func, ast.Attribute) and body[1].value.func.attr == "DataFrame")


def try_plan(sources, target, spec):
    parts = target.split(".")
    if len(parts) != 2:
        return None
    space, root = parts
    for module, source in sources.items():
        if not module.endswith("._mx_classes") or "._m_" in module:
            continue
        tree = ast.parse(source, filename=module)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "_c_" + space:
                continue
            methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
            fn = methods.get("_f_" + root)
            if fn is not None and _shape_pattern(fn):
                cold = set()
                while True:
                    report = _Report(sources, target, spec, module, tree, cls, methods)
                    try:
                        return report.plan(cold)
                    except Unsupported as exc:
                        site = exc.site
                        if (exc.reason == "unproven_integer_division" or site is None or site.cell not in report.promoted
                                or site.cell in cold or site.cell in report.recursive_cone
                                or site.cell not in report.ret_types
                                or _cast_return(report.defs[site.cell]) != report.ret_types[site.cell]):
                            raise
                        cold.add(site.cell)
    return None


class _Report:
    def __init__(self, sources, target, spec, module, tree, cls, methods):
        self.sources, self.target, self.module, self.tree, self.cls = sources, target, module, tree, cls
        self.space, self.root = target.split(".")
        self.methods = methods
        self.defs = {name[3:]: fn for name, fn in methods.items() if name.startswith("_f_")}
        self.refs = {}
        self.imports = {}
        self.members = {}
        self.constants = {}
        self.inputs = {}
        self.cells = {}
        self.thunks = {}
        self.keys = {}
        self.promoted = set()
        self.ret_types = {}
        self.owner_methods = {}
        self.owner_strings = {}
        self.owner_returns = {}
        self.sizes = spec.get("spaces", {}).get(self.space, {}).get("cells_param_size", {})
        self.receiver = self.defs[self.root].args.args[0].arg
        if any(not isinstance(node, ast.FunctionDef) and _single_name(node) != "__slots__" for node in cls.body):
            self.fail("unsupported_report_class_body", self.root, cls)
        self.shadowed = set()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.shadowed.update(n.asname or n.name.split(".")[0] for n in node.names)
            elif isinstance(node, ast.Assign):
                self.shadowed.update(n.id for n in ast.walk(node)
                                     if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
                self.literal(node.value, self.root)
            elif isinstance(node, ast.ClassDef):
                self.shadowed.add(node.name)
            elif not (isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant) and type(node.value.value) is str):
                self.fail("unsupported_report_module", self.root, node)
        if self.shadowed & (_BUILTINS | {"*"}):
            self.fail("shadowed_report_builtin", self.root, cls)
        for name, fn in self.defs.items():
            if not fn.args.args or fn.args.args[0].arg != self.receiver:
                self.fail("unsupported_report_receiver", name, fn)

    def site(self, name, node, key=()):
        return Site(self.module, self.cls.name, name, key, node.lineno, node.col_offset)

    def fail(self, reason, name, node, key=()):
        raise Unsupported(reason, self.target, key, self.site(name, node, key))

    def literal(self, value, name):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            self.fail("unsupported_report_literal", name, value)

    def check_fn(self, name):
        fn = self.defs[name]
        if len(fn.args.args) > 3 or not _export_wrapper(fn, self.methods.get(name), self.receiver):
            self.fail("unverified_report_wrapper", name, fn)
        if _BUILTINS.intersection(_bindings(fn)):
            self.fail("shadowed_report_builtin", name, fn)
        for node in ast.walk(fn):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del))
                    or isinstance(node, ast.Name) and node.id in _DYNAMIC_BINDINGS):
                self.fail("observable_report_mutation", name, node)
        return fn

    def factory(self):
        name = f"_v_space_params_{self.space}"
        values = [self.literal(n.value, self.root) for n in self.tree.body if _single_name(n) == name]
        if len(values) != 1 or type(values[0]) is not list or len(values[0]) != 1:
            self.fail("unsupported_report_factory", self.root, self.cls)
        parameter, = values[0]
        fn = self.methods.get("__call__")
        assign = self.methods.get("_mx_assign_params")
        if (type(parameter) is not str or not parameter.isidentifier() or fn is None or assign is None
                or self.cls.decorator_list or self.cls.keywords
                or any(name in self.methods for name in ("__getattribute__", "__getattr__", "__setattr__"))):
            self.fail("unsupported_report_factory", self.root, self.cls)
        s, p = self.receiver, parameter
        expected = ast.parse(f'''def __call__({s}, {p}):
    _mx_key = {p}
    if _mx_key in {s}._mx_itemspaces:
        return {s}._mx_itemspaces[_mx_key]
    else:
        _mx_base = {s}
        _mx_root = _mx_base.__class__({s})
        for _mx_s, _mx_b in zip(_mx_root._mx_walk(), _mx_base._mx_walk()):
            _mx_s._mx_copy_refs(_mx_b, _mx_base)
            for _mx_r in {s}._mx_roots:
                _mx_r._mx_copy_params(_mx_s)
            {s}._mx_assign_params(_mx_s, {p})
            _mx_s._mx_roots.extend({s}._mx_roots)
            _mx_s._mx_roots.append(_mx_root)
        {s}._mx_itemspaces[_mx_key] = _mx_root
        return _mx_root
''').body[0]
        binding = ast.parse(f'''@staticmethod
def _mx_assign_params(_mx_space, {p}):
    _mx_space.{p} = {p}
''').body[0]
        if ast.dump(fn) != ast.dump(expected) or ast.dump(assign) != ast.dump(binding):
            self.fail("unverified_report_factory", self.root, fn)
        return parameter

    def reference_paths(self):
        assign = self.methods.get("_mx_assign_refs")
        if assign is None:
            self.fail("unverified_report_references", self.root, self.cls)
        for stmt in assign.body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            lhs = _path(stmt.targets[0], self.receiver)
            if lhs is None or len(lhs) != 1:
                continue
            name, = lhs
            rhs = stmt.value
            path = _path(rhs, self.receiver)
            if isinstance(rhs, ast.Constant) and type(rhs.value) in _TYPES:
                self.refs[name] = rhs.value
            elif (isinstance(rhs, ast.Call) and _path(rhs.func, "_mx_sys") == ("import_module",)
                    and len(rhs.args) == 1 and not rhs.keywords and isinstance(rhs.args[0], ast.Constant)):
                self.imports[name] = rhs.args[0].value
            elif path is not None and len(path) == 2 and path[0] == "_parent":
                self.members[name] = path[1]
        return self.refs

    def owner(self, alias):
        if alias not in self.owner_methods:
            cls_name = "_c_" + self.members[alias]
            classes = [node for node in self.tree.body if isinstance(node, ast.ClassDef) and node.name == cls_name]
            methods = {} if len(classes) != 1 else {
                node.name: node for node in classes[0].body if isinstance(node, ast.FunctionDef)
            }
            self.owner_methods[alias] = methods
            assign = methods.get("_mx_assign_refs")
            self.owner_strings[alias] = set() if assign is None else {
                stmt.targets[0].attr for stmt in assign.body
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Attribute)
                and _path(stmt.targets[0].value, self.receiver) == ()
                and isinstance(stmt.value, ast.Constant) and type(stmt.value.value) is str
            }
        return self.owner_methods[alias]

    def external_type(self, path, rank=0):
        if not path or len(path) != 2 or path[0] not in self.members:
            return None
        if not rank and path in self.owner_returns:
            return self.owner_returns[path]
        owner, name = path
        methods = self.owner(owner)
        fn, wrapper = methods.get("_f_" + name), methods.get(name)
        if (fn is None or wrapper is None or ast.dump(fn.args) != ast.dump(wrapper.args)
                or not _export_wrapper(fn, wrapper, self.receiver)
                or len(fn.args.args) != 1 or fn.args.args[0].arg != self.receiver):
            return None
        if rank:
            return "array" + str(rank)
        dtype = _cast_return(fn)
        self.owner_returns[path] = dtype
        return self.owner_returns[path]

    def thunk(self, path, axes, dtype, shape, site):
        thunk = self.thunks.setdefault(path, Thunk(len(self.thunks), path, axes, dtype, shape, site))
        if thunk.type != dtype:
            raise Unsupported("inconsistent_report_thunk", self.target, site.key, site)
        return thunk

    def row_table(self, parameter):
        tables = set()
        for fn in self.defs.values():
            body = _body(fn)
            if len(body) != 1 or not isinstance(body[0], ast.Return):
                continue
            value = body[0].value
            if not isinstance(value, ast.Subscript) or _path(value.slice, self.receiver) != (parameter,):
                continue
            lookup = value.value
            if (not isinstance(lookup, ast.Attribute) or lookup.attr != "iloc"
                    or not isinstance(lookup.value, ast.Call) or lookup.value.args or lookup.value.keywords):
                continue
            path = _path(lookup.value.func, self.receiver)
            if path and len(path) == 2 and path[0] in self.members:
                tables.add(path)
        if len(tables) > 1:
            self.fail("ambiguous_report_row_table", self.root, self.cls)
        return next(iter(tables), ())

    def graph(self):
        edges = {}
        pending = [self.root]
        while pending:
            name = pending.pop()
            if name in edges:
                continue
            fn = self.check_fn(name)
            deps = set()
            for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
                path = _path(call.func, self.receiver)
                if path and len(path) == 1 and path[0] in self.defs:
                    deps.add(path[0])
                    for arg in call.args:
                        if isinstance(arg, ast.Attribute):
                            ref = _path(arg, self.receiver)
                            if ref and len(ref) == 1 and type(self.refs.get(ref[0])) in (int, bool, str):
                                self.constants[ref[0]] = self.refs[ref[0]]
            edges[name] = deps
            pending.extend(sorted(deps.difference(edges)))
        return edges

    def types(self, graph):
        known = {}
        for _ in range(len(graph) + 1):
            previous = known.copy()
            for name in graph:
                fn = self.defs[name]
                local = {p.arg: "i64" for p in fn.args.args[1:]}
                nodes = list(ast.walk(fn))
                for _ in range(len(nodes)):
                    start = local.copy()
                    for node in nodes:
                        variable = _single_name(node)
                        if variable:
                            dtype = self.type_of(node.value, local, known, fn)
                            if dtype is not None:
                                local[variable] = dtype
                        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                            local[node.target.id] = "i64"
                    if start == local:
                        break
                returned = {self.type_of(n.value, local, known, fn) for n in _returns(fn)}
                concrete = returned - {None}
                if len(concrete) == 1:
                    known[name], = concrete
                elif len(concrete) > 1:
                    self.fail("inconsistent_report_type", name, fn)
            if previous == known:
                break
        return known

    def type_of(self, value, local, known, fn):
        def dtype(node):
            return self.type_of(node, local, known, fn)

        if isinstance(value, ast.Constant):
            return _TYPES.get(type(value.value))
        if isinstance(value, ast.Name):
            return local.get(value.id)
        if isinstance(value, ast.Attribute):
            path = _path(value, self.receiver)
            return _TYPES.get(type(self.refs.get(path[0]))) if path and len(path) == 1 else None
        if isinstance(value, ast.Call):
            path = _path(value.func, self.receiver)
            if path and len(path) == 1:
                return known.get(path[0])
            if not value.args and not value.keywords:
                dtype = self.external_type(path)
                if dtype is not None:
                    return dtype
            if isinstance(value.func, ast.Name):
                name = value.func.id
                if name in _CASTS:
                    return _CASTS[name]
                if name in ("min", "max", "abs"):
                    return self.numeric_type(map(dtype, value.args))
        if isinstance(value, ast.UnaryOp):
            return "bool" if isinstance(value.op, ast.Not) else dtype(value.operand)
        if isinstance(value, ast.BinOp):
            left, right = dtype(value.left), dtype(value.right)
            if isinstance(value.op, ast.Pow):
                return "f64" if left == "f64" and self.real_power_base(value.left, right, fn) else None
            return "f64" if isinstance(value.op, ast.Div) else self.numeric_type((left, right))
        if isinstance(value, ast.IfExp):
            choices = {dtype(value.body), dtype(value.orelse)} - {None}
            if len(choices) == 1:
                return next(iter(choices))
        if isinstance(value, (ast.BoolOp, ast.Compare)):
            return "bool"
        return None

    def numeric_type(self, types):
        items = set(types)
        return next((dtype for dtype in ("f64", "pyint", "i64") if dtype in items), None)

    def real_power_base(self, base, exponent, fn=None):
        if exponent == "i64":
            return True
        if exponent != "f64":
            return False
        if fn is not None and isinstance(base, ast.Name):
            base = _local_value(fn, base.id, base)
        lower = self.power_bound(base, False)
        return lower is not None and lower >= 0

    def power_bound(self, node, upper, active=()):
        """Bound ordered float values. A NaN stays real and takes the Python path."""
        if isinstance(node, ast.Constant) and type(node.value) is float and math.isfinite(node.value):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            subtract = isinstance(node.op, ast.Sub)
            left = self.power_bound(node.left, upper, active)
            right = self.power_bound(node.right, upper != subtract, active)
            if left is not None and right is not None:
                return left - right if subtract else left + right
        if isinstance(node, ast.Call):
            if _call(node, "min" if upper else "max", 2):
                limits = [arg.value for arg in node.args if isinstance(arg, ast.Constant)
                          and type(arg.value) is float and math.isfinite(arg.value)]
                if limits:
                    return (min if upper else max)(limits)
            path = _path(node.func, self.receiver)
            if path and len(path) == 1 and path[0] in self.defs and path[0] not in active:
                fn = self.defs[path[0]]
                limits = [self.power_bound(n.value, upper, (*active, path[0])) for n in _returns(fn)]
                if limits and all(bound is not None for bound in limits):
                    return (max if upper else min)(limits)
        return None

    def root_parts(self):
        fn = self.check_fn(self.root)
        axis, result = _body(fn)
        horizon = axis.value.args[0].args[0]
        table = result.value
        pandas = _path(table.func, self.receiver)
        if (len(fn.args.args) != 1 or not pandas or len(pandas) != 2 or self.imports.get(pandas[0]) != "pandas"
                or len(table.args) != 1 or not isinstance(table.args[0], ast.Dict)
                or len(table.keywords) != 1 or table.keywords[0].arg != "index"):
            self.fail("unsupported_report_constructor", self.root, table)
        index = table.keywords[0].value
        axis_name = _single_name(axis)
        if (not isinstance(index, ast.Call) or _path(index.func, self.receiver) != (pandas[0], "Index")
                or len(index.args) != 1 or not _is_name(index.args[0], axis_name)
                or len(index.keywords) != 1 or index.keywords[0].arg != "name"
                or not isinstance(index.keywords[0].value, ast.Constant)
                or type(index.keywords[0].value.value) is not str):
            self.fail("unsupported_report_index", self.root, index)
        fields = []
        columns = table.args[0]
        for label, item in zip(columns.keys, columns.values):
            if (not isinstance(label, ast.Constant) or type(label.value) is not str
                    or not isinstance(item, ast.ListComp) or len(item.generators) != 1):
                self.fail("unsupported_report_column", self.root, item)
            gen, = item.generators
            if (gen.ifs or gen.is_async or not isinstance(gen.target, ast.Name)
                    or not _is_name(gen.iter, axis_name) or not isinstance(item.elt, ast.Call)):
                self.fail("unsupported_report_axis", self.root, item)
            fields.append((label.value, gen.target.id, item.elt))
        if not fields or len({label for label, _, _ in fields}) != len(fields):
            self.fail("unsupported_report_columns", self.root, table)
        return horizon, tuple(fields), index.keywords[0].value.value, (pandas[0],)

    def extents(self, axes, name, node):
        if not axes:
            return ()
        declared = self.sizes.get(axes[0] if len(axes) == 1 else axes)
        shape = (declared,) if len(axes) == 1 else declared
        if (not isinstance(shape, tuple) or len(shape) != len(axes)
                or not all(type(n) is int and 0 < n < 2 ** 31 for n in shape)
                or prod(shape) > 10 ** 7):
            self.fail("unproven_report_extent", name, node)
        return shape

    def horizon_type(self, name, active=()):
        if name in active or len(self.defs[name].args.args) != 1:
            return None

        def resolve(call):
            path = _path(call.func, self.receiver)
            if path and len(path) == 1 and path[0] in self.defs and not call.args and not call.keywords:
                return self.horizon_type(path[0], (*active, name))
            return None

        return _cast_return(self.defs[name], resolve)

    def call(self, name, indices, site):
        fn = self.defs[name]
        axes = tuple(p.arg for p in fn.args.args[1:])
        if len(axes) != len(indices):
            raise Unsupported("unproven_report_cell_type", self.target, site.key, site)
        dtype = self.ret_types.get(name)
        if dtype not in ("i64", "f64", "bool", "str"):
            self.fail("unproven_report_cell_type", name, fn, site.key)
        if name in self.opaque:
            if len(indices) > 1 or name in self.recursive_cone:
                raise Unsupported("opaque_report_dependency", self.target, site.key, site)
            proved = self.horizon_type(name) if name == self.horizon else _cast_return(fn)
            if proved != dtype:
                self.fail("unproven_report_thunk_type", name, fn, site.key)
            if axes and dtype == "i64":
                self.fail("unproved_report_indexed_integer", name, fn, site.key)
            thunk = self.thunk((name,), axes, dtype, self.extents(axes, name, fn), self.site(name, fn))
            return Expr("host", dtype, (thunk.id, indices), site)
        key = tuple((i, arg.type, arg.args[0]) for i, arg in enumerate(indices) if arg.tag == "const")
        keys = tuple(v for i, v in enumerate(indices) if all(i != slot for slot, _, _ in key))
        if any(value.type != "i64" for value in keys):
            raise Unsupported("unsupported_report_key", self.target, site.key, site)
        ident = self.keys.setdefault((name, key), len(self.keys) + 1)
        return Expr("hist", dtype, (ident, keys), site)

    def cell(self, ident, name, key):
        fn = self.defs[name]
        axes = tuple(p.arg for p in fn.args.args[1:])
        full = self.extents(axes, name, fn)
        constant = {pos: (dtype, value) for pos, dtype, value in key}
        if any(dtype != "i64" or not 0 <= value < full[pos] for pos, (dtype, value) in constant.items()):
            self.fail("report_specialization_outside_bounds", name, fn, key)
        shape = tuple(n for i, n in enumerate(full) if i not in constant)
        layout = Storage("history" if shape else "scalar", prod(shape), shape)
        bound = _Formula(self, name, key)
        body, live = bound.block(_body(fn), {})
        if live is not None:
            self.fail("missing_report_return", name, fn, key)
        axes = tuple(p for i, p in enumerate(axes) if i not in constant)
        cell = Cell(ident, axes, self.ret_types[name], body, layout, bound.site(fn))
        return _split_walk(cell, self.target)

    def plan(self, cold):
        parameter = self.parameter = self.factory()
        self.reference_paths()
        horizon, fields, index_name, pandas_ref = self.root_parts()
        graph = self.graph()
        reach = {name: _reachable(name, graph) for name in graph}
        cycles = {name for name, visits in reach.items() if name in visits}
        self.recursive_cone = cycles | {name for name in graph if reach[name].intersection(cycles)}
        path = _path(horizon.func, self.receiver) if isinstance(horizon, ast.Call) else None
        if not path or len(path) != 1 or path[0] not in self.defs or horizon.args or horizon.keywords:
            self.fail("unsupported_report_horizon", self.root, horizon)
        self.horizon = path[0]
        opaque = {self.horizon} | {name for name in graph if _opaque(self.defs[name], self.receiver)}
        self.promoted = {name for name in opaque if len(self.defs[name].args.args) > 1}
        self.opaque = opaque - self.promoted | cold
        self.ret_types = self.types(graph)
        root = _Formula(self, self.root, ())
        length = root.expression(horizon, {})
        if length.type != "i64" or length.tag != "host":
            self.fail("unproven_report_horizon", self.root, horizon)
        local_name = "_report_length"
        bound = Expr("local", "i64", (local_name,), length.site)
        control = [Stmt("let", (local_name, length), length.site)]
        outputs = []
        for label, variable, read in fields:
            value = root.expression(read, {variable: "i64"})
            if value.tag != "hist" or value.type not in ("bool", "i64", "f64"):
                self.fail("unsupported_report_read", self.root, read)
            cell_id, indices = value.args
            if len(indices) != 1 or indices[0].tag != "local" or indices[0].args != (variable,):
                self.fail("unsupported_report_read", self.root, read)
            current = Expr("local", "i64", (variable,), value.site)
            emit = Stmt("emit", (len(outputs), current, value), value.site)
            zero, one = (Expr("const", "i64", (n,), value.site) for n in (0, 1))
            control.append(Stmt("range", (variable, zero, bound, one, (emit,)), value.site))
            outputs.append(Output(cell_id, value, (), (), "column", label, value.type))
        while len(self.cells) < len(self.keys):
            for (name, key), ident in list(self.keys.items()):
                if ident not in self.cells:
                    self.cells[ident] = self.cell(ident, name, key)
        limit = min(self.cells[o.cell].storage.shape[0] for o in outputs)
        report = Report((self.space,), parameter, index_name, limit, pandas_ref, self.row_table(parameter))
        outputs = tuple(replace(o, key=self.cells[o.cell].site.key, shape=(limit,)) for o in outputs)
        guards = [Guard("reference", ((name,), _TYPES[type(value)], value), length.site)
                  for name, value in self.constants.items()]
        guards.append(Guard("horizon", (local_name, limit), length.site))
        for ident, cell in self.cells.items():
            guards.append(Guard("axis_domain", (ident, tuple((0, n) for n in cell.storage.shape), None), cell.site))
        try:
            from ._table_schedule import isl, verify
        except ModuleNotFoundError as exc:
            if exc.name != "islpy":
                raise
            raise Unsupported("missing_islpy", self.target, site=length.site) from exc
        try:
            proved, cells, inputs, thunks = verify(self, tuple(control), outputs)
            guards.extend(proved)
        except isl.Error as exc:
            raise Unsupported("report_isl_proof", self.target, site=length.site) from exc
        head = Cell(0, (), "table", (), Storage("table", 0), root.site(self.defs[self.root]))
        return Plan((Root(self.target, 0),), inputs, (head,) + cells, tuple(control), tuple(guards), outputs, report, thunks)


def _reachable(name, graph):
    seen, pending = set(), list(graph[name])
    while pending:
        item = pending.pop()
        if item not in seen:
            seen.add(item)
            pending.extend(graph[item] - seen)
    return seen


def _opaque(fn, receiver):
    for node in ast.walk(fn):
        if isinstance(node, (ast.Pow, ast.Try, ast.Subscript, ast.While)):
            return True
        if isinstance(node, ast.Attribute):
            path = _path(node, receiver)
            if path is not None and len(path) > 1:
                return True
    return False


class _Formula:
    def __init__(self, report, name, key):
        self.report, self.name, self.key = report, name, key
        stable = {i: (kind, v) for i, kind, v in key}
        counter = 0
        self.params = {}
        for i, arg in enumerate(report.defs[name].args.args[1:]):
            if i in stable:
                dtype, value = stable[i]
                self.params[arg.arg] = self.expr(arg, "const", dtype, value)
            else:
                self.params[arg.arg] = self.expr(arg, "param", "i64", counter)
                counter += 1

    def site(self, node):
        return self.report.site(self.name, node, self.key)

    def expr(self, node, tag, dtype, *args):
        return Expr(tag, dtype, args, self.site(node))

    def fail(self, why, node):
        self.report.fail(why, self.name, node, self.key)

    def expression(self, node, local, *, error=False):
        expr = self.expr
        if isinstance(node, ast.Constant):
            value = node.value
            dtype = _TYPES.get(type(value))
            if dtype is None or dtype == "f64" and not math.isfinite(value):
                self.fail("unsupported_report_constant", node)
            return expr(node, "const", dtype, value)
        if isinstance(node, ast.Name):
            if node.id in local:
                return expr(node, "local", local[node.id], node.id)
            if node.id in self.params:
                return replace(self.params[node.id], site=self.site(node))
        if isinstance(node, ast.Attribute):
            path = _path(node, self.report.receiver)
            if path and len(path) == 1 and path[0] in self.report.refs:
                name, = path
                value = self.report.refs[name]
                dtype = _TYPES[type(value)]
                if name in self.report.constants:
                    return expr(node, "const", dtype, value)
                if dtype not in ("i64", "f64", "bool"):
                    self.fail("unverified_report_reference", node)
                inputs = self.report.inputs
                ref = inputs.setdefault(name, Input(len(inputs), "scalar", dtype, (), name, path))
                return expr(node, "input", dtype, ref.id)
        if isinstance(node, ast.Call) and not node.keywords:
            path = _path(node.func, self.report.receiver)
            if not node.args:
                dtype = self.report.external_type(path)
                if dtype is not None:
                    thunk = self.report.thunk(path, (), dtype, (), self.site(node))
                    return expr(node, "host", dtype, thunk.id, ())
                if path in self.report.owner_returns:
                    self.fail("unproven_report_owner_type", node)
            if _call(node, "float", 1) and isinstance(node.args[0], ast.Subscript):
                return self.lookup(node, local)
            operands = tuple(self.expression(arg, local) for arg in node.args)
            if path and len(path) == 1 and path[0] in self.report.defs:
                return self.report.call(path[0], operands, self.site(node))
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in _CASTS and len(operands) == 1 and operands[0].type in ("i64", "f64", "bool"):
                    if name == "int" and operands[0].type == "f64":
                        self.fail("unproven_report_cast", node)
                    return expr(node, "op", _CASTS[name], name, *operands)
                if (name in ("abs", "min", "max") and len(operands) == (1 if name == "abs" else 2)
                        and {a.type for a in operands} in ({"i64"}, {"f64"})):
                    return expr(node, "op", operands[0].type, name, *operands)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            if isinstance(node.op, ast.Pow):
                return self.power(node, local)
            return self.binary(node, _BIN[type(node.op)], self.expression(node.left, local),
                               self.expression(node.right, local))
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand, local)
            if isinstance(node.op, ast.Not) and value.type == "bool":
                return expr(node, "op", "bool", "not", value)
            if isinstance(node.op, ast.USub) and value.type in ("i64", "f64"):
                return expr(node, "op", value.type, "-", value)
        if isinstance(node, ast.Compare) and all(type(op) in _CMP for op in node.ops):
            operators = tuple(_CMP[type(op)] for op in node.ops)
            values = tuple(self.expression(v, local) for v in (node.left, *node.comparators))
            types = {v.type for v in values}
            if len(types) == 1:
                if all(value.tag == "const" for value in values):
                    test = _compare(operators, values)
                    return expr(node, "const", "bool", test)
                op = (operators[0],) if len(operators) == 1 else ("chain", operators)
                return expr(node, "op", "bool", *op, *values)
        if isinstance(node, ast.IfExp):
            test = self.test(node.test, local)
            if test.tag == "const":
                return self.expression(node.body if test.args[0] else node.orelse, local)
            yes, no = (self.expression(arm, local) for arm in (node.body, node.orelse))
            if yes.type == no.type:
                return expr(node, "select", yes.type, test, yes, no)
        if isinstance(node, ast.BoolOp):
            name = "and" if isinstance(node.op, ast.And) else "or"
            values = []
            for choice in node.values:
                value = self.test(choice, local)
                if value.tag == "const":
                    if value.args[0] == (name == "or"):
                        if not values:
                            return value
                        values.append(value)
                        break
                else:
                    values.append(value)
            if len(values) == 1:
                return values[0]
            return expr(node, "op", "bool", name, *values) if values else expr(node, "const", "bool", name == "and")
        if isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant) and type(value.value) is str:
                    parts.append(value.value)
                elif isinstance(value, ast.FormattedValue) and value.conversion == -1 and value.format_spec is None:
                    path = _path(value.value, self.report.receiver)
                    if error and path and len(path) == 2 and path[0] in self.report.members:
                        self.report.owner(path[0])
                        if path[1] in self.report.owner_strings[path[0]]:
                            parts.append(self.expr(value.value, "attribute", "str", path))
                            continue
                    parts.append(self.expression(value.value, local))
                else:
                    self.fail("unsupported_report_format", value)
            return expr(node, "format", "str", tuple(parts))
        self.fail("unsupported_report_expression", node)

    def lookup(self, node, local):
        subscript, = node.args
        receiver, index = subscript.value, subscript.slice
        path = _path(receiver.func, self.report.receiver) if isinstance(receiver, ast.Call) else None
        indices = tuple(index.elts) if isinstance(index, ast.Tuple) else (index,)
        if (not path or receiver.args or receiver.keywords or len(indices) not in (1, 2)
                or isinstance(index, ast.Tuple) and len(indices) != 2):
            self.fail("unsupported_report_lookup", node)
        dtype = self.report.external_type(path, len(indices))
        if dtype is None:
            self.fail("unverified_report_lookup", node)
        thunk = self.report.thunk(path, (), dtype, (), self.site(receiver))
        parameter = self.report.parameter
        coordinates = []
        for key in indices:
            if _path(key, self.report.receiver) == (parameter,):
                inputs = self.report.inputs
                field = inputs.setdefault(parameter, Input(len(inputs), "scalar", "pyint", (), parameter, (parameter,)))
                coordinates.append(self.expr(key, "item_key", "pyint", field.id, field.path))
            else:
                coordinates.append(self.expression(key, local))
        if any(key.type != "i64" and key.tag != "item_key" for key in coordinates):
            self.fail("unsupported_report_lookup_index", node)
        return self.expr(node, "lookup", "f64", thunk.id, tuple(coordinates))

    def power(self, node, local, *, checked=False):
        base, exponent = (self.expression(value, local) for value in (node.left, node.right))
        if base.type != "f64" or exponent.type not in ("f64", "i64"):
            self.fail("unsupported_report_power", node)
        fn = self.report.defs[self.name] if checked else None
        if not self.report.real_power_base(node.left, exponent.type, fn):
            self.fail("unproven_report_real_power", node)
        return self.expr(node, "op", "f64", "**", base, exponent)

    def checked_power(self, node, local):
        if len(node.body) != 2 or len(node.handlers) != 1 or node.orelse or node.finalbody:
            self.fail("unsupported_report_checked_power", node)
        assign, retry = node.body
        target = _single_name(assign)
        if (target is None or target in self.params or target == self.report.receiver
                or local.get(target, "f64") != "f64" or not isinstance(assign.value, ast.BinOp)
                or not isinstance(assign.value.op, ast.Pow)):
            self.fail("unsupported_report_checked_power", node)
        base, exponent = assign.value.left, assign.value.right
        if (not isinstance(base, ast.Name) or not isinstance(exponent, ast.Name)
                or base.id not in local or exponent.id not in local or target in (base.id, exponent.id)):
            self.fail("unsupported_report_checked_power", node)
        expected = ast.parse(
            f"if {target} - {target} != 0.0 and {base.id} - {base.id} == 0.0:\n"
            f"    raise float.__pow__({base.id}, {exponent.id})"
        ).body[0]
        handler, = node.handlers
        if (ast.dump(retry) != ast.dump(expected) or not _is_name(handler.type, "OverflowError")
                or handler.name is not None or len(handler.body) != 1):
            self.fail("unsupported_report_checked_power", node)
        error, = handler.body
        if (not isinstance(error, ast.Raise) or not _call(error.exc, "ValueError", 1)
                or not isinstance(error.cause, ast.Constant) or error.cause.value is not None
                or any(_is_name(n, target) for n in ast.walk(error.exc))):
            self.fail("unsupported_report_checked_power", node)
        value = self.power(assign.value, local, checked=True)
        message = self.expression(error.exc.args[0], local, error=True)
        if message.type != "str":
            self.fail("unsupported_report_exception", error)
        return Stmt("checked_power", (target, value, message), self.site(node))

    def binary(self, node, op, left, right):
        types = {left.type, right.type}
        if op == "/" and types == {"i64"}:
            self.fail("unproven_integer_division", node)
        if not types <= {"i64", "f64"} or op in ("//", "%") and types != {"i64"}:
            self.fail("unsupported_report_arithmetic", node)
        dtype = "f64" if "f64" in types or op == "/" else "i64"
        return self.expr(node, "op", dtype, op, left, right)

    def test(self, node, local):
        value = self.expression(node, local)
        if value.type != "bool":
            self.fail("unsupported_report_test", node)
        return value

    def block(self, nodes, local):
        result = []
        for node in nodes:
            site = self.site(node)
            if isinstance(node, ast.Return) and self.name in self.report.ret_types:
                value = self.expression(node.value, local)
                if value.type != self.report.ret_types[self.name]:
                    self.fail("report_return_type_mismatch", node)
                return tuple(result + [Stmt("return", (value,), site)]), None
            if isinstance(node, ast.Raise) and node.cause is None and _call(node.exc, "ValueError", 1):
                message = self.expression(node.exc.args[0], local, error=True)
                if message.type != "str":
                    self.fail("unsupported_report_exception", node)
                return tuple(result + [Stmt("raise", ("ValueError", message), site)]), None
            if isinstance(node, ast.Try):
                stmt = self.checked_power(node, local)
                local[stmt.args[0]] = "f64"
                result.append(stmt)
                continue
            if isinstance(node, ast.If):
                test = self.test(node.test, local)
                if test.tag == "const":
                    body, local = self.block(node.body if test.args[0] else node.orelse, local)
                    result.extend(body)
                else:
                    yes, after_yes = self.block(node.body, local.copy())
                    no, after_no = self.block(node.orelse, local.copy())
                    result.append(Stmt("if", (test, yes, no), site))
                    if after_yes is None or after_no is None:
                        local = after_no if after_yes is None else after_yes
                    else:
                        local = {name: dtype for name, dtype in after_yes.items() if after_no.get(name) == dtype}
                if local is None:
                    return tuple(result), None
                continue
            if (isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse
                    and any(_call(node.iter, "range", n) for n in (1, 2))):
                name = node.target.id
                if name in local or name in self.params or name == self.report.receiver:
                    self.fail("rebound_report_iterator", node)
                bounds = tuple(self.expression(arg, local) for arg in node.iter.args)
                if len(bounds) == 1:
                    bounds = (self.expr(node, "const", "i64", 0),) + bounds
                if any(v.type != "i64" for v in bounds):
                    self.fail("unsupported_report_range", node)
                inside, after = self.block(node.body, {**local, name: "i64"})
                if after is None or any(after.get(v) != t for v, t in local.items()):
                    self.fail("unsupported_report_loop_exit", node)
                result.append(Stmt("range", (name, *bounds, self.expr(node, "const", "i64", 1), inside), site))
                continue
            name = _single_name(node)
            if name is not None:
                if name in self.params or name == self.report.receiver:
                    self.fail("rebound_report_parameter", node)
                value = self.expression(node.value, local)
                if name in local and local[name] != value.type:
                    self.fail("inconsistent_report_local", node)
                local[name] = value.type
                result.append(Stmt("let", (name, value), site))
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                result.append(Stmt("eval", (self.expression(node.value, local),), site))
                continue
            self.fail("unsupported_report_statement", node)
        return tuple(result), local


def _compare(operators, values):
    from operator import eq, ge, gt, le, lt, ne

    apply = {"==": eq, "!=": ne, "<": lt, "<=": le, ">": gt, ">=": ge}
    return all(apply[op](a.args[0], b.args[0]) for op, a, b in zip(operators, values, values[1:]))


def _split_walk(cell, target):
    reads = [node for node in _tree(cell.body) if isinstance(node, Expr)
             and node.tag == "hist" and node.args[0] == cell.id]
    if not reads:
        return cell
    read = reads[0]
    if len(reads) != 1:
        raise Unsupported("multiple_report_self_reads", target, cell.site.key, read.site)
    name = "_report_previous"
    live = {}
    for i, stmt in enumerate(cell.body):
        if read in _tree(stmt):
            value = stmt.args[-1]
            # This slice extracts the leftmost operand of a direct value expression.
            # Any impure prefix or nested suspension requires a more general frame.
            if stmt.tag not in ("return", "let"):
                break

            def substitute(expr):
                if expr is read:
                    return Expr("local", read.type, (name,), read.site)
                if expr.tag == "op" and expr.args[0] in ("+", "-", "*", "/"):
                    first = substitute(expr.args[1])
                    if first is not None:
                        return replace(expr, args=(expr.args[0], first, *expr.args[2:]))
                return None

            restarted = substitute(value)
            if restarted is None:
                break
            suspended = Stmt("recur", (read.args[1],), read.site)
            resume = (replace(stmt, args=stmt.args[:-1] + (restarted,)),) + cell.body[i + 1:]
            used = {n.args[0] for n in _tree(resume) if isinstance(n, Expr) and n.tag == "local"}
            locals_ = tuple((n, dtype) for n, dtype in live.items() if n in used)
            return replace(cell, body=cell.body[:i] + (suspended,), walk=Walk(name, resume, locals_, max(cell.storage.shape)))
        if stmt.tag == "let":
            variable, value = stmt.args
            live[variable] = value.type
        elif stmt.tag == "checked_power":
            live[stmt.args[0]] = "f64"
    raise Unsupported("unsupported_report_self_order", target, cell.site.key, read.site)
