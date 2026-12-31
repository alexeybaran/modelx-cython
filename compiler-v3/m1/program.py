"""Resolve a bounded numeric program from live modelx receiver definitions."""

import ast
import builtins
from copy import deepcopy
import dis
import hashlib
import inspect
import json
import keyword
import math
from numbers import Integral, Real
from types import CodeType, ModuleType


TYPES = {"bool": bool, "int": int, "float": float}
ARITHMETIC = {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow}
UNARY = {ast.Not, ast.UAdd, ast.USub}
COMPARE = {ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE}
_INTRINSICS = {"int": int, "min": min, "math.ceil": math.ceil}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _qualified(obj):
    return obj.fullname.removeprefix(obj.model.name + ".")


def _reference(value):
    if isinstance(value, ModuleType):
        return {"kind": "module", "name": value.__name__}
    if type(value) in (str, int, bool, type(None)) or (
        type(value) is float and math.isfinite(value)
    ):
        return {"kind": "value", "value": value}
    from modelx.core.base import Interface

    if isinstance(value, Interface):
        return {"kind": "interface", "model": value.model.name, "name": _qualified(value)}
    return {"kind": "object", "type": type(value).__module__ + "." + type(value).__qualname__}


def _formula_info(formula):
    if formula is None or formula.source is None:
        return None
    params = []
    for param in formula.signature.parameters.values():
        item = {"name": param.name, "kind": param.kind.name}
        if param.default is not inspect.Parameter.empty:
            item["default"] = _reference(param.default)
        params.append(item)
    return {"source": formula.source, "signature": str(formula.signature), "params": params}


def _globals(code):
    for instruction in dis.get_instructions(code):
        if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            yield instruction.argval
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _globals(constant)


def inventory(model):
    """Snapshot authored definitions without creating ItemSpaces or calling Cells."""
    spaces = {}

    def visit(space):
        refs = {key: _reference(value) for key, value in space.refs.items()}
        cells = {}
        for key, cell in space.cells.items():
            info = _formula_info(cell.formula)
            if info is not None:
                reads = sorted(set(_globals(cell.formula.func.__code__)))
                info["reads"] = {
                    k: ("cell" if k in space.cells else "ref" if k in refs else "global")
                    for k in reads
                }
            cells[key] = info
        spaces[_qualified(space)] = {
            "formula": _formula_info(getattr(space, "formula", None)),
            "bases": [{"model": base.model.name, "name": _qualified(base)}
                      for base in getattr(space, "bases", ())],
            "refs": refs,
            "cells": cells,
        }
        for child in space.spaces.values():
            visit(child)

    for space in model.spaces.values():
        visit(space)
    return {"model": model.name, "refs": {k: _reference(v) for k, v in model.refs.items()},
            "spaces": spaces}


def _receiver_name(receiver):
    from modelx.core.space import DynamicSpace

    if isinstance(receiver, DynamicSpace):
        receiver = receiver.bases[0]
    return _qualified(receiver)


def scalar(value, kind, name):
    """Convert a declared scalar to the portable row representation."""
    if kind == "bool" and type(value) is bool:
        return value
    if kind == "int" and isinstance(value, Integral) and type(value) is not bool:
        value = int(value)
        if abs(value) <= 2**53:
            return value
        raise ValueError(f"{name} exceeds the exact integer input range")
    if kind == "float" and isinstance(value, Real) and type(value) is not bool:
        try:
            result = float(value)
        except OverflowError:
            result = math.inf
        if math.isfinite(result) and (not isinstance(value, Integral) or result == value):
            return result
        raise ValueError(f"{name} must be a finite representable float")
    raise ValueError(f"{name} must have type {kind}")


def _assignable(actual, expected):
    return actual == expected or (actual, expected) == ("int", "float")


def _name(symbol):
    return ast.Name(id=symbol, ctx=ast.Load())


def _local(name):
    return (name.isidentifier() and not keyword.iskeyword(name)
            and name not in {"ceil", "int", "min"}
            and not name.startswith(("ref_", "input_", "cell_", "read_")))


def _matches_intrinsic(receiver, name):
    root, _, member = name.partition(".")
    if root in receiver.cells or root in getattr(receiver, "spaces", ()):
        return False
    if member:
        return receiver.refs.get(root) is math and getattr(math, member, None) is _INTRINSICS[name]
    if root in receiver.refs:
        return False
    namespace = receiver.refs.get("__builtins__", builtins)
    if isinstance(namespace, ModuleType):
        namespace = vars(namespace)
    return isinstance(namespace, dict) and namespace.get(root) is _INTRINSICS[name]


def _parameters(formula, axis, name):
    params = []
    for param in formula.signature.parameters.values():
        _require(param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and _local(param.name),
                 f"{name} requires positional parameters with unreserved names")
        annotation = param.annotation
        if annotation in TYPES.values():
            annotation = annotation.__name__
        kind = axis.get(param.name, annotation)
        _require(kind in TYPES and annotation in (inspect.Parameter.empty, kind),
                 f"{name}.{param.name} needs a compatible scalar type")
        item = {"name": param.name, "type": kind,
                "axis": param.name if param.name in axis else None}
        if param.default is not inspect.Parameter.empty:
            item["default"] = scalar(param.default, kind, f"{name}.{param.name}")
        params.append(item)
    return params


class _Operations:
    def block(self, owner, body, frame, locals_, guards):
        statements = []
        for i, stmt in enumerate(body):
            if isinstance(stmt, ast.If) and not stmt.orelse:
                test, kind = self.expr(owner, stmt.test, frame, guards)
                _require(kind == "bool", f"{owner} guard must be boolean")
                branch = self.block(owner, stmt.body, frame.copy(), locals_, (*guards, (test, True)))
                statements.append(ast.If(test=test, body=branch, orelse=[]))
                guards = (*guards, (test, False))
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target = stmt.targets[0].id
                value, kind = self.expr(owner, stmt.value, frame, guards)
                _require(_local(target) and target not in frame and target not in locals_,
                         f"{owner} unsupported assignment to {target}")
                frame[target] = locals_[target] = kind
                statements.append(ast.Assign(targets=stmt.targets, value=value))
            elif isinstance(stmt, ast.Return) and stmt.value is not None and i == len(body) - 1:
                value, kind = self.expr(owner, stmt.value, frame, guards)
                _require(_assignable(kind, self.cell_types[owner]), f"{owner} incompatible return type")
                return [*statements, ast.Return(value=value)]
            else:
                raise ValueError(f"{owner} unsupported statement at line {stmt.lineno}")
        raise ValueError(f"{owner} requires a terminal return")

    def expr(self, owner, expr, frame, guards):
        if isinstance(expr, ast.Constant) and type(expr.value) in TYPES.values():
            kind = type(expr.value).__name__
            scalar(expr.value, kind, owner)
            return expr, kind
        if isinstance(expr, ast.Name):
            if expr.id in frame:
                return expr, frame[expr.id]
            return self.read(owner, expr, guards)
        if isinstance(expr, ast.Call) and not expr.keywords:
            return self.call(owner, expr, frame, guards)
        if isinstance(expr, ast.IfExp):
            test, kind = self.expr(owner, expr.test, frame, guards)
            _require(kind == "bool", f"{owner} conditional test must be boolean")
            body, left = self.expr(owner, expr.body, frame, (*guards, (test, True)))
            other, right = self.expr(owner, expr.orelse, frame, (*guards, (test, False)))
            _require(left == right or "bool" not in (left, right),
                     f"{owner} incompatible conditional result types")
            result = "float" if "float" in (left, right) else left
            return ast.IfExp(test=test, body=body, orelse=other), result
        if isinstance(expr, ast.UnaryOp) and type(expr.op) in UNARY:
            operand, kind = self.expr(owner, expr.operand, frame, guards)
            _require(isinstance(expr.op, ast.Not) == (kind == "bool"),
                     f"{owner} incompatible unary operand")
            return ast.UnaryOp(op=expr.op, operand=operand), kind
        if isinstance(expr, ast.BinOp) and type(expr.op) in ARITHMETIC:
            left, a = self.expr(owner, expr.left, frame, guards)
            right, b = self.expr(owner, expr.right, frame, guards)
            _require("bool" not in (a, b), f"{owner} boolean used as numeric operand")
            if isinstance(expr.op, ast.FloorDiv):
                _require(a == b == "int", f"{owner} floor division needs integer operands")
            if isinstance(expr.op, ast.Pow):
                _require(a == "float" and b == "int",
                         f"{owner} power requires a floating base and integer exponent")
            kind = "float" if "float" in (a, b) or isinstance(expr.op, ast.Div) else "int"
            return ast.BinOp(left=left, op=expr.op, right=right), kind
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and type(expr.ops[0]) in COMPARE:
            left, a = self.expr(owner, expr.left, frame, guards)
            right, b = self.expr(owner, expr.comparators[0], frame, guards)
            _require(a == b or "bool" not in (a, b), f"{owner} incompatible comparison")
            return ast.Compare(left=left, ops=expr.ops, comparators=[right]), "bool"
        raise ValueError(f"{owner} unsupported expression {ast.unparse(expr)}")


class _Resolver(_Operations):
    def __init__(self, receiver, axis, cell_types, input_types):
        self.receiver = receiver
        self.space = _receiver_name(receiver)
        self.axis = axis
        self.cell_types = cell_types
        self.input_types = input_types
        self.cells = {}
        self.active = set()
        self.refs = {}
        self.inputs = {}
        self.intrinsics = set()
        self.symbols = {name: f"cell_{i}" for i, name in enumerate(cell_types)}
        self.declared = {}
        self.occurrences = {}
        self.next_read = 0

    def cell(self, name):
        _require(name not in self.active, f"cyclic numeric closure at {name}")
        if name in self.cells:
            return self.cells[name]
        _require(name in self.receiver.cells, f"unknown Cell {name}")
        live = self.receiver.cells[name]
        _require(live.is_cached, f"{name} requires a cached Cell")
        formula = live.formula
        source = formula.source
        _require(bool(source), f"unavailable source for {name}")
        tree = ast.parse(source.strip()).body
        _require(len(tree) == 1 and isinstance(tree[0], ast.FunctionDef)
                 and not tree[0].decorator_list, f"unsupported definition for {name}")
        params = _parameters(formula, self.axis, name)
        self.active.add(name)
        locals_ = {}
        frame = {p["name"]: p["type"] for p in params}
        body = tree[0].body[1:] if ast.get_docstring(tree[0]) is not None else tree[0].body
        self.declared[name] = {
            node.id for node in ast.walk(tree[0])
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        } | frame.keys()
        self.occurrences[name] = []
        normalized = self.block(name, body, frame, locals_, ())
        result = {"name": f"{self.space}.{name}", "symbol": self.symbols[name],
                  "params": params, "type": self.cell_types[name], "source": source,
                  "body": ast.unparse(ast.fix_missing_locations(
                      ast.Module(body=normalized, type_ignores=[])
                  )),
                  "locals": locals_, "occurrences": self.occurrences[name]}
        self.active.remove(name)
        self.cells[name] = result
        return result

    def occurrence(self, owner, expr, producer, kind, args):
        symbol = f"read_{self.next_read}"
        self.next_read += 1
        self.occurrences[owner].append({
            "id": symbol, "owner": self.symbols[owner], "receiver": self.space,
            "producer": producer["symbol"], "kind": kind, "type": producer["type"],
            "line": expr.lineno, "column": expr.col_offset,
        })
        return ast.Call(func=_name(symbol), args=args, keywords=[]), producer["type"]

    def read(self, owner, expr, guards):
        _require(expr.id not in self.declared[owner], f"{owner} reads unassigned local {expr.id}")
        _require(expr.id in self.receiver.refs, f"{owner} unknown source name {expr.id}")
        value = self.receiver.refs[expr.id]
        kind = type(value).__name__
        _require(kind in TYPES, f"{owner} requires a scalar reference for {expr.id}")
        ref = self.refs.setdefault(expr.id, {
            "name": f"{self.space}.{expr.id}", "symbol": f"ref_{len(self.refs)}", "type": kind,
        })
        return self.occurrence(owner, expr, ref, "ref", [])

    def call(self, owner, expr, frame, guards):
        target = ast.unparse(expr.func)
        root = target.split(".")[0]
        _require(root not in self.declared[owner], f"{owner} cannot call local {root}")
        resolved = [self.expr(owner, arg, frame, guards) for arg in expr.args]
        args, kinds = [a for a, _ in resolved], [k for _, k in resolved]
        if isinstance(expr.func, ast.Name) and target in self.cell_types:
            cell = self.cell(target)
            params = cell["params"]
            _require(len(args) <= len(params) and all("default" in p for p in params[len(args):]),
                     f"{owner} invalid arguments for {target}")
            for param in params[len(args):]:
                args.append(ast.Constant(value=param["default"]))
                kinds.append(param["type"])
            _require(all(_assignable(k, p["type"]) for k, p in zip(kinds, params)),
                     f"{owner} incompatible arguments for {target}")
            return self.occurrence(owner, expr, cell, "cell", args)
        if isinstance(expr.func, ast.Name) and target in self.input_types:
            _require(target in self.receiver.cells, f"{owner} unknown boundary Cell {target}")
            live = self.receiver.cells[target]
            _require(live.is_cached, f"{target} requires a cached boundary Cell")
            formula = live.formula
            try:
                formula.signature.bind(*args)
            except TypeError as error:
                raise ValueError(f"{owner} invalid arguments for boundary Cell {target}") from error
            kind = self.input_types[target]
            params = formula.signature.parameters.values()
            positional = [p for p in params if p.kind in (
                inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
            )]
            minimum = sum(p.default is inspect.Parameter.empty for p in positional)
            variadic = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            producer = self.inputs.setdefault(target, {
                "name": f"{self.space}.{target}", "symbol": f"input_{len(self.inputs)}",
                "type": kind, "source": formula.source,
                "arity": [minimum, None if variadic else len(positional)],
            })
            return self.occurrence(owner, expr, producer, "input", args)
        if target in _INTRINSICS and _matches_intrinsic(self.receiver, target) and "bool" not in kinds:
            if target in {"math.ceil", "int"} and len(args) == 1:
                self.intrinsics.add(target)
                return ast.Call(func=_name(target.rsplit(".", 1)[-1]), args=args, keywords=[]), "int"
            if target == "min" and len(args) == 2:
                self.intrinsics.add(target)
                kind = "float" if "float" in kinds else "int"
                return ast.Call(func=_name(target), args=args, keywords=[]), kind
        raise ValueError(f"{owner} unsupported call {target}")

class _Graph(_Operations):
    """Validate the scoped body and derive ordered, guarded occurrence metadata."""

    def __init__(self, program):
        self.axis = program["axis"]
        self.cells = {item["symbol"]: item for item in program["cells"]}
        self.inputs = {item["symbol"]: item for item in program["inputs"]}
        self.refs = {item["symbol"]: item for item in program["refs"]}
        self.receiver = program["receiver"]
        for prefix, entries in (("cell_", self.cells), ("input_", self.inputs), ("ref_", self.refs)):
            _require(all(symbol.startswith(prefix) and symbol[len(prefix):].isascii()
                         and symbol[len(prefix):].isdigit() for symbol in entries),
                     f"invalid {prefix} symbol")
        items = [*program["cells"], *program["inputs"], *program["refs"]]
        symbols = {item["symbol"] for item in items}
        _require(len(symbols) == len(items) and not symbols.intersection(self.axis),
                 "duplicate or conflicting program symbols")
        _require(len({item["name"] for item in items}) == len(items) and all(
            item["name"].rpartition(".")[0] == self.receiver for item in items
        ), "invalid producer receiver or name")
        _require(all(item["type"] in TYPES for item in items), "unknown program type")
        _require(all(_local(name) and kind in TYPES for name, kind in self.axis.items()),
                 "invalid program axis")
        for item in self.inputs.values():
            _require(set(item) == {"name", "symbol", "type", "source", "arity"},
                     "invalid boundary producer")
            minimum, maximum = item["arity"]
            _require(type(minimum) is int and minimum >= 0 and (
                maximum is None or type(maximum) is int and maximum >= minimum
            ), "invalid boundary producer arity")
        self.cell_types = {symbol: item["type"] for symbol, item in self.cells.items()}
        self.sites = {}
        self.ordered = []
        self.param_axes = {}
        self.intrinsics = set(program["intrinsics"])
        _require(self.intrinsics <= _INTRINSICS.keys(), "invalid program intrinsics")

    def analyze(self, roots):
        producers = {"cell": self.cells, "input": self.inputs, "ref": self.refs}
        seen = set()
        analyzed = set()
        for symbol, item in self.cells.items():
            params = {p["name"]: p["type"] for p in item["params"]}
            _require(len(params) == len(item["params"]) and all(
                _local(name) and kind in TYPES for name, kind in params.items()
            ), f"{symbol} has invalid parameters")
            self.param_axes = {p["name"]: p["axis"] for p in item["params"]}
            _require(all(
                role == (name if name in self.axis else None)
                and (role is None or self.axis[role] == params[name])
                for name, role in self.param_axes.items()
            ), f"{symbol} has invalid parameter axes")
            self.sites = {}
            self.ordered = []
            for site in item["occurrences"]:
                read_id = site.get("id")
                _require(isinstance(read_id, str), "invalid read ID")
                number = read_id.removeprefix("read_")
                _require(read_id.startswith("read_") and number.isascii() and number.isdigit()
                         and read_id not in seen, f"invalid or duplicate read ID {read_id}")
                _require(site.get("owner") == symbol and site.get("receiver") == self.receiver,
                         f"{read_id} has an invalid defining scope")
                producer = producers.get(site.get("kind"), {}).get(site.get("producer"))
                _require(producer is not None and producer["type"] == site.get("type"),
                         f"{read_id} has an invalid producer")
                _require(type(site.get("line")) is int and site["line"] > 0
                         and type(site.get("column")) is int and site["column"] >= 0,
                         f"{read_id} has an invalid source location")
                self.sites[read_id] = site
                seen.add(read_id)
            locals_ = {}
            self.block(symbol, ast.parse(item["body"]).body, params, locals_, ())
            _require(not self.sites, f"{symbol} has missing read occurrences")
            item["occurrences"] = self.ordered
            item["locals"] = locals_
            deps = dict.fromkeys(site["producer"] for site in self.ordered if site["kind"] == "cell")
            _require(deps.keys() <= analyzed,
                     f"{symbol} has unordered or cyclic generated dependencies")
            item["reads"] = [self.cells[dep]["name"] for dep in deps]
            analyzed.add(symbol)
        public = {item["name"]: symbol for symbol, item in self.cells.items()}
        _require(len(public) == len(self.cells) and roots and len(set(roots)) == len(roots)
                 and all(root in public for root in roots), "invalid program roots")
        for root in roots:
            symbol = public[root]
            _require(all(p["axis"] is not None for p in self.cells[symbol]["params"]),
                     f"{root} requires a compatible public axis")

    def read(self, owner, expr, guards):
        raise ValueError(f"{owner} reads an unknown or unassigned value {expr.id}")

    def call(self, owner, expr, frame, guards):
        _require(isinstance(expr.func, ast.Name), f"{owner} unsupported call target")
        kinds = [self.expr(owner, arg, frame, guards)[1] for arg in expr.args]
        target = expr.func.id
        if target.startswith("read_"):
            site = self.sites.pop(target, None)
            _require(site is not None, f"{owner} has an unknown or repeated occurrence {target}")
            axes = [self.param_axes.get(arg.id) if isinstance(arg, ast.Name) else None
                    for arg in expr.args]
            producer = site["producer"]
            if site["kind"] == "cell":
                params = self.cells[producer]["params"]
                _require(len(params) == len(kinds) and all(
                    _assignable(k, p["type"]) for k, p in zip(kinds, params)
                ), f"{owner} incompatible arguments for {producer}")
                _require(all(p["axis"] is None or p["axis"] == axis
                             for p, axis in zip(params, axes)),
                         f"{owner} needs an unsupported shifted key for {producer}")
            elif site["kind"] == "input":
                minimum, maximum = self.inputs[producer]["arity"]
                _require(minimum <= len(kinds) and (maximum is None or len(kinds) <= maximum),
                         f"{owner} invalid arguments for boundary {producer}")
            else:
                _require(not kinds, f"{owner} passed arguments to reference {producer}")
            self.ordered.append({
                **site, "args": [ast.unparse(arg) for arg in expr.args], "arg_types": kinds,
                "guards": [[ast.unparse(test), positive] for test, positive in guards], "axes": axes,
            })
            return expr, site["type"]
        authored = "math.ceil" if target == "ceil" else target
        _require(authored in self.intrinsics and "bool" not in kinds,
                 f"{owner} unsupported call {target}")
        if target in {"ceil", "int"} and len(kinds) == 1:
            return expr, "int"
        if target == "min" and len(kinds) == 2:
            return expr, "float" if "float" in kinds else "int"
        raise ValueError(f"{owner} invalid intrinsic call {target}")


def _digest(program):
    payload = {key: value for key, value in program.items() if key != "program_identity"}
    encoded = json.dumps([list(program["axis"].items()), payload], sort_keys=True,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reseal(program):
    """Seal an intentional edit after refreshing data derived from the bodies."""
    sealed = deepcopy(program)
    _Graph(sealed).analyze(sealed["roots"])
    sealed["program_identity"] = _digest(sealed)
    return sealed


def identity(program):
    """Verify the portable digest and the guard and dependency information."""
    digest = _digest(program)
    _require(program.get("program_identity") == digest, "program identity mismatch")
    _require(reseal(program) == program, "inconsistent program demand metadata")
    return digest


def resolve(receiver, roots, *, axis, cell_types, input_types):
    """Compile an explicitly declared slice and identify every out-of-slice call."""
    _require(set(cell_types).isdisjoint(input_types), "a boundary input cannot be a generated Cell")
    _require(all(t in TYPES for t in (*axis.values(), *cell_types.values(), *input_types.values())),
             "unknown program type")
    roots = list(roots)
    _require(roots and len(set(roots)) == len(roots) and set(roots) <= cell_types.keys(),
             "invalid program roots")
    resolver = _Resolver(receiver, dict(axis), dict(cell_types), dict(input_types))
    for root in roots:
        cell = resolver.cell(root)
        _require(all(p["axis"] is not None for p in cell["params"]),
                 f"{root} requires an undeclared public axis")
    return reseal({"receiver": resolver.space, "axis": dict(axis),
            "roots": [resolver.cells[root]["name"] for root in roots],
            "cells": list(resolver.cells.values()), "inputs": list(resolver.inputs.values()),
            "refs": list(resolver.refs.values()), "intrinsics": sorted(resolver.intrinsics)})


def bind_row(program, receiver, keys):
    """Bind a single row. Prepare a binder once when binding many rows."""
    return prepare_binding(program)(receiver, keys)


def prepare_binding(program):
    """Prepare a reusable binder. Keep live callback receivers and their inputs fixed.

    A live row requires its receiver to stay open. Rebind after editing the model
    or replacing or mutating data reachable by a boundary Cell.
    """
    digest = identity(program)
    snapshot = deepcopy(program)
    producers = {item["symbol"]: item for item in snapshot["inputs"]}
    inputs = {
        read["id"]: (read, producers[read["producer"]])
        for cell in snapshot["cells"] for read in cell["occurrences"]
        if read["kind"] == "input"
    }

    def bind(receiver, keys):
        return _bind_row(snapshot, digest, inputs, receiver, keys)

    return bind


def _checked_cell(receiver, item):
    name = item["name"].rsplit(".", 1)[1]
    _require(name in receiver.cells and receiver.cells[name].formula.source == item["source"],
             f"source changed for {item['name']}; resolve again")
    cell = receiver.cells[name]
    _require(cell.is_cached, f"{item['name']} requires a cached Cell")
    return cell


def _bind_row(program, digest, inputs, receiver, keys):
    space = _receiver_name(receiver)
    _require(space == program["receiver"], f"unexpected receiver {space}")
    _require(set(keys) == set(program["axis"]), "row keys do not match the program axes")
    bound_keys = {name: scalar(keys[name], kind, name) for name, kind in program["axis"].items()}
    _require(all(key == keys[name] for name, key in bound_keys.items()),
             "row key cannot be represented exactly on its program axis")
    for item in (*program["cells"], *program["inputs"]):
        _checked_cell(receiver, item)
    for name in program["intrinsics"]:
        _require(_matches_intrinsic(receiver, name),
                 f"binding changed for intrinsic {name}; resolve again")
    values = {}
    for item in program["refs"]:
        name = item["name"].rsplit(".", 1)[1]
        _require(name in receiver.refs, f"unresolved reference {item['name']}")
        values[item["symbol"]] = scalar(receiver.refs[name], item["type"], item["name"])
    impl = getattr(receiver, "_impl", None)
    # modelx replaces this dictionary when it invalidates the receiver namespace.
    namespace = getattr(impl, "ns_dict", None) if inputs else None
    cache = {}

    def check_namespace():
        _require(namespace is None or impl.ns_dict is namespace,
                 "live receiver namespace changed; bind again")

    def check_observation(node, result):
        _require(node.has_value() and node.value is result,
                 "live boundary value changed; bind again")

    def read_input(occurrence, *args):
        _require(occurrence in inputs, f"unknown boundary occurrence {occurrence}")
        read, item = inputs[occurrence]
        kinds = read["arg_types"]
        _require(len(args) == len(kinds), f"invalid arguments for boundary occurrence {occurrence}")
        actual = tuple(scalar(arg, kind, occurrence) for arg, kind in zip(args, kinds))
        cell = _checked_cell(receiver, item)
        check_namespace()
        node = cell.node(*actual)
        if node in cache:
            result, value = cache[node]
            check_observation(node, result)
            return value

        # Observed values can be invalidated through other live Cells or Spaces
        # without changing this receiver's namespace. Check only this row's reads.
        for observed, (result, _) in cache.items():
            check_observation(observed, result)
        result = cell(*actual)
        check_namespace()
        for observed, (previous, _) in cache.items():
            check_observation(observed, previous)
        check_observation(node, result)
        value = scalar(result, item["type"], item["name"])
        cache[node] = result, value
        return value

    return {"program_identity": digest, "keys": bound_keys, "values": values,
            "read_input": read_input}
