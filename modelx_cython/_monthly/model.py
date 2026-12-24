# SPDX-License-Identifier: MIT
# Adapted from lifelib 1298d14f, copyright (c) 2022 lifelib Developers. See LICENSE.txt.
"""Load a model written as relationships (one Python `def` per Cell), fold its References, specialise Cells on
constant extra arguments, and infer the scalar type of every Cell instance.

The declared configuration supplies the space, item parameter and time axis.
"""
import ast
import copy
from functools import reduce
import operator
import re

from .._formula_semantics import assigned_names, constant_key, fresh_name, validate_flow
from .._isl import FiniteRelation
from .calls import MATH_CALLS

TIME, CONST, KEYED = "time", "const", "keyed"          # Cell kinds by signature


class Cell:
    def __init__(self, name, src, time_param):
        self.name = name
        mod = ast.parse(src)
        fdefs = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
        if len(fdefs) != 1 or fdefs[0].name != name:
            raise ValueError(f"{name}: source must hold exactly one def {name}(...)")
        self.fdef = fdefs[0]
        self.params = [a.arg for a in self.fdef.args.args]
        if not self.params:
            self.kind = CONST
        elif self.params[0] == time_param:
            self.kind = TIME
        else:
            self.kind = KEYED
        if ast.get_docstring(self.fdef) is not None:
            self.fdef.body.pop(0)


class Model:
    def __init__(self, request):
        self.cfg = request
        self.time_param, self.item_param = request["time_param"], request["item_param"]
        self.cells = {n: Cell(n, s, self.time_param) for n, s in request["formulas"].items()}
        types = {"int": int, "bool": bool, "float": float.fromhex, "inttuple": tuple}
        self.refs = {k: types[v["kind"]](v["value"]) for k, v in request["refs"].items()}
        self.data = request["data"]
        results = request["results"]
        self.quantities = results["quantities"]
        self.calls = results["calls"]
        self.T = results["T"]
        self.horizon_cell = request["horizon_cell"]

    def data_type(self, name):
        meta = self.data[name]
        if meta.get("boolean") or type(meta.get("value")) is bool:
            return B
        if meta["kind"] == "scalar":
            return F if type(meta["value"]) is float else I
        return F if meta["dtype"].startswith("float") else I


# ----------------------------------------------------------------------------------------------- folding
class Folder(ast.NodeTransformer):
    """Substitute References and bound parameters by constants, fold constant tests and arithmetic that IEEE
    double arithmetic gives identically everywhere (+ - * / and comparisons; ** is left to the run-time pow),
    and prune branches whose test is constant."""

    def __init__(self, refs, bindings, params_shadow):
        self.refs, self.bind, self.shadow = refs, bindings, params_shadow

    @staticmethod
    def const(v, label=None):
        c = ast.Constant(value=v)
        c._label = label
        return c

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            if node.id in self.bind:
                v, lab = self.bind[node.id]
                return ast.copy_location(self.const(v, lab), node)
            if node.id in self.refs and node.id not in self.shadow:
                return ast.copy_location(self.const(self.refs[node.id], node.id), node)
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        o = node.operand
        if isinstance(o, ast.Constant) and type(o.value) in (bool, int, float):
            if isinstance(node.op, ast.Not):
                return ast.copy_location(self.const(not o.value), node)
            if isinstance(node.op, ast.USub):
                return ast.copy_location(self.const(-o.value), node)
            if isinstance(node.op, ast.UAdd):
                return ast.copy_location(self.const(+o.value), node)
        return node

    _arithmetic = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    _compare = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}

    def visit_BinOp(self, node):
        self.generic_visit(node)
        op = self._arithmetic.get(type(node.op))
        if op and all(isinstance(a, ast.Constant) and type(a.value) in (bool, int, float)
                      for a in (node.left, node.right)):
            try:
                result = op(node.left.value, node.right.value)
            except ArithmeticError:
                return node
            return ast.copy_location(self.const(result), node)
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        values = [node.left, *node.comparators]
        if (all(isinstance(v, ast.Constant) for v in values)
                and all(type(op) in self._compare for op in node.ops)):
            result = all(self._compare[type(op)](a.value, b.value)
                         for op, a, b in zip(node.ops, values, values[1:]))
            return ast.copy_location(self.const(result), node)
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        is_and = isinstance(node.op, ast.And)
        vals = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                if bool(v.value) != is_and:
                    if not vals:
                        return v                         # short-circuits on a constant
                    vals.append(v); break
                if v is node.values[-1]:
                    vals.append(v)
                continue                                 # truthy (and) / falsy (or) constant: drop
            vals.append(v)
        if len(vals) == 1:
            return vals[0]
        node.values = vals
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant):
            return node.body if node.test.value else node.orelse
        return node

    def unroll(self, s):
        """A `for v in range(...)` whose range folds to constants: the body once per value, v bound to it.
        Returns the statements, or None when the loop is not of that form (left for the diagnostics)."""
        it = s.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                and isinstance(s.target, ast.Name) and not s.orelse and 1 <= len(it.args) <= 3):
            return None
        # A range target is assigned on every iteration and remains
        # bound after the loop. Substitution is safe only when its
        # lifetime and writes are confined to this induction variable.
        if s._target_escapes or getattr(s, "_runtime_range", False) or any(
                isinstance(n, (ast.Break, ast.Continue)) or
                (isinstance(n, ast.Name) and n.id == s.target.id and isinstance(n.ctx, ast.Store))
                for stmt in s.body for n in ast.walk(stmt)):
            return None
        args = [self.visit(a) for a in it.args]
        if not all(isinstance(a, ast.Constant) and type(a.value) is int for a in args):
            return None
        rng = range(*(a.value for a in args))
        if rng[64:]:
            return None
        out = []
        for v in rng:
            sub = Folder(self.refs, dict(self.bind, **{s.target.id: (v, str(v))}), self.shadow - {s.target.id})
            body = sub.fold_block(copy.deepcopy(s.body))
            out.extend(body)
            if terminates(body):
                break
        return out

    def fold_block(self, stmts):
        out = []
        for s in stmts:
            if isinstance(s, ast.For) and (u := self.unroll(s)) is not None:
                out.extend(u)
            elif isinstance(s, ast.If):
                s.test = self.visit(s.test)
                if isinstance(s.test, ast.Constant):
                    out.extend(self.fold_block(s.body if s.test.value else s.orelse))
                else:
                    s.body = self.fold_block(s.body) or [ast.Pass()]
                    s.orelse = self.fold_block(s.orelse)
                    out.append(s)
            else:
                out.append(self.visit(s))
            if terminates(out):
                break                                    # what follows is unreachable
        return out


def terminates(stmts):
    """True when every path through `stmts` ends in return or raise."""
    if not stmts:
        return False
    s = stmts[-1]
    if isinstance(s, (ast.Return, ast.Raise)):
        return True
    if isinstance(s, ast.If):
        return terminates(s.body) and terminates(s.orelse)
    return False


def fold_cell(cell, refs, bindings):
    """Substitute references and bound parameters before analysing accesses."""
    fdef = copy.deepcopy(cell.fdef)
    for loop in ast.walk(fdef):
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name):
            inside = set(ast.walk(loop))
            loop._target_escapes = any(
                isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == loop.target.id
                and n not in inside for n in ast.walk(fdef))
    f = Folder(refs, bindings, cell.assigned | set(cell.params))
    fdef.body = f.fold_block(fdef.body)
    return fdef


# ----------------------------------------------------------------------------------------------- instances
class Instance:
    """A Cell with its extra (non-time) arguments bound to constants: claims(t, DEATH) -> claims_DEATH(t)."""

    def __init__(self, key, cell, name, bindings, fdef):
        self.key, self.cell, self.name, self.bind, self.fdef = key, cell, name, bindings, fdef
        self.kind = cell.kind
        self.type = None
        self.calls = []                      # (ast.Call node, callee key)
        self.generic = []                    # extra parameters kept (values known only at run time)

    @property
    def key_positions(self):
        """Only the coordinates still read at run time belong in the native ABI."""
        return [i for i, p in enumerate(self.cell.params) if p not in self.bind]


def cell_calls(fdef, cells):
    for n in ast.walk(fdef):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in cells:
            yield n


# This bounds the planning work even for acyclic, combinatorial fan-out.
MAX_INSTANCES = 4096


def _key_labels(cells, refs):
    """Find finite, immutable integer labels on recursive key paths.

    Restrict specialization to literal and Reference call sites. In
    particular a recursive change of coordinate such as j + 1 must never
    generate a growing sequence of instances during constant folding.
    """
    keyed = {n: c for n, c in cells.items() if c.kind == KEYED}
    candidates = {n for n, c in keyed.items() if len(c.params) > 1}
    if not candidates:
        return set()
    edges = []
    for name, c in cells.items():
        writes = c.assigned
        if writes.intersection(c.params[1:]):
            candidates.discard(name)
        for call in cell_calls(c.fdef, keyed):
            target = call.func.id
            if name in keyed:
                edges.append((name, target))
            for arg in call.args[1:]:
                if isinstance(arg, ast.Constant) and type(arg.value) is int:
                    continue
                if (isinstance(arg, ast.Name) and arg.id not in writes and arg.id not in c.params
                        and type(refs.get(arg.id)) is int):
                    continue
                candidates.discard(target)
    return candidates & FiniteRelation(keyed, edges).cyclic() if candidates else set()


def _specializable(cells, refs, prefixes):
    """Keep computed recursive coordinates symbolic before folding their seeds.

    A literal, Reference or forwarded parameter ranges over a finite set of
    labels. Arithmetic on a parameter can create a new value on each visit,
    including through another Cell. Only edges between candidates can carry
    folded values around such a cycle.
    """
    for cell in cells.values():
        cell.assigned = assigned_names(cell.fdef)
    candidates = _key_labels(cells, refs) if prefixes else set()
    candidates.update(name for name, cell in cells.items() if len(cell.params) > 1 and (
        cell.kind == TIME or any(cells[n.func.id].kind == TIME for n in cell_calls(cell.fdef, cells))))
    edges = [(name, n.func.id) for name in cells if name in candidates
             for n in cell_calls(cells[name].fdef, candidates)]
    for group in FiniteRelation(sorted(candidates), edges).groups():
        for name in group:
            cell = cells[name]
            def key_sources(expr):
                return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and n.id in cell.params[1:]}

            for call in cell_calls(cell.fdef, group):
                call._key_sources = {i: key_sources(arg) for i, arg in enumerate(call.args[1:])
                                     if not isinstance(arg, ast.Name)}
            # Unrolling range(k+1, k+2) would also feed a new constant
            # into a recursive call, even if it only forwards the loop index.
            for loop in ast.walk(cell.fdef):
                if isinstance(loop, ast.For) and key_sources(loop.iter):
                    loop._runtime_range = True
    return candidates


def _finite_label(call, position, arg, caller):
    if not isinstance(arg, ast.Constant):
        return False
    sources = getattr(call, "_key_sources", {}).get(position)
    if not sources:
        return True
    # A decreasing integer lies in the finite interval bounded by its
    # seed, even through mutual calls. A growing key stays on the work stack.
    return type(arg.value) is int and all(
        p in caller.bind and type(caller.bind[p][0]) is int and abs(arg.value) < abs(caller.bind[p][0])
        for p in sources)


def specialise(model, *, prefixes=False):
    """Build the finite set of reachable Cell instances for this report."""
    cells = model.cells
    refs = model.refs
    candidates = _specializable(cells, refs, prefixes)
    insts, work = {}, []
    reserved = set(cells)

    def ensure(name, args=(), *, call=None, caller=None):
        cell = cells[name]
        where = f"{caller.cell.name}:{call.lineno}: {name}" if call else f"{name}:1"
        dense = model.cfg.get("dense_phases", {}).get(name)
        bindings, identity, generic, labels = {}, [], [], []
        if name in candidates:
            for i, (param, arg) in enumerate(zip(cell.params[1:], args)):
                is_dense = dense and param == dense["name"]
                if is_dense or param in cell.assigned or not _finite_label(call, i, arg, caller):
                    if call is None:
                        reason = "dense" if is_dense else "reassigned"
                        raise ValueError(f"{where}: cannot specialize {reason} report parameter {param}")
                    generic.append(param)
                    labels.append("dense" if is_dense else "any")
                    identity.append(None)
                else:
                    try:
                        identity.append(constant_key(arg.value))
                    except ValueError as exc:
                        raise ValueError(f"{where}.{param}: {exc}") from exc
                    label = getattr(arg, "_label", None) or str(arg.value)
                    bindings[param] = arg.value, label
                    labels.append(re.sub(r"\W", "_", label))
        key = name, tuple(identity)
        if key in insts:
            return key
        if len(insts) >= MAX_INSTANCES:
            raise ValueError(f"{where}: specialization exceeds {MAX_INSTANCES} Cell instances")
        if dense and generic != [dense["name"]]:
            raise ValueError(f"{where}: unresolved additional coordinates of a dense Cell")
        unique = fresh_name("_".join([name, *labels]), reserved) if labels else name
        fdef = fold_cell(cell, refs, bindings)
        validate_flow(fdef, unique)
        inst = Instance(key, cell, unique, bindings, fdef)
        inst.generic = generic
        insts[key] = inst
        work.append(inst)
        return key

    roots = {}
    for q in model.quantities:
        name, *args = model.calls[q]
        nodes = [Folder.const(model.refs[a], a) if isinstance(a, str) else Folder.const(a) for a in args]
        roots[q] = ensure(name, nodes)
    ensure(model.horizon_cell)
    if model.cfg.get("start_cell"):
        ensure(model.cfg["start_cell"])
    while work:
        inst = work.pop()
        for call in cell_calls(inst.fdef, cells):
            call._inst = ensure(call.func.id, call.args[1:], call=call, caller=inst)
            inst.calls.append((call, call._inst))
    return insts, roots


# ----------------------------------------------------------------------------------------------- types
F, I, B = "f", "i", "b"


def join(a, b):
    if a is None or a == b:
        return b
    if b is None:
        return a
    return I if {a, b} == {I, B} else F


def arith(a, b):
    if F in (a, b): return F
    if a is None or b is None: return None
    return I


class TypeInfer:
    def __init__(self, model, insts):
        self.m, self.insts = model, insts
        self.key_param_types = {}                # keyed instance -> type of its parameter(s)

    def expr(self, n, env, inst):
        T = lambda x: self.expr(x, env, inst)
        if isinstance(n, ast.Constant):
            v = n.value
            return B if isinstance(v, bool) else I if isinstance(v, int) else F if isinstance(v, float) else "s"
        if isinstance(n, ast.Name):
            if n.id in env: return env[n.id]
            if n.id == self.m.time_param: return I
            if getattr(n, "_item_binding", False): return I
            if n.id in self.m.refs:
                v = self.m.refs[n.id]
                return B if isinstance(v, bool) else I if isinstance(v, int) else F
            return None
        if isinstance(n, ast.BinOp):
            a, b = T(n.left), T(n.right)
            if a == b == B and self.m.numpy_boolean(n, inst.name):
                return B
            if isinstance(n.op, ast.Div): return F
            if isinstance(n.op, ast.Pow): return F if F in (a, b) else I
            return arith(a, b)
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not): return B
            t = T(n.operand)
            return I if t == B else t
        if isinstance(n, ast.BoolOp):
            ts = [T(v) for v in n.values]
            r = None
            for t in ts: r = join(r, t)
            return B if all(t == B for t in ts) else r
        if isinstance(n, ast.Compare):
            for operand in [n.left, *n.comparators]:
                T(operand)
            return B
        if isinstance(n, ast.IfExp):
            T(n.test)
            return join(T(n.body), T(n.orelse))
        if isinstance(n, ast.Subscript):
            return T(n.value)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "data":
            return self.m.data_type(n.attr)
        if isinstance(n, ast.JoinedStr): return "s"
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                return T(f)
            if isinstance(f, ast.Name):
                if f.id == "int": return I
                if f.id == "float": return F
                if f.id == "bool": return B
                if f.id in ("min", "max"):
                    r = None
                    for a in n.args: r = join(r, T(a))
                    return r
                if f.id == "abs":
                    t = T(n.args[0])
                    return I if t == B and not self.m.numpy_boolean(n, inst.name) else t
                if f.id in MATH_CALLS or f.id in ("expm1", "log1p"):
                    T(n.args[0])
                    return F
                if f.id == "round":
                    kind = T(n.args[0])
                    return I if len(n.args) == 1 or kind == B else kind
                if f.id in self.m.cells:
                    k = getattr(n, "_inst", None)
                    if k is not None and k in self.insts:
                        callee = self.insts[k]
                        if callee.kind == KEYED:
                            pt = [T(a) for a in n.args]
                            old = self.key_param_types.get(callee.key)
                            new = tuple(join(o, p) for o, p in zip(old or [None] * len(pt), pt))
                            if new != old:
                                self.key_param_types[callee.key] = new
                                self.changed = True
                        return callee.type
            return None
        return None

    def run(self):
        from .provenance import scalar_dispatch
        scalar_dispatch(self.m, self.insts)

        # Native slots have one type throughout an instance. Join every
        # write, including the integer assignment at a range's entry, until
        # reads of loop-carried slots can no longer change that type.
        writes, returns = {}, {}
        for inst in self.insts.values():
            writes[inst], returns[inst] = [], []
            for stmt in ast.walk(inst.fdef):
                if isinstance(stmt, ast.Assign):
                    writes[inst].append((stmt.targets[0].id, stmt.value))
                elif isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                    writes[inst].append((stmt.target.id, None))
                elif isinstance(stmt, ast.Return):
                    returns[inst].append(stmt.value)

        # One newly resolved type can propagate across one call per pass.
        # Allow for each promotion in the scalar type lattice, and reject
        # a non-converged inference rather than emitting provisional types.
        slots = sum(1 + len(inst.cell.params) for inst in self.insts.values())
        for _ in range(3 * slots + 1):
            self.changed = False
            for inst in self.insts.values():
                env = {}
                if inst.kind == KEYED:
                    pts = self.key_param_types.get(inst.key) or [I] * len(inst.cell.params)
                    env = {p: t for p, t in zip(inst.cell.params, pts)}
                    inst.param_types = pts
                elif inst.generic:
                    env = {p: I for p in inst.generic}
                assignments = writes[inst]
                for _ in range(3 * len(assignments) + 2):
                    previous = env.copy()
                    for target, value in assignments:
                        inferred = I if value is None else self.expr(value, env, inst)
                        env[target] = join(env.get(target), inferred)
                    if env == previous:
                        break
                else:
                    raise TypeError(f"{inst.name}: local storage kinds did not converge")
                for call, _ in inst.calls:
                    self.expr(call, env, inst)
                inst.locals = {k: v for k, v in env.items() if k not in inst.cell.params}
                r = reduce(join, (self.expr(value, env, inst) for value in returns[inst]), None)
                if r != inst.type:
                    inst.type = r; self.changed = True
            if not self.changed:
                break
        else:
            raise TypeError("Monthly type inference did not converge")
        for inst in self.insts.values():
            if inst.type is None:
                raise TypeError(f"{inst.name}:1 unresolved result")
            for k, v in list(inst.locals.items()):
                if v is None: raise TypeError(f"{inst.name}:1 unresolved {k}")
            if inst.kind == KEYED and (inst.key not in self.key_param_types
                                       or None in inst.param_types):
                raise TypeError(f"{inst.name}:1 unresolved key")
            f = inst.cell.fdef
            declared = {"float": F, "int": I, "bool": B}
            def check(node, actual):
                if node is not None and declared.get(ast.unparse(node)) != actual:
                    raise TypeError(f"{inst.name}:{node.lineno} expected {ast.unparse(node)}, inferred {actual}")
            check(f.returns, inst.type)
            if inst.kind == KEYED:
                for a, t in zip(f.args.args, inst.param_types):
                    check(a.annotation, t)
            elif inst.kind == TIME:
                check(f.args.args[0].annotation, I)
        for coordinate in (self.m.horizon_cell, self.m.cfg.get("start_cell")):
            if coordinate and self.insts[(coordinate, ())].type not in (I, B):
                raise TypeError(f"{coordinate}: projection coordinate must be an integer")
        self.check_dispatch()

    def check_dispatch(self):
        """An exact storage conversion can still change the next operation.

        Follow implicit joins through aliases, loops and return values. A
        numeric cast in the formula fixes the kind. A checked conversion
        for storage or report output only fixes the represented value.
        """
        mixed, edges, uses = set(), [], []
        for inst in self.insts.values():
            env = dict(inst.locals)
            if inst.kind == KEYED:
                env.update(zip(inst.cell.params, inst.param_types))
            else:
                env.update(dict.fromkeys(inst.generic, I))

            def slot(expr):
                if isinstance(expr, ast.Name):
                    return inst, expr.id
                if hasattr(expr, "_inst"):
                    return self.insts[expr._inst]
                return expr

            def merge(target, kind, values):
                for value in values:
                    if self.expr(value, env, inst) != kind:
                        mixed.add(target)
                    elif isinstance(value, (ast.Name, ast.Call, ast.IfExp)):
                        edges.append((slot(value), target))

            def consume(node, values):
                if (isinstance(node, ast.UnaryOp) or isinstance(node, ast.Call) and node.func.id == "round"):
                    if self.expr(values[0], env, inst) == B and self.m.numpy_boolean(node, inst.name):
                        raise ValueError(f"{inst.name}:{node.lineno}: unsupported NumPy Boolean operation. "
                                         "Convert the operand explicitly to int")
                uses.append((inst, env, node, [slot(value) for value in values]))

            for node in ast.walk(inst.fdef):
                if isinstance(node, ast.Assign):
                    name = node.targets[0].id
                    if name in inst.locals or self.expr(node.value, env, inst) == env.get(name):
                        # A parameter type change is rejected by the assignment lowering.
                        merge((inst, name), env.get(name), [node.value])
                elif isinstance(node, ast.Return):
                    merge(inst, inst.type, [node.value])
                elif isinstance(node, ast.IfExp):
                    merge(node, self.expr(node, env, inst), [node.body, node.orelse])
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in ("min", "max"):
                        merge(node, self.expr(node, env, inst), node.args)
                    elif hasattr(node, "_inst") or node.func.id in ("abs", "round", "range"):
                        if node.func.id == "round" and len(node.args) == 2:
                            value, digits = node.args
                            if self.expr(digits, env, inst) not in (I, B):
                                raise ValueError(f"{inst.name}:{node.lineno}: round ndigits must be an integer")
                            if (self.expr(value, env, inst) in (I, B) and
                                    not (isinstance(digits, ast.Constant) and digits.value >= 0)):
                                raise ValueError(f"{inst.name}:{node.lineno}: integer round requires "
                                                 "constant nonnegative ndigits")
                        consume(node, node.args)
                elif isinstance(node, ast.BinOp):
                    consume(node, (node.left, node.right))
                elif isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.Not):
                    consume(node, [node.operand])
                elif isinstance(node, ast.Subscript):
                    indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                    consume(node, indices)

        if mixed:
            slots = mixed.union(key for edge in edges for key in edge)
            ambiguous = FiniteRelation(slots, edges).reachable(mixed)
            for inst, env, node, args in uses:
                if ambiguous.isdisjoint(args):
                    continue
                # A definite real operand already forces floating arithmetic
                # on every source path. Two promoted operands do not.
                if isinstance(node, ast.BinOp) and any(
                        key not in ambiguous and self.expr(value, env, inst) == F
                        for key, value in zip(args, (node.left, node.right))):
                    continue
                raise ValueError(f"{inst.name}:{node.lineno}: mixed scalar kinds can change "
                                 "arithmetic or indexing. Convert the selected value explicitly")
