# SPDX-License-Identifier: MIT
# Adapted from lifelib 1298d14f, copyright (c) 2022 lifelib Developers. See LICENSE.txt.
"""Export typed specialized statements and their dependencies to the v1 report format."""
import ast
import math

from .calls import MATH_CALLS
from .model import TIME, CONST, KEYED, F, I, B, join
from .accesses import Accesses, Inputs, Unsupported
from .schedule import ring_size

FORMAT = "modelx-monthly"
VERSION = 1
TY = {F: "f64", I: "i64", B: "bool"}


# ------------------------------------------------------------------------------------------------ typed nodes
def node(op, ty, **kw):
    d = {"op": op, "type": TY[ty] if ty in TY else ty}
    d.update(kw)
    return d


def lit(v):
    if isinstance(v, bool): return node("const", B, value=v), B
    if isinstance(v, int): return node("const", I, value=v), I
    if isinstance(v, float):
        if v != v: return node("const", F, value="nan"), F
        if math.isinf(v): return node("const", F, value="inf" if v > 0 else "-inf"), F
        return node("const", F, value=v), F
    raise Unsupported(f"constant {v!r}")


def zero(ty):
    return lit({F: 0.0, I: 0, B: False}[ty])[0]


def truth(x, t):
    if t == B: return x
    return node("ne", B, a=x, b=zero(t))


def cast(x, frm, to):
    """Explicit conversions of bool<->number, int->float, float->int (truncation), number->bool (!= 0)."""
    if frm == to or to is None: return x
    if to == B: return truth(x, frm)
    return node("cast", to, x=x)


def storage_cast(value, source, target):
    """Implicit joins must preserve integer values until a real float operation.

    An explicit float conversion, or an operation with a floating operand,
    already converts in the source. A branch, min/max or return does not.
    """
    if source == F and target in (I, B):
        raise Unsupported("Implicit storage conversion from float to an integer is unsafe")
    if source == I and target == F and not (
            value["op"] == "const" and abs(value["value"]) <= 2**53):
        return node("comparison_float", F, x=value)
    return cast(value, source, target)


def num(x, t):
    return (cast(x, B, I), I) if t == B else (x, t)


def comparison_operand(value, kind, other):
    """Keep integer and float comparisons exact at digital thresholds."""
    if kind == F:
        return value
    # A small constant integer has an exact conversion. A small constant
    # float cannot tie with an integer rounded at the edge of binary64.
    if ((value["op"] == "const" and abs(value["value"]) <= 2**53)
            or (other["op"] == "const" and abs(float(other["value"])) < 2**53)):
        return cast(value, kind, F)
    return node("comparison_float", F, x=value)


class Translator:
    """Produce typed expression nodes for a specialized formula."""

    def __init__(self, ex, inst, ctx):
        self.exporter, self.accesses, self.inst, self.ctx = ex, ex.accesses, inst, ctx
        self.m = ex.model

    def ex(self, n):
        m = self.m
        if isinstance(n, ast.Constant):
            return lit(n.value)
        if isinstance(n, ast.Name):
            nm = n.id
            if nm in self.inst.locals: return node("local", self.inst.locals[nm], name=nm), self.inst.locals[nm]
            if nm == m.time_param and self.inst.kind == TIME: return node("month", I), I
            if self.inst.kind == KEYED and nm in self.inst.cell.params:
                pt = self.inst.param_types[self.inst.cell.params.index(nm)] or I
                return node("param", pt, name=nm), pt
            if nm in self.inst.generic:
                return node("param", I, name=nm), I
            if getattr(n, "_item_binding", False):
                if self.ctx == "demand":
                    return node("item", I), I
                raise Unsupported(f"the policy index {nm} used as a value (only as the first index of a table)")
            raise Unsupported(f"name {nm}")
        if isinstance(n, ast.Attribute):
            if isinstance(n.value, ast.Name) and n.value.id == "data":
                t = self.m.data_type(n.attr)
                return node("data_scalar", t, name=n.attr), t
            raise Unsupported("attribute")
        if isinstance(n, ast.BinOp):
            a, ta = self.ex(n.left)
            b, tb = self.ex(n.right)
            if ta == tb == B and m.numpy_boolean(n, self.inst.name):
                # Both arguments must evaluate. Using logical or/and here
                # would suppress failures or a required read on the right.
                combine = "max" if isinstance(n.op, ast.Add) else "min"
                result = node(combine, I, a=cast(a, B, I), b=cast(b, B, I))
                return truth(result, I), B
            a, ta = num(a, ta)
            b, tb = num(b, tb)
            op = type(n.op)
            if op in (ast.Add, ast.Sub, ast.Mult):
                s = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}[op]
                if F in (ta, tb): return node(s, F, a=cast(a, ta, F), b=cast(b, tb, F)), F
                return node(s, I, a=a, b=b), I
            if op is ast.Div:
                # Python integer division rounds the exact quotient only once.
                convert = storage_cast if ta == tb == I else cast
                kind = "div" if isinstance(n.right, ast.Constant) and n.right.value != 0 else "div_checked"
                return node(kind, F, a=convert(a, ta, F), b=convert(b, tb, F)), F
            if op is ast.FloorDiv:
                if F in (ta, tb): return node("floordiv", F, a=cast(a, ta, F), b=cast(b, tb, F)), F
                return node("floordiv", I, a=a, b=b), I
            if op is ast.Mod:
                if F in (ta, tb): return node("mod", F, a=cast(a, ta, F), b=cast(b, tb, F)), F
                return node("mod", I, a=a, b=b), I
            if op is ast.Pow:
                if getattr(n, "_capture_overflow", False):
                    if F not in (ta, tb):
                        raise Unsupported(f"{self.inst.name}:{n.lineno}: overflow recovery requires a real power")
                    return node("pow", F, a=cast(a, ta, F), b=cast(b, tb, F), capture_overflow=True), F
                if F in (ta, tb): return node("pow", F, a=cast(a, ta, F), b=cast(b, tb, F)), F
                return node("pow", I, a=a, b=b), I
            raise Unsupported(ast.dump(n.op))
        if isinstance(n, ast.UnaryOp):
            a, ta = self.ex(n.operand)
            if isinstance(n.op, ast.Not): return node("not", B, x=truth(a, ta)), B
            a, ta = num(a, ta)
            if isinstance(n.op, ast.USub): return node("neg", ta, x=a), ta
            if isinstance(n.op, ast.UAdd): return a, ta
            raise Unsupported("unary op")
        if isinstance(n, ast.BoolOp):
            operands = [self.ex(v) for v in n.values]
            if not getattr(n, "_truth_only", False) and any(t != B for _, t in operands):
                raise Unsupported(f"{self.inst.name}:{n.lineno}: operand-valued and/or requires "
                                  "an explicit conditional expression")
            parts = [truth(x, t) for x, t in operands]
            return node("and" if isinstance(n.op, ast.And) else "or", B, args=parts), B
        if isinstance(n, ast.Compare):
            ops = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}
            vals = [self.ex(v) for v in [n.left] + n.comparators]
            parts = []
            for op, (a, x), (b, y) in zip(n.ops, vals, vals[1:]):
                if type(op) not in ops: raise Unsupported("comparison " + type(op).__name__)
                if (x == B) != (y == B):
                    a, x = num(a, x); b, y = num(b, y)
                if x != y and B not in (x, y):
                    a, b = comparison_operand(a, x, b), comparison_operand(b, y, a)
                parts.append(node(ops[type(op)], B, a=a, b=b))
            return (node("and", B, args=parts) if len(parts) > 1 else parts[0]), B
        if isinstance(n, ast.IfExp):
            c, tc = self.ex(n.test)
            a, ta = self.ex(n.body)
            b, tb = self.ex(n.orelse)
            t = join(ta, tb)
            return node("select", t, c=truth(c, tc), a=storage_cast(a, ta, t), b=storage_cast(b, tb, t)), t
        if isinstance(n, ast.Subscript):
            return self.subscript(n)
        if isinstance(n, ast.Call):
            return self.call(n)
        raise Unsupported(type(n).__name__)

    def subscript(self, n):
        base = n.value
        if isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute) and \
                isinstance(base.func.value, ast.Name) and base.func.value.id == "data":
            nm = base.func.attr
        elif isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id == "data":
            nm = base.attr
        else:
            raise Unsupported("subscript of something other than data.NAME() or data.NAME")
        kind = self.exporter.data.kind[nm]
        t = self.m.data_type(nm)
        if kind == "policy":
            if not getattr(n.slice, "_item_binding", False):
                raise Unsupported(f"{self.inst.name}:{n.lineno}: unproved policy access to {nm}")
            return node("data_policy", t, name=nm), t
        idx = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
        per_policy = nm in self.exporter.data.ptables
        if per_policy:
            i0 = idx[0]
            if not getattr(i0, "_item_binding", False):
                raise Unsupported(f"per-policy table {nm} indexed first by something other than the policy")
            rest = idx[1:]
        else:
            rest = idx
        parts = []
        for ix in rest:
            value, kind = self.ex(ix)
            if kind != I:
                raise Unsupported(f"{self.inst.name}:{ix.lineno}: data.{nm} requires an integer index")
            parts.append(value)
        return node("data_table", t, name=nm, per_policy=per_policy, idx=parts), t

    def call(self, n):
        f = n.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "data":
            nm = f.attr
            if self.exporter.data.kind[nm] != "scalar": raise Unsupported(f"data.{nm}() used whole")
            t = self.m.data_type(nm)
            return node("data_scalar", t, name=nm), t
        if not isinstance(f, ast.Name): raise Unsupported("call")
        nm = f.id
        if nm == "float" and isinstance(n.args[0], ast.Constant) and type(n.args[0].value) is str:
            return lit(float(n.args[0].value))
        args = [self.ex(a) for a in n.args]
        if nm == "int":
            c, t = args[0]; return cast(c, t, I), I
        if nm == "float":
            c, t = args[0]; return cast(c, t, F), F
        if nm == "bool":
            c, t = args[0]; return truth(c, t), B
        if nm in ("min", "max"):
            t = None
            for _, ta in args: t = join(t, ta)
            # These builtins select an operand. A Boolean result stays
            # Boolean for the next operation, including NumPy addition.
            acc = storage_cast(*args[0], t)
            for c, ta in args[1:]:
                acc = node(nm, t, a=acc, b=storage_cast(c, ta, t))
            return acc, t
        if nm == "abs":
            if args[0][1] == B and self.m.numpy_boolean(n, self.inst.name):
                # abs(np.bool_) is a NumPy Boolean. Python abs(bool) is int.
                return args[0]
            c, t = num(*args[0]); return node("abs", t, x=c), t
        if nm in MATH_CALLS or nm in ("expm1", "log1p"):
            return node(MATH_CALLS.get(nm, nm), F, x=cast(*args[0], F)), F
        if nm == "round":
            c, t = args[0]
            if t in (I, B):
                # Type checking proves any supplied precision is a nonnegative
                # constant, so Python returns the original integer exactly.
                return num(c, t)
            if len(args) == 2:
                return node("round_n", F, x=c, n=cast(*args[1], I)), F
            return node("round_i", I, x=c), I
        if nm in self.m.cells:
            return self.cell_ref(n, nm, args)
        raise Unsupported(f"call {nm}")

    def cell_ref(self, n, nm, args):
        g, ctx = self.accesses, self.ctx
        key = n._inst
        callee = self.exporter.instances[key]
        ty = callee.type
        # Both backends must see the same typed runtime arguments. A bound
        # literal has already been substituted into this particular body.
        positions = callee.key_positions
        dynamic = [args[j] for j in positions]
        if callee.kind == KEYED:
            if [t for _, t in args] != list(callee.param_types):
                raise TypeError(f"{self.inst.name}:{n.lineno} inconsistent keys for {nm}")
        elif callee.kind == TIME:
            for j, (_, kind) in zip(positions, dynamic):
                if kind != I:
                    param = callee.cell.params[j]
                    raise Unsupported(f"{self.inst.name}:{n.lineno}: {nm}.{param} requires an integer coordinate")
        operands = [x for x, _ in dynamic]
        if ctx == "demand":
            return node("demand", ty, name=callee.name, args=operands), ty
        if callee.kind == CONST:
            return node("const_ref", ty, name=callee.name), ty
        if callee.kind == KEYED:
            return node("call_keyed", ty, name=callee.name, args=operands), ty
        tt, *extra = operands
        mode = g.node_mode(self.inst, n, ctx)
        key_arg = {}
        if nm in self.m.cfg.get("dense_phases", {}):
            if mode not in ("cur", "hist") or callee.generic != [callee.cell.params[1]]:
                raise Unsupported(f"{nm}: expected one scheduled integer index after the clock")
            key_arg["index"] = cast(*args[1], I)
        if mode == "cur":
            # Even if the result is the current coordinate, evaluating
            # the argument can perform checked arithmetic or raise.
            if tt["op"] not in ("month", "const", "local", "param"):
                key_arg["check_month"] = tt
            return node("cur", ty, name=callee.name, origins=sorted(g.origins[id(n)]), **key_arg), ty
        if mode == "hist":
            read = node("hist", ty, name=callee.name, t=tt, shift=g.shift(self.inst, n, key),
                        origins=sorted(g.origins[id(n)]), **key_arg)
            if key in g.S.opening:
                # The pre-entry path is an ordinary typed call. Keep it
                # visible to source slicing, effect analysis and auditing.
                start = (node("const_ref", I, name=g.S.insts[(g.start_cell, ())].name)
                         if g.start_cell else node("const", I, value=0))
                prior = node("call_pure", ty, name=callee.name, t=tt, args=[], cached=key in g.S.lazy)
                read = node("select", ty, c=node("lt", B, a=tt, b=start), a=prior, b=read)
            return read, ty
        if mode == "func":
            # The one-slot cache is keyed by the actual argument. Several
            # consecutive months can use the same anniversary or reset date.
            cached = key in g.S.lazy and not callee.generic
            return node("call_pure", ty, name=callee.name, t=tt, args=extra, cached=cached), ty
        raise Unsupported(f"reference to {callee.name} in mode {mode}")

    def block(self, statements):
        out = []
        for stmt in statements:
            if isinstance(stmt, ast.If):
                out.append(dict(s='if', c=truth(*self.ex(stmt.test)),
                                then=self.block(stmt.body), **{'else': self.block(stmt.orelse)}))
            elif isinstance(stmt, ast.For):
                r = stmt.iter
                if (not isinstance(stmt.target, ast.Name) or stmt.target.id not in self.inst.locals
                        or stmt.orelse or not isinstance(r, ast.Call) or not isinstance(r.func, ast.Name)
                        or r.func.id != 'range' or r.keywords or not 1 <= len(r.args) <= 3):
                    raise Unsupported('expected a range loop over a local integer')
                if self.inst.locals[stmt.target.id] != I:
                    raise Unsupported(f"{self.inst.name}:{stmt.lineno}: range target {stmt.target.id} "
                                      "must remain an integer")
                start, stop = [ast.Constant(0), *r.args] if len(r.args) == 1 else r.args[:2]
                stride = ast.literal_eval(r.args[2]) if len(r.args) == 3 else 1
                if type(stride) is not int or not stride:
                    raise Unsupported('range step must be a nonzero integer constant')
                bounds = [self.ex(x) for x in (start, stop)]
                if any(ty not in (I, B) for _, ty in bounds):
                    raise Unsupported('range bounds must be integers')
                out.append(dict(s='range', name=stmt.target.id, start=bounds[0][0],
                                stop=bounds[1][0], step=stride, body=self.block(stmt.body)))
            elif isinstance(stmt, ast.While) and not stmt.orelse:
                out.append(dict(s='while', c=truth(*self.ex(stmt.test)), body=self.block(stmt.body)))
            elif isinstance(stmt, (ast.Break, ast.Continue)):
                out.append(dict(s=type(stmt).__name__.lower()))
            elif isinstance(stmt, ast.Expr):
                out.append(dict(s='eval', x=self.ex(stmt.value)[0]))
            else:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    out.append(dict(s='return', x=storage_cast(*self.ex(stmt.value), self.inst.type)))
                    break
                if isinstance(stmt, ast.Raise):
                    out.append(dict(s='raise', cell_id=self.exporter.cell_id(self.inst)))
                    break
                if isinstance(stmt, ast.Assign):
                    out.append(self.assign(stmt))
                elif not isinstance(stmt, ast.Pass):
                    raise Unsupported(f"{self.inst.name}:{stmt.lineno}: {type(stmt).__name__}")
        return out

    def assign(self, s):
        nm = s.targets[0].id
        c, t = self.ex(s.value)
        if nm in self.inst.locals:
            return {"s": "let", "name": nm, "x": storage_cast(c, t, self.inst.locals[nm])}
        if self.inst.kind == KEYED and nm in self.inst.cell.params:
            expected = self.inst.param_types[self.inst.cell.params.index(nm)]
        elif nm in self.inst.generic:
            expected = I
        else:
            raise Unsupported(f"assignment to {nm}, which is neither a local nor a parameter")
        if expected != t:
            raise Unsupported(f"{self.inst.name}:{s.lineno}: assignment changes type of parameter {nm}")
        return {"s": "set_param", "name": nm, "x": c}

    def body(self):
        inst = self.inst
        try:
            statements = self.block(inst.fdef.body)
        except Unsupported as exc:
            raise Unsupported(f"{inst.name}: {exc}") from exc
        return dict(name=inst.name, source=inst.cell.name, type=TY[inst.type],
                    locals=[dict(name=nm, type=TY[t]) for nm, t in sorted(inst.locals.items())],
                    stmts=statements)


class Exporter:
    """Lower a typed monthly program to fixed phases or demand calls."""

    def __init__(self, model, instances, roots):
        self.model, self.instances, self.roots = model, instances, roots
        self.data = Inputs(model, [inst.fdef for inst in instances.values()])
        self.ids = {}
        self.accesses = None

    def cell_id(self, inst):
        return self.ids.setdefault(inst.name, len(self.ids) + 1)

    def demand(self):
        cells = []
        for inst in self.instances.values():
            if inst.kind == TIME:
                params = ["t", *inst.generic]
                abi = ["i64"] * len(params)
            elif inst.kind == KEYED:
                params = [inst.cell.params[i] for i in inst.key_positions]
                abi = [TY[inst.param_types[i]] for i in inst.key_positions]
            else:
                params, abi = [], []
            cells.append(dict(id=self.cell_id(inst), time=inst.kind == TIME, params=params, abi=abi,
                              **Translator(self, inst, "demand").body()))
        horizon = self.instances[(self.model.horizon_cell, ())]
        return dict(format=FORMAT, version=VERSION, mode="demand",
                    inputs=dict(T=self.model.T, fields=self.data.fields()),
                    constants=[], pure_functions=[], keyed_functions=[],
                    month=dict(max_delay=0, cells=[]), demand_cells=cells,
                    horizon=dict(constant=horizon.name, type=TY[horizon.type]),
                    quantities=[dict(name=q, cell=self.instances[k].name, delay=0) for q, k in self.roots.items()],
                    errors=dict(cell_ids=self.ids, flags={"MATH": 256}))

    def fixed(self, schedule):
        self.accesses = Accesses(schedule)
        S, g, m = schedule, self.accesses, self.model
        results = m.cfg["results"]
        dl = {k: S.delay[k] for k in g.month_keys}
        dmax = max(dl.values(), default=0)
        consts = [Translator(self, S.insts[k], "init").body() for k in S.const_order]
        month = []
        for k in g.month_keys:
            i = S.insts[k]
            e = dict(delay=dl[k])
            if i.cell.name in m.cfg.get("dense_phases", {}):
                e["dense"] = m.cfg["dense_phases"][i.cell.name]
            # Keep source-relative intervals, including reads through keyed
            # helpers. A history reference's emitted shift alone loses these.
            e["reads"] = sorted({(S.insts[r.callee].name, *r.offset)
                                 for r in S.refs[k] if r.mode in ("cur", "hist")})
            # Retain strided/guarded month maps as well as v1 interval
            # summaries. Equal dense coordinates are exact only for a direct
            # unmodified key, never for a gather or an arbitrary helper.
            accesses = []
            for r in S.refs[k]:
                if r.mode not in ("cur", "hist"):
                    continue
                source = S.insts[r.callee]
                edge = dict(source=source.name, offsets=list(r.offset), line=r.node.lineno,
                            via=S.insts[r.via].name if r.via else None, kind=TY[source.type])
                edge["months"] = r.months
                if r.via is None and source.cell.name in m.cfg.get("dense_phases", {}):
                    key = r.node.args[1]
                    if (isinstance(key, ast.Name) and key.id == e.get("dense", {}).get("name")
                            and not any(isinstance(x, ast.Name) and x.id == key.id
                                        and isinstance(x.ctx, ast.Store) for x in ast.walk(i.fdef))):
                        edge["same_key"] = True
                accesses.append(edge)
            e["accesses"] = accesses
            e["coordinates"] = [i.bind[p][0] if p in i.bind and type(i.bind[p][0]) is int else None
                                for p in i.cell.params[1:]]
            if k in S.hist_depth:
                e["ring_depth"] = S.hist_depth[k]
                e["ring_size"] = ring_size(S.hist_depth[k])
            e.update(Translator(self, i, "month").body())
            month.append(e)
        pure = []
        for k in S.month_order:
            if k in S.func_needed:
                i = S.insts[k]
                pure.append(dict(params=["t", *i.generic], month_cached=k in S.lazy and not i.generic,
                                 **Translator(self, i, "func").body()))
        keyed = []
        for k in S.keyed:
            i = S.insts[k]
            keyed.append(dict(params=[i.cell.params[j] for j in i.key_positions],
                              abi=[TY[i.param_types[j]] for j in i.key_positions],
                              **Translator(self, i, "keyed").body()))
        hz = S.insts[S.horizon]
        quantities = [{"name": qn, "index": q, "cell": S.insts[S.roots[qn]].name, "delay": dl.get(S.roots[qn], 0)}
                      for q, qn in enumerate(m.quantities)]
        return {
            "scheduler": "isl", "access_version": 1, "structured_control": True,
            "format": FORMAT, "version": VERSION,
            "inputs": {"points": results["points"], "T": m.T, "fields": self.data.fields()},
            "quantities": quantities,
            "constants": consts,
            "policy_bounds": m.cfg.get("policy_bounds", {}),
            "horizon": {"constant": hz.name, "type": TY[hz.type]},
            "month": {"max_delay": dmax, "cells": month,
                      **({"start": {"constant": S.insts[(g.start_cell, ())].name,
                                    "type": TY[S.insts[(g.start_cell, ())].type]}} if g.start_cell else {})},
            "pure_functions": pure,
            "keyed_functions": keyed,
            "errors": {"flags": {"INDEX": 1, "DIV0": 2, "POW": 4, "RAISE": 8, "HIST": 16, "HORIZON": 32, "ROUND": 64, "POLICY_BOUND": 128, "MATH": 256, "COORDINATE": 512},
                       "cell_ids": self.ids},
            "counts": {"constants": len(consts), "month_cells": len(month), "pure_functions": len(pure),
                       "keyed_functions": len(keyed), "rings": sum(1 for e in month if "ring_depth" in e),
                       "delayed_cells": sum(1 for e in month if e["delay"])},
        }
