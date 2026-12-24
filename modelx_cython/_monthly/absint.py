# SPDX-License-Identifier: MIT
# Adapted from lifelib 1298d14f, copyright (c) 2022 lifelib Developers. See LICENSE.txt.
"""Evaluate integer Cell indices as ISL sets, including floors and congruences.

Symbols (the projection clock, policy constants and helper parameters) are
ISL parameters. A value is a set of possible integers for each parameter
tuple. Unknown values stay unknown, except for one-sided bounds and min/max.
"""
import ast
from functools import lru_cache

import islpy as isl
from .._formula_semantics import assigned_names
from .model import TIME, CONST, KEYED, I, B


@lru_cache(maxsize=256)
def const(v):
    return isl.Set.universe(isl.Space.set_alloc(isl.DEFAULT_CONTEXT, 0, 1)).fix_val(
        isl.dim_type.set, 0, v)


@lru_cache(maxsize=256)
def sym(name):
    # Use disjoint, parser-safe identifiers even with Unicode Cell names.
    var = 'p' + name.encode().hex()
    return isl.Set(f'[{var}] -> {{ [{var}] }}')


def integer(a):
    if a is not None:
        v = a.plain_get_val_if_fixed(isl.dim_type.set, 0)
        if v.is_int():
            return v.to_python()


@lru_cache(maxsize=256)
def relation(predicate):
    return isl.Map('{ [x] -> [y] : ' + predicate + ' }')


def add(a, b):
    if a is not None and b is not None:
        a = a.align_params(b.space)
        return a.sum(b.align_params(a.space))


def neg(a):
    return None if a is None else a.neg()


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    if a is not None and b is not None:
        for x, y in ((a, b), (b, a)):
            k = integer(y)
            if k is not None:
                return x.apply(relation(f'y = {k}x'))


def floordiv(a, b):
    k = integer(b)
    if a is not None and k and k > 0:
        return a.apply(relation(f'y = floor(x/{k})'))


def mod(a, b):
    k = integer(b)
    if a is not None and k and k > 0:
        return a.apply(relation(f'y = x mod {k}'))


def join(a, b):
    if a is not None and b is not None:
        value = a.union(b).coalesce()
        # Limit growth at data-dependent branch joins. A hull can only
        # widen the set of possible reads.
        return value.simple_hull().to_set() if value.n_basic_set() > 8 else value


def range_values(start, stop, step):
    """Image of the Python range ordinal. Preserve phase even for a negative step."""
    if step == 0:
        raise ValueError("range step must be nonzero")
    if start is None or stop is None or step is None:
        return None
    values = start.apply(relation(f"exists j : j >= 0 and y = x + {step}j"))
    return values.intersect(stop.apply(relation("y < x" if step > 0 else "y > x")))


def month_map(when, tp, horizon=None):
    """Project a symbolic source index to [producer month] -> [reader month].

    Eliminate local symbols only after equating shared parameters. The
    resulting relation can conservatively include several policies' reads.
    """
    if when is not None:
        result = isl.Map.from_domain_and_range(when, sym(tp))
        if horizon is None:
            return result.project_out_all_params().coalesce()
        kind = isl.dim_type.param
        length = sym(horizon).get_dim_name(kind, 0)
        for i in reversed(range(result.dim(kind))):
            if result.get_dim_name(kind, i) == length:
                result = result.set_dim_name(kind, i, "N")
            else:
                result = result.project_out(kind, i, 1)
        return result.coalesce()


def extremum(a, b, op):
    if a is None or b is None:
        known = a if b is None else b
        return None if known is None else known.apply(relation(f'y {op} x'))
    return a.flat_product(b).apply(isl.Map(
        '{ [x, y] -> [z] : (z = x or z = y) and z ' + op + ' x and z ' + op + ' y }'))


def offset_of(when, tp):
    if when is not None:
        delta = sub(when, sym(tp))
        if not delta.is_empty():
            lo, hi = delta.dim_min_val(0), delta.dim_max_val(0)
            return (lo.to_python() if lo.is_int() else None,
                    hi.to_python() if hi.is_int() else None)


class Ref:
    """One reference from an instance to a time Cell instance (or constant Cell), with the month it reads."""

    def __init__(self, callee, when, node, via):
        self.callee, self.when, self.node, self.via = callee, when, node, via
        self.offset = None            # (lo, hi) months relative to t, or None when not of the form t + [lo, hi]
        self.mode = None              # cur | hist | func | const


class Analyzer:
    def __init__(self, model, insts):
        self.m, self.insts = model, insts
        self.tp = model.time_param
        self.calls = {}
        self.active = set()
        self.recursive_keys = set()
        self.range_ids, self.scan_ids = {}, {}

    def analyse(self, inst):
        """References of `inst`, each with the abstract month it reads."""
        refs = []
        env = {}
        if inst.kind == TIME:
            env[self.tp] = sym(self.tp)
        elif inst.kind == KEYED:
            for p in inst.cell.params:
                env[p] = sym("@" + p)
        self.block(inst.fdef.body, env, frozenset(), refs, [], via=None)
        return refs

    # ---- statements
    def block(self, stmts, env, facts, refs, rets, via):
        counts = {}
        for s in stmts:
            if isinstance(s, ast.Return):
                rets.append(self.ev(s.value, env, facts, refs, via) if s.value is not None else None)
            elif isinstance(s, ast.Assign):
                v = self.ev(s.value, env, facts, refs, via)
                count = self._fixed_count(s.value, counts) if v is None else None
                for tg in s.targets:
                    env[tg.id] = v
                    if count is not None:
                        counts[tg.id] = count
                    else:
                        counts.pop(tg.id, None)
            elif isinstance(s, ast.If):
                self.ev(s.test, env, facts, refs, via)
                tf = facts | self.test_facts(s.test, env, facts)
                e1, e2 = dict(env), dict(env)
                self.block(s.body, e1, tf, refs, rets, via)
                ff = facts | self.test_facts(s.test, env, facts, negative=True)
                self.block(s.orelse, e2, ff, refs, rets, via)
                if s.body and isinstance(s.body[-1], (ast.Return, ast.Raise)):
                    facts = ff
                elif s.orelse and isinstance(s.orelse[-1], (ast.Return, ast.Raise)):
                    facts = tf
                for k in set(e1) | set(e2):
                    env[k] = join(e1.get(k), e2.get(k)) if k in e1 and k in e2 else None
                if counts:
                    for name in assigned_names(s):
                        counts.pop(name, None)
            elif isinstance(s, (ast.For, ast.While)):
                # The body can observe locals from a previous iteration.
                changes = assigned_names(s)
                loop = dict(env, **dict.fromkeys(changes))
                for name in changes:
                    counts.pop(name, None)
                if isinstance(s, ast.For) and isinstance(s.target, ast.Name):
                    self.ev(s.iter, env, facts, refs, via)
                    if isinstance(s.iter, ast.Call) and 1 <= len(s.iter.args) <= 3:
                        args = [self.ev(arg, env, facts, None, via) for arg in s.iter.args]
                        start, stop = [const(0), args[0]] if len(args) == 1 else args[:2]
                        step = integer(args[2]) if len(args) == 3 else 1
                        loop[s.target.id] = self.range_index(s, start, stop, step)
                elif isinstance(s, ast.While):
                    self.ev(s.test, loop, facts, refs, via)
                self.block(s.body, loop, facts, refs, rets, via)
                exits = self._scan_exit(s, env, facts, counts) if isinstance(s, ast.While) else {}
                env.update(dict.fromkeys(changes))
                env.update(exits)
            elif isinstance(s, ast.Raise):
                pass
            elif isinstance(s, ast.Expr):
                self.ev(s.value, env, facts, refs, via)

    def _fixed_count(self, value, counts):
        """A whole folded float is exact as a comparison bound only."""
        if isinstance(value, ast.Name):
            return counts.get(value.id)
        if isinstance(value, ast.Call) and getattr(value, '_inst', None) in self.insts:
            cell = self.insts[value._inst]
            body = cell.fdef.body
            if cell.kind == CONST and len(body) == 1 and isinstance(body[0], ast.Return):
                value = body[0].value
        if (isinstance(value, ast.Constant) and type(value.value) is float
                and abs(value.value) < 2**53 and value.value.is_integer()):
            return ast.Constant(int(value.value))

    def _scan_exit(self, loop, env, facts, counts):
        """Image at exit from a counted scan. Keep the executable loop intact."""
        if len(loop.body) != 1 or loop.orelse:
            return {}
        assign = loop.body[0]
        if (not isinstance(assign, ast.Assign) or len(assign.targets) != 1
                or not isinstance(assign.targets[0], ast.Name)):
            return {}
        name, update = assign.targets[0].id, assign.value
        start = env.get(name)
        if (start is None or not isinstance(update, ast.BinOp)
                or not isinstance(update.op, (ast.Add, ast.Sub))
                or not isinstance(update.left, ast.Name) or update.left.id != name
                or not isinstance(update.right, ast.Constant) or type(update.right.value) is not int
                or update.right.value != 1):
            return {}

        # Model each successful condition as a unit transition. False
        # conditions select possible exits, including the zero-trip case.
        # A guard can call an integer helper which has its own counter.
        # Project only this scan, keeping enclosing indices independent.
        identity = self.scan_ids.setdefault(loop, len(self.scan_ids))
        index = sym(f"#scan{identity}")
        bindings = dict(env, **{name: index})
        tests = (loop.test.values if isinstance(loop.test, ast.BoolOp) and
                 isinstance(loop.test.op, ast.And) else [loop.test])
        enabled, stops = index, isl.Set.empty(index.space)
        for test in tests:
            if not isinstance(test, ast.Compare) or len(test.ops) != 1:
                return {}
            left, right = test.left, test.comparators[0]
            condition = ast.Compare(self._fixed_count(left, counts) or left, test.ops,
                                    [self._fixed_count(right, counts) or right])
            yes = self.test_facts(condition, bindings, facts)
            no = self.test_facts(condition, bindings, facts, negative=True)
            if not yes or not no:
                return {}
            enabled = enabled.intersect_params(next(iter(yes)))
            stops = stops.union(index.intersect_params(next(iter(no))))

        def project(value):
            p = isl.dim_type.param
            return value.project_out(p, value.find_dim_by_name(p, index.get_dim_name(p, 0)), 1)

        step = relation("y = x + 1" if isinstance(update.op, ast.Add) else "y = x - 1")
        closure, exact = step.intersect_domain(project(enabled)).transitive_closure()
        if not exact:
            return {}
        exits = start.union(start.apply(closure)).intersect(project(stops)).coalesce()
        return {} if exits.is_empty() else {name: exits}

    def range_index(self, loop, start, stop, step):
        values = range_values(start, stop, step)
        if values is None or values.is_empty():
            return None
        # One integer identity per syntactic loop. A test on the induction
        # variable and a later read refer to the very same iteration.
        index = self.range_ids.setdefault(loop, len(self.range_ids))
        return values.intersect(sym(f"#range{index}"))

    def test_facts(self, test, env, facts, negative=False):
        """Only conjoin constraints required on the selected branch."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.test_facts(test.operand, env, facts, not negative)
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or if negative else ast.And):
            return set().union(*(self.test_facts(x, env, facts, negative) for x in test.values))
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            op = {ast.Eq: "=", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
                  ast.Gt: ">", ast.GtE: ">="}.get(type(test.ops[0]))
            if op:
                if negative:
                    op = {"=": "!=", "!=": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}[op]
                a = self.ev(test.left, env, facts, None, None)
                b = self.ev(test.comparators[0], env, facts, None, None)
                if a is not None and b is not None:
                    return {a.apply(relation(f"x {op} y")).intersect(b).params()}
        return set()

    # ---- expressions (refs=None: evaluate the value only, do not record references)
    def ev(self, n, env, facts, refs, via):
        E = lambda x: self.ev(x, env, facts, refs, via)
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool): return const(int(v))
            if isinstance(v, int): return const(v)
            return None
        if isinstance(n, ast.Name):
            return env.get(n.id)
        if isinstance(n, ast.BinOp):
            a, b = E(n.left), E(n.right)
            op = type(n.op)
            if op is ast.Add: return add(a, b)
            if op is ast.Sub: return sub(a, b)
            if op is ast.Mult: return mul(a, b)
            if op is ast.FloorDiv: return floordiv(a, b)
            if op is ast.Mod: return mod(a, b)
            return None
        if isinstance(n, ast.UnaryOp):
            a = E(n.operand)
            if isinstance(n.op, ast.USub): return neg(a)
            if isinstance(n.op, ast.UAdd): return a
            return None
        if isinstance(n, ast.IfExp):
            E(n.test)
            tf = facts | self.test_facts(n.test, env, facts)
            a = self.ev(n.body, env, tf, refs, via)
            ff = facts | self.test_facts(n.test, env, facts, negative=True)
            b = self.ev(n.orelse, env, ff, refs, via)
            return join(a, b)
        if isinstance(n, ast.Call):
            args = [E(a) for a in n.args]
            f = n.func
            if isinstance(f, ast.Name):
                if f.id == "int" and args: return args[0]
                if f.id == "min" and len(args) == 2: return extremum(*args, '<=')
                if f.id == "max" and len(args) == 2: return extremum(*args, '>=')
                k = getattr(n, "_inst", None)
                if k is not None:
                    return self.call(n, self.insts[k], args, facts, refs, via)
            return None
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.expr): E(c)
        return None

    def call(self, n, callee, args, facts, refs, via):
        if callee.kind == CONST:
            if refs is not None:
                refs.append(Ref(callee.key, None, n, via))
            if callee.type not in (I, B):
                return None
            value = sym(callee.cell.name)
            bounds = self.m.cfg.get("policy_bounds", {}).get(callee.cell.name)
            if bounds is not None:
                lo, hi = bounds
                value = value.intersect(isl.Set(f"{{ [x] : {lo} <= x <= {hi} }}"))
            return value
        if callee.kind == TIME:
            when = args[0] if args else None
            if refs is not None:
                if when is not None:
                    guarded = when
                    for guard in facts:
                        guarded = guarded.intersect_params(guard)
                    # Preserve a conservative obligation for dead branches
                    # until the corresponding expression is also eliminated.
                    if not guarded.is_empty():
                        when = guarded
                refs.append(Ref(callee.key, when, n, via))
            if callee.type not in (I, B):
                return None
            # Reading a phase records one dependency. Its value may refine
            # a later index, but its own reads belong to its scheduled body.
            args, refs, via = [when], None, None
        else:
            # A keyed helper executes in the caller's month.
            via = via or callee.key
        if callee.key in self.active:
            if refs is not None:
                self.recursive_keys.add(callee.key)
            return None

        key = (callee.key, tuple(args), facts, via, refs is not None)
        if key not in self.calls:
            found = [] if refs is not None else None
            env = dict(zip(callee.cell.params, args))
            returns = []
            self.active.add(callee.key)
            try:
                self.block(callee.fdef.body, env, facts, found, returns, via)
            finally:
                self.active.remove(callee.key)
            value = returns[0] if returns and callee.type in (I, B) else None
            for result in returns[1:]:
                value = join(value, result)
            records = dict.fromkeys((r.callee, r.when, r.node, r.via) for r in found or ())
            self.calls[key] = value, records
        value, records = self.calls[key]
        if refs is not None:
            refs.extend(Ref(*record) for record in records)
        return value
