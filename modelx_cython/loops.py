# This library is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, version 3.

"""Schedule scalar Cells at fixed offsets on an integer axis.

The delay and same-tick order follow lifelib's PoC 7 monthly scheduler
(04ed423a, looptool/schedule.py). This pass works on exported methods and
uses their existing typed caches as history. It proves each indexed read
against the cache bounds in the branches where the read can execute.
"""

import ast
import operator
from collections import defaultdict
from dataclasses import dataclass

import libcst as cst

from modelx_cython.config import TransSpec
from modelx_cython.consts import MX_SELF, VAR_PREF
from modelx_cython.typedefs import CY_BOOL_T, CY_FLOAT_T, CY_INT_T


_SCALARS = {CY_BOOL_T, CY_FLOAT_T, CY_INT_T}
MAX_SPLIT_PHASES = 120
_COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


@dataclass(frozen=True)
class Loop:
    axis: str
    size: int
    number: int
    delays: dict
    local_history: dict
    locals: dict

    @property
    def cursor(self):
        return f"_mx_loop_next_{self.number}"

    @property
    def fill(self):
        name = f"_mx_loop_fill_{self.number}"
        return name + "_" if name == self.axis else name


class _Unsupported(Exception):
    pass


def _integer(expr):
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        value = _integer(expr.operand)
        if value is not None:
            return -value if isinstance(expr.op, ast.USub) else value
    return None


def _offset(expr, axis, locals_):
    if isinstance(expr, ast.Name):
        return 0 if expr.id == axis else locals_.get(expr.id)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        base = _offset(expr.left, axis, locals_)
        shift = _integer(expr.right)
        if base is not None and shift is not None:
            return base + shift if isinstance(expr.op, ast.Add) else base - shift
    return None


def _clip(domain, low, high):
    low, high = max(domain[0], low), min(domain[1], high)
    return (low, high) if low <= high else None


def _union(left, right):
    if left is None or right is None:
        return left if right is None else right
    return min(left[0], right[0]), max(left[1], right[1])


def _split(test, domain, axis, locals_):
    """Return conservative axis ranges for a true and a false test."""
    if domain is None:
        return None, None
    if isinstance(test, ast.Constant):
        return (domain, None) if test.value else (None, domain)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        yes, no = _split(test.operand, domain, axis, locals_)
        return no, yes
    if isinstance(test, ast.BoolOp):
        is_and = isinstance(test.op, ast.And)
        continuing, finished = domain, None
        for value in test.values:
            yes, no = _split(value, continuing, axis, locals_)
            continuing, stopped = (yes, no) if is_and else (no, yes)
            finished = _union(finished, stopped)
        return (continuing, finished) if is_and else (finished, continuing)
    if isinstance(test, ast.Compare):
        left, yes, no = test.left, domain, None
        for op, right in zip(test.ops, test.comparators):
            if yes is None:
                break
            yes, failed = _compare(left, op, right, yes, axis, locals_)
            no = _union(no, failed)
            left = right
        return yes, no
    return domain, domain


def _compare(left, op, right, domain, axis, locals_):
    compare = _COMPARISONS[type(op)]
    bound = _integer(right)
    literal = _integer(left)
    if literal is not None and bound is not None:
        return (domain, None) if compare(literal, bound) else (None, domain)
    offset = _offset(left, axis, locals_)
    reversed_operands = False
    if literal is not None:
        offset, bound = _offset(right, axis, locals_), literal
        reversed_operands = True
    if bound is None or offset is None:
        return domain, domain
    bound -= offset
    # The predicate is constant between the two boundaries around bound.
    lo, hi = domain
    yes = no = None
    for start, end in ((lo, bound - 1), (bound, bound), (bound + 1, hi)):
        piece = _clip(domain, start, end)
        if piece is not None:
            succeeds = compare(bound, piece[0]) if reversed_operands else compare(piece[0], bound)
            if succeeds:
                yes = _union(yes, piece)
            else:
                no = _union(no, piece)
    return yes, no


def _self_attr(expr):
    if (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
            and expr.value.id == MX_SELF):
        return expr.attr
    return None


class _Reads:
    """Find relative reads in side-effect-free, scalar exported formulas."""

    def __init__(self, axis, size, candidates, refs):
        self.axis = axis
        self.size = size
        self.candidates = candidates
        self.refs = refs
        self.offsets = defaultdict(set)
        self.locals = set()

    def index(self, name, expr, domain, locals_):
        if isinstance(expr, ast.IfExp):
            self.expression(expr.test, domain, locals_)
            yes, no = _split(expr.test, domain, self.axis, locals_)
            self.index(name, expr.body, yes, locals_)
            self.index(name, expr.orelse, no, locals_)
            return
        self.expression(expr, domain, locals_)
        offset = _offset(expr, self.axis, locals_)
        if offset is None or abs(offset) >= 2**31:
            raise _Unsupported
        if domain is not None:
            if not (0 <= domain[0] + offset <= domain[1] + offset < self.size):
                raise _Unsupported
            self.offsets[name].add(offset)

    def expression(self, expr, domain, locals_):
        if isinstance(expr, ast.Constant):
            if type(expr.value) in (bool, float) or (
                    type(expr.value) is int and abs(expr.value) < 2**31):
                return
        elif isinstance(expr, ast.Name) and (expr.id == self.axis or expr.id in locals_):
            return
        elif isinstance(expr, ast.Attribute) and _self_attr(expr) in self.refs:
            return
        elif isinstance(expr, ast.Call):
            name = _self_attr(expr.func)
            if name in self.candidates and len(expr.args) == 1 and not expr.keywords:
                self.index(name, expr.args[0], domain, locals_)
                return
        elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.Not, ast.UAdd, ast.USub)):
            self.expression(expr.operand, domain, locals_)
            return
        elif isinstance(expr, ast.BinOp):
            if isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)) or (
                    isinstance(expr.op, ast.Div) and isinstance(expr.right, ast.Constant)
                    and type(expr.right.value) in (int, float) and expr.right.value != 0):
                self.expression(expr.left, domain, locals_)
                self.expression(expr.right, domain, locals_)
                return
        elif isinstance(expr, ast.Compare) and all(type(op) in _COMPARISONS for op in expr.ops):
            for operand in (expr.left, *expr.comparators):
                self.expression(operand, domain, locals_)
            return
        elif isinstance(expr, ast.BoolOp):
            is_and = isinstance(expr.op, ast.And)
            for value in expr.values:
                self.expression(value, domain, locals_)
                yes, no = _split(value, domain, self.axis, locals_)
                domain = yes if is_and else no
            return
        elif isinstance(expr, ast.IfExp):
            self.expression(expr.test, domain, locals_)
            yes, no = _split(expr.test, domain, self.axis, locals_)
            self.expression(expr.body, yes, locals_)
            self.expression(expr.orelse, no, locals_)
            return
        raise _Unsupported

    def block(self, statements, domain, locals_):
        locals_ = locals_.copy()
        for statement in statements:
            if isinstance(statement, ast.Return):
                self.expression(statement.value, domain, locals_)
                domain = None
            elif (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                  and isinstance(statement.targets[0], ast.Name)):
                name = statement.targets[0].id
                if name in (self.axis, MX_SELF):
                    raise _Unsupported
                self.expression(statement.value, domain, locals_)
                locals_[name] = _offset(statement.value, self.axis, locals_)
                self.locals.add(name)
            elif isinstance(statement, ast.If):
                self.expression(statement.test, domain, locals_)
                yes, no = _split(statement.test, domain, self.axis, locals_)
                yes, after_yes = self.block(statement.body, yes, locals_)
                no, after_no = self.block(statement.orelse, no, locals_)
                if yes is None or no is None:
                    locals_ = after_no if yes is None else after_yes
                else:
                    locals_ = {name: after_yes[name] if after_yes[name] == after_no[name] else None
                               for name in after_yes.keys() & after_no.keys()}
                domain = _union(yes, no)
            elif not isinstance(statement, ast.Pass):
                raise _Unsupported
        return domain, locals_


def _order(dependencies):
    """Order producers before consumers and reject a cycle."""
    remaining = {name: set(deps) for name, deps in dependencies.items()}
    order = []
    while remaining:
        ready = [name for name, deps in remaining.items() if not deps]
        if not ready:
            return None
        order.extend(ready)
        for name in ready:
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return order


def _retime(reads):
    delays = dict.fromkeys(reads, 0)
    for _ in delays:
        changed = False
        for reader, producers in reads.items():
            for producer, offsets in producers.items():
                needed = delays[producer] + max(offsets)
                if delays[reader] < needed:
                    delays[reader] = needed
                    changed = True
        if not changed:
            break
    else:
        return None  # a cycle of positive total offset
    same_tick = {
        reader: {producer for producer, offsets in producers.items()
                 if delays[reader] == delays[producer] + max(offsets)}
        for reader, producers in reads.items()
    }
    order = _order(same_tick)
    if order is not None:
        return {name: delays[name] for name in order}
    return None


def _components(reads):
    neighbors = {name: set(producers) for name, producers in reads.items()}
    for reader, producers in reads.items():
        for producer in producers:
            neighbors[producer].add(reader)
    remaining = set(reads)
    for first in reads:
        if first not in remaining:
            continue
        component = {first}
        pending = [first]
        while pending:
            added = neighbors[pending.pop()] - component
            component.update(added)
            pending.extend(added)
        remaining.difference_update(component)
        group = {name: producers for name, producers in reads.items() if name in component}
        if _order(group) is None:
            yield group


def _class_loops(cls, formulas, first_number):
    axis_spec = cls.module.spec.get_spec(cls.fqname).get(TransSpec.LOOP_AXIS)
    refs = {name for name, ref in cls.refs.items()
            if ref.get_type_expr(c_style=True) in _SCALARS} if axis_spec else set()
    axes = defaultdict(set)
    for name, cells in cls.cells.items():
        if (len(cells.params) == 1 and cells.has_formula_def and cells.has_typeinfo()
                and not (cells.called_with_kwargs or cells.body_has_closure
                         or cells.formula_is_generator)
                and cells.is_arrayable() and cells.get_argtype_expr(cells.params[0], c_style=True) == CY_INT_T):
            axis = cells.params[0]
            if axis_spec is None or axis == axis_spec:
                axes[axis].add(name)
    for axis, candidates in axes.items():
        size = cls.cells_arg_sizes[(axis,)][0]
        reads = {}
        locals_ = {}
        for name, formula in formulas.items():
            if name not in candidates:
                continue
            analysis = _Reads(axis, size, candidates, refs)
            body = formula.body
            if (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body = body[1:]
            try:
                remaining, _ = analysis.block(body, (0, size - 1), {})
                if remaining is None:
                    reads[name] = dict(analysis.offsets)
                    locals_[name] = tuple(sorted(analysis.locals))
            except _Unsupported:
                continue
        while True:
            supported = {name: deps for name, deps in reads.items() if deps.keys() <= reads.keys()}
            if len(supported) == len(reads):
                break
            reads = supported
        for component in _components(reads):
            delays = _retime(component)
            if delays is not None:
                # The smallest history rings in the reference fit in a
                # handful of typed locals. Longer reads use the C caches.
                history = defaultdict(int)
                for reader, producers in component.items():
                    for producer, offsets in producers.items():
                        for offset in offsets:
                            age = delays[reader] - delays[producer] - offset
                            if 0 < age < 4:
                                history[producer] = max(history[producer], age)
                yield Loop(axis, size, first_number, delays, dict(history),
                           {name: locals_[name] for name in delays})
                first_number += 1


def plan_loops(module):
    """Return proven loop plans grouped by their exported space class."""
    by_class = {}
    number = 0
    for name, formulas in module.cell_formulas.items():
        loops = tuple(_class_loops(module.classes[name], formulas, number))
        if loops:
            by_class[name] = loops
            number += len(loops)
    return by_class


class StepBody(cst.CSTTransformer):
    """Inline a formula into one phase of the generated loop."""

    def __init__(self, module, loop, cell, destination, names, previous=()):
        self.module = module
        self.loop = loop
        self.cell = cell
        self.destination = destination
        self.names = names
        self.previous = previous

    def leave_Name(self, original_node, updated_node):
        if original_node.value in self.names:
            return updated_node.with_changes(value=self.names[original_node.value])
        return updated_node

    def leave_Attribute(self, original_node, updated_node):
        return updated_node.with_changes(attr=original_node.attr)

    def leave_Call(self, original_node, updated_node):
        target = updated_node.func
        if (isinstance(target, cst.Attribute) and isinstance(target.value, cst.Name)
                and target.value.value == MX_SELF and target.attr.value in self.loop.delays):
            name = target.attr.value
            index = updated_node.args[0].value
            if name in self.previous:
                source = self.module.code_for_node(original_node.args[0].value)
                expr = ast.parse(f"(\n{source}\n)", mode="eval").body
                offset = _offset(expr, self.loop.axis, {})
                if offset is not None:
                    age = self.loop.delays[self.cell] - self.loop.delays[name] - offset
                    if 0 < age <= len(self.previous[name]):
                        return cst.Name(self.previous[name][age - 1],
                                        lpar=updated_node.lpar, rpar=updated_node.rpar)
            return cst.Subscript(
                value=target.with_changes(attr=cst.Name(VAR_PREF + name)),
                slice=(cst.SubscriptElement(cst.Index(index)),),
                lpar=updated_node.lpar, rpar=updated_node.rpar,
            )
        return updated_node

    def leave_Return(self, original_node, updated_node):
        # A phase is a one-shot loop, so an early return still ends just
        # this formula. Cython types the assignment using its cache field.
        return cst.FlattenSentinel((cst.Assign(
            targets=(cst.AssignTarget(self.destination),),
            value=updated_node.value,
        ), cst.Break()))
