# This library is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, version 3.

"""Schedule bounded scalar Cells from their ISL instance dependencies.

Branch domains bound each read. ISL orders all instances, then emits only
the new part of the dependency-closed prefix for a particular cache miss.
The original typed caches store the values between fills.
"""

import ast
import logging
from collections import defaultdict
from dataclasses import dataclass

import islpy as isl
import libcst as cst

from modelx_cython._isl import FiniteRelation, Program, ScheduleError as _Unsupported
from modelx_cython.config import TransSpec
from modelx_cython.consts import MX_RECEIVER, MX_SELF, VAR_PREF
from modelx_cython.loop_compiler.symbolic import COMPARISONS, IntegerAnalysis
from modelx_cython.typedefs import CY_BOOL_T, CY_FLOAT_T, CY_INT_T


_logger = logging.getLogger(__name__)
_SCALARS = {CY_BOOL_T, CY_FLOAT_T, CY_INT_T}


@dataclass(frozen=True)
class Loop:
    axis: str
    number: int
    locals: dict
    program: list

    @property
    def cursor(self):
        return f"_mx_loop_next_{self.number}"

    @property
    def fill(self):
        name = f"_mx_loop_fill_{self.number}"
        return name + "_" if name == self.axis else name


def _self_attr(expr, receiver):
    if (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
            and expr.value.id == receiver):
        return expr.attr
    return None


class _Reads(IntegerAnalysis):
    """Find relative reads in side-effect-free, scalar exported formulas."""

    def __init__(self, axis, bounds, candidates, refs, receiver=MX_SELF):
        super().__init__(bounds.get_space(), {})
        self.names[axis] = isl.Aff.var_on_domain(self.local, isl.dim_type.set, 0).to_pw_aff()
        self.axis = axis
        self.bounds = bounds
        self.candidates = candidates
        self.refs = refs
        self.receiver = receiver
        self.maps = {}
        self.locals = set()

    def affine(self, expr, locals_):
        # Keep the ordinary prefix proof on its original integer subset.
        # Check each intermediate over the full cache domain before reuse.
        if (isinstance(expr, (ast.Constant, ast.Name))
                or isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub))
                or isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub))):
            value = super().affine(expr, locals_)
            if value is not None:
                bounded = value.intersect_domain(self.bounds)
                if (bounded.min_val().ge(-2**63) and bounded.max_val().le(2**63 - 1)
                        and bounded.domain().is_equal(self.bounds)):
                    return value
        return None

    def split(self, test, domain, locals_):
        yes, no = super().split(test, domain, locals_)
        if not yes.is_disjoint(no) or not yes.union(no).is_equal(domain):
            raise _Unsupported("cannot prove the branch domain")
        return yes, no

    def index(self, name, expr, domain, locals_):
        if isinstance(expr, ast.IfExp):
            self.expression(expr.test, domain, locals_)
            yes, no = self.split(expr.test, domain, locals_)
            self.index(name, expr.body, yes, locals_)
            self.index(name, expr.orelse, no, locals_)
            return
        self.expression(expr, domain, locals_)
        if domain.is_empty():
            return
        index = self.affine(expr, locals_)
        if index is None:
            raise _Unsupported(f"{name} has a non-affine index")
        access = index.as_map().intersect_domain(domain)
        if not access.range().is_subset(self.bounds):
            raise _Unsupported(f"{name} can read outside its cache")
        self.maps[name] = self.maps[name].union(access) if name in self.maps else access

    def expression(self, expr, domain, locals_):
        if isinstance(expr, ast.Constant):
            if type(expr.value) in (bool, float) or (
                    type(expr.value) is int and abs(expr.value) < 2**31):
                return
        elif isinstance(expr, ast.Name) and (expr.id == self.axis or expr.id in locals_):
            return
        elif isinstance(expr, ast.Attribute) and _self_attr(expr, self.receiver) in self.refs:
            return
        elif isinstance(expr, ast.Call):
            name = _self_attr(expr.func, self.receiver)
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
        elif isinstance(expr, ast.Compare) and all(type(op) in COMPARISONS for op in expr.ops):
            self.expression(expr.left, domain, locals_)
            left = expr.left
            for op, right in zip(expr.ops, expr.comparators):
                self.expression(right, domain, locals_)
                if right is not expr.comparators[-1]:
                    # A later comparator is evaluated only after a match.
                    domain, _ = self.split(ast.Compare(left, [op], [right]), domain, locals_)
                left = right
            return
        elif isinstance(expr, ast.BoolOp):
            is_and = isinstance(expr.op, ast.And)
            for value in expr.values:
                self.expression(value, domain, locals_)
                if value is not expr.values[-1]:
                    yes, no = self.split(value, domain, locals_)
                    domain = yes if is_and else no
            return
        elif isinstance(expr, ast.IfExp):
            self.expression(expr.test, domain, locals_)
            yes, no = self.split(expr.test, domain, locals_)
            self.expression(expr.body, yes, locals_)
            self.expression(expr.orelse, no, locals_)
            return
        raise _Unsupported(f"unsupported {type(expr).__name__} at line {getattr(expr, 'lineno', '?')}")

    def block(self, statements, domain, locals_):
        locals_ = locals_.copy()
        for statement in statements:
            if isinstance(statement, ast.Return):
                self.expression(statement.value, domain, locals_)
                domain = isl.Set.empty(domain.get_space())
            elif (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                  and isinstance(statement.targets[0], ast.Name)):
                name = statement.targets[0].id
                if name in (self.axis, self.receiver):
                    raise _Unsupported(f"assignment to {name}")
                self.expression(statement.value, domain, locals_)
                locals_[name] = self.affine(statement.value, locals_)
                self.locals.add(name)
            elif isinstance(statement, ast.If):
                self.expression(statement.test, domain, locals_)
                yes, no = self.split(statement.test, domain, locals_)
                yes, after_yes = self.block(statement.body, yes, locals_)
                no, after_no = self.block(statement.orelse, no, locals_)
                if yes.is_empty() or no.is_empty():
                    locals_ = after_no if yes.is_empty() else after_yes
                else:
                    locals_ = {}
                    for key in after_yes.keys() & after_no.keys():
                        left, right = after_yes[key], after_no[key]
                        equal = left is not None and right is not None and left.plain_is_equal(right)
                        locals_[key] = left if equal else None
                domain = yes.union(no)
            elif not isinstance(statement, ast.Pass):
                raise _Unsupported(f"unsupported {type(statement).__name__} at line {statement.lineno}")
        return domain, locals_


def _components(reads):
    # Only groups with a recursive call need an alternative entry point.
    calls = [(name, dep) for name, deps in reads.items() for dep in deps]
    missing = {dep for _, dep in calls if dep not in reads}
    if missing:
        rejected = FiniteRelation([*reads, *missing], calls).reachable(missing, reverse=True)
        _logger.debug("Scalar loop excluded %s, unavailable dependencies %s", rejected, missing)
        reads = {key: deps for key, deps in reads.items() if key not in rejected}
        calls = [(a, b) for a, b in calls if a in reads]
    # Only inline the recurrence itself. Other producers are called through
    # their ordinary caches at the actual read, independently of siblings.
    for keys in FiniteRelation(reads, calls).groups():
        yield {key: {k: access for k, access in reads[key].items() if k in keys}
               for key in reads if key in keys}


def _schedule(reads, bounds, size, *, lazy=False):
    """Generate an incremental loop nest for the complete guarded dependence map."""
    ctx = bounds.get_ctx()
    ids = {key: f"S{i}" for i, key in enumerate(reads)}
    domain = isl.UnionSet("{}", ctx)
    deps = isl.UnionMap("{}", ctx)
    for reader, accesses in reads.items():
        domain = domain.add_set(bounds.set_tuple_name(ids[reader]))
        for source, access in accesses.items():
            edge = access.reverse().set_tuple_name(isl.dim_type.in_, ids[source])
            deps = deps.add_map(edge.set_tuple_name(isl.dim_type.out, ids[reader]))
    def request(limit):
        return isl.UnionSet("[start,stop] -> {" + "; ".join(
            f"{name}[i] : i < {limit}" for name in ids.values()) + "}", ctx).intersect(domain)

    context = isl.Set("[start,stop] -> { : 0 <= start < stop <= " + str(size) + " }", ctx)
    program = Program(domain, deps)
    requested = request("stop")
    if lazy:
        # Share the prefix cursor only when every possible root needs that
        # entire prefix. A stride, reset or reverse scan may leave holes.
        for name in ids.values():
            root = isl.UnionSet(f"[start,stop] -> {{ {name}[stop - 1] }}", ctx).intersect(domain)
            if not requested.intersect_params(context).is_subset(program.demand(root)):
                raise _Unsupported("a single read does not require this prefix")
    return program.lower(context=context, requested=requested,
                         completed=request("start"), names={v: k for k, v in ids.items()})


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
                continue
        if name in formulas:
            _logger.debug("%s.%s excluded from scalar loops, requires a single dense integer axis "
                          "with a traced cached formula, positional calls and no closures", cls.fqname, name)
    for axis, candidates in axes.items():
        size = cls.cells_arg_sizes[(axis,)][0]
        if not 0 < size < 2**31:
            _logger.debug("%s.%s excluded from scalar loops, invalid cache size %s", cls.fqname, axis, size)
            continue
        bounds = isl.Set("{ [i] : 0 <= i < " + str(size) + " }", isl.Context())
        reads = {}
        locals_ = {}
        for name, formula in formulas.items():
            if name not in candidates or formula.args.args[0].arg != MX_RECEIVER:
                continue
            analysis = _Reads(axis, bounds, candidates, refs, MX_RECEIVER)
            body = formula.body
            if (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body = body[1:]
            try:
                remaining, _ = analysis.block(body, bounds, {})
                if not remaining.is_empty():
                    raise _Unsupported("incomplete return coverage")
                reads[name] = analysis.maps
                locals_[name] = tuple(sorted(analysis.locals))
            except (_Unsupported, isl.Error) as error:
                _logger.debug("%s.%s excluded from scalar loops, %s", cls.fqname, name, error)
        for component in _components(reads):
            try:
                program = _schedule(component, bounds, size, lazy=True)
            except (_Unsupported, isl.Error) as error:
                _logger.debug("%s cannot schedule %s, %s", cls.fqname, tuple(component), error)
                continue
            _logger.debug("%s scheduled on 0 <= %s < %d, reads %s, program %s",
                          cls.fqname, axis, size, component, program)
            yield Loop(axis, first_number, {k: locals_[k] for k in component}, program)
            first_number += 1


def plan_loops(module):
    """Return proven loop plans grouped by their exported space class."""
    if not module.spec.scalar_loops:
        _logger.debug("%s scalar loops disabled by spec", module.fqname)
        return {}
    by_class = {}
    number = 0
    for name, formulas in module.ordinary_formulas.items():
        loops = tuple(_class_loops(module.classes[name], formulas, number))
        if loops:
            by_class[name] = loops
            number += len(loops)
    return by_class


class StepBody(cst.CSTTransformer):
    """Inline a formula into one phase of the generated loop."""

    def __init__(self, loop, destination, names):
        self.loop = loop
        self.destination = destination
        self.names = names

    def leave_Name(self, original_node, updated_node):
        if original_node.value in self.names:
            return updated_node.with_changes(value=self.names[original_node.value])
        return updated_node

    def leave_Attribute(self, original_node, updated_node):
        return updated_node.with_changes(attr=original_node.attr)

    def leave_Call(self, original_node, updated_node):
        target = updated_node.func
        if (isinstance(target, cst.Attribute) and isinstance(target.value, cst.Name)
                and target.value.value == MX_RECEIVER and target.attr.value in self.loop.locals):
            name = target.attr.value
            index = updated_node.args[0].value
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
