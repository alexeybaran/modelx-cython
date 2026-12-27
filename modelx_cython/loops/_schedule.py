"""Verify affine demand, source order and scratch lifetimes with ISL."""

from dataclasses import dataclass, replace
from operator import add, sub

import islpy as isl

from ._ir import Expr, Guard, Stmt, Storage, Unsupported


_COMPARE = {"==": "=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}


def _region(cell, predicate):
    return isl.Set(f"{{ c{cell}[t] : {predicate} }}")


def _interval(cell, start, stop):
    return _region(cell, f"{start} <= t < {stop}")


def _affine(value, variable=("param", (0,))):
    if value.type != "i64":
        return None
    if value.tag == "const":
        return 0, value.args[0]
    if (value.tag, value.args) == variable:
        return 1, 0
    if value.tag != "op":
        return None
    op, *operands = value.args
    terms = tuple(_affine(operand, variable) for operand in operands)
    if any(term is None for term in terms):
        return None
    if len(terms) == 1 and op == "-":
        a, b = terms[0]
        return -a, -b
    if len(terms) != 2 or op not in ("+", "-", "*"):
        return None
    (a, b), (c, d) = terms
    if op == "*":
        return None if a and c else (a * d + b * c, b * d)
    apply = add if op == "+" else sub
    return apply(a, c), apply(b, d)


def _predicate(value, variable=("param", (0,))):
    if value.tag == "const" and value.type == "bool":
        return "1 = 1" if value.args[0] else "1 = 0"
    if value.tag != "op":
        return None
    op, *operands = value.args
    if op in ("and", "or", "not"):
        terms = tuple(_predicate(operand, variable) for operand in operands)
        if any(term is None for term in terms):
            return None
        if op == "not":
            return f"not ({terms[0]})"
        return f" {op} ".join(f"({term})" for term in terms)
    if op in _COMPARE:
        terms = tuple(_affine(operand, variable) for operand in operands)
        if any(term is None for term in terms):
            return None
        (a, b), (c, d) = terms
        return f"{a}t + ({b}) {_COMPARE[op]} {c}t + ({d})"
    return None


def _extents(region):
    if region.is_empty():
        return 0, 0
    return region.dim_min_val(0).to_python(), region.dim_max_val(0).to_python() + 1


@dataclass(frozen=True)
class _Path:
    active: isl.Set
    uncertain: isl.Set

    def restrict(self, active):
        return _Path(active, self.uncertain.intersect(active))

    def split(self, cell, test):
        cond = _predicate(test)
        if cond is None:
            uncertain = _Path(self.active, self.active)
            return uncertain, uncertain
        truth = _region(cell, cond)
        return self.restrict(self.active.intersect(truth)), self.restrict(self.active.subtract(truth))

    def merge(self, yes, no):
        return _Path(yes.active.union(no.active), yes.uncertain.union(no.uncertain))


@dataclass(frozen=True)
class _Visit:
    expr: Expr
    path: _Path


class _Effects:
    """Record evaluation events in source order without executing expressions."""

    def __init__(self, cell, scope):
        self.cell = cell
        self.events = []
        self.block(cell.body, _Path(scope, scope.subtract(scope)))

    def expression(self, expr, path):
        tag, args = expr.tag, expr.args
        if tag in ("cur", "hist", "index"):
            for index in args[1]:
                self.expression(index, path)
            self.events.append(_Visit(expr, path))
        elif tag == "select":
            test, yes, no = args
            self.expression(test, path)
            on_true, on_false = path.split(self.cell.id, test)
            self.expression(yes, on_true)
            self.expression(no, on_false)
        elif tag == "op":
            op, *values = args
            for value in values:
                self.expression(value, path)
                if op in ("and", "or"):
                    yes, no = path.split(self.cell.id, value)
                    path = yes if op == "and" else no
            if op == "/" or expr.type == "i64" and op in ("*", "+", "-"):
                self.events.append(_Visit(expr, path))

    def block(self, body, path):
        for stmt in body:
            if path.active.is_empty():
                break
            if stmt.tag == "return":
                self.expression(stmt.args[0], path)
                return path.restrict(path.active.subtract(path.active))
            if stmt.tag == "let":
                self.expression(stmt.args[1], path)
            elif stmt.tag == "if":
                test, yes, no = stmt.args
                self.expression(test, path)
                on_true, on_false = path.split(self.cell.id, test)
                path = path.merge(self.block(yes, on_true), self.block(no, on_false))
            else:
                raise ValueError(f"Unexpected indexed statement {stmt.tag}")
        return path


@dataclass(frozen=True)
class _Edge:
    producer: int
    consumer: int
    delta: int
    visit: _Visit
    relation: isl.Map


def _edges(effects, fail):
    edges = []
    for cell, body in effects.items():
        for visit in body.events:
            expr, path = visit.expr, visit.path
            if expr.tag not in ("cur", "hist") or path.active.is_empty():
                continue
            producer, (index,) = expr.args
            if producer not in effects:
                fail("unsupported_cell_axes", expr.site)
            affine = _affine(index)
            if affine is None or affine[0] != 1 or abs(affine[1]) > 1:
                fail("nonunit_cell_shift", expr.site)
            delta = affine[1]
            relation = isl.Map(f"{{ c{producer}[p] -> c{cell}[t] : p = t + ({delta}) }}")
            edges.append(_Edge(producer, cell, delta, visit, relation.intersect_range(path.active)))
    return edges


def _witness(relation):
    sample = relation.wrap().sample_point()
    return tuple(sample.get_coordinate_val(isl.dim_type.set, n).to_python() for n in (0, 1))


def _order_and_regions(cells, limits, root_read, bounds, fail):
    production = {i: _interval(i, 0, size) for i, size in enumerate(limits, 1)}
    effects = {i: _Effects(cells[i], area) for i, area in production.items()}
    edges = _edges(effects, fail)
    relation = isl.UnionMap("{ }")
    for edge in edges:
        relation = relation.union(edge.relation.to_union_map())
    root_cell = root_read.args[0]
    start, stop, step = bounds
    low, high = (start, max(start, stop)) if step == 1 else (stop + 1, max(stop + 1, start + 1))
    seeds = _interval(root_cell, low, high)
    if not seeds.is_subset(production[root_cell]):
        witness = seeds.subtract(production[root_cell]).sample_point()
        fail("root_outside_cell_bounds", root_read.site, (witness.get_coordinate_val(isl.dim_type.set, 0).to_python(),))
    closure, exact = relation.transitive_closure()
    if not exact:
        fail("inexact_demand", root_read.site)
    ancestry = closure.reverse().intersect_domain(seeds.to_union_set()).union(seeds.identity().to_union_map())
    wanted = ancestry.range()
    domains = {i: wanted.extract_set(area.get_space()) for i, area in production.items()}
    active = []
    for edge in edges:
        uses = edge.relation.intersect_range(domains[edge.consumer])
        if uses.is_empty():
            continue
        # Check both endpoints before restricting the producer side, so a
        # missing producer cannot disappear from the proof.
        inside = uses.intersect_domain(production[edge.producer]).intersect_range(production[edge.consumer])
        if not inside.is_equal(uses):
            fail("edge_outside_cell_bounds", edge.visit.expr.site, _witness(uses.subtract(inside)))
        if not uses.range().is_disjoint(edge.visit.path.uncertain):
            fail("conditional_cell_demand", edge.visit.expr.site, _witness(uses))
        active.append((edge, uses))
    for cell, domain in domains.items():
        if not domain.is_equal(_interval(cell, *_extents(domain))):
            fail("noninterval_cell_demand", cells[cell].site)
    return effects, active, domains, ancestry.reverse(), (low, high)


def _request_order(first_read, domains, bounds, span, direction, fail, read):
    """Choose offsets for phases first needed at a shifted root read."""
    _, _, step = bounds
    low, high = span
    starts = [_extents(d)[0] for d in domains.values() if not d.is_empty()]
    stops = [_extents(d)[1] for d in domains.values() if not d.is_empty()]
    origin = -min(starts, default=0) if direction == 1 else max(stops, default=1) - 1
    offsets = {}
    same_order = step == direction and low < high
    for cell, domain in domains.items():
        if domain.is_empty():
            offsets[cell] = 0
            continue
        # For matching sweeps, first demand is an affine function of rank
        # clamped to the first requested point. This allows B(t-1) -> A(t),
        # where B(t-1) is first needed only at time t of the reduction.
        if same_order:
            pairs = first_read.intersect_domain(domain.to_union_set()).as_map().wrap().flatten()
            diff_map = isl.Map(f"{{ [t, q] -> [d] : d = q - {step}t }}")
            offset = pairs.apply(diff_map).dim_min_val(0).to_python()
            if offset < 0:
                fail("nonmonotone_request", read.site)
        else:
            offset = 0
        offsets[cell] = offset
    return origin, offsets


def _schedule_order(edges, domains, offsets, direction, fail):
    """Order phases sharing a time coordinate, keeping positive-lag arcs."""
    phases = {cell: set() for cell in domains}
    for edge, relation in edges:
        earlier = direction * edge.delta + offsets[edge.producer] - offsets[edge.consumer]
        if earlier > 0:
            fail("nonmonotone_recurrence", edge.visit.expr.site, _witness(relation))
        if earlier == 0:
            phases[edge.consumer].add(edge.producer)
    order = []
    while phases:
        ready = tuple(cell for cell, parents in phases.items() if not parents)
        if not ready:
            cycle, relation = next((e, r) for e, r in edges if e.producer in phases and e.consumer in phases)
            fail("cyclic_schedule", cycle.visit.expr.site, _witness(relation))
        order.extend(ready)
        phases = {cell: parents.difference(ready) for cell, parents in phases.items() if cell not in ready}
    return order


def _actual_schedule(control, request_span, request_step):
    """Decode the emitted control back to ISL, without using phase offsets."""
    schedule = isl.UnionMap("{ }")
    if not control:
        return schedule, schedule
    outer, = control
    iterator, initial, stop, step, block = outer.args
    if (outer.tag != "range" or initial.tag != "param" or initial.args != (1,)
            or step.tag != "const" or step.args != (1,)):
        raise ValueError("Invalid outer control range")
    scale, bias = _affine(stop)
    lo, hi = request_span
    end = max(scale * lo + bias, scale * (hi - 1) + bias)
    variable = ("local", (iterator,))
    for phase, branch in enumerate(block):
        condition, (call,), other = branch.args
        cell, (index,) = call.args
        if branch.tag != "if" or other or call.tag != "call":
            raise ValueError("Invalid phase control")
        predicate = _predicate(condition, variable)
        a, b = _affine(index, variable)
        times = isl.Map(f"{{ c{cell}[k] -> [t, p] : 0 <= t < {end} and p = {phase} "
                        f"and k = {a}t + ({b}) and ({predicate}) }}")
        schedule = schedule.union(times.to_union_map())
    low, high = (lo, hi - 1) if request_step == 1 else (1 - hi, -lo)
    triggered = schedule.apply_range(isl.UnionMap(
        f"{{ [t, p] -> [q] : {low} <= q <= {high} and t < {scale * request_step}q + ({bias}) }}"
    )).lexmin()
    return schedule, triggered


def _verify_schedule(control, edges, domains, span, request_step, first_read, fail, site):
    schedule, triggered = _actual_schedule(control, span, request_step)
    domain = isl.UnionSet("{ }")
    for points in domains.values():
        domain = domain.union(points.to_union_set())
    if not schedule.domain().is_equal(domain) or not schedule.is_single_valued() or not schedule.is_injective():
        fail("nonunique_schedule", site)
    if not triggered.is_equal(first_read):
        fail("unproven_request_schedule", site)
    times = schedule.range().universe()
    earlier = times.lex_lt_union_set(times)
    for edge, relation in edges:
        use = relation.to_union_map().apply_domain(schedule).apply_range(schedule)
        if not use.is_subset(earlier):
            fail("nonforward_schedule", edge.visit.expr.site, _witness(relation))


def _endpoints(expr, active):
    affine = _affine(expr)
    if affine is None:
        return None
    a, b = affine
    lo, hi = _extents(active)
    return tuple(sorted((a * lo + b, a * (hi - 1) + b)))


def _check_effects(effects, domains, fail):
    lengths = {}
    for cell, body in effects.items():
        domain = domains[cell]
        previous = domain.subtract(domain)
        for visit in body.events:
            expr = visit.expr
            active = visit.path.active.intersect(domain)
            if active.is_empty():
                continue
            if expr.tag == "op" and expr.type == "i64":
                interval = _endpoints(expr, active)
                if interval is None or not -(2 ** 63) <= interval[0] <= interval[1] < 2 ** 63:
                    fail("unproven_integer_range", expr.site)
                continue
            if expr.tag == "index":
                input_id, (index,) = expr.args
                interval = _endpoints(index, active)
                if interval is None:
                    fail("unproven_array_index", expr.site)
                if interval[0] < 0 or interval[1] >= 2 ** 31:
                    fail("array_index_outside_bounds", expr.site)
                lengths[input_id] = max(lengths.get(input_id, 0), interval[1] + 1)
            if expr.tag in ("cur", "hist") and not active.is_disjoint(previous):
                fail("observable_prefix_before_dependency", expr.site)
            previous = previous.union(active)
    return lengths


def _capacity(producer, offsets, edges, direction, root_cell, root_slots, bounds):
    start, stop = bounds
    if start == stop:
        return Storage("history", 0)
    slots = root_slots if producer == root_cell else 1
    for edge, _ in edges:
        if edge.producer == producer:
            lag = offsets[edge.consumer] - offsets[producer] - direction * edge.delta
            slots = max(slots, lag + 1)
    return Storage("history", min(stop - start, slots))


def _control(site, span, direction, origin, offsets, phases, domains):
    if span[0] == span[1]:
        return ()

    def const(n):
        return Expr("const", "i64", (n,), site)

    def op(name, a, b, dtype="i64"):
        return Expr("op", dtype, (name, a, b), site)

    iterator = "position"
    position = Expr("local", "i64", (iterator,), site)
    cursor = Expr("param", "i64", (1,), site)
    request = Expr("param", "i64", (0,), site)
    stop = op("+", request, const(origin + 1)) if direction == 1 else op("-", const(origin + 1), request)
    phases_body = []
    for cell in phases:
        lo, hi = _extents(domains[cell])
        if lo == hi:
            continue
        offset = offsets[cell]
        if direction == 1:
            shift = origin + offset
            logical = position if shift == 0 else op("-", position, const(shift))
        else:
            logical = op("-", const(origin + offset), position)
        lower = op("<=", const(lo), logical, "bool")
        upper = op("<", logical, const(hi), "bool")
        test = Expr("op", "bool", ("and", lower, upper), site)
        phases_body.append(Stmt("if", (test, (Stmt("call", (cell, (logical,)), site),), ()), site))
    return (Stmt("range", (iterator, cursor, stop, const(1), tuple(phases_body)), site),)


def lower(cells, limits, root_read, bounds, target):
    def fail(reason, site, key=()):
        raise Unsupported(reason, target, key, site)

    effects, edges, domains, ancestry, span = _order_and_regions(cells, limits, root_read, bounds, fail)
    lengths = _check_effects(effects, domains, fail)
    shifts = {e.delta for e, _ in edges if e.delta}
    if len(shifts) > 1:
        fail("mixed_recurrence_directions", root_read.site)
    direction = -next(iter(shifts)) if shifts else bounds[2]
    request = isl.UnionMap(f"{{ c{root_read.args[0]}[t] -> [q] : q = {bounds[2]}t }}")
    first_read = ancestry.apply_range(request).lexmin()
    origin, offsets = _request_order(first_read, domains, bounds, span, direction, fail, root_read)
    phases = _schedule_order(edges, domains, offsets, direction, fail)
    control = _control(root_read.site, span, direction, origin, offsets, phases, domains)
    _verify_schedule(control, edges, domains, span, bounds[2], first_read, fail, root_read.site)
    intervals = {cell: _extents(domain) for cell, domain in domains.items()}
    root_cell = root_read.args[0]
    root_slots = 1 if bounds[2] == direction else span[1] - span[0]
    storage = tuple(replace(
        cell, storage=_capacity(cell.id, offsets, edges, direction, root_cell, root_slots, intervals[cell.id]),
    ) for cell in cells[1:])
    guards = tuple(Guard("domain", (cell, lo, hi), cells[cell].site) for cell, (lo, hi) in intervals.items())
    if span[0] < span[1]:
        last = span[1] - 1 if direction == 1 else span[0]
        guards += (Guard("frontier", (last,), root_read.site),)
    return (cells[0],) + storage, control, guards, lengths
