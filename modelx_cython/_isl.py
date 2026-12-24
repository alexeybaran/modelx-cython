# SPDX-License-Identifier: LGPL-3.0-only
"""Shared integer iteration domains, producer -> consumer edges and schedules.

The isolated planner and the compiler use this same implementation.
"""

from dataclasses import dataclass

import islpy as isl

from modelx_cython.consts import GLOBAL_PREF
from modelx_cython._isl_control import verify_control


def _walk(node):
    if isinstance(node, dict):
        yield node
        for item in node.values():
            yield from _walk(item)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


class ScheduleError(ValueError):
    """The proposed schedule does not implement the supplied dependences."""


class FiniteRelation:
    """ISL relation between named statements, independent of their time axes.

    Used for compatibility groups, source slicing and diagnostics only. A
    name cycle says nothing about legality of the instance schedule. All
    names, including specialization keys, stay outside the ISL parser.
    """

    def __init__(self, keys, pairs):
        self.ids = {key: f"v{i}" for i, key in enumerate(dict.fromkeys(keys))}
        self.keys = {v: k for k, v in self.ids.items()}
        try:
            edges = {f"{self.ids[a]}[] -> {self.ids[b]}[]" for a, b in pairs}
        except KeyError as exc:
            raise ScheduleError(f"Unknown statement {exc}") from exc
        self.edges = isl.UnionMap("{ " + "; ".join(sorted(edges)) + " }")
        self._closure = None

    def _points(self, keys):
        return isl.UnionSet("{ " + "; ".join(self.ids[k] + "[]" for k in keys) + " }")

    def _decode(self, points):
        result = set()
        points.foreach_set(lambda s: result.add(self.keys[s.get_tuple_name()]))
        return result

    @property
    def closure(self):
        if self._closure is None:
            closure, exact = self.edges.transitive_closure()
            if not exact:
                raise ScheduleError("Inexact finite dependency closure")
            self._closure = closure
        return self._closure

    def reachable(self, seeds, *, reverse=False):
        """Image including seeds. Avoid all-pairs closure for a single query."""
        start = self._points(seeds)
        if self._closure is not None:
            edges = self.closure.reverse() if reverse else self.closure
            return self._decode(start.union(start.apply(edges)))
        return self._decode(self._grow(start, self.edges.reverse() if reverse else self.edges))

    @staticmethod
    def _grow(points, edges):
        frontier = points
        while not frontier.is_empty():
            frontier = frontier.apply(edges).subtract(points)
            points = points.union(frontier)
        return points

    def cyclic(self):
        """Positive-length diagonal, including direct self references."""
        return self._decode(self.closure.intersect(self.edges.domain().identity()).domain())

    def components(self):
        """Weak components including isolated statements, without all-pairs closure."""
        links = self.edges.union(self.edges.reverse())
        remaining = set(self.ids)
        for key in self.ids:
            if key in remaining:
                group = self._decode(self._grow(self._points([key]), links))
                remaining.difference_update(group)
                yield group

    def groups(self, *, weak=False):
        """Yield cyclic groups in input order, optionally with connected siblings."""
        live = self.cyclic()
        if not live:
            return
        links = (self.edges.union(self.edges.reverse()) if weak else
                 self.closure.intersect(self.closure.reverse()))
        for key in self.ids:
            if key in live:
                start = self._points([key])
                group = self._decode(self._grow(start, links) if weak else start.apply(links))
                live.difference_update(group)
                yield group

    def path(self, starts, end):
        """Shortest nonempty path for a diagnostic, including a cycle witness."""
        layers = [self._points(starts)]
        seen = layers[0]
        target = self._points([end])
        while not layers[-1].is_empty():
            image = layers[-1].apply(self.edges)
            if not image.is_disjoint(target):
                path = [end]
                for layer in reversed(layers):
                    sources = self._decode(layer.intersect(target.apply(self.edges.reverse())))
                    path.append(min(sources, key=self.ids.get))
                    target = self._points([path[-1]])
                return path[::-1]
            layers.append(image.subtract(seen))
            seen = seen.union(image)
        return None


@dataclass(frozen=True)
class Program:
    domain: isl.UnionSet
    dependencies: isl.UnionMap

    def __post_init__(self):
        edges = self.dependencies
        if not (edges.domain().is_subset(self.domain) and edges.range().is_subset(self.domain)):
            raise ScheduleError("Dependency outside the iteration domain")

    def check(self, order):
        """Check every edge, including reflexive ones ISL may discard."""
        if not order.domain().is_equal(self.domain) or not order.is_single_valued():
            raise ScheduleError("Expected one timestamp for every instance")
        times = order.range().universe()
        edges = self.dependencies.apply_domain(order).apply_range(order)
        if not edges.is_subset(times.lex_lt_union_set(times)):
            raise ScheduleError("Dependency is not strictly forward in schedule time")
        return order

    def schedule(self, *, proximity=True):
        constraints = isl.ScheduleConstraints.on_domain(self.domain).set_validity(self.dependencies)
        if proximity:
            constraints = constraints.set_proximity(self.dependencies)
        order = constraints.compute_schedule().get_map().intersect_domain(self.domain)
        return self.check(order)

    def demand(self, requested):
        """Exact producer closure, including all requested instances."""
        if not requested.is_subset(self.domain):
            raise ScheduleError("Request outside the iteration domain")
        if self.dependencies.intersect_range(requested).domain().is_subset(requested):
            return requested
        closure, exact = self.dependencies.transitive_closure()
        if not exact:
            raise ScheduleError("Inexact dependency closure")
        return requested.union(closure.intersect_range(requested).domain()).coalesce()

    def lower(self, *, order=None, context=None, requested=None, completed=None,
              omit=None, names=None, proximity=True, ast_options=None):
        """Compile the missing producer closure to a structured control block.

        Verify the entire order before slicing. Omitted instances are supplied
        by the caller (a lazy read or a final return outside the loop).
        """
        order = self.schedule(proximity=proximity) if order is None else self.check(order)
        active = self.domain if requested is None else self.demand(requested)
        if completed is not None:
            active = active.subtract(self.demand(completed))
        if omit is not None:
            if not omit.is_subset(self.domain):
                raise ScheduleError("Omitted instance outside the iteration domain")
            active = active.subtract(omit)
        build = (isl.AstBuild.alloc(self.domain.get_ctx()) if context is None else
                 isl.AstBuild.from_context(context))
        if ast_options is not None:
            build = build.set_options(ast_options)
        expected = order.intersect_domain(active.coalesce())
        tree = build.node_from_schedule_map(expected)
        block = _block(tree, names or {})
        try:
            verify_control(block, expected, context, LOOP_PREFIX, names or {})
        except (isl.Error, ValueError) as exc:
            raise ScheduleError(f"ISL control validation failed: {exc}") from exc
        return block


LOOP_PREFIX = GLOBAL_PREF + "loop_"
_OPS = {"add": "+", "sub": "-", "mul": "*", "div": "//", "fdiv_q": "//",
        "pdiv_q": "//", "pdiv_r": "%", "zdiv_r": "%", "eq": "==", "le": "<=",
        "lt": "<", "ge": ">=", "gt": ">", "and_": "and", "and_then": "and",
        "or_": "or", "or_else": "or"}


def _expr(expr):
    """Render the integer subset of the ISL control AST in Python syntax."""
    if expr.get_type() == isl.ast_expr_type.int:
        return str(expr.get_val().to_python())
    if expr.get_type() == isl.ast_expr_type.id:
        return LOOP_PREFIX + expr.get_id().get_name()
    op = expr.get_op_type().name
    args = [_expr(expr.get_op_arg(i)) for i in range(expr.get_op_n_arg())]
    if op == "minus":
        return f"(-{args[0]})"
    if op in ("min", "max"):
        return f"{op}({', '.join(args)})"
    if op in ("select", "cond"):
        return f"({args[1]} if {args[0]} else {args[2]})"
    if op in _OPS:
        return f"({args[0]} {_OPS[op]} {args[1]})"
    raise ScheduleError


def _block(node, names):
    """Decode ISL once, with the same range and branch nodes as the typed plan."""
    kind = node.get_type()
    if kind == isl.ast_node_type.block:
        children = node.block_get_children()
        return [s for i in range(children.n_ast_node()) for s in _block(children.get_at(i), names)]
    if kind == isl.ast_node_type.for_:
        var, cond = _expr(node.for_get_iterator()), node.for_get_cond()
        op = cond.get_op_type().name
        if op not in ("lt", "le") or _expr(cond.get_op_arg(0)) != var:
            raise ScheduleError("Expected a bounded increasing loop")
        stop = _expr(cond.get_op_arg(1)) + (" + 1" if op == "le" else "")
        return [dict(s="range", name=var, start=_expr(node.for_get_init()), stop=stop,
                     step=_expr(node.for_get_inc()), body=_block(node.for_get_body(), names))]
    if kind == isl.ast_node_type.if_:
        return [{"s": "if", "c": _expr(node.if_get_cond()), "then": _block(node.if_get_then(), names),
                 "else": _block(node.if_get_else(), names) if node.if_has_else() else []}]
    if kind == isl.ast_node_type.user:
        call = node.user_get_expr()
        name = call.get_op_arg(0).get_id().get_name()
        args = tuple(_expr(call.get_op_arg(i)) for i in range(1, call.get_op_n_arg()))
        return [dict(s="call", name=names.get(name, name), args=args)]
    raise ScheduleError(f"Unsupported ISL node: {kind}")


def iterators(block):
    return sorted({s["name"] for s in _walk(block) if s.get("s") == "range"})


def render(block, emit, indent="    ", expr=str, local="", loop_guard=()):
    """Emit all control flow here. The caller supplies only leaf operations."""
    def nested(body):
        return render(body, emit, indent + "    ", expr, local, loop_guard)

    if not block:
        yield indent + "pass"
    for s in block:
        tag = s["s"]
        if tag == "range":
            start, stop = expr(s["start"]), expr(s["stop"])
            yield indent + f'for {local}{s["name"]} in range({start}, {stop}, {s["step"]}):'
            yield from (indent + "    " + line for line in loop_guard)
            yield from nested(s["body"])
        elif tag == "while":
            yield indent + f'while {expr(s["c"])}:'
            yield from (indent + "    " + line for line in loop_guard)
            yield from nested(s["body"])
        elif tag == "if":
            yield indent + f'if {expr(s["c"])}:'
            yield from nested(s["then"])
            if s["else"]:
                yield indent + "else:"
                yield from nested(s["else"])
        else:
            for line in emit(s):
                yield indent + line


def point_order(keys, pairs):
    """Schedule an indivisible set of statements, e.g. one tick of a stream."""
    if not keys:
        return []
    ids = {key: f"v{i}[]" for i, key in enumerate(keys)}
    domain = isl.UnionSet("{ " + "; ".join(ids.values()) + " }")
    edges = isl.UnionMap("{ " + "; ".join(sorted(f"{ids[a]} -> {ids[b]}" for a, b in pairs)) + " }")
    block = Program(domain, edges).lower(proximity=False)
    result = [keys[int(s["name"][1:])] for s in block if s["s"] == "call"]
    if len(result) != len(keys) or set(result) != set(keys):
        raise ScheduleError("Missing or repeated statement")
    return result


def minimum_shifts(keys, constraints, limits=None):
    """Least nonnegative shifts satisfying x[b] >= x[a] + delta.

    Such difference constraints are closed under componentwise minima, so
    minimizing their sum gives the simultaneous least solution.
    """
    if not keys:
        return {}
    space = isl.Space.set_alloc(isl.DEFAULT_CONTEXT, 0, len(keys))
    system = isl.BasicSet.universe(space)
    local = isl.LocalSpace.from_space(space)
    v = {k: isl.Aff.var_on_domain(local, isl.dim_type.set, i) for i, k in enumerate(keys)}
    terms = list(v.values())
    if limits is not None:
        terms.extend(limits[k] - v[k] for k in keys)
    terms.extend(v[b] - v[a] - delta for a, b, delta in constraints)
    for term in terms:
        system = system.add_constraint(isl.Constraint.inequality_from_aff(term))
    objective = sum(v.values())
    cost = system.to_set().min_val(objective)
    if not cost.is_int():
        raise ScheduleError("No feasible streaming schedule")
    point = system.add_constraint(isl.Constraint.equality_from_aff(objective - cost)).sample_point()
    return {k: point.get_coordinate_val(isl.dim_type.set, i).to_python()
            for i, k in enumerate(keys)}


@dataclass(frozen=True)
class Series:
    """A stream of scalar or dense rows with optional fixed integer labels."""
    number: int
    width: int = 0
    coordinates: tuple = ()
    triangular: bool = False

    def instance(self, t, j):
        dims = [t] + ([j] if self.width else []) + list(map(str, self.coordinates))
        return f'P{self.number}[{", ".join(dims)}]'

    def bounds(self, j, t="t"):
        upper = f" and {j} <= {t}" if self.triangular else ""
        return f" and 0 <= {j} < {self.width}{upper}" if self.width else ""

    def edge(self, reader, offsets):
        """Conservatively order every position of the producing row before a gather."""
        lo, hi = offsets
        return (f"{self.instance('s', 'j')} -> {reader.instance('t', 'i')} : "
                f"{lo} <= s - t <= {hi}{self.bounds('j', 's')}{reader.bounds('i')}")

    def dependence(self, reader, offsets, *, months=None, same_key=False, ctx=None):
        """Lift a projected month relation onto actual specialized rows.

        Keep the full bounded row for a data-dependent gather. Only a
        proven equal dense argument permits restricting the key pair.
        """
        edge = isl.Map("{ " + self.edge(reader, offsets) + " }", ctx)
        if months is not None:
            relation = isl.Map(months, ctx)
            src, dst = isl.dim_type.in_, isl.dim_type.out
            if (relation.dim(src) != 1 or relation.dim(dst) != 1
                    or any(relation.get_dim_name(isl.dim_type.param, i) != 'N'
                           for i in range(relation.dim(isl.dim_type.param))) or relation.is_empty()):
                raise ScheduleError("Expected a nonempty producer -> reader month map")
            delta = relation.reverse().deltas()
            if (delta.dim_min_val(0).to_python(), delta.dim_max_val(0).to_python()) != tuple(offsets):
                raise ScheduleError("Month relation differs from the declared offset interval")
            for axis in (src, dst):
                relation = relation.add_dims(axis, edge.dim(axis) - 1)
                relation = relation.set_tuple_name(axis, edge.get_tuple_name(axis))
            edge = edge.intersect(relation)
        if same_key:
            if not self.width or not reader.width or reader.width > self.width:
                raise ScheduleError("Equal key is outside the producing row")
            edge = edge.equate(isl.dim_type.in_, 1, isl.dim_type.out, 1)
        return edge

    def clock(self, delay):
        return isl.Map(f"{{ {self.instance('t', 'j')} -> [t + {delay}] }}")

    def distances(self, reader, offsets, source_delay, reader_delay):
        reads = isl.Map("{ " + self.edge(reader, offsets) + " }")
        ages = reads.apply_domain(self.clock(source_delay)).apply_range(reader.clock(reader_delay)).deltas()
        return ages.dim_min_val(0).to_python(), ages.dim_max_val(0).to_python()
