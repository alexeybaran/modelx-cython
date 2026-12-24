# SPDX-License-Identifier: LGPL-3.0-only
"""Schedule integer dependencies and verify non-overlapping storage lifetimes."""

from math import prod
from struct import calcsize

import islpy as isl

from modelx_cython._isl import FiniteRelation, Program, ScheduleError

from .frontend import CompileError
from .runtime import slot_bytes


def _union(graph, sets):
    result = isl.UnionSet(graph.prefix + "{}", graph.ctx)
    for item in sets:
        result = result.add_set(item)
    return result


def _coordinate_map(graph, cells, coordinate):
    entries = []
    for cell in cells:
        args = ", ".join(f"x{i}" for i in range(len(cell.args)))
        entries.append(f"{cell.identifier}[{args}] -> [{coordinate(cell)}]")
    return isl.UnionMap(graph.prefix + "{ " + "; ".join(entries) + " }", graph.ctx)


def _storage(graph, cells, order, deps, retained):
    times = order.range().universe()
    lt = times.lex_lt_union_set(times)
    before = order.apply_range(lt).apply_range(order.reverse())
    last_use = deps.apply_range(order).lexmax()
    # If two values share a slot, the original must have been consumed before
    # the new value is stored. The producing statement reads before it writes.
    conflicts = before.intersect(last_use.apply_range(lt.reverse()).apply_range(order.reverse()))
    ranges = {}
    for cell in cells:
        live = conflicts.intersect_domain(cell.domain.to_union_set()).intersect_range(cell.domain.to_union_set())
        slots = list(cell.widths)
        if cell.name in retained:
            ranges[cell.identifier] = tuple(slots)
            continue

        def aliases(candidate):
            x = [f"x{i}" for i in range(len(candidate))]
            y = [f"y{i}" for i in range(len(candidate))]
            conditions = []
            for axis, size in enumerate(candidate):
                if size == cell.widths[axis]:
                    conditions.append(f"{x[axis]} = {y[axis]}")
                elif size != "1":
                    conditions.append(f"({x[axis]} - {y[axis]}) mod {size} = 0")
            guard = " : " + " and ".join(conditions) if conditions else ""
            return isl.Map(
                graph.prefix + f"{{ {cell.identifier}[{', '.join(x)}] -> "
                f"{cell.identifier}[{', '.join(y)}]{guard} }}", graph.ctx)

        for axis, bound in enumerate(cell.widths):
            candidates = {1}
            # Derive a finite capacity for long histories as well. If no pair
            # of overlapping instances is farther apart than d on this axis,
            # a ring of d + 1 separates all nonzero distances.
            relaxed = list(slots)
            relaxed[axis] = "1"
            same_other_slots = aliases(relaxed)
            overlap = live.extract_map(same_other_slots.get_space()).intersect(same_other_slots)
            if not overlap.is_empty():
                distances = overlap.deltas()
                low, high = distances.dim_min_val(axis), distances.dim_max_val(axis)
                if low.is_int() and high.is_int():
                    capacity = 1 + max(abs(low.to_python()), abs(high.to_python()))
                    if capacity < 2**31 - 1:
                        candidates.add(capacity)
                    # Check cheaper power-of-two rings too. Sparse schedules
                    # can have large gaps between simultaneous live values.
                    candidates.update(1 << bit for bit in range(1, min(32, capacity.bit_length())))
            for candidate in sorted(candidates):
                if bound.isdecimal() and candidate >= int(bound):
                    break
                proposed = list(slots)
                proposed[axis] = str(candidate)
                if live.is_disjoint(aliases(proposed).to_union_map()):
                    slots = proposed
                    break
        ranges[cell.identifier] = tuple(slots)
    return ranges


def _regions(graph, retained, sites):
    """Partition the selected graph at declared operations and guarded helpers.

    Edges between regions remain in the instance schedule. In particular,
    a ledger and a projection feeding each other must interleave by date.
    """
    def mode(name):
        if name in graph.operation_cells:
            return "operation"
        if name in graph.deferred:
            return "on_demand"
        if name in graph.object_cells:
            return "scalar"
        return "native"

    modes = {name: mode(name) for name in graph.cells}
    pairs = {(a["source"], a["reader"]) for a in graph.accesses if a["kind"] == "cell"}
    internal = ((a, b) for a, b in pairs if modes[a] == modes[b] and modes[a] != "operation")
    for members in FiniteRelation(graph.cells, internal).components():
        names = sorted(members)
        yield dict(mode=modes[names[0]], cells=names,
                   reads=sorted({a for a, b in pairs if b in members and a not in members}),
                   operations=sorted(key for key in sites if any(s["cell"] in members for s in sites[key])),
                   retained=sorted(members & retained), may_fail=sorted(members & graph.may_fail))


def _widths(cell):
    """ISL bounds the actual row widths, including shifted, constrained axes."""
    if cell.domain.is_empty():
        return (0,) * len(cell.args)
    return tuple(1 + cell.domain.dim_max(i).sub(cell.domain.dim_min(i)).max_val().to_python()
                 for i in range(len(cell.args)))


def _slot_layout(graph, cell):
    """Shared layout for scoring, binding and workspace diagnostics."""
    fixed = (calcsize("P") if cell.name in graph.object_cells
             else 1 if cell.dtype == "bool" else 8)
    if graph.check_slots:
        fixed += 8 * (1 + len(cell.args))
    if cell.name in graph.array_records:
        # NumPy promotion depends on the original scalar types at bind.
        # The constructor enforces this bound even after a rebind.
        fixed += 8 * len(graph.array_records[cell.name].args[0].elts)
    record = graph.records.get(cell.name, {})
    # operation_record creates an owned tuple with one pointer per field.
    fixed += calcsize("P") * len(record.get("fields", ()))
    return fixed, record.get("batch", 0), 1 if record.get("type") == "bool" else 8


def _choose_layout(graph, cells, candidates, deps, retained, slots):
    """Rank legal schedules by storage at the declared parameter limits."""
    widths = {cell.identifier: _widths(cell) for cell in cells}
    item_sizes = {}
    for ident, (fixed, count, stride) in slots.items():
        if isinstance(count, str):
            i = list(graph.parameters).index(count)
            domain = graph.context.params().move_dims(isl.dim_type.set, 0, isl.dim_type.param, i, 1)
            count = domain.dim_max_val(0).to_python()
        item_sizes[ident] = slot_bytes(1, fixed, count, stride)

    layouts, costs = [], []
    for axis, candidate in candidates:
        sizes = ({cell.identifier: cell.widths for cell in cells} if graph.storage == "full"
                 else _storage(graph, cells, candidate, deps, retained))
        total = 0
        for ident, shape in sizes.items():
            capacity = (min(int(slot), width) if slot.isdecimal() else width
                        for slot, width in zip(shape, widths[ident]))
            total += item_sizes[ident] * prod(capacity)
        costs.append(dict(outer_axis=axis, workspace_upper_bytes=total))
        layouts.append((sizes, candidate))
    # Ties preserve ISL's proximity schedule and locality choices.
    choice = min(range(len(costs)), key=lambda i: costs[i]["workspace_upper_bytes"])
    return costs, choice, *layouts[choice]


def schedule(graph):
    cells = [cell for cell in graph.cells.values() if cell.name not in graph.unscheduled]
    domain = _union(graph, (cell.domain for cell in cells))
    stored_cells = [cell for cell in cells if cell.name not in graph.deferred]
    materialized = _union(graph, (cell.domain for cell in stored_cells))
    edges = graph.edges.intersect_domain(materialized).intersect_range(materialized)
    requested = _union(graph, (out.domain for out in graph.outputs))
    program = Program(domain, edges)
    try:
        # Keep the complete dependency graph for audit but schedule only the
        # exact (possibly conservative with respect to runtime guards) closure.
        active = program.demand(requested)
        # A trial must affect at least one selected coordinate. A deferred
        # helper is called on demand, so include its original reads here.
        trial_demand = active
        if graph.trial_inputs and graph.deferred:
            all_cells = _union(graph, (cell.domain for cell in graph.cells.values()))
            trial_demand = Program(all_cells, graph.edges).demand(requested)
        trial_reads = {}
        for key in sorted(graph.trial_inputs):
            readers = _union(graph, graph.trial_reads.get(key, ())).intersect(trial_demand)
            if readers.is_empty():
                raise CompileError(f"Trial input {key!r} has no reads for the selected outputs")
            trial_reads[key] = str(readers)
        deps = edges.intersect_domain(active).intersect_range(active)
        sliced = Program(active, deps)
        order = sliced.schedule()
        tie = _coordinate_map(graph, cells, lambda cell: ", ".join(
            [cell.identifier[1:]] + [f"x{i}" for i in range(len(cell.args))]
            + ["0"] * (max(len(item.args) for item in cells) - len(cell.args))))
        order = order.flat_range_product(tie.intersect_domain(active))
        candidates = [(None, sliced.check(order))]
        common = set(cells[0].args).intersection(*(cell.args for cell in cells))
        for axis in cells[0].args:
            if axis in common:
                outer = _coordinate_map(graph, cells, lambda cell: f"x{cell.args.index(axis)}")
                candidate = outer.intersect_domain(active).flat_range_product(order)
                try:
                    candidates.append((axis, sliced.check(candidate)))
                except ScheduleError:
                    # Moving this axis outside would violate a dependence.
                    continue

        invariant, retained = graph.trial_invariants()
        layout = {cell.identifier: _slot_layout(graph, cell) for cell in stored_cells}
        costs, choice, slots, order = _choose_layout(graph, stored_cells, candidates, deps, retained, layout)
        # An explicit retention request is a contract. With a fixed book and
        # no preference, try a cheaper schedule before refusing an allocation.
        cache = graph.trial_cache
        if (invariant and graph.workspace_budget is not None and "trial_cache" not in graph.options
                and all(type(source) is int for _, source in graph.parameters.values())):
            cached = sum((1 if out.cell.dtype == "bool" else 8) * prod(
                width for arg, width in zip(out.cell.args, _widths(out.cell)) if arg not in out.at)
                for out in graph.outputs if out.cell.name in invariant)
            if costs[choice]["workspace_upper_bytes"] + cached > graph.workspace_budget:
                cache, invariant, retained = "recompute", set(), set()
                costs, choice, slots, order = _choose_layout(graph, stored_cells, candidates, deps, retained, layout)
        control = sliced.lower(order=order, context=graph.context)
        trial_control = None
        if invariant:
            reused = _union(graph, (cell.domain for cell in cells if cell.name in invariant))
            trial_domain = active.subtract(reused)
            trial_deps = deps.intersect_domain(trial_domain).intersect_range(trial_domain)
            trial_control = Program(trial_domain, trial_deps).lower(
                order=order.intersect_domain(trial_domain), context=graph.context)

    except (ScheduleError, isl.Error) as exc:
        names = ", ".join(cell.name for cell in cells)
        raise CompileError(f"ISL scheduling failed for {names}: {exc}") from exc
    sites = {key: [] for key in graph.operations}
    for key, calls in graph.operation_sites.items():
        for cell, line, domain in calls:
            selected = active.intersect(domain.to_union_set())
            if not selected.is_empty():
                sites[key].append(dict(cell=cell.name, line=line, domain=str(selected)))
    return dict(domain=str(active), dependencies=str(deps), order=str(order),
                layouts=costs, selected_layout=choice, slot_layout=layout, trial_cache=cache,
                operation_sites=sites, regions=list(_regions(graph, retained, sites)),
                control=control, storage=slots, trial_control=trial_control, trial_reads=trial_reads,
                trial_invariants=sorted(invariant), trial_retained=sorted(retained),
                deferred=sorted(graph.deferred))
