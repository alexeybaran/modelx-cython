# SPDX-License-Identifier: LGPL-3.0-only
"""Schedule integer dependencies and verify non-overlapping storage lifetimes."""

import islpy as isl

from modelx_cython._isl import Program, ScheduleError

from .frontend import CompileError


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
            candidates = {1, 2, 3, 4, 8, 12, 13, 16, 24, 32, 60, 64, 128}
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
        deps = edges.intersect_domain(active).intersect_range(active)
        sliced = Program(active, deps)
        order = sliced.schedule()
        tie = _coordinate_map(graph, cells, lambda cell: ", ".join(
            [cell.identifier[1:]] + [f"x{i}" for i in range(len(cell.args))]
            + ["0"] * (max(len(item.args) for item in cells) - len(cell.args))))
        order = order.flat_range_product(tie.intersect_domain(active))
        candidates = [sliced.check(order)]
        common = set(cells[0].args).intersection(*(cell.args for cell in cells))
        for axis in cells[0].args:
            if axis in common:
                outer = _coordinate_map(graph, cells, lambda cell: f"x{cell.args.index(axis)}")
                candidate = outer.intersect_domain(active).flat_range_product(order)
                try:
                    candidates.append(sliced.check(candidate))
                except ScheduleError:
                    # Moving this axis outside would violate a dependence.
                    continue

        def score(item):
            sizes, _ = item
            def estimate(value):
                # Compare layouts using one representative symbolic extent.
                return int(value) if value.isdecimal() else 64
            return sum(_product(min(estimate(slot), estimate(width))
                                for slot, width in zip(sizes[cell.identifier], cell.widths))
                       for cell in stored_cells)

        invariant, retained = graph.trial_invariants()
        slots, order = min(((_storage(graph, stored_cells, candidate, deps, retained), candidate)
                            for candidate in candidates), key=score)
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
    return dict(domain=str(active), dependencies=str(deps), order=str(order),
                control=control, storage=slots, trial_control=trial_control,
                trial_invariants=sorted(invariant), trial_retained=sorted(retained),
                deferred=sorted(graph.deferred))


def _product(values):
    result = 1
    for value in values:
        result *= value
    return result
