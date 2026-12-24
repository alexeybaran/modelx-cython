# SPDX-License-Identifier: LGPL-3.0-only
"""Cross-check executable reads without running the source index analyzer."""

import islpy as isl
from modelx_cython._isl import FiniteRelation, ScheduleError, _walk


def boundary_demand(domain, dependencies, series, delays, tails, context, *, speculative=None):
    """Close the active report over guarded reads on both sides of the calendar.

    A phase at logical month m is evaluated at tick m + delay. In particular
    a negative logical month may be produced at (or after) the first tick.
    Reads before tick zero are history accesses, checked on the actual path
    by the ring loader or evaluated by a pre-entry pure function. There is
    no such exception for a missing opening or closing producer on the clock.
    """
    ctx = domain.get_ctx()
    extra = []
    before = []
    for name, row in series.items():
        point = row.instance("t", "j")
        if delays[name] or tails[name]:
            extra.append(f"{point} : t < 0 or t >= N")
        before.append(f"{point} : t + {delays[name]} < 0")
    fringe = isl.UnionSet("[N] -> { " + "; ".join(extra) + " }", ctx).intersect(domain)
    reads = dependencies.intersect_domain(fringe).reverse()
    core = domain.subtract(fringe)
    needed = FiniteRelation._grow(core.apply(reads), reads)
    active = core.union(needed)
    # Check before restricting the producer end of an edge. Intersecting both
    # ends with the execution domain first would silently erase a missing load.
    missing = dependencies.intersect_range(active).domain().subtract(active)
    missing = missing.intersect_params(context.params())
    if not missing.is_subset(isl.UnionSet("{ " + "; ".join(before) + " }", ctx)):
        raise ScheduleError("Missing monthly producer at the report boundary")
    if speculative is not None and not missing.is_empty():
        # A guard depending on policy data can leave an apparent read of
        # unavailable history. Follow only the negative instances affected
        # by those reads. A nonnegative consumer is the first point where
        # an actual load, rather than a potential dependence, requires replay.
        opening = needed.intersect(isl.UnionSet("{ " + "; ".join(
            f"{row.instance('t', 'j')} : t < 0" for row in series.values()) + " }", ctx))
        forward = dependencies.intersect_range(opening)
        affected = FiniteRelation._grow(missing.apply(forward), forward)
        by_id = {f"P{row.number}": name for name, row in series.items()}
        affected.foreach_set(lambda region: speculative.add(by_id[region.get_tuple_name()]))
    return fringe.subtract(needed)


def _index(node):
    """Integer expressions that can be read directly from the executable IR."""
    op = node.get('op')
    if op == 'month':
        return 't'
    if op == 'const' and type(node['value']) is int:
        return str(node['value'])
    if op in ('add', 'sub', 'mul', 'floordiv', 'mod') and node['type'] == 'i64':
        a, b = _index(node['a']), _index(node['b'])
        if a is None or b is None:
            return None
        if op == 'mul' and not (a.lstrip('-').isdigit() or b.lstrip('-').isdigit()):
            return None
        if op in ('floordiv', 'mod') and (not b.isdigit() or int(b) <= 0):
            return None
        symbol = dict(add='+', sub='-', mul='*', floordiv='//', mod='%')[op]
        return f'({a} {symbol} {b})'


def verify_loads(phases):
    """A legal declared order cannot compensate for loading a different date."""
    sources = {c['name']: c for c in phases}
    for cell in phases:
        for node in _walk(cell['stmts']):
            if node.get('op') not in ('cur', 'hist'):
                continue
            name, reader = node['name'], cell['name']
            source = sources[name]
            if source['type'] != node['type'] or ('dense' in source) != ('index' in node):
                raise ValueError(f'Inconsistent load of {name} in {reader}')
            if node['op'] == 'hist':
                if not source.get('ring_size'):
                    raise ValueError(f'No storage for history of {name} in {reader}')
                coord = _index(node['t'])
            else:
                coord = f"t + {cell['delay'] - source['delay']}"
            if coord is None:
                # A dynamic key uses the certified interval plus the native
                # bounds check. Do not treat it as an affine expression.
                continue
            actual = isl.Map(f'{{ [t] -> [{coord}] }}').reverse()
            for owner, _, _, months in node['origins']:
                if owner == reader and not isl.Map(months).is_subset(actual):
                    raise ValueError(f'Executable month differs from source access: {reader} reads {name}')
