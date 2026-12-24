# SPDX-License-Identifier: LGPL-3.0-only
"""Analyze the lowered report *after* specialization and prefix conversion.

Scheduling determines a legal time order. This pass separately establishes
initializer order, demand, possible failure and the permissible cache scope.
Both fixed and work-stack emitters consume the same binding decisions.
"""

from collections import Counter

from .reuse import shared_keys
from .verify import verify_loads

from modelx_cython._isl import (
    FiniteRelation, _walk as _schedule_nodes,
    minimum_shifts, point_order,
)


def _materialized_reads(plan, roots):
    """Resolve lowered reads through any number of pure/keyed helpers.

    Roots and materialized values have distinct tuple identities. This
    stops composition at a stored value, even for a self-lag. The shift
    belongs to the lowered read and survives helper composition.
    """
    helpers = _helper_cells(plan['pure_functions'], plan['keyed_functions'])
    bodies = {('root', c['name']): c for c in roots}
    bodies.update(helpers)
    links, sinks = [], set()
    for caller, body in bodies.items():
        for node in _schedule_nodes(body['stmts']):
            op = node.get('op')
            if op in ('call_pure', 'call_keyed'):
                key = (op, node['name'])
                if key not in helpers:
                    raise ValueError(f"Unknown helper {key[1]} required by {caller[1]}")
            elif op in ('const_ref', 'cur', 'hist'):
                origins = tuple(map(tuple, node.get('origins', ())))
                key = (op, node['name'], node.get('shift'), origins)
                sinks.add(key)
            else:
                continue
            links.append((caller, key))
    calls = FiniteRelation([*bodies, *sinks], links)
    return {cell['name']: calls.reachable([('root', cell['name'])]) & sinks for cell in roots}


def _phase_reads(plan, *, verify=False):
    phases = plan['month']['cells']
    delays = {cell['name']: cell['delay'] for cell in phases}
    declared = {c['name']: c.get('reads', ()) for c in phases} if verify else None
    if verify and plan.get('access_version') == 1:
        maps = {c['name']: {(a['source'], *a['offsets'], a.get('months')) for a in c['accesses']}
                for c in phases}
    reads = set()
    for reader, uses in _materialized_reads(plan, phases).items():
        for op, source, shift, origins in uses:
            if op == 'const_ref':
                continue
            if source not in delays:
                raise ValueError(f'Unknown phase {source} required by {reader}')
            expected = delays[reader] - delays[source]
            if op == 'hist' and shift != expected:
                raise ValueError(f'Incorrect history shift for {source} read by {reader}')
            if verify and not any(name == source and (op == 'hist' or lo <= expected <= hi)
                                  for name, lo, hi in declared[reader]):
                raise ValueError(f"Missing phase dependency: {reader} reads {source} ({op})")
            if verify and plan.get('access_version') == 1:
                actual = {(source, lo, hi, months) for owner, lo, hi, months in origins if owner == reader}
                if not actual or not actual <= maps[reader]:
                    raise ValueError(f"Missing source access: {reader} reads {source}")
            reads.add((reader, source, expected))
    if verify and plan.get("access_version") == 1:
        verify_loads(phases)
    return reads


def _order_initializers(plan):
    """Compose constant reads through specialized helpers, then verify the actual order.

    A pure time helper can still read policy constants. Their values must be
    established before the caller, even when there is no direct constant edge.
    """
    constants = {c['name']: c for c in plan['constants']}
    if len(constants) != len(plan['constants']):
        raise ValueError('Duplicate policy initializer')
    if not constants:
        return
    edges = set()
    for name, reads in _materialized_reads(plan, plan['constants']).items():
        for op, source, _, _ in reads:
            if op != 'const_ref':
                raise ValueError(f"Initializer {name} depends on monthly state {source}")
            if source not in constants:
                raise ValueError(f"Unknown initializer {source} required by {name}")
            edges.add((source, name))
    # Keep the existing order when it already satisfies every requirement.
    # Otherwise use the same verified ISL scheduler as other point phases.
    position = {name: i for i, name in enumerate(constants)}
    if any(position[source] >= position[reader] for source, reader in edges):
        plan['constants'] = [constants[k] for k in point_order(list(constants), edges)]


def _required_same_tick(block):
    """Reads executed on every successful path through a scheduled body."""
    if isinstance(block, list):
        result = set()
        for stmt in block:
            result.update(_required_same_tick(stmt))
            # A partial return or early exit can skip the remainder.
            if any(n.get("s") in ("return", "raise", "continue", "break") for n in _schedule_nodes(stmt)):
                break
        return result
    if not isinstance(block, dict):
        return set()
    op, stmt = block.get("op"), block.get("s")
    if op == "cur":
        return {block["name"]}
    if stmt == "if" or op == "select":
        a, b = ("then", "else") if stmt == "if" else ("a", "b")
        return (_required_same_tick(block["c"]) |
                (_required_same_tick(block[a]) & _required_same_tick(block[b])))
    if op in ("and", "or"):
        return _required_same_tick(block["args"][0])
    if stmt in ("range", "while"):
        return set()
    return set().union(*(_required_same_tick(value) for value in block.values()))


def _eager_phases(plan, tails):
    """Prove full-tick demand from outputs and already materialized rows."""
    phases = {c["name"]: c for c in plan["month"]["cells"]}
    roots = {q["cell"] for q in plan["quantities"]}
    for name, c in phases.items():
        if "ring_size" in c or "dense" in c:
            roots.add(name)
    pairs = [(name, target) for name, c in phases.items() for target in _required_same_tick(c["stmts"])
             if c["delay"] == phases[target]["delay"] and tails[name] >= tails[target]]
    return FiniteRelation(phases, pairs).reachable(roots)


def _fallible_reads(plan, eager):
    """Mark checked operations and all readers, including transitive helper calls."""
    groups = [('const_ref', plan['constants']), ('call_pure', plan['pure_functions']),
              ('call_keyed', plan['keyed_functions']), ('cur', plan['month']['cells'])]
    partial = {'div_checked', 'floordiv', 'mod', 'pow', 'round_n', 'round_i', 'data_table',
               'log', 'log1p', 'sqrt', 'exp', 'expm1', 'comparison_float'}
    keys, edges, seeds = [], set(), set()
    for role, cells in groups:
        for cell in cells:
            key = role, cell['name']
            keys.append(key)
            for node in _schedule_nodes(cell['stmts']):
                op = node.get('op')
                denominator = node.get('b') if op in ('floordiv', 'mod') else None
                known_divisor = (denominator is not None and denominator.get('op') == 'const'
                                 and type(denominator['value']) in (int, float) and denominator['value'] > 0)
                checked_cast = op == 'cast' and node['type'] == 'i64' and node['x']['type'] == 'f64'
                if node.get('s') == 'raise' or checked_cast or (op in partial and not known_divisor):
                    seeds.add(key)
                if (role == 'cur' and op == 'const_ref' and node['name'] == plan['horizon']['constant']):
                    continue  # A failed horizon prevents the clock from starting.
                if op == 'cur' and node['name'] in eager:
                    continue  # Already computed on every tick. Loading the value cannot fail.
                if op in ('call_pure', 'call_keyed', 'const_ref', 'cur'):
                    edges.add((key, (op, node['name'])))
    return FiniteRelation(keys, edges).reachable(seeds, reverse=True) if seeds else set()


def _conditional_phases(plan, fallible, eager, tails):
    phases = plan['month']['cells']
    helpers = plan['keyed_functions'] + plan['pure_functions'] + plan['constants']
    outputs = {q['cell'] for q in plan['quantities']}
    helper_reads = {node['name'] for cell in helpers for node in _schedule_nodes(cell['stmts'])
                    if node.get('op') == 'cur'}
    # An integer or Boolean decision is an optional output. Only the trace
    # request forces it, otherwise it obeys the same guards as a float.
    # Reuse a direct call only if the caller's entire clock is covered.
    # A loop or dense reader can invoke one syntactic site many times.
    delays = {c['name']: c['delay'] for c in phases}
    sites = Counter()
    scans = set()
    for c in phases:
        body = tuple(_schedule_nodes(c['stmts']))
        if any(x.get('s') in ('while', 'range') for x in body):
            scans.add(c['name'])
        for x in body:
            if x.get('op') == 'cur':
                key = x['name']
                direct = ('dense' not in c and c['name'] not in scans
                          and c['delay'] == delays[key] and tails[c['name']] <= tails[key])
                sites[key] += 1 if direct else 2

    conditional, once = set(), set()
    for c in phases:
        name = c['name']
        if name in outputs | helper_reads | eager or 'ring_size' in c or 'dense' in c:
            continue
        # A guarded scan can turn linear work into quadratic work when
        # speculated each tick, even when the arithmetic cannot fail.
        if name not in scans:
            if plan['month']['max_delay'] or ('cur', name) not in fallible:
                continue
            # A ready flag and two cache probes cost more than an
            # arithmetic operation between two current scalars. Replay
            # still tracks any failure inherited from their producers.
            if sites[name] > 1 and len(c['stmts']) == 1 and c['stmts'][0]['s'] == 'return':
                expr = c['stmts'][0]['x']
                if expr['op'] in ('mul', 'add', 'sub') and all(
                    expr[k]['op'] in ('cur', 'const') and not {'check_month', 'index'} & expr[k].keys()
                    for k in ('a', 'b')
                ):
                    continue
        conditional.add(name)
        if c['type'] == 'f64' and sites[name] == 1:
            once.add(name)
    return conditional, once


def _terminal_reads(plan):
    phases = plan['month']['cells']
    halo = dict.fromkeys((c['name'] for c in phases), 0)
    if not plan['month']['max_delay']:
        return halo
    delays = {cell['name']: cell['delay'] for cell in phases}
    relations = _phase_reads(plan)
    # For every read, the last producer tick must be at least the last
    # consumer tick. Solve these bounds in one ISL integer set.
    limits = {k: plan['month']['max_delay'] - delay for k, delay in delays.items()}
    return minimum_shifts(delays, relations, limits)


def _helper_cells(pure, keyed):
    return {(role, cell['name']): cell for role, cells in [('call_pure', pure), ('call_keyed', keyed)]
            for cell in cells}


def _check_helper_calls(plan):
    """A fixed report must not delegate a recursive cycle to a helper."""
    edges = []
    for role, cells in (("call_pure", plan["pure_functions"]), ("call_keyed", plan["keyed_functions"]),
                        ("const_ref", plan["constants"]), ("cur", plan["month"]["cells"])):
        for cell in cells:
            for n in _schedule_nodes(cell["stmts"]):
                if n.get("op") in ("call_pure", "call_keyed", "const_ref", "cur"):
                    edges.append(((role, cell["name"]), (n["op"], n["name"])))
    calls = FiniteRelation((key for pair in edges for key in pair), edges)
    cyclic = calls.cyclic()
    if cyclic:
        start = min(cyclic)
        names = [key[1] for key in calls.path([start], start)]
        raise ValueError("Recursive fixed-report calls: " + " -> ".join(names))


def _helper_effects(helpers, *, include_calls=False):
    """Compute transitive state and time dependencies once for every helper.

    A policy-wide key cache must be isolated from both effects. A cache
    indexed by month can depend on time, but never on projected state.
    """
    reads_state, reads_time, calls = set(), set(), []
    for key, cell in helpers.items():
        for node in _schedule_nodes(cell['stmts']):
            op = node.get('op')
            if op in ('cur', 'hist'):
                reads_state.add(key)
            if op == 'month' or (op == 'call_pure' and 't' not in node):
                reads_time.add(key)
            if op in ('call_pure', 'call_keyed'):
                calls.append((key, (op, node['name'])))
    relation = FiniteRelation(helpers, calls)
    # Keyed calls inherit the caller's clock. A pure call supplies its own
    # clock expression, already visited in the caller. Only state effects
    # propagate through both kinds of edge.
    inherited = FiniteRelation(helpers, ((a, b) for a, b in calls if b[0] == 'call_keyed'))
    effects = (relation.reachable(reads_state, reverse=True),
               inherited.reachable(reads_time, reverse=True))
    return (*effects, relation) if include_calls else effects


def _stateless_phase_inputs(phases, reads_state):
    independent = {}
    for cell in phases:
        if 'dense' in cell:
            continue
        dependencies = set()
        for node in _schedule_nodes(cell['stmts']):
            op = node.get('op')
            if op == 'hist':
                break
            if op == 'cur':
                name = node['name']
                if name not in independent:
                    break
                dependencies.add(name)
                dependencies.update(independent[name])
            if op in ('call_pure', 'call_keyed') and (op, node['name']) in reads_state:
                break
        else:
            independent[cell['name']] = dependencies
    return independent


class EvaluationPolicy:
    """Lifetime and evaluation choices for one lowered monthly plan."""

    def __init__(self, plan):
        self.phases = plan['month']['cells']
        self.cached = [cell for cell in plan['pure_functions'] if cell.get('month_cached')]
        self.terminal_reads = _terminal_reads(plan)
        eager = _eager_phases(plan, self.terminal_reads) if self.phases else set()
        fallible = _fallible_reads(plan, eager)
        self.lazy_constants = {name for role, name in fallible if role == 'const_ref'}
        self.conditional_phases, self.once = _conditional_phases(
            plan, fallible, eager, self.terminal_reads)
        self.cached_phases = self.conditional_phases - self.once
        self.delays = {cell['name']: cell['delay'] for cell in self.phases}
        helpers = _helper_cells(plan['pure_functions'], plan['keyed_functions'])
        reads_state, reads_time = _helper_effects(helpers)

        def can_cache(key):
            return key not in reads_state and (key[0] == 'call_pure' or key not in reads_time)

        # Automatic, explicit and pre-bound reuse share the same proof.
        for cell in self.cached:
            if not can_cache(('call_pure', cell['name'])) or len(cell['params']) != 1:
                raise ValueError(f"Invalid month cache for {cell['name']}")
        self.memoized_keys = {key: cell.get('memo_shape', (cell.get('memo_width'),))
                              for key, cell in helpers.items()
                              if ('memo_shape' in cell or 'memo_width' in cell) and can_cache(key)}
        self.bound_inputs = {}
        functions = {**helpers, **{('phase', cell['name']): cell for cell in self.phases}}
        self.stateless_phases = (_stateless_phase_inputs(self.phases, reads_state)
                                 if any(cell.get('bind_monthly') for cell in self.phases) else {})
        assumptions = set()
        for key, cell in functions.items():
            role, name = key
            if not (cell.get('bind_monthly') or 'bind_keys' in cell):
                continue
            width = cell.get('bind_keys') if role == 'call_keyed' else plan['inputs']['T']
            independent = (name in self.stateless_phases if role == 'phase'
                           else can_cache(key))
            if (cell['type'] != 'f64' or 'dense' in cell or len(cell.get('params', ['t'])) != 1
                    or type(width) is not int or not 0 < width < 2**31 or name in assumptions
                    or not independent):
                raise ValueError(f'Bound input Cell {name} must compute a scalar independently of projection state')
            assumptions.add(name)
            self.bound_inputs[key] = width
            self.memoized_keys.pop(key, None)

        self.month_histories = {('call_pure', cell['name']): cell['month_history']
                                for cell in self.cached if 'month_history' in cell}
        self.shared = shared_keys(self.phases, helpers, reads_state, reads_time,
                                  self.memoized_keys.keys() | self.bound_inputs.keys() | self.month_histories.keys())
        self.slot = {id(node): i for i, (_, _, calls) in enumerate(self.shared) for node in calls}
