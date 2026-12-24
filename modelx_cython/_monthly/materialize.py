# SPDX-License-Identifier: LGPL-3.0-only
"""Select bounded, policy-local memo tables separately from schedule legality."""
from collections import Counter
from math import prod

import islpy as isl

from modelx_cython._isl import _walk
from .execution import _helper_cells, _helper_effects
from .verify import _index


def _read_spans(plan):
    """Derive date offsets for direct reads on the projection clock."""
    shifts = {}
    unknown = set()
    for cell in [*plan['month']['cells'], *plan['constants'],
                 *plan['pure_functions'], *plan['keyed_functions']]:
        for read in _walk(cell['stmts']):
            if read.get('op') != 'call_pure' or not read.get('cached'):
                continue
            name = read['name']
            date = _index(read['t']) if 'delay' in cell else None
            if date is None:
                unknown.add(name)
                continue
            shifts.setdefault(name, []).append(
                f'[tick] -> [observed] : exists t : t = tick - {cell["delay"]} and observed = {date}')
    for name in sorted(shifts.keys() - unknown):
        delta = isl.Map('{ ' + '; '.join(shifts[name]) + ' }').deltas()
        lo, hi = delta.dim_min_val(0), delta.dim_max_val(0)
        if lo.is_int() and hi.is_int() and hi.gt(lo):
            yield name, hi.to_python() - lo.to_python()


def choose_reuse(plan, sizes_by_params, requested, budget):
    """Only spend the optional budget on helpers that can reuse a result.

    The estimate counts syntactic call sites, work per invocation, projection
    length and distinct possible keys. It never controls which calls execute.
    Misses and out-of-range keys evaluate at the original guarded call site.
    """
    helpers = _helper_cells(plan['pure_functions'], plan['keyed_functions'])
    state, time, calls = _helper_effects(helpers, include_calls=True)
    # A cheap wrapper may dominate a large subtree. Count a shared callee
    # once per estimate, including when a recursive prefix reaches itself.
    costs = {k: sum(1 for v in _walk(c['stmts']) if 'op' in v)
             for k, c in helpers.items()} if budget else {}
    sites = Counter((v['op'], v['name']) for v in _walk(plan)
                    if v.get('op') in ('call_keyed', 'call_pure'))
    candidates, decisions, resolved = [], [], set()
    for key, cell in helpers.items():
        role, name = key
        source = cell['source']
        explicit = source in requested
        if explicit:
            resolved.add(source)
        bound = cell.get('bind_monthly') or 'bind_keys' in cell
        if not (explicit or bound or (budget and role == 'call_keyed')):
            continue
        info = dict(cell=name, source=source, call_sites=sites[key], explicit=explicit)
        decisions.append(info)
        if bound:
            info.update(action='bind', width=cell.get('bind_keys', plan['inputs']['T']))
            if explicit:
                info['reason'] = 'bound input replaces key cache'
                cell.pop('memo_shape', None)
            continue
        if key in state or (key in time and role == 'call_keyed'):
            info.update(action='compute', reason='depends on projection state or implicit time')
            cell.pop('memo_shape', None)
            if explicit:
                raise ValueError(f"Cannot memoize {source}: {info['reason']}")
            continue
        shape = cell.get('memo_shape')
        if shape is None and role == 'call_keyed' and all(t == 'i64' for t in cell['abi']):
            shape = sizes_by_params.get(tuple(cell['params']))
        if shape is None or any(type(i) is not int or i <= 0 for i in shape) or prod(shape) >= 2**31:
            info.update(action='compute', reason='no valid bounded integer key')
            if explicit:
                raise ValueError(f"Cannot memoize {source}: {info['reason']}")
            continue
        count = prod(shape)
        # A Cython bint and the result, rounded up for alignment. The true
        # complete workspace is checked against sizeof at runtime.
        size = (count * 12 + 7) // 8 * 8 + (8 if role == 'call_pure' else 0)
        info.update(shape=list(shape), estimated_table_bytes=size)
        if explicit:
            info.update(action='memoize', reason='requested')
            cell['memo_shape'] = list(shape)
            continue
        if not budget:
            info.update(action='compute', reason='automatic reuse disabled')
            continue
        work = sum(costs[k] for k in calls.reachable([key]))
        info['estimated_transitive_ops'] = work
        saved = (sites[key] * plan['inputs']['T'] - count) * work
        info['estimated_saved_ops'] = max(0, saved)
        if saved <= 0:
            info.update(action='compute', reason='insufficient estimated reuse')
        else:
            candidates.append((-saved / size, name, size, cell, info, 'memoize', list(shape)))
    if missing := set(requested) - resolved:
        raise ValueError(f"Unknown or unused memoized_keys: {', '.join(sorted(missing))}")
    if budget and any(cell.get('month_cached') for cell in plan['pure_functions']):
        for name, span in _read_spans(plan):
            key = ('call_pure', name)
            cell = helpers[key]
            if (key in state or not cell.get('month_cached')
                    or cell['source'] in requested or cell.get('bind_monthly')):
                continue
            width = 1 << span.bit_length()
            # A date tag, validity and scalar payload in fast and replay state.
            size = 48 * width
            if size > budget:
                continue
            work = sum(costs[k] for k in calls.reachable([key]))
            saved = (sites[key] - 1) * plan['inputs']['T'] * work
            info = dict(cell=name, source=cell['source'], call_sites=sites[key],
                        history_width=width, estimated_table_bytes=size, estimated_saved_ops=saved)
            candidates.append((-saved / size, name, size, cell, info, 'date_history', width))
            decisions.append(info)
    remaining = budget
    for _, _, size, cell, info, action, shape in sorted(candidates, key=lambda x: x[:2]):
        if size <= remaining:
            remaining -= size
            cell['memo_shape' if action == 'memoize' else 'month_history'] = shape
            info.update(action=action, reason='estimated work saved per byte')
        else:
            info.update(action='compute', reason='reuse budget')
    plan['reuse'] = dict(automatic_budget_bytes=budget, automatic_estimated_bytes=budget-remaining,
                         decisions=decisions)


def describe_execution(plan, policy):
    """Check that later lowering has not silently dropped a cache request."""
    memo = {name: list(shape) for (_, name), shape in policy.memoized_keys.items()}
    bound = {name: width for (_, name), width in policy.bound_inputs.items()}
    histories = {name: width for (_, name), width in policy.month_histories.items()}
    for choice in plan.get('reuse', {}).get('decisions', []):
        name = choice['cell']
        if choice['action'] == 'memoize' and name not in memo:
            raise ValueError(f"Requested reuse for {name} is not valid after lowering")
        if choice['action'] == 'date_history' and histories.get(name) != choice['history_width']:
            raise ValueError(f"Date history for {name} is not valid after lowering")
    report = plan.setdefault('report', {})
    report.update(reuse=plan.get('reuse', {}), memoized_shapes=memo, bound_inputs=bound,
                  date_histories=histories,
                  binding_scope=plan.get('binding_scope', 'book') if bound else None,
                  bound_bytes_per_policy=8*sum(bound.values()), prefixes=plan.get('isl_prefixes', []),
                  schedule=plan.get('scheduler', plan.get('mode')),
                  phases=len(plan['month']['cells']), demand_limits=plan.get('demand_limits'),
                  captures=plan.get('captures', []))
