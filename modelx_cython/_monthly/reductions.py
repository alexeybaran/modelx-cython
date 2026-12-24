# SPDX-License-Identifier: LGPL-3.0-only
"""Coalesce ordered scalar folds over an already computed dense row."""
from collections import defaultdict
from copy import deepcopy
import json

import islpy as isl

from modelx_cython._isl import LOOP_PREFIX, Program, ScheduleError, _walk
from .execution import _required_same_tick


def _ordered(count):
    """Each output retains its own carried state and ascending key order."""
    ctx = isl.Context()

    def maps(template):
        return isl.UnionMap('[L,H] -> { ' + '; '.join(
            f'R{i}[k] -> ' + template.format(i=i) for i in range(count)) + ' }', ctx)

    order = maps('[k,{i}] : L <= k < H')
    edges = maps('R{i}[k+1] : L <= k < H-1')
    try:
        block = Program(order.domain(), edges).lower(order=order)
    except (ScheduleError, isl.Error):
        return False
    if len(block) != 1 or block[0]['s'] != 'range':
        return False
    loop = block[0]
    return (loop['start'] == LOOP_PREFIX + 'L' and loop['stop'] == LOOP_PREFIX + 'H'
            and loop['step'] == '1' and loop['body'] == [
                dict(s='call', name=f'R{i}', args=(loop['name'],)) for i in range(count)])


def _guard(body):
    if body and body[0]['s'] == 'if' and not body[0]['else']:
        test = body[0]['c']
        neg = test['op'] == 'not'
        x = test['x'] if neg else test
        if x['op'] == 'cur' and x['type'] == 'bool' and not {'index', 'check_month'} & x.keys():
            return neg, x['name']


def fuse(phases, policy):
    """The first member can compute every result from the same eager sources.

    No history access, hidden time dependency, parameter write or nonlocal
    control transfer may cross iterations. A single-use guarded scan is
    eligible only if an eager reader under the same guard requires it.
    Original per-phase bodies and history writes remain for checked replay.
    """
    dense = {c['name'] for c in phases if 'dense' in c}
    eager = {c['name'] for c in phases} - policy.conditional_phases
    # A conditional scan can be prefetched under a common early exit.
    # Do not speculate a scan hidden inside another branch or a lazy reader.
    required = {(n, guard) for c in phases if c['name'] in eager and 'dense' not in c
                and (guard := _guard(c['stmts'])) for n in _required_same_tick(c['stmts'][1:])}
    groups = defaultdict(list)
    for i, cell in enumerate(phases):
        name, reads = cell['name'], cell.get('reads', ())
        if (name in dense or cell['type'] != 'f64' or ('phase', name) in policy.bound_inputs
                or not any(k in dense for k, _, _ in reads)
                or any(a or b or k not in eager for k, a, b in reads)):
            continue
        body = deepcopy(cell['stmts'])
        guard = _guard(body)
        if name not in eager and (name not in policy.once or (name, guard) not in required):
            continue
        if guard:
            seed = body.pop(0)['then']
            if (len(seed) != 1 or seed[0]['s'] != 'return' or seed[0]['x']['op'] != 'const'
                    or repr(seed[0]['x']['value']) != '0.0'):
                continue
        loops = [j for j, s in enumerate(body) if s['s'] == 'range']
        if len(loops) != 1 or body[-1]['s'] != 'return':
            continue
        j, = loops
        loop = body[j]
        key = loop['name']
        if any(v.get('s') not in (None, 'if', 'let') or v.get('s') == 'let' and v['name'] == key
               for v in _walk(body[:j] + loop['body'] + body[j+1:-1])):
            continue
        if any(v.get('op') in ('hist', 'call_pure') or
               v.get('op') == 'call_keyed' and ('call_keyed', v['name']) not in policy.bound_inputs
               for v in _walk(body)):
            continue
        bounds = dict(loop, name='key', body=[])
        if (type(loop['step']) is not int or loop['step'] != 1
                or any(v.get('op') == 'local' for v in _walk(bounds))):
            continue
        # Identity ignores source line provenance on this private copy.
        # The loop key is shared. Every other local retains its own value.
        for v in _walk(body):
            v.pop('origins', None)
            if v.get('op') == 'local' or v.get('s') == 'let':
                v['name'] = 'key' if v['name'] == key else f'v{i}_' + v['name']
        locals_ = [dict(x, name=f'v{i}_' + x['name']) for x in cell['locals'] if x['name'] != key]
        groups[json.dumps([reads, guard, bounds], sort_keys=True)].append(
            (cell, locals_, body[:j], loop, body[j+1:-1], body[-1]['x']))

    for group in groups.values():
        if len(group) < 2 or not _ordered(len(group)):
            continue
        first = group[0][0]
        exit_ = dict(s='return', x=dict(op='const', type='i64', value=0))
        initial, body, final, locals_, names = [], [], [], [dict(name='key', type='i64')], []
        for c, local, pre, loop, post, result in group:
            name = c['name']
            names.append(name)
            locals_.extend(local)
            initial.extend(pre)
            body.extend(loop['body'])
            final.extend([*post, dict(s='save_current', name=name, x=result)])
        clear = [dict(s='save_current', name=n, x=dict(op='const', type='f64', value=0.0)) for n in names]
        if _guard(first['stmts']):
            clear.append(dict(first['stmts'][0], then=[exit_]))
        merged = dict(group[0][3], name='key', body=body)
        yield dict(name=first['name'], type='i64', locals=locals_, members=names,
                   stmts=[*clear, *initial, merged, *final, exit_])
