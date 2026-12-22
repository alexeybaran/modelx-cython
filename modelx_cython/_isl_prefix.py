"""Lower unary keyed prefix recurrences in a typed monthly report plan."""

from copy import deepcopy

import islpy as isl
import networkx as nx

from modelx_cython._isl import LOOP_PREFIX, Program, ScheduleError, _walk


def _scan(index, lower, key, update):
    # Keep the requested step in the original return expression. Only its
    # prerequisites run in the loop, avoiding a possible overflow at K + 1.
    ctx = isl.Context()
    domain = isl.UnionSet("[L,K] -> { Step[i] : L <= i <= K }", ctx)
    deps = isl.UnionMap("[L,K] -> { Step[i] -> Step[i+1] : L <= i < K }", ctx)
    target = isl.UnionSet("[L,K] -> { Step[K] : L <= K }", ctx)
    try:
        block = Program(domain, deps).lower(requested=target, omit=target)
    except (ScheduleError, isl.Error):
        return None
    # Bind the typed bounds and accumulator only for a proven unit-lag scan.
    if len(block) == 1 and block[0]['s'] == 'range':
        loop = block[0]
        if (loop['start'] == LOOP_PREFIX + 'L' and loop['stop'] == LOOP_PREFIX + 'K'
                and loop['step'] == '1' and loop['body'] == [dict(s='call', name='Step', args=(loop['name'],))]):
            return dict(loop, name=index, start=lower, stop=key, step=1, body=[update])


def _recurrence(cells, group, root):
    """Lower a guarded k-1 recurrence, optionally cached or reached via a helper.

    A probe follows the original guards to the first predecessor read or
    seed. Descend only as far as that seed or a cached value. ISL schedules
    the missing suffix, threading its previous scalar through the helpers.
    """
    cell = cells[root]
    kind = cell['type']
    one = dict(op='const', type='i64', value=1)
    prior = dict(op='param', name='isl_prior', type=kind)

    def key_of(c):
        return dict(op='param', name=c['params'][0], type='i64')

    def sub(x):
        return dict(op='sub', type='i64', a=x, b=one)

    def calls(x):
        return [v for v in _walk(x) if v.get('op') == 'call_keyed' and v['name'] in group]

    if ('memo_shape' in cell and len(cell['memo_shape']) != 1) or any(
            c['abi'] != ['i64'] or 'isl_prior' in c['params'] or {'bind_keys', 'memo_width'} & c.keys()
            for c in (cells[n] for n in group)):
        return False

    # Prove a base case for the decreasing edge, including k == INT64_MIN.
    # The bound comes from key-independent setup or a constant. A conditional
    # read must guard the sole predecessor to prevent accidental extra steps.
    key, body = key_of(cell), cell['stmts']
    head = next((s for s in body if s['s'] != 'let' or calls(s)), None)
    if not head or any(v.get('op') == 'param' for v in _walk(body[:body.index(head)])):
        return False
    reads = calls(body)
    selects = [v for v in _walk(body) if v.get('op') == 'select' and v['a'] in reads]
    if selects:
        sel = selects[0]
        if (len(group) != 1 or len(reads) != 1 or sel['c']['op'] != 'gt' or sel['c']['a'] != key
                or sel['c']['b']['type'] != 'i64' or sel['b']['type'] != kind
                or any(v.get('op') == 'param' for v in _walk([sel['c']['b'], sel['b']]))):
            return False
    else:
        if (head['s'] != 'if' or head['c']['op'] not in ('le', 'lt') or head['c']['a'] != key
                or head['else'] or calls(head) or len(head['then']) != 1 or head['then'][0]['s'] != 'return'):
            return False
        bound = head['c']['b']
        if (bound['type'] != 'i64' or any(v.get('op') == 'param' for v in _walk([bound, head['then']]))
                or head['c']['op'] == 'lt' and not (bound['op'] == 'const' and bound['value'] > -(2**63))):
            return False
    same = nx.DiGraph()
    for n in group:
        c = cells[n]
        if any(v.get('s') == 'set_param' for v in _walk(c['stmts'])):
            return False
        for v in calls(c['stmts']):
            if v.get('cached') or v['args'] != [sub(key_of(c)) if v['name'] == root else key_of(c)]:
                return False
            if v['name'] != root:
                same.add_edge(n, v['name'])
    if not nx.is_directed_acyclic_graph(same):
        return False

    def ret(value):
        return dict(s='return', x=dict(op='const', type='bool', value=value))

    def probe(block):
        # The step will evaluate this terminal block once. Never
        # execute a potentially expensive restart to look for a read.
        if block and block[-1]['s'] in ('return', 'raise') and not calls(block):
            return [ret(False)]
        out = []
        for s in block:
            tag = s['s']
            if tag == 'if' and not calls(s['c']):
                out.append(dict(s, then=probe(s['then']), **{'else': probe(s['else'])}))
            elif tag in ('return', 'let') and calls(s):
                x = s['x']
                if tag == 'return' and x['op'] == 'call_keyed' and x['name'] in group - {root}:
                    return out + [dict(s, x=dict(x, name='isl_need_' + x['name'], type='bool'))]
                if (x['op'] == 'select' and x['a'] in calls(s)
                        and len(calls(s)) == 1 and x['a']['name'] == root):
                    out.append({'s': 'if', 'c': x['c'], 'then': [ret(True)], 'else': []})
                    out.append(dict(s, x=x['b']) if tag == 'let' else ret(False))
                elif (all(v['name'] == root for v in calls(s))
                      and not any(v.get('op') in ('and', 'or', 'select') for v in _walk(x))):
                    return out + [ret(True)]
                else:
                    raise ValueError
            elif calls(s) or tag == 'set_param':
                raise ValueError
            elif tag in ('return', 'raise'):
                return out + [ret(False)]
            elif tag in ('let', 'range') and not any(x.get('s') in ('return', 'raise', 'set_param') for x in _walk(s)):
                out.append(s)
            else:
                raise ValueError
        return out

    extra = {}
    for n in sorted(group):
        c = cells[n]
        step = deepcopy(c['stmts'])
        for call in calls(step):
            if call['name'] == root:
                call.clear()
                call.update(prior)
            else:
                call['name'] = 'isl_step_' + call['name']
                call['args'].append(prior)
        try:
            need = probe(c['stmts'])
        except ValueError:
            return False
        extra['isl_step_' + n] = dict(type=c['type'], params=c['params'] + [prior['name']],
                                       abi=c['abi'] + [kind], stmts=step)
        extra['isl_need_' + n] = dict(type='bool', params=c['params'], abi=c['abi'], stmts=need)
        for name in ('isl_step_' + n, 'isl_need_' + n):
            extra[name].update(name=name, locals=c['locals'], formula=c.get('formula', ''))
    if cells.keys() & extra.keys():
        return False
    base = dict(op='local', type='i64', name='isl_base')
    i = dict(op='local', type='i64', name='isl_i')
    prev = dict(prior, op='local')

    def step(k):
        return dict(op='call_keyed', name='isl_step_' + root, args=[k, prev], type=kind)
    loop = _scan(i['name'], base, key, dict(s='let', name=prev['name'], x=step(i)))
    if loop is None:
        return False
    descend = [dict(s='let', name=base['name'], x=sub(base))]
    if 'memo_shape' in cell:
        loop['body'].append(dict(s='prefix_store', name=root, index=i, x=prev))
        hit = dict(op='prefix_hit', name=root, type='bool', index=sub(base))
        load = dict(op='prefix_value', name=root, type=kind, index=sub(base))
        found = [dict(s='let', name=prev['name'], x=load), dict(s='break')]
        descend.insert(0, {'s': 'if', 'c': hit, 'then': found, 'else': []})
    cell['locals'] = [dict(name=x['name'], type=x['type']) for x in (i, base, prev)]
    cell['stmts'] = [
        dict(s='let', name=base['name'], x=key),
        dict(s='let', name=prev['name'], x=dict(op='const', type=kind, value=0)),
        dict(s='while', c=dict(op='call_keyed', type='bool', name='isl_need_' + root, args=[base]),
             body=descend),
        loop, dict(s='return', x=step(key))]
    cells.update(extra)
    return True


def lower_prefixes(plan):
    """Update a typed plan in place and return the names of lowered helpers."""
    cells = {c['name']: c for c in plan.get('keyed_functions', ())}
    lowered = []
    edges = nx.DiGraph()
    for n, c in cells.items():
        for node in _walk(c['stmts']):
            if node.get('op') == 'call_keyed' and node['name'] in cells:
                edges.add_edge(n, node['name'])
    for group in nx.strongly_connected_components(edges):
        for n in sorted(group):
            if (len(group) > 1 or edges.has_edge(n, n)) and _recurrence(cells, group, n):
                lowered.append(n)
                break
    if cells:
        plan['keyed_functions'] = list(cells.values())
    return tuple(lowered)
