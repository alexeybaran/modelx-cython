"""Lower keyed prefix recurrences in a typed monthly report plan."""

from copy import deepcopy

import islpy as isl

from modelx_cython._isl import LOOP_PREFIX, FiniteRelation, Program, ScheduleError, _walk, minimum_shifts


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


def _guarded_predecessor(block, key, calls):
    """Prove that a run of terminal seed guards excludes INT64_MIN.

    An opening balance can differ before and at the first event. Keep
    these branches intact, including their different valuations. Only
    subtract a guard when its taken path cannot reach a predecessor.
    """
    comparisons = {'le': '<=', 'lt': '<', 'eq': '='}
    minimum = -(2**63)
    domain = isl.Set(f'{{ [k, b] : k = {minimum} and b >= {minimum} }}')
    bounds, remaining = [], []

    def sufficient_tests(expr):
        # Each disjunct is sufficient for the seed path. Ignore opaque
        # predicates rather than assuming a policy option or a date.
        if expr['op'] == 'or':
            for term in expr['args']:
                yield from sufficient_tests(term)
        elif expr['op'] in comparisons and expr['a'] == key:
            yield expr

    for stmt in block:
        if (stmt['s'] != 'if' or stmt['else'] or calls(stmt) or not stmt['then']
                or stmt['then'][-1]['s'] not in ('return', 'raise')):
            break
        varies = any(v == key for v in _walk(stmt['then']))
        for cond in sufficient_tests(stmt['c']):
            # An equality fixes the key at the opening valuation. A
            # variable range seed must be independent of the key.
            if varies and cond['op'] != 'eq':
                continue
            bound = cond['b']
            if bound['type'] != 'i64' or any(v == key for v in _walk(bound)):
                continue
            # Distinct policy expressions need not have the same value.
            if bound not in bounds:
                bounds.append(bound)
                remaining.append(domain.fix_val(isl.dim_type.set, 1, bound['value'])
                                 if bound['op'] == 'const' else domain)
            i = bounds.index(bound)
            test = isl.Set(f"{{ [k, b] : k {comparisons[cond['op']]} b }}")
            remaining[i] = remaining[i].subtract(test)
            if remaining[i].is_empty():
                return True
    return False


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

    def coordinates(c):
        return [dict(op='param', name=p, type='i64') for p in c['params']]

    def sub(x):
        return dict(op='sub', type='i64', a=x, b=one)

    def calls(x):
        return [v for v in _walk(x) if v.get('op') == 'call_keyed' and v['name'] in group]

    rank = len(cell['params'])
    if not rank or ('memo_shape' in cell and len(cell['memo_shape']) != rank) or any(
            c['abi'] != ['i64'] * rank or 'isl_prior' in c['params'] or {'bind_keys', 'memo_width'} & c.keys()
            for c in (cells[n] for n in group)):
        return False

    # Prove a base case for the decreasing edge, including k == INT64_MIN.
    # The bound comes from key-independent setup or a constant. A conditional
    # read must guard the sole predecessor to prevent accidental extra steps.
    key, *fixed = coordinates(cell)
    body = cell['stmts']
    head = next((s for s in body if s['s'] != 'let' or calls(s)), None)
    if not head or any(v == key for v in _walk(body[:body.index(head)])):
        return False
    reads = calls(body)
    selects = [v for v in _walk(body) if v.get('op') == 'select' and v['a'] in reads]
    if selects:
        sel = selects[0]
        if (len(group) != 1 or len(reads) != 1 or sel['c']['op'] != 'gt' or sel['c']['a'] != key
                or sel['c']['b']['type'] != 'i64' or sel['b']['type'] != kind
                or any(v == key for v in _walk([sel['c']['b'], sel['b']]))):
            return False
    elif not _guarded_predecessor(body[body.index(head):], key, calls):
        return False

    # A helper can apply the lag itself, or receive the lagged key and
    # read its caller's state there. Assign each helper a consistent key
    # relative to the step. Every path back to the root must consume the
    # *same* prior scalar, and remaining helper paths must be acyclic.
    helpers, shifts = [], []
    for n in group:
        c = cells[n]
        if any(v.get('s') == 'set_param' for v in _walk(c['stmts'])):
            return False
        # All calls in the component must forward the other coordinates
        # unchanged. This leaves independent one-dimensional ISL scans.
        axis, *rest = coordinates(c)
        for v in calls(c['stmts']):
            if v.get('cached') or v['args'] not in ([axis, *rest], [sub(axis), *rest]):
                return False
            target = v['name']
            delta = int(v['args'][0] != axis) - int(target == root)
            shifts.extend(((n, target, delta), (target, n, -delta)))
            if target != root:
                helpers.append((n, target))
    if FiniteRelation(group, helpers).cyclic():
        return False
    try:
        minimum_shifts(sorted(group), shifts, {n: int(n != root) for n in group})
    except ScheduleError:
        return False

    def flag(value):
        return dict(op='const', type='bool', value=value)

    def ret(value):
        return dict(s='return', x=flag(value))

    def needs(x):
        """Predicate for a predecessor read in a return expression.

        Ordinary scalar operators evaluate all their operands. A select
        or Boolean chain evaluates only a guarded subset. Keep the actual
        guard in the probe, and refuse if it depends on the missing value.
        """
        if not calls(x):
            return flag(False)
        if x['op'] == 'select':
            if calls(x['c']):
                raise ValueError
            return dict(op='select', type='bool', c=x['c'], a=needs(x['a']), b=needs(x['b']))
        if x['op'] in ('and', 'or'):
            head, tail = x['args'][:-1], x['args'][-1]
            if not head:
                return needs(tail)
            if calls(head):
                raise ValueError
            guard = dict(x, args=head) if len(head) > 1 else head[0]
            if x['op'] == 'or':
                guard = dict(op='not', type='bool', x=guard)
            return dict(op='and', type='bool', args=[guard, needs(tail)])
        if x['op'] == 'call_keyed' and x['name'] in group:
            if x['name'] == root:
                return flag(True)
            return dict(x, name='isl_need_' + x['name'], type='bool')
        # Recurse through eager operands, including vector indices and
        # helper arguments. Keep short-circuit subexpressions intact.
        parts = [needs(arg) for value in x.values()
                 for arg in (value if isinstance(value, list) else (value,))
                 if isinstance(arg, dict) and calls(arg)]
        if not parts:
            raise ValueError
        if flag(True) in parts:
            return flag(True)
        return parts[0] if len(parts) == 1 else dict(op='or', type='bool', args=parts)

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
            elif tag == 'return' and calls(s):
                return out + [dict(s, x=needs(s['x']))]
            elif tag == 'let' and calls(s):
                x = s['x']
                if (x['op'] == 'select' and x['a'] in calls(s)
                        and len(calls(s)) == 1 and x['a']['name'] == root):
                    out.append({'s': 'if', 'c': x['c'], 'then': [ret(True)], 'else': []})
                    out.append(dict(s, x=x['b']))
                elif (any(v['name'] == root for v in calls(s))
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
            extra[name].update(name=name, locals=c['locals'], source=c.get('source', name))
    if cells.keys() & extra.keys():
        return False
    base = dict(op='local', type='i64', name='isl_base')
    i = dict(op='local', type='i64', name='isl_i')
    prev = dict(prior, op='local')

    def step(k):
        return dict(op='call_keyed', name='isl_step_' + root, args=[k, *fixed, prev], type=kind)
    loop = _scan(i['name'], base, key, dict(s='let', name=prev['name'], x=step(i)))
    if loop is None:
        return False
    descend = [dict(s='let', name=base['name'], x=sub(base))]
    if 'memo_shape' in cell:
        loop['body'].append(dict(s='prefix_store', name=root, index=i, fixed=fixed, x=prev))
        hit = dict(op='prefix_hit', name=root, type='bool', index=sub(base), fixed=fixed)
        load = dict(op='prefix_value', name=root, type=kind, index=sub(base), fixed=fixed)
        found = [dict(s='let', name=prev['name'], x=load), dict(s='break')]
        descend.insert(0, {'s': 'if', 'c': hit, 'then': found, 'else': []})
    cell['locals'] = [dict(name=x['name'], type=x['type']) for x in (i, base, prev)]
    cell['stmts'] = [
        dict(s='let', name=base['name'], x=key),
        dict(s='let', name=prev['name'], x=dict(op='const', type=kind, value=0)),
        dict(s='while', c=dict(op='call_keyed', type='bool', name='isl_need_' + root, args=[base, *fixed]),
             body=descend),
        loop, dict(s='return', x=step(key))]
    cells.update(extra)
    return True


def lower_prefixes(plan):
    """Update a typed plan in place and return the names of lowered helpers."""
    cells = {c['name']: c for c in plan.get('keyed_functions', ())}
    lowered = []
    edges = []
    for n, c in cells.items():
        for node in _walk(c['stmts']):
            if node.get('op') == 'call_keyed' and node['name'] in cells:
                edges.append((n, node['name']))
    for group in FiniteRelation(cells, edges).groups():
        for n in sorted(group):
            if _recurrence(cells, group, n):
                lowered.append(n)
                break
    if cells:
        plan['keyed_functions'] = list(cells.values())
    return tuple(lowered)
