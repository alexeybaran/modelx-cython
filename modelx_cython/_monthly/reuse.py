# SPDX-License-Identifier: LGPL-3.0-only
"""Identify repeated pure calls on fixed policy coordinates.

Use local value numbers only inside a basic block. The numbers decide
whether two *keys* are identical. Actual expressions (and their guards)
are still evaluated at the original call sites. Calendar calls additionally
compare the runtime date. No reuse across policy initializations.
"""
from collections import defaultdict

import islpy as isl

from modelx_cython._isl import Series, _walk


def shared_keys(phases, helpers, reads_state, reads_time, reserved):
    groups = defaultdict(list)

    def number(node, env):
        op = node.get('op')
        if op == 'local':
            return env.get(node['name'])
        if op == 'const' and node['type'] in ('bool', 'i64'):
            return op, node['type'], node['value']
        if op == 'const_ref' and node['type'] in ('bool', 'i64'):
            return op, node['name']
        if op not in ('call_keyed', 'call_pure') or not node['args']:
            return None
        key = op, node['name']
        if key in reserved or key in reads_state or (op == 'call_keyed' and key in reads_time):
            return None
        if any(arg.get('type') not in ('i64', 'bool') or arg.get('op') == 'call_pure'
               for arg in node['args']):
            return None
        args = tuple(number(arg, env) for arg in node['args'])
        if None not in args:
            return key, args

    def visit(block, env):
        for stmt in block:
            tag = stmt['s']
            if tag == 'if':
                visit(stmt['then'], env.copy())
                visit(stmt['else'], env.copy())
                nodes = _walk(stmt['c'])
            elif tag in ('range', 'while'):
                # No loop-invariant local is assumed across iterations.
                visit(stmt['body'], {})
                env.clear()
                continue
            else:
                nodes = _walk(stmt)
            for node in nodes:
                if node.get('op') in ('call_keyed', 'call_pure'):
                    identity = number(node, env)
                    if identity is not None:
                        groups[identity].append(node)
            if tag == 'let':
                value = number(stmt['x'], env)
                if stmt['x'].get('op') == 'call_pure':
                    value = None
                env[stmt['name']] = value
            elif tag == 'if':
                for child in _walk(stmt):
                    if child.get('s') in ('let', 'range'):
                        env.pop(child['name'], None)

    for cell in phases:
        visit(cell['stmts'], {})
    return [(key, helpers[key], calls) for (key, _), calls in groups.items() if len(calls) > 1]


def _zero_guard(cell, deferred):
    """Prove that a leading guard returns positive zero beyond a current key.

    Only total tests of the key may precede the upper bound. In particular,
    do not erase a checked date, a lazy calculation, or the sign of -0.0.
    """
    if not cell['stmts'] or cell['stmts'][0]['s'] != 'if':
        return
    first = cell['stmts'][0]
    if len(first['then']) != 1 or first['then'][0]['s'] != 'return':
        return
    value = first['then'][0]['x']
    if value.get('op') != 'const' or repr(value['value']) not in ('0', '0.0', 'False'):
        return
    condition = first['c']
    terms = condition['args'] if condition['op'] == 'or' else (condition,)
    for term in terms:
        if term['op'] not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'):
            return
        a, b = term['a'], term['b']
        if a['op'] != 'param' or a['name'] != cell['dense']['name']:
            return
        if b['op'] == 'const':
            continue
        if term['op'] not in ('gt', 'ge') or b.get('type') != 'i64':
            return
        if b['op'] == 'cur' and b['name'] not in deferred and not {'check_month', 'index'} & b.keys():
            return term
        # A cached limit may itself fail. Only probe it where the original
        # guard must also read it, at this month and independent of the key.
        if (term is terms[0] and b['op'] == 'call_pure' and b.get('cached')
                and not b['args'] and b['t']['op'] == 'month'):
            return term
        return


def dense_loops(program, phases):
    """Find consecutive writes in a verified, single-operation key loop.

    The checked ISL domain already proves that the range fits in the row.
    Leave split, strided, fused and non-identity key traversals unchanged
    unless a whole contiguous run can be replaced at the point of use.
    """
    for loop in _walk(program):
        if loop.get('s') != 'range' or int(loop['step']) != 1 or len(loop['body']) != 1:
            continue
        op = loop['body'][0]
        if op['s'] != 'call' or len(op['args']) != 2 or op['args'][1] != loop['name']:
            continue
        month, _ = op['args']
        if loop['name'] in month or loop['name'] in loop['stop']:
            continue
        cell = phases[int(op['name'][1:])]
        if 'dense' in cell and not op['name'].startswith('Z'):
            yield id(op), cell, loop['stop']


def zero_suffixes(program, phases, deferred):
    return {key: (bound, stop) for key, cell, stop in dense_loops(program, phases)
            if (bound := _zero_guard(cell, deferred)) is not None}


def row_update(cell):
    """Lift scalar operands out of a dense, elementwise update.

    Keep the seed keys and all checked replay in the scalar loop. For the
    remaining keys prove each shifted read lies in a prior row of the same
    ring. A conditional operation depending on a key stays scalar.
    """
    dense, body = cell['dense'], cell['stmts']
    if cell['type'] != 'f64' or cell.get('locals') or not body or body[-1]['s'] != 'return':
        return
    key = dict(op='param', type='i64', name=dense['name'])
    start = 0
    for guard in body[:-1]:
        if guard['s'] != 'if' or guard['else']:
            return
        c = guard['c']
        if c['op'] not in ('lt', 'le', 'eq') or c['a'] != key or c['b']['op'] != 'const' or c['b']['type'] != 'i64':
            return
        start = max(start, c['b']['value'] + (c['op'] != 'lt'))
    if start >= dense['width']:
        return
    row = Series(0, dense['width'], triangular=dense.get('triangular', False))
    bounds = isl.Set(f'{{ [t,k] : t >= 0 {row.bounds("k")} }}')
    leaves = {}

    def offset(expr, base):
        if expr == base:
            return 0
        if (expr['op'] == 'sub' and expr['a'] == base and expr['b']['op'] == 'const'
                and expr['b']['type'] == 'i64'):
            return expr['b']['value']

    def split(x):
        if x['type'] != 'f64':
            return False
        if not any(n.get('op') == 'param' for n in _walk(x)):
            leaves[id(x)] = x
            return True
        if x['op'] in ('add', 'sub', 'mul'):
            return split(x['a']) and split(x['b'])
        if x['op'] != 'hist' or x['name'] != cell['name'] or x['shift']:
            return False
        d = offset(x['t'], dict(op='month', type='i64'))
        j = offset(x['index'], key)
        if d is None or j is None or not 0 < d <= cell['ring_depth'] or not 0 <= j <= start:
            return False
        access = isl.Map(f'{{ [t,k] -> [t-{d},k-{j}] : k >= {start} and t >= {d} }}')
        if not bounds.apply(access).is_subset(bounds):
            return False
        leaves[id(x)] = (d, j)
        return True

    if split(body[-1]['x']) and any(isinstance(v, tuple) for v in leaves.values()):
        return start, leaves
