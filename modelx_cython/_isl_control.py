# SPDX-License-Identifier: LGPL-3.0-only
"""Reconstruct the execution relation from the *decoded* control tree.

ISL accepts the integer syntax emitted for Python ranges, including //,
mod, min and max. Encode lexical statement position and induction variables
as separate dimensions. This checks the translation, independently of the
scheduler's original domain, timestamps, order and loop bounds.
"""

import re

import islpy as isl


def _leaves(block, path=(), guards=()):
    for i, stmt in enumerate(block):
        pos = path + (str(i),)
        if stmt['s'] == 'range':
            var = stmt['name']
            start, stop, step = stmt['start'], stmt['stop'], int(stmt['step'])
            if step <= 0:
                raise ValueError('Expected positive ISL induction step')
            bounds = (f'({start}) <= {var} < ({stop})',)
            if step != 1:
                bounds += (f'({var} - ({start})) mod {step} = 0',)
            yield from _leaves(stmt['body'], pos + (var,), guards + bounds)
        elif stmt['s'] == 'if':
            test = '(' + stmt['c'] + ')'
            yield from _leaves(stmt['then'], pos, guards + (test,))
            yield from _leaves(stmt['else'], pos, guards + ('not ' + test,))
        elif stmt['s'] == 'call':
            yield pos, guards, stmt
        else:
            raise ValueError('Unexpected ISL control statement')


def verify_control(block, expected, context, prefix, names):
    """Prove exact coverage, multiplicity and order, including storage reuse."""
    reverse = {value: key for key, value in names.items()}
    if len(reverse) != len(names):
        raise ValueError('Ambiguous ISL statement names')
    if context is not None:
        expected = expected.intersect_params(context.params())
    params = expected.get_space()
    symbols = [params.get_dim_name(isl.dim_type.param, i)
               for i in range(params.dim(isl.dim_type.param))]
    leaves = list(_leaves(block))
    depth = max((len(path) for path, _, _ in leaves), default=0)
    iterator_prefix = re.compile(r'\b' + re.escape(prefix))

    def expression(text):
        # _expr decodes equality as Python '=='. ISL requires '=' when
        # reading the guards back. Do not rewrite the statement identifier.
        return iterator_prefix.sub('', text).replace('==', '=')

    rows = []
    for path, tests, call in leaves:
        source = reverse.get(call['name'], call['name'])
        where = ' : ' + expression(' and '.join(tests)) if tests else ''
        coords = expression(','.join((*path, *(['0'] * (depth - len(path))))))
        args = expression(','.join(call['args']))
        rows.append(f'[{coords}] -> {source}[{args}]{where}')
    relation = '[' + ','.join(symbols) + '] -> { ' + '; '.join(rows) + ' }'
    visits = isl.UnionMap(relation, expected.get_ctx())
    if context is not None:
        visits = visits.intersect_params(context.params())
    if not visits.is_bijective() or not visits.range().is_equal(expected.domain()):
        raise ValueError('Emitted ISL control has missing, duplicated or extraneous instances')
    # Storage reuse depends on the selected order, even between independent
    # producers. Compare full orders, permitting arbitrary ties in the plan.
    stamps = visits.apply_range(expected).coalesce()
    times = stamps.domain().universe()
    if not stamps.lex_gt_union_map(stamps).intersect(times.lex_lt_union_set(times)).is_empty():
        raise ValueError('Emitted ISL control reverses the selected schedule')
