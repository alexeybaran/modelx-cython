"""Exercise memoized unit-lag lowering without compiling an extension."""
from copy import deepcopy

import pytest

from modelx_cython._isl_prefix import lower_prefixes
from modelx_cython.tests.test_isl_prefix import evaluate
from modelx_cython.prepared_loops import _check_helper_calls


def plan_for_test():
    """A(k) seeds at 0, restarts at 5, reads A(k-1) directly or via B(k)."""
    def integer(x):
        return dict(op='const', type='i64', value=x)

    def expr(op, a, b):
        return dict(op=op, type='bool' if op in ('le', 'eq') else 'i64', a=a, b=b)

    def ret(x):
        return dict(s='return', x=x)

    def cell(name, body, **kwargs):
        return dict(name=name, params=['k'], abi=['i64'], type='i64', locals=[], stmts=body, **kwargs)

    k = dict(op='param', name='k', type='i64')
    prev = dict(op='call_keyed', name='A', type='i64', args=[expr('sub', k, integer(1))])
    body = [
        {'s': 'if', 'c': expr('le', k, integer(0)), 'then': [ret(integer(1))], 'else': []},
        {'s': 'if', 'c': expr('eq', k, integer(5)), 'then': [
            dict(s='let', name='seed', x=integer(20)),
            ret(dict(op='local', name='seed', type='i64'))], 'else': []},
        {'s': 'if', 'c': expr('eq', k, integer(7)), 'then': [
            ret(dict(op='call_keyed', type='i64', name='B', args=[k]))], 'else': []},
        ret(expr('add', prev, k))]
    root = cell('A', body, memo_shape=[10])
    root['locals'].append(dict(name='seed', type='i64'))
    helper = cell('B', [ret(expr('add', deepcopy(prev), integer(100)))])
    return dict(keyed_functions=[root, helper], pure_functions=[], constants=[], month={'cells': []})


def test_restarts_and_cached_suffixes():
    plan = plan_for_test()
    original = deepcopy(plan)
    assert lower_prefixes(plan) == ('A',)
    _check_helper_calls(plan)
    assert lower_prefixes(plan) == ()
    assert plan['keyed_functions'][0]['memo_shape'] == [10]
    probe = next(c for c in plan['keyed_functions'] if c['name'] == 'isl_need_A')
    assert probe['stmts'][1]['then'] == [dict(s='return', x=dict(op='const', type='bool', value=False))]
    cache = {}
    for key, expected in [(8, [5, 6, 7, 8]), (9, [8, 9]), (12, [9, 10, 11, 12]),
                          (3, [0, 1, 2, 3]), (-2, [-2])]:
        steps = []
        assert evaluate(plan, key, cache, steps) == evaluate(original, key)
        assert steps == expected
    assert all(0 <= k < 10 for k in cache)


@pytest.mark.parametrize('case', ['stride', 'variable_bound', 'same_key_cycle', 'strict_min'])
def test_no_unproved_memo_prefix(case):
    plan = plan_for_test()
    root, helper = plan['keyed_functions']
    head = root['stmts'][0]['c']
    if case == 'stride':
        helper['stmts'][0]['x']['a']['args'][0]['b']['value'] = 2
    elif case == 'variable_bound':
        head['b'] = head['a']
    elif case == 'same_key_cycle':
        helper['stmts'][0]['x']['a']['args'] = [head['a']]
    elif case == 'strict_min':
        head['op'] = 'lt'
        head['b']['value'] = -(2**63)
    before = deepcopy(plan)
    assert lower_prefixes(plan) == ()
    assert plan == before
