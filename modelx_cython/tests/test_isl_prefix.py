"""Regression cases for a keyed prefix with a nontrivial restart value."""
from copy import deepcopy
import operator

import pytest

from modelx_cython._isl import Program, ScheduleError
from modelx_cython._isl_prefix import lower_prefixes
from modelx_cython.prepared_loops import _check_helper_calls


def integer(i):
    return dict(op="const", type="i64", value=i)


def op(name, a, b):
    return dict(op=name, a=a, b=b, type="i64" if name in ("add", "sub") else "bool")


def fixture(low, restart):
    key = dict(op="param", type="i64", name="n")
    result = dict(op="local", type="i64", name="balance")
    prev = dict(op="call_keyed", name="accumulate", type="i64", args=[op("sub", key, integer(1))])
    step = dict(op="select", c=op("gt", key, integer(low)), a=prev, b=integer(3), type="i64")
    body = [{"s": "if", "c": op("lt", key, integer(low)),
             "then": [dict(s="return", x=integer(-7))], "else": []}]
    if restart is not None:
        body.append({"s": "if", "c": op("eq", key, integer(restart)),
                     "then": [dict(s="return", x=op("add", integer(10000), key))], "else": []})
    body.extend([dict(s="let", name="balance", x=step),
                 dict(s="return", x=op("add", result, key))])
    return {"keyed_functions": [dict(name="accumulate", params=["n"], abi=["i64"], type="i64",
                                     locals=[dict(name="balance", type="i64")], stmts=body)]}


def evaluate(plan, n, cache=None, steps=None):
    if cache is None:
        cache = {}
    root = plan['keyed_functions'][0]['name']
    cells = {c['name']: c for c in plan['keyed_functions']}

    def call(name, *args):
        if steps is not None and name == 'isl_step_' + root:
            steps.append(args[0])
        params = dict(zip(cells[name]['params'], args))
        local = {}

        def expr(node):
            op = node['op']
            if op == 'const':
                return node['value']
            if op in ('param', 'local'):
                return (params if op == 'param' else local)[node['name']]
            if op == 'call_keyed':
                return call(node['name'], *map(expr, node['args']))
            if op == 'select':
                return expr(node['a'] if expr(node['c']) else node['b'])
            if op == 'and':
                return all(map(expr, node['args']))
            if op == 'prefix_hit':
                return expr(node['index']) in cache
            if op == 'prefix_value':
                return cache[expr(node['index'])]
            return getattr(operator, op)(expr(node['a']), expr(node['b']))

        def run(block):
            for s in block:
                tag = s['s']
                if tag == 'return':
                    return expr(s['x'])
                if tag == 'let':
                    local[s['name']] = expr(s['x'])
                elif tag == 'if':
                    value = run(s['then'] if expr(s['c']) else s['else'])
                    if value is not None:
                        return value
                elif tag == 'range':
                    for i in range(expr(s['start']), expr(s['stop']), s['step']):
                        local[s['name']] = i
                        run(s['body'])
                elif tag == 'while':
                    while expr(s['c']):
                        if run(s['body']) == 'break':
                            break
                elif tag == 'break':
                    return 'break'
                elif tag == 'prefix_store':
                    index = expr(s['index'])
                    if 0 <= index < cells[s['name']]['memo_shape'][0]:
                        cache[index] = expr(s['x'])
                else:
                    raise AssertionError(tag)
        return run(cells[name]['stmts'])
    return call(root, n)


def test_checkpoint_and_boundaries():
    for low in (-4, 0, 7):
        for restart in (None, low - 2, low, low + 2, low + 50):
            plan = fixture(low, restart)
            assert lower_prefixes(plan) == ("accumulate",)
            assert lower_prefixes(plan) == ()
            value = 3
            for n in range(low - 3, low + 60):
                if n >= low:
                    value = 10000 + n if n == restart else value + n
                assert evaluate(plan, n) == (value if n >= low else -7)
    plan = fixture(1, None)
    lower_prefixes(plan)
    assert evaluate(plan, 100000) == 5000050003


def test_last_step_avoids_overflow_of_the_integer_key():
    last = 2**63 - 1
    plan = fixture(last - 2, None)
    block = plan["keyed_functions"][0]["stmts"]
    block[-1]["x"]["b"] = integer(1)
    assert lower_prefixes(plan) == ("accumulate",)
    block = plan["keyed_functions"][0]["stmts"]
    assert block[-2]["s"] == "range" and block[-2]["stop"]["op"] == "param"
    assert evaluate(plan, last) == 6


def test_unproven_closure_keeps_the_original_helper(monkeypatch):
    def unknown(self, requested):
        raise ScheduleError("inexact closure")

    plan = fixture(1, 4)
    original = deepcopy(plan)
    monkeypatch.setattr(Program, "demand", unknown)
    assert lower_prefixes(plan) == ()
    assert plan == original


def test_unsupported_recurrences_unchanged():
    for change in ("stride", "reversed", "key_dependent_seed", "memo", "repeated_call"):
        plan = fixture(1, 4)
        cell = plan["keyed_functions"][0]
        select = cell["stmts"][-2]["x"]
        if change == "stride":
            select["a"]["args"][0]["b"] = integer(2)
        elif change == "reversed":
            select["c"]["op"] = "lt"
        elif change == "key_dependent_seed":
            select["b"] = select["c"]["a"]
        elif change == "memo":
            cell["memo_width"] = 20
        else:
            cell["stmts"][-1]["x"]["b"] = select["a"]
        before = deepcopy(plan)
        assert lower_prefixes(plan) == ()
        assert before == plan


def test_residual_cycle_guard():
    plan = dict(fixture(1, None), pure_functions=[], constants=[], month={"cells": []})
    with pytest.raises(ValueError, match='accumulate'):
        _check_helper_calls(plan)
    lower_prefixes(plan)
    _check_helper_calls(plan)


def _direct(restart=None):
    plan = fixture(1, restart)
    cell = plan["keyed_functions"][0]
    guard, *middle, assignment, result = cell["stmts"]
    guard["c"]["op"] = "le"
    result["x"]["a"] = assignment["x"]["a"]
    cell["stmts"] = [guard, *middle, result]
    return plan


def test_direct_return_with_early_base():
    for restart in (None, -1, 1, 2, 6, 40):
        plan = _direct(restart)
        assert lower_prefixes(plan) == ("accumulate",)
        def ref(n):
            if n <= 1:
                return -7
            if n == restart:
                return 10000 + n
            return ref(n - 1) + n
        for n in range(-2, 22):
            assert evaluate(plan, n) == ref(n)


def test_direct_rejects_non_unit_and_key_dependent_seed():
    for vary in (True, False):
        plan = _direct()
        stmts = plan["keyed_functions"][0]["stmts"]
        if vary:
            stmts[0]["then"][0]["x"] = stmts[0]["c"]["a"]
        else:
            stmts[-1]["x"]["a"]["args"][0]["b"] = integer(2)
        old = deepcopy(plan)
        assert not lower_prefixes(plan)
        assert old == plan


def test_select_is_its_own_lower_guard():
    """A strict predecessor select terminates even without a leading return."""
    from modelx_cython._isl import _walk

    plan = fixture(2, None)
    plan['keyed_functions'][0]['stmts'].pop(0)
    original = deepcopy(plan)
    assert lower_prefixes(plan) == ('accumulate',)
    assert not any(node.get('op') in ('prefix_hit', 'prefix_value') or node.get('s') == 'prefix_store'
                   for node in _walk(plan))
    for key in range(-4, 21):
        assert evaluate(plan, key) == evaluate(original, key)


def test_minimum_key_prevents_unguarded_decrement():
    plan = fixture(-(2**63), None)
    plan['keyed_functions'][0]['stmts'][-1]['x']['b'] = integer(1)
    assert lower_prefixes(plan) == ('accumulate',)
    assert evaluate(plan, -(2**63) + 3) == 7


def test_predecessor_only_reached_through_same_key_helper():
    plan = _direct()
    root = plan['keyed_functions'][0]
    helper = dict(root, name='step', stmts=[root['stmts'].pop()])
    plan['keyed_functions'].append(helper)
    root['stmts'].append(dict(s='return', x=dict(op='call_keyed', name='step', type='i64',
                                                   args=[root['stmts'][0]['c']['a']])))
    original = deepcopy(plan)
    assert lower_prefixes(plan) == ('accumulate',)
    _check_helper_calls(dict(plan, pure_functions=[], constants=[], month={'cells': []}))
    for key in range(-1, 17):
        assert evaluate(plan, key) == evaluate(original, key)
