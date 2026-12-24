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
            if op == 'or':
                return any(map(expr, node['args']))
            if op == 'not':
                return not expr(node['x'])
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


def _opening_balance(first):
    """Two distinct seed valuations, then balance(k-1) plus a charge at k-1."""
    plan = _direct()
    root = plan['keyed_functions'][0]
    guard, step = root['stmts']
    key = guard['c']['a']
    seed = dict(op='local', type='i64', name='opening')
    root['locals'].append(dict(name='opening', type='i64'))
    guard['c'] = op('lt', key, seed)
    opening = {'s': 'if', 'c': op('eq', key, seed),
               'then': [dict(s='return', x=integer(3))], 'else': []}
    root['stmts'] = [dict(s='let', name='opening', x=integer(first)), guard, opening, step]
    prev = step['x']['a']
    step['x']['b'] = dict(prev, name='charge')
    helper = dict(root, name='charge', locals=[],
                  stmts=[dict(s='return', x=op('add', dict(prev, args=[key]), integer(1)))])
    plan['keyed_functions'].append(helper)
    return plan


@pytest.mark.parametrize('first', [-(2**63), -4, 0, 7])
def test_distinct_prior_and_opening_values_with_lagged_helper(first):
    plan = _opening_balance(first)
    original = deepcopy(plan)
    assert lower_prefixes(plan) == ('accumulate',)
    _check_helper_calls(dict(plan, pure_functions=[], constants=[], month={'cells': []}))
    for key in range(max(-(2**63), first - 2), first + 12):
        assert evaluate(plan, key) == evaluate(original, key)
    # The helper is also exposed to independent callers, with no supplied prior.
    for version in (plan, original):
        cells = version['keyed_functions']
        cells[0], cells[1] = cells[1], cells[0]
    assert evaluate(plan, first + 5) == evaluate(original, first + 5)


@pytest.mark.parametrize('change', ['gap', 'fallthrough', 'reassigned', 'double_lag', 'conflicting_keys'])
def test_unproved_opening_or_inconsistent_helper_lag_preserves_plan(change):
    plan = _opening_balance(5)
    root, helper = plan['keyed_functions']
    _, guard, opening, step = root['stmts']
    if change == 'gap':
        opening['c']['b'] = integer(6)
    elif change == 'fallthrough':
        opening['then'].clear()
    elif change == 'reassigned':
        root['stmts'].insert(2, dict(s='let', name='opening', x=integer(7)))
    elif change == 'double_lag':
        helper['stmts'][0]['x']['a'] = step['x']['a']
    else:
        step['x']['a'] = dict(step['x']['b'], args=[guard['c']['a']])
    before = deepcopy(plan)
    assert lower_prefixes(plan) == ()
    assert before == plan


def _fixed_report(formulas, refs=None):
    from modelx_cython._monthly.planner import export_report
    return export_report(dict(
        time_param="t", item_param="policy", horizon_cell="length", data={},
        formulas={"length": "def length(): return 20", **formulas}, refs=refs or {},
        results=dict(T=20, points=2, quantities=["amount"], calls={"amount": ["amount"]}),
    ), fixed=True)


def test_immutable_phase_labels_and_short_circuit_seed_valuation():
    # A policy-dependent lower bound, a separate opening valuation and
    # a restart. The prior value is reached only through two labeled
    # helper calls, both nested in ordinary scalar arithmetic.
    plan = _fixed_report(dict(
        amount="def amount(t): return balance(t)",
        balance="""def balance(k):
    first = 2
    if k > 12 or k < first:
        return 0
    if k >= 6 and k <= 7:
        return 9
    if k == first:
        return k + 1
    return 50 if k == 10 else stage(k - 1, END) + k""",
        stage="""def stage(k, phase):
    if phase == OPEN:
        return balance(k) + 1
    if phase == END:
        return stage(k, OPEN) * 2
    raise ValueError()"""),
        {n: dict(kind="int", value=i) for i, n in enumerate(["OPEN", "END"])})
    cells = {c["name"]: c for c in plan["keyed_functions"]}
    assert set(cells) == {"balance", "stage_OPEN", "stage_END"}
    assert all(c["params"] == ["k"] and c["abi"] == ["i64"] for c in cells.values())
    cells["balance"]["memo_shape"] = [9]
    assert lower_prefixes(plan) == ("balance",)
    _check_helper_calls(plan)

    def expected(k):
        if k > 12 or k < 2:
            return 0
        if 6 <= k <= 7:
            return 9
        if k == 2:
            return k + 1
        if k == 10:
            return 50
        return (expected(k - 1) + 1) * 2 + k

    for k in range(-4, 19):
        assert evaluate(plan, k) == expected(k)
    steps = []
    assert evaluate(plan, 12, steps=steps) == expected(12)
    assert steps == [10, 11, 12]


@pytest.mark.parametrize("guard", ["k != 7 and", "k == 7 or"])
def test_predecessor_read_under_boolean_short_circuit(guard):
    plan = _fixed_report(dict(
        amount="def amount(t): return int(flag(t))",
        flag=f"""def flag(k):
    if k <= 0:
        return False
    return {guard} not flag(k - 1)"""))
    original = deepcopy(plan)
    assert lower_prefixes(plan) == ("flag",)
    steps = []
    assert evaluate(plan, 11, steps=steps) == evaluate(original, 11)
    assert steps == [7, 8, 9, 10, 11]


@pytest.mark.parametrize("extra", ["phase + 1", "k"])
def test_dynamic_key_is_not_a_finite_label(extra):
    plan = _fixed_report(dict(
        amount="def amount(t): return stage(t, 0)",
        stage=f"""def stage(k, phase):
    if k <= 0:
        return phase
    return stage(k - 1, {extra}) + k"""))
    assert [c["params"] for c in plan["keyed_functions"]] == [["k", "phase"]]
    assert lower_prefixes(plan) == ()
    with pytest.raises(ValueError, match="stage"):
        _check_helper_calls(plan)


def test_conditional_guard_does_not_prove_a_lower_bound():
    plan = _direct()
    guard = plan["keyed_functions"][0]["stmts"][0]
    guard["c"] = dict(op="and", type="bool", args=[guard["c"], op("eq", integer(0), integer(1))])
    before = deepcopy(plan)
    assert lower_prefixes(plan) == ()
    assert plan == before


@pytest.mark.parametrize('forward', ['balance(k, j + 1)', 'balance(k, k)', 'balance(k, 0)'])
def test_shifted_extra_coordinate_in_helper_refuses_prefix(forward):
    plan = _fixed_report(dict(
        amount="def amount(t): return balance(t, t % 2)",
        balance='''def balance(year, scenario):
    if year <= scenario:
        return scenario
    return stage(year - 1, scenario)''',
        stage=f'def stage(k, j): return {forward} + 1'))
    assert lower_prefixes(plan) == ()
    with pytest.raises(ValueError, match="stage"):
        _check_helper_calls(plan)
