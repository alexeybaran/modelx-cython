# SPDX-License-Identifier: LGPL-3.0-only
"""Ordered dense reductions with conditional payments and fallible cells."""
from contextlib import closing
from copy import deepcopy
import json
import os
import subprocess
import sys

import modelx as mx
import pytest

from modelx_cython._monthly.planner import export_report
from modelx_cython._isl import Program, ScheduleError
from modelx_cython._monthly.execution import EvaluationPolicy
from modelx_cython._monthly.reductions import fuse
from modelx_cython.prepared_loops import _Emitter


def _scan(name, term, stop='width(t)'):
    return f"""def {name}(t):
    if not active(t):
        return 0.0
    amount = 0.0
    for j in range({stop}):
        amount += {term}
    return amount"""


FORMULAS = dict(
    proj_len="def proj_len(): return 3",
    active="def active(t): return t != 1",
    width="def width(t): return data.size()[idx] if active(t) else 0",
    cohort="""def cohort(t, j):
    if j >= width(t):
        if data.reject()[idx]:
            raise ValueError('expired cohort')
        return 0.0
    if t > 0 and active(t - 1):
        return cohort(t - 1, j)
    return data.cash()[j]""",
    total=_scan("total", "cohort(t, j)"),
    twice=_scan("twice", "2.0 * cohort(t, j)"),
    interest=_scan("interest", "cohort(t, j) * (2.0 ** data.exponent()[idx])"),
    paid="""def paid(t):
    if not active(t):
        return 0.0
    return interest(t)""",
    omitted=_scan("omitted", "cohort(t, j) / 0.0"),
    optional="""def optional(t):
    if not active(t):
        return 0.0
    return omitted(t) if data.trigger()[idx] else 1.0""",
    partial=_scan("partial", "cohort(t, j)", "width(t) - 1"),
)
COLUMNS = ["total", "twice", "paid", "optional", "partial"]


def _plan():
    fields = {k: dict(kind='array', dtype='int64', shape=[1]) for k in ('size', 'trigger', 'exponent', 'reject')}
    fields['cash'] = dict(kind='array', dtype='float64', shape=[4])
    return export_report(dict(
        time_param="t", item_param="idx", horizon_cell="proj_len", formulas=FORMULAS, refs={},
        dense_phases={"cohort": dict(name='j', width=5)}, data=fields,
        results=dict(T=3, points=1, quantities=COLUMNS, calls={q: [q] for q in COLUMNS})), fixed=True)


def test_compatible_uses_and_control_proof(monkeypatch):
    plan = _plan()
    phases = plan['month']['cells']
    original = deepcopy(phases)
    ordinary = _Emitter(plan, {}, 'example.space', 'Projection').render()
    assert 'fold_total(' not in ordinary
    plan['fuse_reductions'] = True
    emitter = _Emitter(plan, {}, 'example.space', 'Projection')
    group, = emitter.fold_groups
    assert set(group['members']) == {'total', 'twice', 'interest'}
    assert emitter.prefetched == {'interest'}
    assert {'omitted', 'interest'} <= emitter.policy.once
    assert phases == original

    def replay(src):
        return src.split('cdef void replay(')[1].split('cdef void project(')[0]
    assert replay(ordinary) == replay(emitter.render())

    def reject(*args, **kwargs):
        raise ScheduleError('unproven')
    monkeypatch.setattr(Program, "lower", reject)
    with pytest.raises(ValueError, match="fuse_reductions requires"):
        _Emitter(plan, {}, 'example.space', 'Projection')


@pytest.mark.parametrize('change', ['key_write', 'break', 'history', 'unbound', 'guard', 'negative_zero'])
def test_nonindependent_or_unequal_ranges_are_left_alone(change):
    plan = _plan()
    phases = plan['month']['cells']
    policy = EvaluationPolicy(plan)
    cell = next(c for c in phases if c['name'] == 'interest')
    loop = next(s for s in cell['stmts'] if s['s'] == 'range')
    if change == 'key_write':
        loop['body'].append(dict(s='let', name=loop['name'], x=dict(op='const', type='i64', value=0)))
    if change == 'break':
        loop['body'].append(dict(s='break'))
    if change == 'history':
        cell['reads'] = [(k, -1, -1) for k, _, _ in cell['reads']]
    if change == 'unbound':
        loop['body'].append(dict(s='let', name='amount', x=dict(op='call_keyed', name='other', args=[])))
    if change == 'guard':
        cell['stmts'][0]['c']['x']['name'] = 'other'
    if change == 'negative_zero':
        cell['stmts'][0]['then'][0]['x']['value'] = -0.0
    before = deepcopy(phases)
    group, = fuse(phases, policy)
    assert set(group['members']) == {'total', 'twice'}
    assert phases == before


@pytest.mark.parametrize('step', [0, -1, 2])
def test_incompatible_step_declines_explicit_request(step):
    plan = _plan()
    plan['fuse_reductions'] = True
    for phase in plan['month']['cells']:
        for stmt in phase['stmts']:
            if stmt['s'] == 'range':
                stmt['step'] = step
    with pytest.raises(ValueError, match='fuse_reductions requires'):
        _Emitter(plan, {}, 'example.space', 'Projection')


def _native(tmp_path, cells, columns, dense, key, size, fields, expected_group, checks, *, triangular=False):
    with closing(mx.new_model("Folds")) as model:
        data = model.new_space("Data")
        for name, values in dict(model_point_table=[0], **fields).items():
            data.new_cells(name, f'lambda: {values!r}')
        projection = model.new_space("Projection", formula="lambda idx: None")
        projection.data = data
        for name, source in cells.items():
            projection.new_cells(name, source)
        model.export(tmp_path / "Folds")
    options = dict(engine="isl", months=3, quantities={n: n for n in columns},
                   dense_phases=[dense], fuse_reductions=True)
    if triangular:
        options["triangular_phases"] = options.pop("dense_phases")
    settings = {"spaces": {"Projection": {"cells_param_size": {("t", key): (3, size)}}},
                "prepared_loop": {"space": "Projection", "planner": options}}
    (tmp_path / "spec.py").write_text(repr(settings))
    (tmp_path / "sample.py").write_text(f"""
from Folds import mx_model
for n in {columns!r}:
    for t in range(3):
        getattr(mx_model.Projection[0], n)(t)
""")

    def run(*args):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
        subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, check=True)

    run("-m", "modelx_cython", "Folds")
    plan = json.loads((tmp_path / "Folds_cy" / "_mx_prepared_plan.json").read_text())
    group, = plan['report']['ordered_groups']
    assert set(group) == expected_group
    run("-c", """
from Folds import mx_model as ref
from Folds_cy import mx_model
from Folds_cy._mx_prepared_loop import PreparedLoop, QUANTITIES
import numpy as np
def project():
    return PreparedLoop(mx_model.Projection).shipped()[0]
expected = [[getattr(ref.Projection[0], q)(t) for t in range(3)] for q in QUANTITIES]
np.testing.assert_array_equal(project(), expected)
""" + checks)


def test_guarded_sums_and_checked_replay(tmp_path):
    fields = dict(size=[4], trigger=[0], exponent=[1], reject=[0], cash=[1e16, 1.0, -1e16, 3.0])
    _native(tmp_path, FORMULAS, COLUMNS, "cohort", "j", 5, fields, {'total', 'twice', 'interest'}, """
assert project()[:, 0].tolist() == [3.0, 6.0, 6.0, 1.0, 0.0]
assert project()[:, 1].tolist() == [0.0] * 5
# The speculative dense row now fails on expired keys. Checked replay
# must still publish exactly the same active values.
mx_model.Data.reject()[0] = 1
np.testing.assert_array_equal(project(), expected)
mx_model.Data.reject()[0] = 0
for field, value, flag in [('exponent', 1024, 4), ('trigger', 1, 2), ('size', 5, 1)]:
    data = getattr(mx_model.Data, field)()
    prior, data[0] = data[0], value
    with np.testing.assert_raises(ValueError) as failure:
        project()
    assert failure.exception.args[0][1] & flag, failure.exception
    data[0] = prior
    np.testing.assert_array_equal(project(), expected)
""")


def test_different_private_locals_and_empty_range(tmp_path):
    # Both scans use the same bucket interval with different loop-variable
    # names and a local called key. The empty prefix pays no interest.
    cells = dict(
        proj_len="def proj_len(): return 3",
        limit="""def limit(t):
    if t == 1 and data.width()[idx] < 0:
        raise ValueError("invalid width")
    return int(data.width()[idx]) if t == 1 else 2""",
        bucket="""def bucket(t, tenor):
    if tenor >= limit(t):
        return 0.0
    return bucket(t - 1, tenor) * 0.5 if t else data.exposure()[tenor]""",
        value="""def value(t):
    key = 0.0
    for i in range(t):
        key = key + bucket(t, i)
    return key""",
        weighted="""def weighted(t):
    key = 0.0
    for j in range(t):
        key = key + (j + 1) * bucket(t, j)
    return key""")
    _native(tmp_path, cells, ["value", "weighted"], "bucket", "tenor", 2,
            dict(exposure=[120.0, 80.0], width=[2]), {"value", "weighted"}, """
np.testing.assert_array_equal(project(), [[0.0, 60.0, 50.0], [0.0, 60.0, 70.0]])
# The last month reads the shrinking previous row, including its zero suffix.
mx_model.Data.width()[0] = 1
np.testing.assert_array_equal(project(), [[0.0, 60.0, 30.0], [0.0, 60.0, 30.0]])
mx_model.Data.width()[0] = 0
np.testing.assert_array_equal(project(), [[0.0] * 3] * 2)
mx_model.Data.width()[0] = -1
with np.testing.assert_raises(ValueError) as failure:
    project()
assert failure.exception.args[0][1] & 8
""")
    source = (tmp_path / "Folds_cy" / "_mx_prepared_loop.pyx").read_text()
    assert ">= cached_limit(" in source.split("cdef void project(")[1]


def test_aging_inventory_and_checked_replay(tmp_path):
    cells = dict(
        proj_len="def proj_len(): return 3",
        inventory="""def inventory(t, age):
    if age <= 0:
        return 3.0
    return inventory(t - 1, age - 1) * (1.0 / data.divisor()[t]) + 1.0""",
        assets="""def assets(t):
    cash = 0.0
    for i in range(t + 1):
        cash += inventory(t, i)
    return cash""",
        total="""def total(t):
    cash = 0.0
    for i in range(t + 1):
        cash += 2.0 * inventory(t, i)
    return cash""")
    _native(tmp_path, cells, ["assets", "total"], "inventory", "age", 3,
            dict(divisor=[0.0, 2.0, 4.0]), {"assets", "total"}, """
np.testing.assert_array_equal(project(), [[3, 5.5, 6.375], [6, 11, 12.75]])
mx_model.Data.divisor()[2] = 0.0
with np.testing.assert_raises(ValueError) as failure:
    project()
assert failure.exception.args[0][1] & 2
mx_model.Data.divisor()[2] = 4.0
np.testing.assert_array_equal(project(), expected)
""", triangular=True)
    source = (tmp_path / "Folds_cy" / "_mx_prepared_loop.pyx").read_text()
    replay, project = source.split('cdef void project(')
    assert 'for row_key in range(' in project and 'for row_key in range(' not in replay


def test_row_optimization_requires_complete_prior_storage():
    from modelx_cython._monthly.reuse import row_update

    def previous(x):
        return dict(op='sub', type='i64', a=x, b=dict(op='const', type='i64', value=1))

    age = dict(op='param', type='i64', name='age')
    load = dict(op='hist', name='inventory', type='f64', shift=0,
                t=previous(dict(op='month', type='i64')), index=previous(age))
    seed = dict(op='const', type='f64', value=3.0)
    guard = dict(op='le', a=age, b=dict(op='const', type='i64', value=0))
    cell = dict(name='inventory', type='f64', ring_depth=1, dense=dict(name='age', width=5, triangular=True),
                stmts=[{'s': 'if', 'c': guard, 'then': [dict(s='return', x=seed)], 'else': []},
                       dict(s='return', x=load)])
    assert row_update(cell)[0] == 1
    for obj, field, unsafe in [(load, 'index', age),  # the diagonal is missing from the previous month
                               (load, 't', previous(load['t'])), (load, 'shift', 1),
                               (guard, 'op', 'ge'), (guard['b'], 'value', -1),
                               (load, 'name', 'other')]:
        old, obj[field] = obj[field], unsafe
        assert row_update(cell) is None
        obj[field] = old
