"""Exercise the explicit M2.1 routes through real exports and extension modules."""

import ast
import os
import subprocess
import sys

import modelx as mx
import numpy as np
import pytest


def A(t):
    if t == 0:
        return x[t]
    return B(t) + float(x[t])


def B(t):
    return A(t - 1) * 0.5


def total():
    value = 0.0
    for t in range(4):
        value += A(t)
    return value


def _process(project, *args):
    return subprocess.run(
        [sys.executable, *args], cwd=project, text=True, capture_output=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )


def _create_project(path, mode, *, formulas=None, horizon=4):
    path.mkdir()
    if formulas is None:
        formulas = {"A": A, "B": B, "total": total}
    model = mx.new_model("LoopFixture")
    try:
        projection = model.new_space("Projection")
        projection.x = np.array([1.25, 2.5, 3.75, 5.0], dtype=np.float64)
        for name, formula in formulas.items():
            projection.new_cells(name=name, formula=formula)
        model.export(path / "LoopFixture")
    finally:
        model.close()

    (path / "spec.py").write_text(repr({
        "spaces": {"Projection": {
            "cells_param_size": {"t": max(horizon, 1)},
            "cells": {name: {"return_type": "float"} for name in formulas},
        }},
        "loops": {"targets": ["Projection.total"], "mode": mode},
    }), encoding="utf-8")
    (path / "sample.py").write_text(
        "from pathlib import Path\n"
        "Path('sample.flag').write_text('sample completed', encoding='utf-8')\n"
        "from LoopFixture import mx_model\n"
        + ("mx_model.Projection.total()\n" if mode == "off" else ""),
        encoding="utf-8",
    )
    return path


def _translate(project, *args):
    return _process(project, "-m", "modelx_cython", "LoopFixture", *args)


@pytest.fixture(scope="module")
def native_projects(tmp_path_factory):
    pytest.importorskip("islpy")
    parent = tmp_path_factory.mktemp("m2-native")
    native = _create_project(parent / "native", "require")
    ordinary = _create_project(parent / "ordinary", "off")
    for project in (native, ordinary):
        build = _translate(project)
        assert build.returncode == 0, build.stdout + build.stderr
        assert (project / "sample.flag").is_file()
    return native, ordinary


_NATIVE_BOOTSTRAP = """
from importlib.machinery import EXTENSION_SUFFIXES
import random
import sys

import numpy as np

class BlockBuilder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('islpy', 'modelx_cython.loops._plan', 'modelx_cython.loops._emit'):
            raise AssertionError('unexpected build-time import: ' + fullname)

sys.meta_path.insert(0, BlockBuilder())
from LoopFixture_cy import _mx_classes, mx_model
from modelx_cython.loops import prepare

assert _mx_classes.__file__.endswith(tuple(EXTENSION_SUFFIXES)), _mx_classes.__file__
native = sys.argv[1] == 'kernel'

def host(values):
    space = type(mx_model.Projection)(mx_model)
    space.x = np.frombuffer(np.array(values, dtype=np.float64).tobytes(), dtype=np.float64)
    return space
"""

_DRIVER = _NATIVE_BOOTSTRAP + """
def expected(values):
    # Independent recursive scalar recurrence, evaluated on plain Python floats.
    def a(t):
        if t == 0:
            return values[0]
        return b(t) + values[t]

    def b(t):
        return a(t - 1) * 0.5

    aa = [a(t) for t in range(4)]
    bb = [b(t) for t in range(1, 4)]
    return aa, bb, sum(aa, 0.0)

rng = random.Random(20261227)
for _ in range(1024):
    # Eighths are represented exactly and keep the independent sum exact.
    values = [rng.randint(-80, 80) / 8 for t in range(4)]
    aa, bb, answer = expected(values)
    space = host(values)
    direct = space.total()
    assert type(direct) is float and direct == answer, (values, direct, answer)
    space.x = host([500.0] * 4).x
    assert space.total() == answer
    assert [space.A(t) for t in range(4)] == aa
    assert [space.B(t) for t in range(1, 4)] == bb

    space = host(values)
    query = prepare(space, targets=['total'], mode='require' if native else 'off')
    explanation = query.explain()
    assert explanation['route'] == ('kernel' if native else 'host'), explanation
    assert explanation['selected'] == int(native), explanation
    packed = query.run()['total']
    assert type(packed) is float and packed == answer
    if native:
        # A packed request rebinds and has no observable effects on Direct caches.
        space.x = host([500.0] * 4).x
        rebound = expected([500.0] * 4)[2]
        assert query.run() == {'total': rebound}
        assert space.total() == rebound

if native:
    from modelx_cython.loops._ir import Unsupported

    class UnreadableHost:
        def __getattribute__(self, name):
            raise AssertionError(name)

    for unknown, targets in [(UnreadableHost(), ['total']),
                             (mx_model.Projection, ['total', 'A'])]:
        query = prepare(unknown, targets=targets, mode='require')
        assert query.explain()['route'] == 'reject'
        try:
            query.run()
        except RuntimeError as err:
            assert 'no_qualified_kernel' in str(err)
        else:
            raise AssertionError('uncertified request ran')

    for invalid, reason in [
        (host([1.0, 2.0, 3.0]).x, 'input_array_shape'),
        (np.arange(4, dtype=np.float32), 'input_array_dtype'),
        (host([1.0, 2.0, 3.0, 4.0]).x[::-1], 'input_array_stride'),
        (np.arange(4, dtype=np.float64), 'input_array_owner'),
    ]:
        space = host([1.0, 2.0, 3.0, 4.0])
        good = space.x
        space.x = invalid
        query = prepare(space, targets=['total'], mode='require')
        for run in (space.total, query.run):
            try:
                run()
            except Unsupported as err:
                assert err.reason == reason, (err.reason, reason)
                assert err.site.cell == 'total'
            else:
                raise AssertionError('invalid binding reached computation')
        space.x = good
        answer = expected([1.0, 2.0, 3.0, 4.0])[2]
        assert query.run() == {'total': answer}
        assert space.total() == answer
"""


def test_native_direct_and_prepare(native_projects):
    native, ordinary = native_projects
    for project, route in ((native, "kernel"), (ordinary, "host")):
        proc = _process(project, "-c", _DRIVER, route)
        assert proc.returncode == 0, proc.stdout + proc.stderr


def test_native_prefix_only_on_requested_formula(native_projects):
    native, ordinary = native_projects
    filename = "LoopFixture_cy/_mx_classes.py"
    plain = (ordinary / filename).read_text(encoding="utf-8")
    assert "modelx_cython.loops" not in plain
    candidate = (native / filename).read_text(encoding="utf-8")

    def formulas(code):
        space = next(node for node in ast.parse(code).body
                     if isinstance(node, ast.ClassDef) and node.name == "_c_Projection")
        return {node.name: node for node in space.body
                if isinstance(node, ast.FunctionDef) and node.name.startswith("_f_")}

    before, after = formulas(plain), formulas(candidate)
    assert before.keys() == after.keys()
    assert ast.dump(before["_f_A"]) == ast.dump(after["_f_A"])
    assert ast.dump(before["_f_B"]) == ast.dump(after["_f_B"])
    assert len(after["_f_total"].body) > len(before["_f_total"].body)
    ordinary_body = before["_f_total"].body
    assert list(map(ast.dump, after["_f_total"].body[-len(ordinary_body):])) == list(
        map(ast.dump, ordinary_body))


def test_require_checks_admitted_sources_again_after_sample(tmp_path):
    pytest.importorskip("islpy")
    project = _create_project(tmp_path / "project", "require")
    with (project / "sample.py").open("a", encoding="utf-8") as sample:
        sample.write("with Path('LoopFixture/_mx_classes.py').open('a') as source:\n"
                     "    source.write('\\n# changed by sample\\n')\n")
    result = _translate(project, "--translate-only")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "the sample changed the admitted source or spec" in result.stderr
    assert (project / "sample.flag").is_file()
    assert not (project / "setup.py").exists()


def test_require_checks_final_u0_cache_extent(tmp_path):
    pytest.importorskip("islpy")
    project = _create_project(tmp_path / "project", "require")
    with (project / "sample.py").open("a", encoding="utf-8") as sample:
        sample.write("mx_model.Projection.x = [1.0, 2.0, 3.0, 4.0, 5.0]\n"
                     "mx_model.Projection.A(4)\n")
    result = _translate(project, "--translate-only")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "abi_changed" in result.stderr
    assert (project / "sample.flag").is_file()
    assert not (project / "setup.py").exists()


def test_require_refuses_cycle_before_effects(tmp_path):
    pytest.importorskip("islpy")
    project = _create_project(tmp_path / "project", "require", formulas={
        "A": "def A(t):\n    return A(t) + 1.0\n",
        "total": total,
    })
    output = project / "LoopFixture_cy"
    output.mkdir()
    (output / "old.flag").touch()
    result = _translate(project, "--translate-only")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "cyclic_schedule" in result.stderr and "Projection.total" in result.stderr
    assert not (project / "sample.flag").exists()
    assert not (project / "setup.py").exists()
    assert (output / "old.flag").is_file()
    assert not (project / "LoopFixture_cy_BAK1").exists()


_BOUNDARY_DRIVER = _NATIVE_BOOTSTRAP + """
answer = float(sys.argv[2])
space = host([] if answer == 0.0 and sys.argv[3] == 'ok' else [1.25, 2.5, 3.75, 5.0])
query = prepare(space, targets=['total'], mode='require')
assert query.explain()['route'] == 'kernel'
if sys.argv[3] == 'ok':
    for result in (query.run()['total'], space.total()):
        assert type(result) is float and result == answer, result
else:
    for call in (query.run, space.total):
        try:
            call()
        except ZeroDivisionError:
            pass
        else:
            raise AssertionError('the chosen exceptional branch did not run')
    space.x = host([500.0] * 4).x
    assert space.A(0) == 1.0
    assert space.A(1) == 3.5
"""


@pytest.mark.parametrize("horizon,base,offset,bad,answer", [
    (0, 0, -1, 2, 0.0),
    (1, 0, -1, 2, 1.0),
    (4, 3, 1, 9, 21.5),
    (4, 0, -1, 9, 24.0),
    (4, 0, -1, 2, None),
])
def test_native_recurrence_boundaries_and_lazy_errors(tmp_path, horizon, base, offset, bad, answer):
    pytest.importorskip("islpy")
    operator = "+" if offset > 0 else "-"
    formulas = {
        "A": (
            "def A(t):\n"
            f"    if t == {base}:\n"
            "        return 1.0\n"
            f"    previous = A(t {operator} 1)\n"
            f"    return previous + (1.0 / float(t - t) if t == {bad} else float(x[t]))\n"
        ),
        "total": (
            "def total():\n"
            "    value = 0.0\n"
            f"    for t in range({horizon}):\n"
            "        value += A(t)\n"
            "    return value\n"
        ),
    }
    project = _create_project(tmp_path / "project", "require", formulas=formulas, horizon=horizon)
    result = _translate(project)
    assert result.returncode == 0, result.stdout + result.stderr
    if answer is None:
        args = ("0.0", "error")
    else:
        args = (str(answer), "ok")
    proc = _process(project, "-c", _BOUNDARY_DRIVER, "kernel", *args)
    assert proc.returncode == 0, proc.stdout + proc.stderr
