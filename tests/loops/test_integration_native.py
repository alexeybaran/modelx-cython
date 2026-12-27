"""Exercise the explicit M2.1 routes through real exports and extension modules."""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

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


_IMPORT_SAMPLE = "from LoopFixture import mx_model\n"
_FULL_SAMPLE = _IMPORT_SAMPLE + "mx_model.Projection.total()\n"
_Q_FORMULAS = {
    "a": "def a(t):\n    return 1.0 / b(t)\n",
    "b": "def b(t):\n    return x[t]\n",
    "total": "def total():\n    s = 0.0\n    for t in range(2):\n        s += a(t)\n    return s\n",
}


def _create_project(path, mode, *, formulas=None, horizon=4, sample=_FULL_SAMPLE,
                    values=(1.25, 2.5, 3.75, 5.0), export_from=None):
    path.mkdir()
    if formulas is None:
        formulas = {"A": A, "B": B, "total": total}
    if export_from is not None:
        shutil.copytree(export_from / "LoopFixture", path / "LoopFixture")
    else:
        model = mx.new_model("LoopFixture")
        try:
            projection = model.new_space("Projection")
            projection.x = np.array(values, dtype=np.float64)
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
    (path / "sample.py").write_text(sample, encoding="utf-8")
    return path


def _pair(parent, **options):
    native = _create_project(parent / "native", "require", **options)
    ordinary = _create_project(parent / "ordinary", "off", export_from=native, **options)
    assert (native / "sample.py").read_bytes() == (ordinary / "sample.py").read_bytes()
    return native, ordinary


def _translate(project, *args, after_sample=None):
    if after_sample is None:
        return _process(project, "-m", "modelx_cython", "LoopFixture", *args)
    # Observe entry into run_sample and optionally perturb its result, while
    # keeping the file examined by static admission identical to a normal sample.
    script = (
        "from pathlib import Path\n"
        "from modelx_cython import cli\n"
        "original = cli.run_sample\n"
        "def run_sample(*args, **kwargs):\n"
        "    Path('sample.flag').touch()\n"
        "    logger = original(*args, **kwargs)\n"
        + "".join("    " + line + "\n" for line in after_sample.splitlines())
        + "    return logger\n"
        "cli.run_sample = run_sample\n"
        "cli.entry_point_main()\n"
    )
    return _process(project, "-c", script, "LoopFixture", *args)


@pytest.fixture(scope="module")
def native_projects(tmp_path_factory):
    pytest.importorskip("islpy")
    parent = tmp_path_factory.mktemp("m2-native")
    return _build_pair(parent)


def _build_pair(parent, **options):
    pair = _pair(parent, **options)
    for project in pair:
        build = _translate(project)
        assert build.returncode == 0, build.stdout + build.stderr
    return pair


def _seed_outputs(project):
    paths = [project / "setup.py"]
    for dirname in ("LoopFixture_cy", "LoopFixture_cy_BAK1", "LoopFixture_cy_BAK2"):
        directory = project / dirname
        directory.mkdir()
        paths.append(directory / "old.flag")
    for number, path in enumerate(paths):
        path.write_bytes(bytes([number]))
    return _outputs(project)


def _outputs(project):
    return {
        path.relative_to(project): path.read_bytes()
        for path in project.rglob("*") if path.is_file() and (
            path.name == "setup.py" or path.relative_to(project).parts[0].startswith("LoopFixture_cy")
        )
    }


@pytest.mark.parametrize("sample", [
    _IMPORT_SAMPLE,
    _IMPORT_SAMPLE + "mx_model.Projection.b(0)\n",
    _IMPORT_SAMPLE + "if False:\n    mx_model.Projection.total()\n",
], ids=["import-only", "partial", "conditional"])
def test_require_refuses_incomplete_trace_before_effects(tmp_path, sample):
    pytest.importorskip("islpy")
    native, ordinary = _pair(tmp_path, formulas=_Q_FORMULAS, horizon=2,
                             sample=sample, values=(2.0, 4.0))
    outputs = _seed_outputs(native)
    result = _translate(native, "--translate-only", after_sample="")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "unsupported_sample" in result.stderr and "Projection.total" in result.stderr
    assert not (native / "sample.flag").exists()
    assert _outputs(native) == outputs

    result = _translate(ordinary, "--translate-only", after_sample="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (ordinary / "sample.flag").is_file()
    source = (ordinary / "LoopFixture_cy/_mx_classes.py").read_text(encoding="utf-8")
    assert "def total(_self) -> object:" in source
    # The uncalled indexed formula uses ordinary dict storage.
    assert "_v_a: dict" in source
    if sample == _IMPORT_SAMPLE:
        result = _translate(ordinary, "--compile-only")
        assert result.returncode == 0, result.stdout + result.stderr
        proc = _process(ordinary, "-c", _Q_UNTRACED_DRIVER, "host")
        assert proc.returncode == 0, proc.stdout + proc.stderr


def test_require_refuses_initializer_effect_before_import(tmp_path):
    pytest.importorskip("islpy")
    native, ordinary = _pair(tmp_path)
    for project in (native, ordinary):
        init = project / "LoopFixture/__init__.py"
        with init.open("a", encoding="utf-8") as source:
            source.write("\nfrom pathlib import Path\nPath('init.flag').touch()\n")
    outputs = _seed_outputs(native)
    result = _translate(native, "--translate-only", after_sample="")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "unsupported_export_boot" in result.stderr and "Projection.total" in result.stderr
    assert not (native / "sample.flag").exists()
    assert not (native / "init.flag").exists()
    assert _outputs(native) == outputs

    result = _translate(ordinary, "--translate-only", after_sample="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (ordinary / "init.flag").is_file()


def test_complete_sample_exception_preserves_u0_failure(tmp_path):
    pytest.importorskip("islpy")
    formulas = {**_Q_FORMULAS, "b": "def b(t):\n    return float(x[t])\n"}
    for project in _pair(tmp_path, formulas=formulas, horizon=2, values=(1.0, 0.0)):
        outputs = _seed_outputs(project)
        result = _translate(project, "--translate-only", after_sample="")
        assert result.returncode != 0, result.stdout + result.stderr
        assert "ZeroDivisionError" in result.stderr
        assert (project / "sample.flag").is_file()
        assert (project / "setup.py").read_bytes() == outputs[Path("setup.py")]
        assert (project / "LoopFixture_cy_BAK1/old.flag").read_bytes() == outputs[
            Path("LoopFixture_cy/old.flag")
        ]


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
        (host([1.0, 2.0, 3.0, 4.0]).x.reshape((2, 2)), 'input_array_shape'),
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


def _space_methods(project):
    path = project / "LoopFixture_cy/_mx_classes.py"
    code = path.read_text(encoding="utf-8")
    space = next(node for node in ast.parse(code).body
                 if isinstance(node, ast.ClassDef) and node.name == "_c_Projection")
    return {node.name: node for node in space.body if isinstance(node, ast.FunctionDef)}


def _assert_abi_equal(native, ordinary):
    filename = "LoopFixture_cy/_mx_classes.pxd"
    assert (native / filename).read_bytes() == (ordinary / filename).read_bytes()
    before, after = _space_methods(ordinary), _space_methods(native)
    assert before.keys() == after.keys()
    for name in before.keys() - {"_f_total"}:
        assert ast.dump(before[name]) == ast.dump(after[name]), name


def test_native_prefix_only_on_requested_formula(native_projects):
    native, ordinary = native_projects
    filename = "LoopFixture_cy/_mx_classes.py"
    assert "modelx_cython.loops" not in (ordinary / filename).read_text(encoding="utf-8")
    _assert_abi_equal(native, ordinary)
    before, after = _space_methods(ordinary), _space_methods(native)
    assert len(after["_f_total"].body) > len(before["_f_total"].body)
    ordinary_body = before["_f_total"].body
    assert list(map(ast.dump, after["_f_total"].body[-len(ordinary_body):])) == list(
        map(ast.dump, ordinary_body))


_Q_UNTRACED_DRIVER = _NATIVE_BOOTSTRAP + """
import warnings

space = host([2.0, 4.0])
for value in (space.total(), space.a(0), space.b(0), space.b(-1)):
    assert type(value) is np.float64 and np.isfinite(value)
assert space.b(-1) == 4.0
assert space.b(0) is space.b(0) and space.a(0) is space.a(0)
try:
    space.b(0.25)
except IndexError:
    pass
else:
    raise AssertionError('untraced NumPy index silently converted')
space = host([1.0, 0.0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    value = space.total()
assert type(value) is np.float64 and np.isposinf(value)
assert [item.category for item in caught] == [RuntimeWarning]
space.x = host([8.0, 4.0]).x
assert space.total() is value
"""


_Q_FULL_DRIVER = _NATIVE_BOOTSTRAP + """
import inspect
import json
import warnings


def observe(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value = fn()
            outcome = (type(value).__name__, repr(value))
        except (IndexError, OverflowError, TypeError, ZeroDivisionError) as exc:
            outcome = (type(exc).__name__, str(exc))
    return outcome, [item.category.__name__ for item in caught]

initial = [2.0, 4.0]
observations = {}
for name in ('a', 'b', 'total'):
    observations[name] = str(inspect.signature(getattr(host(initial), name)))
    if name != 'total':
        for key in (-1, 0, 1, 2, 0.25, np.int64(1)):
            call = getattr(host(initial), name)
            observation = observe(lambda: call(key))
            if key in (-1, 2):
                assert observation[0][0] == 'IndexError', observation
            observations[(name + ':' + type(key).__name__ + ':' + repr(key))] = observation

space = host(initial)
result = space.total()
assert type(result) is float and result == 0.75
space.x = host([8.0, 4.0]).x
assert space.total() == 0.75 and space.b(0) == 2.0 and space.b(1) == 4.0

space = host([1.0, 0.0])
observations['direct-error'] = observe(space.total)
assert observations['direct-error'][0][0] == 'ZeroDivisionError'
space.x = host([8.0, 4.0]).x
observations['direct-retry'] = observe(space.total)
assert observations['direct-retry'] == observations['direct-error']
assert type(space.b(1)) is float and space.b(1) == 0.0
assert space.b(0) == 1.0 and space.a(0) == 1.0
assert observe(lambda: space.a(1)) == observations['direct-error']

mode = 'require' if native else 'off'
space = host(initial)
query = prepare(space, targets=['total'], mode=mode)
assert query.explain()['route'] == ('kernel' if native else 'host')
answer = query.run()['total']
assert type(answer) is float and answer == 0.75
space = host([1.0, 0.0])
query = prepare(space, targets=['total'], mode=mode)
observations['batch-error'] = observe(query.run)
assert observations['batch-error'] == observations['direct-error']
space.x = host([8.0, 4.0]).x
if native:
    assert query.run() == {'total': 0.375}
else:
    assert observe(query.run) == observations['batch-error']
print(json.dumps(observations, sort_keys=True))
"""


def test_complete_trace_preserves_public_abi_and_errors(tmp_path):
    pytest.importorskip("islpy")
    native, ordinary = _build_pair(tmp_path, formulas=_Q_FORMULAS, horizon=2, values=(2.0, 4.0))
    _assert_abi_equal(native, ordinary)
    outcomes = []
    for project, route in ((native, "kernel"), (ordinary, "host")):
        proc = _process(project, "-c", _Q_FULL_DRIVER, route)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        outcomes.append(proc.stdout)
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("changed", ["LoopFixture/_mx_classes.py", "LoopFixture_cy/_mx_classes.py", "spec.py"])
def test_require_checks_admitted_sources_again_after_sample(tmp_path, changed):
    pytest.importorskip("islpy")
    project = _create_project(tmp_path / "project", "require")
    result = _translate(project, "--translate-only", after_sample=(
        f"changed = Path({changed!r})\n"
        "changed.write_bytes(changed.read_bytes() + b'\\n# changed by sample\\n')"
    ))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "the sample changed the admitted source or spec" in result.stderr
    assert (project / "sample.flag").is_file()
    assert not (project / "setup.py").exists()


def test_require_uses_real_u0_cache_extent(tmp_path):
    pytest.importorskip("islpy")
    native, ordinary = _pair(tmp_path)
    observed_extra_key = (
        "from LoopFixture import mx_model\n"
        "from modelx_cython.tracer import MxCodeFilter, trace_calls\n"
        "import numpy as np\n"
        "projection = mx_model.Projection\n"
        "projection.x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])\n"
        "with trace_calls(module='LoopFixture', logger=logger, max_typed_dict_size=0, "
        "code_filter=MxCodeFilter()):\n"
        "    projection.A(4)"
    )
    for project in (native, ordinary):
        result = _translate(project, "--translate-only", after_sample=observed_extra_key)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (project / "sample.flag").is_file()
    declaration = "LoopFixture_cy/_mx_classes.pxd"
    expected = (ordinary / declaration).read_bytes()
    assert b"[5] _has_A" in expected and b"[5] _has_B" in expected
    assert (native / declaration).read_bytes() == expected


def test_require_refuses_missing_actual_trace(tmp_path):
    pytest.importorskip("islpy")
    project = _create_project(tmp_path / "project", "require")
    result = _translate(project, "--translate-only", after_sample="logger.cells_info.clear()")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "incomplete_sample_trace" in result.stderr and "Projection.total" in result.stderr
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
    result = _translate(project, "--translate-only", after_sample="")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "cyclic_schedule" in result.stderr and "Projection.total" in result.stderr
    assert not (project / "sample.flag").exists()
    assert not (project / "setup.py").exists()
    assert (output / "old.flag").is_file()
    assert not (project / "LoopFixture_cy_BAK1").exists()


_BOUNDARY_DRIVER = _NATIVE_BOOTSTRAP + """
answer = float(sys.argv[2])
mode = 'require' if native else 'off'
space = host([] if answer == 0.0 and sys.argv[3] == 'ok' else [1.25, 2.5, 3.75, 5.0])
query = prepare(space, targets=['total'], mode=mode)
assert query.explain()['route'] == ('kernel' if native else 'host')
if sys.argv[3] == 'ok':
    for result in (query.run()['total'], space.total()):
        assert type(result) is float and result == answer, result
    if sys.argv[4] == '4':
        unchecked = host([1.25, 2.5, 0.0, 5.0])
        expected = 10.25 if sys.argv[5] == '1' else 16.5
        assert prepare(unchecked, targets=['total'], mode=mode).run() == {'total': expected}
        assert unchecked.total() == expected
else:
    values = [1.25, 2.5, 0.0, 5.0]
    package_host, direct_host = host(values), host(values)
    package = prepare(package_host, targets=['total'], mode=mode)
    for call in (package.run, direct_host.total):
        try:
            call()
        except ZeroDivisionError:
            pass
        else:
            raise AssertionError('the chosen exceptional branch did not run')
    updated = [500.0, 300.0, 4.0, 8.0]
    direct_host.x = package_host.x = host(updated).x
    assert direct_host.A(0) == 1.0
    assert direct_host.A(1) == 3.5
    assert direct_host.total() == 20.0
    assert package.run() == {'total': 912.5 if native else 20.0}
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
            f"    return previous + (1.0 / float(x[t]) if t == {bad} else float(x[t]))\n"
        ),
        "total": (
            "def total():\n"
            "    value = 0.0\n"
            f"    for t in range({horizon}):\n"
            "        value += A(t)\n"
            "    return value\n"
        ),
    }
    if horizon == 1:
        formulas["A"] = "def A(t):\n    if t == 0:\n        return 1.0\n    return B(t) + float(x[t])\n"
        formulas["B"] = "def B(t):\n    return A(t - 1) + 1.0\n"
    native, ordinary = _build_pair(tmp_path, formulas=formulas, horizon=horizon)
    _assert_abi_equal(native, ordinary)
    if answer is None:
        args = ("0.0", "error")
    else:
        args = (str(answer), "ok")
    args += (str(horizon), str(offset))
    for project, route in ((native, "kernel"), (ordinary, "host")):
        proc = _process(project, "-c", _BOUNDARY_DRIVER, route, *args)
        assert proc.returncode == 0, proc.stdout + proc.stderr
