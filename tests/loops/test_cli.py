import io
import os
import subprocess
import sys
from types import SimpleNamespace

import modelx as mx
import pytest

from modelx_cython.cli import main


@pytest.fixture
def project(tmp_path):
    model_path = tmp_path / "BoundaryModel"
    model = mx.new_model()
    try:
        space = model.new_space(name="Projection")

        @mx.defcells(space=space)
        def pay(t):
            return t * 1.5

        model.export(model_path)
    finally:
        model.close()

    sample = tmp_path / "sample.py"
    journal = tmp_path / "sample.log"
    sample.write_text(
        "from pathlib import Path\n"
        f"with Path({str(journal)!r}).open('a') as log:\n"
        "    log.write('sample\\n')\n"
        "from BoundaryModel import mx_model\n"
        "assert mx_model.Projection.pay(2) == 3.0\n",
        encoding="utf-8",
    )
    return SimpleNamespace(
        path=tmp_path, source=model_path, sample=sample, journal=journal,
        spec=tmp_path / "spec.py", setup=tmp_path / "setup.py",
        output=tmp_path / "BoundaryModel_cy",
    )


def _arguments(project, *, mode="--translate-only", no_spec=False):
    spec_args = ["--no-spec"] if no_spec else ["--spec", str(project.spec)]
    return [str(project.source), "--sample", str(project.sample), mode, *spec_args]


def _run_cli(project, *, blocked=(), mode="--translate-only", no_spec=False):
    # Fail the subprocess if an optional module is imported on these paths.
    bootstrap = f"""
import runpy
import sys

class BlockedImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {blocked!r}:
            raise AssertionError('unexpected import: ' + fullname)

sys.meta_path.insert(0, BlockedImports())
runpy.run_module('modelx_cython', run_name='__main__')
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-Wdefault", "-c", bootstrap,
         *_arguments(project, mode=mode, no_spec=no_spec)],
        cwd=project.path, env=env, text=True, capture_output=True,
    )


def _snapshot(path):
    return {
        child.relative_to(path): child.read_bytes()
        for child in path.rglob("*") if child.is_file()
    }


def test_direct_auto_and_off_match_default_translation(project):
    project.spec.write_text("{}", encoding="utf-8")
    default = _run_cli(project, blocked=("modelx_cython.loops", "islpy"))
    assert default.returncode == 0, default.stderr
    assert default.stderr == ""
    code = _snapshot(project.output)
    setup = project.setup.read_bytes()
    assert any(path.suffix == ".pxd" for path in code)
    assert project.journal.read_text(encoding="utf-8") == "sample\n"

    project.spec.write_text(
        '{"loops": {"targets": ["Projection.pay"], "mode": "off"}}',
        encoding="utf-8",
    )
    off = _run_cli(project, blocked=("islpy",))
    assert off.returncode == 0, off.stderr
    assert (off.stdout, off.stderr) == (default.stdout, default.stderr)
    assert _snapshot(project.output) == code
    assert project.setup.read_bytes() == setup
    assert project.journal.read_text(encoding="utf-8") == "sample\nsample\n"

    project.spec.write_text('{"loops": {"targets": ["Projection.pay"]}}', encoding="utf-8")
    broken = project.path / "islpy.py"
    marker = project.path / "optimizer.log"
    broken.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "raise ImportError('broken optional dependency')\n",
        encoding="utf-8",
    )
    auto = _run_cli(project)
    assert auto.returncode == 0, auto.stderr
    assert auto.stdout == default.stdout
    assert auto.stderr.splitlines() == [
        "loops: {'mode': 'auto', 'targets': ['Projection.pay'], 'route': 'host', "
        "'reason': 'no_qualified_kernel', 'selected': 0, 'total': 1}",
    ]
    assert not marker.exists()
    assert _snapshot(project.output) == code
    assert _snapshot(project.path / "BoundaryModel_cy_BAK1") == code
    assert project.setup.read_bytes() == setup
    assert project.journal.read_text(encoding="utf-8") == "sample\nsample\nsample\n"


def test_direct_require_rejects_before_import_sample_or_writes(project):
    project.spec.write_text(
        '{"loops": {"targets": ["Projection.pay"], "mode": "require"}}',
        encoding="utf-8",
    )
    project.journal.write_text("sample sentinel", encoding="utf-8")
    project.setup.write_text("setup sentinel", encoding="utf-8")
    model_import = project.path / "model-import.log"
    with (project.source / "__init__.py").open("a", encoding="utf-8") as source:
        source.write(f"\nfrom pathlib import Path\nPath({str(model_import)!r}).touch()\n")
    for folder in ("BoundaryModel_cy", "BoundaryModel_cy_BAK1", "BoundaryModel_cy_BAK2"):
        directory = project.path / folder
        directory.mkdir()
        (directory / "sentinel").write_text(folder, encoding="utf-8")
    before = _snapshot(project.path)

    result = _run_cli(project, blocked=("islpy",))
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "loops: {'mode': 'require', 'targets': ['Projection.pay'], 'route': 'reject', "
        "'reason': 'no_qualified_kernel', 'selected': 0, 'total': 1}",
    ]
    assert not model_import.exists()
    assert _snapshot(project.path) == before


@pytest.mark.parametrize("block, diagnostic", [
    (None, "dict"),
    ({"targets": ["pay"], "flag": True}, "dict"),
    ({"mode": "off"}, "targets"),
    ({"mode": None, "targets": ["pay"]}, "mode"),
    ({"targets": ["Projection[0].pay"]}, "target"),
])
def test_invalid_direct_config_has_no_effects(project, block, diagnostic):
    project.spec.write_text(repr({"loops": block}), encoding="utf-8")
    before = _snapshot(project.path)
    stderr = io.StringIO()
    assert main(_arguments(project), io.StringIO(), stderr) == 1
    assert diagnostic in stderr.getvalue()
    assert _snapshot(project.path) == before


@pytest.mark.parametrize("early, late", [
    (None, {"targets": ["pay"], "mode": "require"}),
    ({"targets": ["Projection.pay"]}, {"targets": ["pay"], "mode": "auto"}),
    ({"targets": ["Projection.pay"], "mode": "off"}, None),
])
def test_sample_cannot_add_change_or_remove_the_declaration(project, early, late):
    if early is not None:
        project.spec.write_text(repr({"loops": early}), encoding="utf-8")
    late_spec = repr({"loops": late} if late is not None else {})
    with project.sample.open("a", encoding="utf-8") as sample:
        sample.write(f"Path({str(project.spec)!r}).write_text({late_spec!r}, encoding='utf-8')\n")

    result = _run_cli(project)
    assert result.returncode == 1
    assert "the declaration must be defined before the sample and preserved by it" in result.stderr
    assert project.journal.read_text(encoding="utf-8") == "sample\n"
    assert not project.setup.exists()


@pytest.mark.parametrize("old_spec", [None, "[", b"\x80"])
def test_ordinary_sample_can_supply_or_fix_spec(project, old_spec):
    if isinstance(old_spec, bytes):
        project.spec.write_bytes(old_spec)
    elif old_spec is not None:
        project.spec.write_text(old_spec, encoding="utf-8")
    with project.sample.open("a", encoding="utf-8") as sample:
        sample.write(f"Path({str(project.spec)!r}).write_text('{{}}', encoding='utf-8')\n")

    result = _run_cli(project, blocked=("modelx_cython.loops", "islpy"))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert project.setup.exists()
    assert project.journal.read_text(encoding="utf-8") == "sample\n"


def test_missing_ordinary_spec_reports_existing_error_after_sample(project):
    result = _run_cli(project)
    assert result.returncode == 1
    assert "FileNotFoundError" in result.stderr
    assert "Add '--no-spec' to omit the spec file." in result.stderr
    assert project.journal.read_text(encoding="utf-8") == "sample\n"
    assert not project.setup.exists()


def test_preliminary_parse_does_not_duplicate_spec_warnings(project):
    project.spec.write_text(r'{"unknown": "\z"}', encoding="utf-8")
    result = _run_cli(project)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("invalid escape sequence") == 1


def test_auto_does_not_retry_sample_on_error(project):
    project.spec.write_text('{"loops": {"targets": ["Projection.pay"]}}', encoding="utf-8")
    with project.sample.open("a", encoding="utf-8") as sample:
        sample.write("raise ImportError('sample body failed')\n")

    result = _run_cli(project)
    assert result.returncode == 1
    assert result.stderr.count("no_qualified_kernel") == 1
    assert "ImportError: sample body failed" in result.stderr
    assert project.journal.read_text(encoding="utf-8") == "sample\n"
    assert not project.setup.exists()


def test_no_spec_and_compile_only_do_not_read_loop_declaration(project):
    project.spec.write_text(
        '{"loops": {"targets": ["Projection.pay"], "mode": "require"}}',
        encoding="utf-8",
    )
    blocked = ("modelx_cython.loops", "islpy")
    translation = _run_cli(project, blocked=blocked, no_spec=True)
    assert translation.returncode == 0, translation.stderr
    assert translation.stderr == ""

    project.sample.unlink()
    project.setup.write_text(
        "import sys\nassert sys.argv[1:] == ['build_ext', '--inplace']\nsys.exit(7)\n",
        encoding="utf-8",
    )
    compilation = _run_cli(project, blocked=blocked, mode="--compile-only")
    assert compilation.returncode == 7, compilation.stderr
    assert compilation.stderr == ""
    assert project.journal.read_text(encoding="utf-8") == "sample\n"
