"""Exercise an installed distribution from a directory outside the checkout."""

import argparse
from importlib import import_module, machinery, metadata, util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


def run_python(*args):
    subprocess.run([sys.executable, *args], check=True)


def assert_gil_disabled():
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        assert "PYTHON_GIL" not in os.environ
        assert not sys._is_gil_enabled()


def import_extension(name):
    assert_gil_disabled()
    module = import_module(name)
    assert isinstance(module.__loader__, machinery.ExtensionFileLoader), module
    assert module.__file__.endswith(sysconfig.get_config_var("EXT_SUFFIX"))
    assert_gil_disabled()
    print("Native extension", module.__file__)
    return module


def build_typed_fixture():
    # This fixture checks the toolchain before the compiler emits loop kernels.
    Path("typed_fixture.pyx").write_text(
        """# cython: freethreading_compatible=True
def weighted_sum(Py_ssize_t n, long long step):
    cdef Py_ssize_t i
    cdef long long total = 0
    with nogil:
        for i in range(n):
            total += i * (step + i)
    return total
""",
        encoding="utf-8",
    )
    Path("setup_fixture.py").write_text(
        """from Cython.Build import cythonize
from setuptools import setup

setup(ext_modules=cythonize("typed_fixture.pyx", language_level=3))
""",
        encoding="utf-8",
    )
    run_python("setup_fixture.py", "build_ext", "--inplace")
    return import_extension("typed_fixture")


def check_requests(fixture, prepare):
    for n, step in [(0, 3), (7, 3), (37, -2)]:
        expected = n * (n - 1) * (3 * step + 2 * n - 1) // 6
        result = fixture.weighted_sum(n, step)
        assert type(result) is int and result == expected, (n, step, result)

    calls = []

    class Host:
        def weighted_sum(self):
            calls.append("weighted_sum")
            return fixture.weighted_sum(7, 3)

    host = Host()
    auto = prepare(host, targets=["weighted_sum"])
    assert auto.explain()["reason"] == "no_qualified_kernel"
    assert auto.explain()["route"] == "host"
    assert calls == []
    assert auto.run() == {"weighted_sum": 154}
    assert calls == ["weighted_sum"]

    required = prepare(host, targets=["weighted_sum"], mode="require")
    assert required.explain()["route"] == "reject"
    try:
        required.run()
    except RuntimeError as error:
        assert "no_qualified_kernel" in str(error), error
    else:
        raise AssertionError("require accepted a request without a qualified kernel")
    assert calls == ["weighted_sum"]


def check_installed_runtime():
    assert_gil_disabled()
    assert util.find_spec("islpy") is None

    attempts = []

    class WatchIslImport:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "islpy":
                attempts.append(fullname)
            return None

    sys.meta_path.insert(0, WatchIslImport())
    import modelx_cython
    from modelx_cython.loops import prepare

    assert sys.prefix != sys.base_prefix
    origin = Path(modelx_cython.__file__).resolve()
    assert Path(sys.prefix).resolve() in origin.parents, origin
    assert (origin.parent / "_mx_sys.pxd").is_file()
    files = metadata.files("modelx-cython")
    assert any(path.name == "LICENSE_MONKEYTYPE.txt" for path in files)
    print("Installed package", origin, "| ABI", sysconfig.get_config_var("SOABI"))

    fixture = build_typed_fixture()
    check_requests(fixture, prepare)

    run_python("build_model.py")
    run_python("-m", "modelx_cython", "LockedSpaces_nomx")
    run_python("assert_cy.py")
    for module in ("_mx_classes", "_mx_sys"):
        import_extension(f"LockedSpaces_nomx_cy.{module}")
    assert attempts == [] and "islpy" not in sys.modules


def check_build_time_isl():
    import islpy as isl

    grid = isl.Set("{ [i, j] : 0 <= i < 4 and 0 <= j < 5 }")
    diagonal = isl.Set("{ [i, j] : j = 2 * i - 1 }")
    result = grid.intersect(diagonal)
    expected = isl.Set("{ [1, 1]; [2, 3] }")
    assert result.is_equal(expected)
    assert result.count_val().to_python() == 2
    print("islpy", metadata.version("islpy"), "| integer points", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isl", action="store_true", help="check the optional build dependency")
    args = parser.parse_args()
    if args.isl:
        check_build_time_isl()
    else:
        check_installed_runtime()
