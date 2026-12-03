import pathlib
from types import SimpleNamespace

import Cython.Build
import pytest
import setuptools

from modelx_cython.cli import iter_module_files, create_setup


def test_create_setup_declares_free_threading(tmp_path):
    """Importing a compiled model must not re-enable the GIL on 3.13t+."""
    setup_file = tmp_path / "setup.py"
    create_setup("Model_nomx_cy",
                 [pathlib.PurePath("Model_nomx_cy/_mx_sys.py"),
                  pathlib.PurePath("Model_nomx_cy/_mx_classes.py")],
                 setup_file)
    code = setup_file.read_text(encoding="utf-8")
    assert 'compiler_directives={"freethreading_compatible": True}' in code
    assert '"Model_nomx_cy/_mx_classes.py"' in code


def test_create_setup_uses_cython_output_as_generated(tmp_path, monkeypatch):
    setup_file = tmp_path / "setup.py"
    module = pathlib.PurePath("Model_nomx_cy/_mx_classes.py")
    create_setup("Model_nomx_cy", [module], setup_file)
    source = tmp_path / "_mx_classes.c"
    dense = "static CYTHON_INLINE double __pyx_f_13Model_nomx_cy_11_mx_classes__mx_cache_entry_0(void)"
    original = f"{dense};\n{dense} {{ return 0.0; }}\n"
    source.write_text(original, encoding="utf-8")
    extensions = [SimpleNamespace(name="Model_nomx_cy._mx_classes", sources=[str(source)])]
    received = {}

    def cythonize(paths, **kwargs):
        assert paths == [module.as_posix()]
        return extensions

    monkeypatch.setattr(Cython.Build, "cythonize", cythonize)
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: received.update(kwargs))
    exec(compile(setup_file.read_text(encoding="utf-8"), str(setup_file), "exec"), {"__name__": "__main__"})
    assert received["ext_modules"] is extensions
    assert source.read_text(encoding="utf-8") == original


def test_iter_module_files(tmp_path):
    root = tmp_path / "Model_nomx_cy"
    (root / "_m_Sub" / "_m_Nested").mkdir(parents=True)
    (root / "_mx_model.py").write_text("")
    (root / "_mx_classes.py").write_text("")
    (root / "_mx_sys.py").write_text("")    # not a model/space module
    (root / "_m_Sub" / "_mx_classes.py").write_text("")
    (root / "_m_Sub" / "_m_Nested" / "_mx_classes.py").write_text("")

    found = dict(iter_module_files(root))

    assert set(found) == {
        "Model_nomx_cy._mx_model",
        "Model_nomx_cy._mx_classes",
        "Model_nomx_cy._m_Sub._mx_classes",
        "Model_nomx_cy._m_Sub._m_Nested._mx_classes",
    }
    for fqname, path in found.items():
        assert path.is_file()


def test_create_setup_build_options(tmp_path):
    """Worker processes, annotation and debug information reach the generated script, and the
    build runs only when the script is run (a cythonize worker may import it again)."""
    setup_file = tmp_path / "setup.py"
    module = pathlib.PurePath("Model_nomx_cy/_mx_classes.py")
    create_setup("Model_nomx_cy", [module], setup_file)
    code = setup_file.read_text(encoding="utf-8")
    assert "nthreads=0," in code and "annotate=False," in code and "debug_info=False," in code
    assert "warnings=False)" in code
    assert 'if __name__ == "__main__":' in code
    create_setup("Model_nomx_cy", [module], setup_file, jobs=4, annotate=True, debug_info=True,
                 c_warnings=True)
    code = setup_file.read_text(encoding="utf-8")
    assert "nthreads=4," in code and "annotate=True," in code and "debug_info=True," in code
    assert "warnings=True)" in code
    received = {}
    import setuptools as st
    original = st.setup
    st.setup = lambda **kwargs: received.update(kwargs)
    try:
        exec(compile(code, str(setup_file), "exec"), {"__name__": "setup_imported"})
    finally:
        st.setup = original
    assert received == {}


def test_jobs_option():
    import argparse
    from modelx_cython.cli import _positive_int, default_jobs
    assert default_jobs() >= 1
    assert _positive_int("3") == 3
    for bad in ("0", "-1", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            _positive_int(bad)


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="no fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_run_in_child_reports_like_the_interpreter(capfd):
    from modelx_cython.cli import _run_in_child

    def fail():
        raise ValueError("translation failed")

    def leave(code):
        def task():
            raise SystemExit(code)
        return task

    assert _run_in_child(lambda: None) == 0
    assert _run_in_child(leave(None)) == 0
    assert _run_in_child(leave(3)) == 3
    assert _run_in_child(leave("message")) == 1
    assert _run_in_child(fail) == 1
    err = capfd.readouterr().err
    assert "message" in err
    assert "ValueError: translation failed" in err and "Traceback" in err
