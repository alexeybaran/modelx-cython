import pathlib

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


def test_create_setup_preserves_report_toolchain(tmp_path, monkeypatch):
    """C++17 is local to the runtime report. Every strict target retains its FP flags."""
    import runpy
    import sys

    import setuptools

    monkeypatch.chdir(tmp_path)
    model = pathlib.Path('Model_cy')
    model.mkdir()
    ordinary = model / '_mx_classes.py'
    report = model / '_mx_prepared_loop.pyx'
    ordinary.write_text('value = 1\n')
    cxx = '/std:c++17' if sys.platform == 'win32' else '-std=c++17'
    fp = ['/fp:strict'] if sys.platform == 'win32' else ['-fno-fast-math', '-ffp-contract=off']
    report.write_text(f'# distutils: language = c++\n# distutils: extra_compile_args = {cxx}\nvalue = 1\n')
    setup = tmp_path / 'setup.py'
    build = {}
    monkeypatch.setattr(setuptools, 'setup', build.update)
    for strict_model in (False, True):
        create_setup(model.name, [ordinary, report], setup,
                     strict_model_fp=strict_model, strict_report_fp=True)
        runpy.run_path(str(setup))
        classes, prepared = build['ext_modules']
        assert classes.name == 'Model_cy._mx_classes'
        assert classes.extra_compile_args == (fp if strict_model else [])
        assert prepared.name == 'Model_cy._mx_prepared_loop'
        assert prepared.language == 'c++'
        assert set(prepared.extra_compile_args) == {cxx, *fp}
