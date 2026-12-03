import pytest

from modelx_cython.config import TransSpec


testdata_nested = {"cells": {"sample": None}}
testdata_space = {
    "cells_params": {"t": {"size": 241}},
    "cells": {"disc_factors": {"return_type": "object"}},
    "spaces": {"Nested": testdata_nested},
}

testdata = {"spaces": {"Projection": testdata_space}}


class TestConf:
    @pytest.mark.parametrize(
        "obj_path",
        ["ModelName._mx_class_._c_Projection", "ModelName._mx_class_._m_Projection"],
    )
    def test_get_data(self, obj_path):
        data = TransSpec(testdata).get_spec(obj_path)
        assert data == testdata_space

    @pytest.mark.parametrize(
        "obj_path",
        [
            "ModelName._m_Projection._mx_classes._c_Nested",
            "ModelName._m_Projection._m_Nested",
        ],
    )
    def test_get_data2(self, obj_path):
        data = TransSpec(testdata).get_spec(obj_path)
        assert data == testdata_nested


@pytest.mark.parametrize('data',[
    {'automatic_optimizations':1}, {'native_cache_hits':True},
    {'dense_miss_binding':False,'native_cache_hits':'both'},
    {'dense_miss_binding':False,'propagate_exact_receiver':True},
])
def test_invalid_dependent_policy_is_rejected_before_emission(data):
    with pytest.raises(ValueError):
        TransSpec(data)


def test_explicit_policy_overrides_keep_their_existing_dependencies():
    policy=TransSpec({'automatic_optimizations':False,'dense_miss_binding':True,
        'propagate_exact_receiver':True,'native_cache_hits':'both'}).policy
    assert policy.propagate_exact_receiver and policy.native_cache_hits=='both'


def test_disabling_automatic_selection_disables_implicit_dense_entries():
    policy = TransSpec({'automatic_optimizations': False}).policy
    assert not policy.dense_miss_binding
    assert not policy.propagate_exact_receiver
    assert policy.native_cache_hits == 'none'


def test_spec_entry_for_a_space_at_another_level_is_an_error():
    """lifelib ALM core repro_spec_unknown_space.py: a nested Space declared at the top level was
    ignored, and its ranges inferred from the sample."""
    import pytest
    from modelx_cython.config import SpecError
    tree = {'Outer': {'Inner': {}}, 'Other': {}}
    right = TransSpec({'spaces': {'Outer': {'cells_param_size': {'t': 10},
                                            'spaces': {'Inner': {'cells_param_size': {'d': 3}}}}}})
    right.check_spaces(tree)
    wrong = TransSpec({'spaces': {'Outer': {'cells_param_size': {'t': 10}},
                                  'Inner': {'cells_param_size': {'d': 3}}}})
    with pytest.raises(SpecError, match=r"spec entry \['spaces'\]\['Inner'\]: the model has no child "
                                        r"Space 'Inner'; a Space 'Inner' is at Outer.Inner: write its "
                                        r"entry in the 'spaces' of 'Outer'"):
        wrong.check_spaces(tree)
    with pytest.raises(SpecError, match=r"\['spaces'\]\['Outer'\]\['spaces'\]\['Missing'\]: Outer has "
                                        r"no child Space 'Missing'$"):
        TransSpec({'spaces': {'Outer': {'spaces': {'Missing': {}}}}}).check_spaces(tree)
    with pytest.raises(SpecError, match="must be a dict"):
        TransSpec({'spaces': {'Other': 3}}).check_spaces(tree)


def test_space_tree_reads_the_export_layout(tmp_path):
    from modelx_cython.config import space_tree
    (tmp_path / '_m_A' / '_m_B').mkdir(parents=True)
    (tmp_path / '_mx_classes.py').write_text('class _c_A(_mx_sys.BaseSpace):\n    pass\n'
                                             'class _c_C(_mx_sys.BaseSpace):\n    pass\n')
    (tmp_path / '_m_A' / '_mx_classes.py').write_text('class _c_B(_mx_sys.BaseSpace):\n    pass\n')
    assert space_tree(tmp_path) == {'A': {'B': {}}, 'C': {}}


def test_mx2cy_rejects_the_spec_before_tracing(tmp_path):
    import subprocess, sys
    import modelx as mx
    m = mx.new_model('SpecLevels')
    try:
        m.new_space('Outer').new_space('Inner').new_cells('f', lambda d: d)
        m.export(tmp_path / 'exported')
    finally:
        m.close()
    (tmp_path / 'sample.py').write_text("raise SystemExit('the sample must not run')\n")
    (tmp_path / 'spec.py').write_text(repr({'spaces': {'Inner': {'cells_param_size': {'d': 5}}}}))
    done = subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--translate-only'],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode != 0
    assert "a Space 'Inner' is at Outer.Inner" in done.stderr
    assert 'the sample must not run' not in done.stderr


def test_undeclared_ranges_rule():
    from modelx_cython.config import undeclared_ranges
    report = {
        'm._m_P._mx_classes._c_Q._f_f': {'cache': 'dense', 'arguments': {'t': 'long long', 'k': 'object'},
                                          'declared_sizes': {}},
        'm._mx_classes._c_P._f_g': {'cache': 'dense', 'arguments': {'t': 'long long'},
                                     'declared_sizes': {'t': 'P'}},
        'm._mx_classes._c_P._f_h': {'cache': 'scalar', 'arguments': {}, 'declared_sizes': {}},
    }
    assert undeclared_ranges(report) == ['P.Q.f(t)']


def test_mx2cy_require_declared_ranges(tmp_path):
    import subprocess, sys
    import modelx as mx
    m = mx.new_model('DeclaredRanges')
    try:
        s = m.new_space('S')
        s.new_cells('f', lambda t: t * 2.0)
        s.new_cells('g', lambda u: u * 3.0)
        m.export(tmp_path / 'exported')
    finally:
        m.close()
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.S.f(3)\nm.S.g(2)\n')
    spec = {'require_declared_ranges': True, 'spaces': {'S': {'cells_param_size': {'t': 600}}}}
    (tmp_path / 'spec.py').write_text(repr(spec))
    done = subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--translate-only'],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode != 0
    assert "not declared in 'cells_param_size'" in done.stderr and 'S.g(u)' in done.stderr
    assert 'S.f(t)' not in done.stderr
    spec['spaces']['S']['cells_param_size']['u'] = 10
    (tmp_path / 'spec.py').write_text(repr(spec))
    done = subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--translate-only'],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
