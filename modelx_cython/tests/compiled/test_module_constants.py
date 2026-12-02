"""Label families as modules of int constants held in the model (modelx ``new_module``).

``AvTiming.BEF_INV`` is a plain int in Python. In the compiled model, a module Reference holding int
constants is fixed, as an IntEnum class Reference is. Its constants in comparisons, member tuples, typed
Cell arguments and table key parts are C constants. A Cell parameter compared with one family's
constants takes the family's range: its cache covers every label, not only the ones the sample used.
Values are ints on both sides, so no member conversion is involved.

The exported package can load such a module only with a modelx whose export runtime has a ModuleIO loader.
"""
import json
import subprocess
import sys

import modelx as mx
import pytest
from modelx.export import _mx_sys as export_runtime

pytestmark = pytest.mark.skipif(not hasattr(export_runtime, 'MiniModuleIO'),
                                reason="modelx's export runtime has no ModuleIO loader")

MODULES = {
    'AvTiming': 'BEF_WD = 0\nBEF_INV = 1\nEOM = 2\n',
    'Kind': 'DEATH = 0\nLAPSE = 1\nMATURITY = 2\n',
    'Sex': 'M = 0\nF = 1\nBY_LABEL = {"M": M, "F": F}\n',
}

FORMULAS = {
    'table': "lambda: pd.DataFrame({'q': [0.01, 0.02, 0.03, 0.04]}, "
             "index=pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 0), (1, 1)], names=['kind', 'sex']))",
    'labels': "lambda: pd.Series(['M', 'F', 'F'])",
    'sex': "lambda: Sex.BY_LABEL[labels()[k - 1]] if k % 2 else getattr(Sex, labels()[k - 1])",
    'kind': 'lambda: Kind.LAPSE if k > 1 else Kind.DEATH',
    'rate': 'lambda kind: 0.5 if kind == Kind.LAPSE else 1.0',
    'av_pp_at': 'lambda t, timing: 100.0 * t + (1.0 if timing == AvTiming.BEF_WD '
                'else 2.0 if timing == AvTiming.BEF_INV else 3.0)',
    'decr': "lambda t, kind: table().loc[(kind, Sex.F), 'q'] * t",
    'total': 'lambda: sum(decr(t, Kind.DEATH) + decr(t, Kind.LAPSE) + av_pp_at(t, AvTiming.BEF_INV) '
             'for t in range(4)) + rate(Kind.LAPSE)',
    'payout': 'lambda: kind() in (Kind.LAPSE, Kind.MATURITY)',
    'timing': 'lambda: AvTiming.EOM',
}

CHECK = '''\
from exported import mx_model as original
from exported_cy import mx_model as compiled
for k in (1, 2, 3):
    o, c = original.P[k], compiled.P[k]
    for name in ('total', 'payout', 'kind', 'sex', 'timing'):
        assert getattr(c, name)() == getattr(o, name)(), (name, k)
    for name in ('kind', 'sex', 'timing'):      # labels are ints in Python, compiled as live
        assert type(getattr(c, name)()) is int and type(getattr(o, name)()) is int, name
# labels the sample never passed: the caches span each family
assert compiled.P[1].av_pp_at(0, 2) == original.P[1].av_pp_at(0, 2) == 3.0
assert compiled.P[1].rate(2) == original.P[1].rate(2) == 1.0
try:
    compiled.P.Kind = None
except AttributeError:
    pass
else:
    raise AssertionError('a label module was rebindable in the compiled model')
print('module constants ok')
'''


def _build(tmp_path):
    import pandas as pd
    model = mx.new_model('ModuleConstants')
    try:
        space = model.new_space('P', formula='lambda k: None', refs={'pd': pd})
        for name, source in MODULES.items():
            (tmp_path / f'{name}_src.py').write_text(source, encoding='utf-8')
            space.new_module(name, f'{name}.py', tmp_path / f'{name}_src.py')
        for name, formula in FORMULAS.items():
            space.new_cells(name, formula)
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    for name in MODULES:
        (tmp_path / f'{name}_src.py').unlink()
    (tmp_path / 'sample.py').write_text(
        'from exported import mx_model as m\nfor k in (1, 2, 3):\n'
        '    p = m.P[k]; p.total(); p.payout(); p.kind(); p.sex(); p.timing()\n', encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                   cwd=tmp_path, check=True)


def test_label_modules_compile_to_constants(tmp_path):
    _build(tmp_path)
    report = json.loads((tmp_path / 'exported_cy' / '_mx_admission.json').read_text(encoding='utf-8'))
    cells = {key.rsplit('._f_', 1)[-1]: entry for key, entry in report.items() if isinstance(entry, dict)}
    assert cells['av_pp_at']['native_enum_comparisons'] == 2
    assert cells['payout']['native_enum_comparisons'] == 2
    assert cells['total']['native_enum_constants'] == 4      # Kind.DEATH, Kind.LAPSE twice, AvTiming.BEF_INV
    source = (tmp_path / 'exported_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    for family in ('AvTiming', 'Kind'):
        assert f'self.{family}.' not in source, family
    assert '_v_av_pp_at: _mx_cy.double[4][3]' in source and '_v_rate: _mx_cy.double[3]' in source
    assert 'enum_member' not in source
    (tmp_path / 'check.py').write_text(CHECK, encoding='utf-8')
    result = subprocess.run([sys.executable, 'check.py'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'module constants ok' in result.stdout


def test_a_label_module_edited_after_the_build_raises(tmp_path):
    _build(tmp_path)
    (tmp_path / 'exported_cy' / 'Kind.py').write_text('DEATH = 0\nLAPSE = 2\nMATURITY = 1\n', encoding='utf-8')
    result = subprocess.run([sys.executable, '-c', 'from exported_cy import mx_model'], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert 'a label module differs' in result.stderr and "'LAPSE'" in result.stderr
