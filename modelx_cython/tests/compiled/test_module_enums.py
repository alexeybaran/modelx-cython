"""IntEnum classes held in a model module (modelx ``new_module``) are enum definitions.

A module Reference whose module defines enum-safe IntEnum classes is fixed in the compiled model, as an
IntEnum class Reference is: ``enums.Kind.DEATH`` in a comparison, a member tuple, an argument of a typed
Cell or a table key part is a C constant, an argument traced as the class takes its whole member range,
and a Cell holding a member gives Python the member. The module has no importable name (modelx runs it
as ``<unnamed module>``): the compiled package finds its classes through the bound Reference, which checks
that their members are the ones the model was compiled with.

The exported package can load such a module only with a modelx whose export runtime has a ModuleIO loader.
"""
import json
import subprocess
import sys
import textwrap

import modelx as mx
import pytest
from modelx.export import _mx_sys as export_runtime

pytestmark = pytest.mark.skipif(not hasattr(export_runtime, 'MiniModuleIO'),
                                reason="modelx's export runtime has no ModuleIO loader")

SOURCE = textwrap.dedent('''\
    from enum import IntEnum


    class Kind(IntEnum):
        DEATH = 0
        LAPSE = 1
        MATURITY = 2


    class Sex(IntEnum):
        M = 0
        F = 1
    ''')

FORMULAS = {
    'table': '''lambda: pd.DataFrame({'q': [0.01, 0.02, 0.03, 0.04]},
        index=pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 0), (1, 1)], names=['kind', 'sex']))''',
    'sex': "lambda: enums.Sex['F'] if k % 2 else enums.Sex['M']",
    'kind': 'lambda: enums.Kind.LAPSE if k > 1 else enums.Kind.DEATH',
    'rate': 'lambda kind: 0.5 if kind == enums.Kind.LAPSE else 1.0',
    'decr': "lambda t, kind: table().loc[(kind, enums.Sex.F), 'q'] * t",
    'total': 'lambda: sum(decr(t, enums.Kind.DEATH) + decr(t, enums.Kind.LAPSE) for t in range(4)) '
             '+ rate(enums.Kind.LAPSE)',
    'payout': 'lambda: kind() in (enums.Kind.LAPSE, enums.Kind.MATURITY)',
    'label': 'lambda: kind().name + sex().name',
}

CHECK = '''\
from exported import mx_model as original
from exported_cy import mx_model as compiled
for k in (1, 2, 3):
    o, c = original.P[k], compiled.P[k]
    for name in ('kind', 'sex'):
        assert getattr(c, name)() is getattr(o, name)() or repr(getattr(c, name)()) == repr(getattr(o, name)()), name
        assert type(getattr(c, name)()).__name__ == type(getattr(o, name)()).__name__, name
    for name in ('total', 'payout', 'label'):
        assert getattr(c, name)() == getattr(o, name)(), (name, k)
assert compiled.P.rate(2) == original.P.rate(2) == 1.0      # beyond the traced members: the class's range
try:
    compiled.P.enums = None
except AttributeError:
    pass
else:
    raise AssertionError('a module definition was rebindable in the compiled model')
print('module enums ok')
'''


def _build(tmp_path):
    import pandas as pd
    (tmp_path / 'enums_src.py').write_text(SOURCE, encoding='utf-8')
    model = mx.new_model('ModuleEnums')
    try:
        space = model.new_space('P', formula='lambda k: None', refs={'pd': pd})
        space.new_module('enums', 'enums.py', tmp_path / 'enums_src.py')
        for name, formula in FORMULAS.items():
            space.new_cells(name, formula)
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'enums_src.py').unlink()        # only the copy in the model folder remains
    (tmp_path / 'sample.py').write_text(
        'from exported import mx_model as m\nfor k in (1, 2, 3):\n'
        '    p = m.P[k]; p.total(); p.payout(); p.label(); p.kind(); p.sex()\n', encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                   cwd=tmp_path, check=True)


def test_module_enums_are_definitions(tmp_path):
    _build(tmp_path)
    report = json.loads((tmp_path / 'exported_cy' / '_mx_admission.json').read_text(encoding='utf-8'))
    cells = {key.rsplit('._f_', 1)[-1]: entry for key, entry in report.items() if isinstance(entry, dict)}
    assert cells['rate']['native_enum_comparisons'] == 1
    assert cells['payout']['native_enum_comparisons'] == 2
    assert cells['total']['native_enum_constants'] == 3
    assert cells['rate']['enum_domains'] == {'kind': '<unnamed module>.Kind (3 members)'}
    source = (tmp_path / 'exported_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    assert 'self.enums.Kind' not in source and '_mx_enum_const_' in source
    (tmp_path / 'check.py').write_text(CHECK, encoding='utf-8')
    result = subprocess.run([sys.executable, 'check.py'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'module enums ok' in result.stdout


def test_a_module_edited_after_the_build_raises(tmp_path):
    _build(tmp_path)
    module = tmp_path / 'exported_cy' / 'enums.py'
    module.write_text(SOURCE.replace('MATURITY = 2', 'MATURITY = 3'), encoding='utf-8')
    result = subprocess.run([sys.executable, '-c', 'from exported_cy import mx_model'], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "enum definition 'Kind' of a model module differs" in result.stderr
