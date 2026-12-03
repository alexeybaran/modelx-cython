"""One coding of a key part per evaluation of the formula: the membership test and the reads of the same stable key
part share its level code (FrameReads.code_memo), a C local set at the first read.

A part is stable when it has one value for the whole evaluation: an int literal, a parameter the formula never binds
again, or a local bound once, by a plain assignment outside any loop. A local bound again (``rebound``) or bound in a
loop (``looped``) is coded at each read. The values, misses included (KeyError), are live's.
"""
import re

from forms_probe import compare

FRAMES = {'rates': 'pd.DataFrame({"v": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]}, index=pd.MultiIndex.from_product('
                   '[[0, 1, 2, 3], [0, 1]], names=["age", "sex"]))'}
CELLS = {
    'shared': ('t', 'a = t + 1\nif (a, policy_id % 2) not in data.rates().index:\n    return -1.0\n'
                    'return float(data.rates().loc[(a, policy_id % 2), "v"]) + data.rates().loc[(a, 0), "v"]'),
    'param': ('t', 'if (t, 1) in data.rates().index:\n    return float(data.rates().loc[(t, 1), "v"])\nreturn 0.0'),
    'rebound': ('t', 'a = t\nx = data.rates().loc[(a, 0), "v"] if (a, 0) in data.rates().index else 0.0\n'
                     'a = a + 2\nreturn x + data.rates().loc[(a, 1), "v"]'),
    'looped': ('t', 'total = 0.0\nfor k in range(3):\n    a = k + t\n    total += data.rates().loc[(a, 0), "v"]\n'
                    'return total'),
}


def test_a_stable_key_part_is_coded_once_per_evaluation(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)
    source = (tmp_path / 'probe_nomx_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    formulas = {}
    for name in CELLS:
        dense = re.search(rf'def _f_{name}\(self[^)]*\)[^\n]*\n\s+return (_mx_dense_formula_\d+)\(', source).group(1)
        formulas[name] = re.search(rf'\ndef {dense}\(.*?(?=\n@|\Z)', source, re.S).group(0)
    # `a` at its three reads, the literal 0 at its one; `t` and the literal 1 at both reads of `param`
    assert formulas['shared'].count('(_mx_kc_0 if _mx_kc_0 != -3 else (_mx_kc_0 := ') == 3
    assert formulas['shared'].count('_mx_kc_0: _mx_cy.Py_ssize_t = -3') == 1
    assert formulas['param'].count('(_mx_kc_0 if _mx_kc_0 != -3 else (_mx_kc_0 := ') == 2
    # `a` bound twice, or in a loop, is coded at each read (its literal second parts are still shared)
    memo_of_a = re.compile(r':= _mx_helper_\w+\.kcode\(_mx_cy\.cast\(_mx_helper_\w+\.PreparedRef, self\._mx_tp_\d+\), 0, a\)')
    for name in ('rebound', 'looped'):
        assert not memo_of_a.search(formulas[name]) and '.kcode(' in formulas[name], name
    assert memo_of_a.search(formulas['shared'])
