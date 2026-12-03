"""A local assigned from a native table read has the C type of the read, for every pass that classifies locals.

The power pass and the passes after it (ordered_arguments, space_results) classify a formula's locals from their
assignments (powers.formula_local_kinds). A lowered table read is ``<native read> if <guard> else _mx_cy.cast(<C
type>, <pandas>)``, and its native read is a provider function of that C type (frame_reads.read_c_type), so the
local has that type, as a local from a Cell of that type does. Without it the power below, whose loop bound comes
from the table, stayed a power on objects (DIA_US guarantee_mths_pricing in its tables-only text). The values are
live's in every case.
"""
import json
import subprocess
import sys
import textwrap

from forms_probe import compare

FRAMES = {
    'prem': 'pd.DataFrame({"amt": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=pd.MultiIndex.from_tuples('
            '[(1, 0), (1, 2), (2, 0), (2, 1), (3, 3)], names=["point_id", "tk"]))',
    'cnt': 'pd.DataFrame({"n": [2, 3, 4, 5]}, index=pd.Index([0, 1, 2, 3], name="point_id"))',
}
CELLS = {
    'start_at': ('tk', 'return tk + 1'),
    'pricing': ('', 'table = data.prem()\nkeys = table.loc[policy_id].index\nprem_last = int(keys[len(keys) - 1])\n'
                    'v = 1.0 / 1.03\na = 0.0\nfor tk in range(prem_last + 1):\n'
                    '    if (policy_id, tk) not in table.index:\n        continue\n    s = start_at(tk) + 6\n'
                    '    a += 0.5 * v ** ((s - tk) / 12.0) * max(1.0, 0.5)\nreturn a'),
    # ordered_arguments: an integer exponent keeps the native power, int() of an integer is the integer
    'int_power': ('', 'n = int(data.cnt().loc[policy_id, "n"])\ny = 1.05 ** n\nreturn y + 1.0'),
    'int_power_neg': ('', 'n = int(data.cnt().loc[policy_id, "n"])\ny = 2 ** (-n)\nreturn y + 1.0'),
    'int_identity': ('', 'n = data.cnt().loc[policy_id, "n"]\nm = int(n) + 1\nreturn m * 0.5'),
}


def test_a_loop_bound_read_from_a_table_proves_the_power(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)
    report = json.loads((tmp_path / 'probe_nomx_cy' / '_mx_admission.json').read_text(encoding='utf-8'))
    pricing, = (entry for name, entry in report.items() if name.endswith('._f_pricing'))
    assert pricing['power_memo'], pricing
    source = (tmp_path / 'probe_nomx_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    assert '_mx_sys._mx_memo_pow(_mx_cy.address(self._mx_power_pricing), v, ((s - tk) / 12.0))' in source
    for line in ('    y = 1.05 ** n\n', '    y = 2 ** (-n)\n', '    m = (n) + 1\n'):
        assert line in source, line


HELD = '''\
import modelx as mx
import pandas as pd


def build():
    model = mx.new_model("Held")
    data = model.new_space("Data")
    data.raw_cnt = pd.DataFrame({"r": [0.01, 0.02, 0.03]}, index=pd.Index([0, 1, 2], name="point_id"))
    data.new_cells("cnt", "def cnt():\\n    return raw_cnt\\n")
    market = model.new_space("Market", formula="lambda shock=0: None")
    market.new_cells("rate", "lambda t, x: 0.01 + 0.5 * x + 0.001 * t + 0.0001 * shock")
    p = model.new_space("P", formula="lambda policy_id: None", refs={"data": data, "Market": market})
    p.new_cells("market", "lambda: Market(1)")
    p.new_cells("held", "def held(t):\\n    r = float(data.cnt().loc[policy_id, 'r'])\\n    return market().rate(t, r)\\n")
    return model
'''


def test_a_double_read_is_a_native_argument_of_a_held_item_cell(tmp_path):
    """space_results: the local is a C double, so the call goes through the held item's native method."""
    (tmp_path / 'held_model.py').write_text(HELD, encoding='utf-8')
    (tmp_path / 'build_model.py').write_text(
        'from held_model import build\nm = build()\nm.export("held_nomx", locked_spaces=["Data"])\nm.close()\n')
    (tmp_path / 'sample.py').write_text(
        'from held_nomx import mx_model as m\nfor i in range(3):\n    for t in range(3):\n        m.P[i].held(t)\n')
    (tmp_path / 'spec.py').write_text(repr({'parallel_workers': 1}))
    (tmp_path / 'checks.py').write_text(textwrap.dedent('''\
        import json
        from held_model import build
        import held_nomx_cy as c
        compiled, live = type(c.mx_model)(), build()
        print(json.dumps([[compiled.P[i].held(t), live.P[i].held(t)] for i in range(3) for t in range(3)]))
        '''))
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=tmp_path, check=True, timeout=1200,
                                    capture_output=True, text=True)
    run('build_model.py')
    run('-m', 'modelx_cython', 'held_nomx', '--sample', 'sample.py', '--spec', 'spec.py')
    pairs = json.loads(run('checks.py').stdout.strip().splitlines()[-1])
    assert all(got == want for got, want in pairs), pairs
    source = (tmp_path / 'held_nomx_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    assert '_mx_cy.cast(_c_Market, _mx_pin_held_item_0(self)).rate(t, r)' in source
