"""``sub.index.asof(t)`` with a C long long ``t`` reads the inline integer search (asof_at_ll), and ``sub.index[i]``
the inline position; their errors are pandas' as before: no label at or below ``t`` is ValueError under ``int()``
and KeyError as a key, a position out of range IndexError. A double argument keeps asof_at.
"""
from forms_probe import compare

FRAMES = {'steps': 'pd.DataFrame({"r": [0.1, 0.2, 0.3, 0.4, 0.5]}, index=pd.MultiIndex.from_tuples('
                   '[(0, 1), (0, 4), (0, 9), (1, 0), (1, 6)], names=["scenario", "t"]))'}
SUB = 'sub = data.steps().loc[policy_id % 2]\n'
CELLS = {
    'rate_at': ('t', SUB + 'return float(sub.loc[sub.index.asof(t), "r"])'),
    'step_of': ('t', SUB + 'return int(sub.index.asof(t)) + t'),
    'step_lit': ('t', SUB + 'return int(sub.index.asof(5)) * t'),
    'rate_half': ('t', SUB + 'return float(sub.loc[sub.index.asof(t + 0.5), "r"])'),
    'first': ('t', SUB + 'return sub.index[0] + t'),
    'third': ('t', SUB + 'return sub.index[2] + t'),
    'back': ('t', SUB + 'return sub.index[-1 - t] * 2'),
}


def test_integer_asof_and_positions_are_inline_with_pandas_errors(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)
    source = (tmp_path / 'probe_nomx_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    # rate_at and rate_half also name their native key in the pandas branch of the read: two each
    assert source.count('.asof_at_ll(') == 4, source.count('.asof_at_ll(')
    assert source.count('.asof_at(') == 2, source.count('.asof_at(')
    assert source.count('.position(') >= 3
