"""``int()`` of an int64 read is a Python int, as live: arithmetic on it does not wrap. The builtin is dropped only
where the value goes straight into a C long long use (a key part, a comparison, a ``range()`` bound, the return of a
cell of C long long result), where the int64 value itself is exact."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"n": [3_000_000, 5, -7]}, index=pd.Index([0, 1, 2], name="k"))',
          'U': 'pd.DataFrame({"v": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]}, index=pd.Index(range(7), name="i"))'}
CELLS = {
    'power': ('', 'm = int(data.T().loc[policy_id % 3, "n"])\nreturn float(m * m * m * m % 1_000_003)'),
    'product': ('t', 'return int(data.T().loc[policy_id % 3, "n"]) * 10 ** 13 + t'),
    'as_key': ('t', 'return data.U().loc[int(data.T().loc[1, "n"]) - t, "v"]'),
    'compare': ('t', 'return 1.0 if int(data.T().loc[policy_id % 3, "n"]) > t else 0.0'),
}


def test_int_of_an_int_read_is_a_python_int(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(0, 1, 2))
    assert not failures, '\n'.join(failures)
    source = (tmp_path / 'probe_nomx_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    assert source.count('m = int((') == 1, 'int() kept where the value is multiplied'
