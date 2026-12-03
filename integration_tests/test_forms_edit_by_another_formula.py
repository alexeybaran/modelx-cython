"""A frame edited in place by one formula is read by another as edited, as live: the edit is found in any formula of
the model, not only in the formula being lowered, so the reads of the edited frame stay pandas everywhere."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="k"))'}
CELLS = {
    'a_mut': ('', 'df = data.T()\ndf.loc[policy_id % 3, "x"] = 100.0 + policy_id\nreturn 0.0'),
    'b_read': ('t', 'return data.T().loc[policy_id % 3, "x"] + t'),
}


def test_an_edit_by_another_formula_is_read_as_live(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)


REFERENCE_EDIT = {
    'a_mut': ('', 'data.raw_T.loc[policy_id % 3, "x"] = 200.0 + policy_id\nreturn 0.0'),
    'b_read': ('t', 'return data.T().loc[policy_id % 3, "x"] + t'),
}


def test_an_edit_the_compiler_cannot_name_keeps_every_read_on_pandas(tmp_path):
    """An edit through a Reference (``data.raw_T``, the object ``data.T()`` returns): the compiler cannot tell which
    frame it edits, so every table read of the model stays pandas, and is read as live."""
    reads, failures = compare(tmp_path, FRAMES, REFERENCE_EDIT, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)
    assert not any(entry.get('form') not in (None, 'pandas') for entries in reads.values() if isinstance(entries, list)
                   for entry in entries if isinstance(entry, dict)), reads
