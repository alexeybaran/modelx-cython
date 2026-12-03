# Tables-only: fixes after the independent review (R1–R10)

The review of r5/tables-only (verdict NOT READY) listed R1–R10. Each fix below is its own commit on r5/tables-only,
with a test that compares the compiled model with live modelx and fails before the fix. The yardstick is the owner's
rule: compiled equals live, or the build stops or the call raises. A different value is a defect. A raise where live
returns is accepted and documented here.

## Fixed

- **R1, tables edited in place.**
  - A table that is a cell's value or a Reference is assumed fixed. No model-wide tracking: the build warns when a
    formula edits such a table in place (fcf77b4).
  - The per-formula rule follows edits inside one formula through containers, held methods, unknown callees and views
    (c0eb72e). A formula's own copy (`.copy()`, a filter or merge result, `pd.DataFrame(...)`) is not warned about.
  - verify_inputs is deleted.
- **R3, membership.** A key whose hash raises makes the membership raise, as live (263a294).
- **R4, float levels.** A float level finds only a number, as pandas does. Complex, Decimal and Fraction keys are
  absent (bcabf4c).
- **R5, labels.**
  - An index label or extreme is boxed as numpy.int64 where numpy's rules differ from a C integer's (61bd8f4).
  - `int()` of a label stays a Python int (a59be8a).
  - The builtin `max(T.index)` and `min(...)` over an index walk give Python's int, as live (see the commit after
    2dc2d71).
- **R6, numpy arithmetic.** `/`, `**`, `//` and `%` on a native read follow numpy (C pow, inf or nan on division by
  zero, numpy's floor division and modulo) through inline helpers in `_tables.pxd` (d36ab64).
- **R8, the test_fuzz_vector_keys SIGSEGV.**
  - The cause is a Cython bug, present from 3.2.4 to 3.3.2: in a chained comparison of Python objects
    (`T["q"] > 0.02 not in T.index`), the truth test of the first pair is not checked.
  - When it raises (a Series), the cell continues with the exception set and releases the Series twice. It then
    returns with the exception pending (SystemError), or a later garbage collection crashes.
  - Fix (344d245): the last pass splits every chain into `and` of its pairs. Each operand is evaluated once, in order.
- **View key parts** (found by the fuzz test once it stopped crashing; predates R3). A view's read or prefix looked up
  a list, an array or an index as one label: TypeError where live selects rows. The read now tests is_label. A prefix
  part goes through `pcode`, which is -1 when the part is not one label (350bcf4, 93ccad1).
- **R9.** A frame of a child space of an item class is computed per item. It is no longer taken as shared, so it keeps
  the per-item evaluation threshold (b95eb7c).
- **R10.** Every key pandas treats as list-like selects rows: range, ExtensionArray, Categorical, frozenset, dict views
  (b5677e3).
- **R8b.** The integration tests import their helper modules under the CI command (e0725a2).

## Accepted limits (documented, no code)

- **R2, int64 wraparound.** C int64 arithmetic on native reads wraps past 2**63, as numpy's int64 does for arrays.
  Python ints do not wrap. The owner's decision is to ignore overflow (d089420 reverts the R2 fix).
- **R7, raises where live continues.** These raise; they never return another value:
  - an int extreme of an empty index (`T.index.max()` of no rows; live returns NaN): ValueError "cannot convert
    float NaN to integer";
  - a column or level whose kind at run time differs from the kind traced (live continues with the object).

  test_forms_raises_where_live_continues pins the first.
- **Chains in a comprehension's iterable.** A chained comparison whose inner operand is not a name or a literal, inside
  a comprehension's iterable, is not split: Python forbids the assignment expression there. Cython's unchecked truth
  test remains for that form.
- **R1, in-formula edits not audited.** These are not followed: `setattr`, `getattr` calls, `exec`/`eval`, and an
  edit through an object that holds the table and is shared between cells. Neither are numpy writes through
  `.values` or `.to_numpy()` views.

## Tests

- **Exact comparisons.** forms_probe compares the kind and the exact value, NaN-aware (d8db0b0). The held,
  constant-key, stress and table API tests compare with `==` (cd3c977). All pass exactly.
  - test_table_cells_api differed by one ulp only through its own `sum()`. Python compensates the rounding for exact
    floats (a compiled C-typed cell returns float) but not for numpy.float64. Both sides now add with `+`.
- **Probe boundary.** The probe's 'vector for list' boundary is removed: tables-only has no vector types (f8530f1).
- **Text-only tests.** 82 test functions only check generated text: 59 unit, 12 compiled and 11 integration. Most are
  translator-pass unit tests (test_powers 18, test_read_audit 8, test_ordered_arguments 7, test_cache_hits 7). In the
  integration suites:
  - test_table_fuzz: four translation-only tests;
  - test_table_probe: 598 and 632;
  - test_forms_edit_by_another_formula: the warning;
  - test_table_numpy_values: 117;
  - test_table_read_warnings, test_table_safety_net, test_pandas_read_report.

  Side finding: test_tracer.py defines `test_logger_dedup_retains_native_admission_observations` twice, so the first
  copy never runs.

## Open items

- **A part of a MultiIndex extreme can differ in type only.** In the probe's sgrid (`extreme_part_key__sgrid`),
  live gives a Python int for `T.index.min()[1]`, and the compiled read gives numpy.int64 with the same value. A
  MultiIndex built with from_tuples or from_product gives numpy.int64 live, as compiled does. The probe frame's level
  is probably object-dtype holding Python ints (not verified). test_probe_compiled_equals_live fails on it.
- **A translator crash.** A formula that binds a MultiIndex frame to a local named `M`
  (`M = data.M()` then `M.index.max()[1]`, or `max(b for a, b in M.index)`) stops the build with an AttributeError in
  `without_fallbacks` (`'Call' object has no attribute 'value'`). The same formula with the local named `T` compiles.
  The crash predates this block; its cause has not been looked at.

## Not in this branch

These stay out until after the milestone: r5/tables-only-fast-reads, power-kinds, the complexity cuts (ZIP prefix,
ordered_view_read, the helpers cimport audit) and the hygiene items.
