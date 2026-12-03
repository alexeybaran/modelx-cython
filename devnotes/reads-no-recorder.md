# Table reads without the read recorder

Round 5. This removes the sample-run recorder of table reads (`read_notes.py`) from the row-and-table-reads
layer. The branch is `r5/reads-no-recorder`, on `r5/syntax-stack-on-64` (c04ca11).

## Reporting contract (owner)

No sample is involved in any of it.

1. A read **left on pandas** inside a per-step Cell (one with arguments) gives a build warning naming the Cell.
   The strict switch (`strict_tables` / `MX_CY_STRICT_TABLES=1`) stays opt-in and turns the warning into a build
   failure. Reads left on pandas in per-policy Cells, and pandas operations (a column selection, `.index`, a
   method on the frame), are listed in `_mx_read_audit.json`.
2. A read compiled **behind a run-time test** (native path plus pandas fallback) is listed with its Cell in the
   build report of lowered reads (`_mx_table_reads.json`, with `pandas_when`). It gives no warning.
3. Nothing is counted at run time.

## Commits

| Commit | Step | Content |
|---|---|---|
| 4743ddc | 1 | A key part that is a comparison or a boolean mask (`T['sa'] > x`, `&`, `\|`, `^`, `~` of them, also inside a tuple key) is declined from its text: the read stays pandas' own selection. |
| 2373a4f | 2 | The audit reads the formula as compiled, without its lowered reads' fallbacks. Every read of a traced frame left in it is a read or a pandas operation, with its decline reason. The sample-dependent fields (`evaluations`, `*_not_reached_by_the_sample`) are gone. |
| f2eaeb6 | 3 | No decision reads the notes (port of 3e7e3b6). |
| 4f89c46 | 4 | The recorder and everything only it used are removed. |
| (this) | — | This note. |

Why the earlier deletion failed: once the notes were ignored, the per-step mask read
`T.loc[T['sa'] > 100.0 * t, 'rate']` lowered behind `is_label`. The audit then skipped it as lowered, so the
warning and the strict stop were lost (values stayed right). Step 1 declines it by its text, and step 2 reports
it from the text.

## Lines

Step 4 removes 558 non-test lines and adds 28: `read_notes.py` (477), the sample run's recording branch, the
resolver's notes, `_mx_read_notes.json`, and in `frame_reads` `note_of`, the raised-in-the-sample veto and its
three calls, the selects-rows-in-the-sample decline, the several-numbers note of asof/searchsorted, and
`_ReadSources`. It removes 73 test lines (`test_read_notes.py`). `normal()` moves to `frame_reads`.

## Results with the notes off (step 3, f2eaeb6)

- **Unit:** 683 passed, 7 skipped.
- **Compiled and integration** (the table matrix, `test_table_read_warnings` in both modes, the small fuzz):
  977 passed, 1 skipped, 1 failed. The failure is the SIGSEGV of `test_fuzz_vector_keys`, which 59e8036 has as
  well. With the garbage collector disabled, that test's verdicts equal 59e8036's.
- **Full fuzz:** five differences across the two seeds, all both-raise with a different error type. Live raises
  `FormulaError`; compiled raises `KeyError('A', None)` (or `('B', None)`). All are on reads through a prefix
  view `sub = T.loc[...]` with a non-label key: a list, a Series, a boolean array, or a starred tuple.
  - Seed 1293137996: v137, z1011, z2710, z902.
  - Seed 2140845533: v1057.

  With the notes on, the sample saw these places raise or select rows, so they stayed on pandas. No value
  changed.

## Results of step 4 (4f89c46)

- **Unit:** 680 passed, 7 skipped. The three tests of the deleted `test_read_notes.py` are gone.
- **Compiled and integration:** 977 passed, 1 skipped, 1 failed. The failure is the SIGSEGV of `test_fuzz_vector_keys`, the same as at step 3 and in 59e8036.
- **The five fuzz cases** rebuilt on step 4 give the same verdicts as with the notes off: v1057, v137, z902
  (`KeyError('A', None)`) and z1011, z2710 (`KeyError('B', None)`), live `FormulaError`.
- **MYGA_US_S:** the generated sources and the read audit are the same as with the notes on. The audit has two
  entries and one per-step warning. Translate-only time, two runs each on an idle machine, MYGA_US_S:
  - c04ca11: 39.1 s and 41.3 s.
  - Step 4: 33.0 s and 33.5 s. The sample run no longer records reads.

## Load-time mask reads in Data (after step 4)

The validation in MYGA_US_SEC's Data Cells selects rows by masks built from the frame. Examples:
`lines[(ages < 0).to_numpy()]`, `table.index[~t['wd_schedule_id'].isin(programmes)]` and
`table.index[table.index.duplicated()]`. Those reads ran on pandas but were listed nowhere, because the step 1
text rule only knew comparisons and `&`, `|`, `^`, `~` of them.

The rule now also takes these as masks:
- `isin(...)`;
- `duplicated()`, `isna()`, `notna()`, `isnull()` and `notnull()` called without positional arguments;
- a mask's `.to_numpy()`, `.values` or `.array`.

These reads are listed in `_mx_table_reads.json` with form `pandas` and reason "a key part selects several
rows". This is a listing only: such a read is not counted at run time. A load-time Cell is per-policy, so it
gives no warning. The generated sources of MYGA_US_SEC and MYGA_US_S are unchanged. On MYGA_US_SEC, 24 Data
mask reads were listed before the change and 55 after.

## A prefix view's fallback is not a read left on pandas

A prefix view `sub = T.loc[group]` whose uses are read natively keeps its own assignment only behind
`if _mx_vs_sub < 0:`. That branch runs when the group's rows are not found, so pandas raises its `KeyError`
as live does. The audit (and the untyped-read report of the admission) used to read that statement as a read left
on pandas in a per-step Cell. That gave a warning, and a failure under strict, for a read that runs natively.

`without_fallbacks` now drops that statement, as it drops the pandas branches of lowered reads.

- **CI_UK:** this was the cause of the `pivot_interp` warning, `.loc[group]`.
- **MYGA_US_S:** its one per-step warning, `scenario_rate`'s `.loc[self.scenario_id()]`, was the same case. It is
  gone, and the audit summary now reads 0 per-step.
- **Unchanged:** generated sources are the same, and MYGA_US_SEC's output is identical.

## The five differences: cause

On a prefix view (`sub = T.loc[...]`), the read `sub.at[...]`/`sub.loc[...]` is lowered by the view's key-code
path. That path has no text check for a key part that selects several rows: a list, a Series, a boolean array,
or a starred tuple. The notes used to cover this gap.

The compiled read finds no row for such a key and raises `KeyError`. Live raises a `FormulaError` around pandas'
own error. Values are never affected, because pandas cannot give one number for those keys either.

A fix would decline these key parts in the view path by text, as step 1 does for masks. It is not done here.

## Sizing note (dropped by the owner, not built): a column traced with two kinds

`tracer.frame_schema` keeps a column only where every traced frame gives it the same kind. A column that is
text in one frame and int64 in another is dropped, and its reads are then declined ("column ... is not in every
traced frame").

The run-time guard for compiling such a read already exists: each read's signature carries the hold kind, and a
prepared table whose column kind differs gets slot -1 and falls back to pandas.

The change would keep a column traced as obj and as a numeric kind, with kind `'obj'`. That is about 10–15
tracer lines and about 70 test lines (estimate). Reads would then compile on the existing object-column path:
fast for frames whose column is object, pandas otherwise. A float64/int64 mix would stay dropped, since an
`'obj'` read always falls back.

The hazards:
- The kind choice must not depend on the order of the traces.
- A numeric frame falls back for every field of a row read.
- A Cell typed `str` from the text frame alone raises on a numeric frame. This is unchanged from today.

The owner dropped the item because the case comes from a second sample instance that is not to be supported.
