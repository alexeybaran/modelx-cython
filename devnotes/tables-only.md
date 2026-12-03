# Tables-only compiler

Round 5, branch `r5/tables-only`, from Collect `0cb1cb7`. The owner's direction is that the higher-level syntax is
limited to table improvements. This branch holds the pandas table blocks only. Vectors, reductions, enums, typed
item locals, typed min/max and the native math and power passes are not in it; they stay on
`r5/reads-no-recorder` for separate proposals.

## How it was built

The branch was re-layered from the 64 stack, not cut from e23959e. In that stack, L2 (66945ce, over L1) is tables
only, and the seven round-5 commits touch only table files.

| Commit | Content |
|---|---|
| 40822d5 | 66945ce's tree (L1 + L2) without IntEnum definitions. Removed: `enums.py`; L1's `reductions.py` stub (enum helpers only); the enum half of the scaffold (`enum_cells`, enum parameters and members in `RenameMembers`, `runtime.enum_member`); the enum report fields; `_mx_sys.pxd`'s enum schema check; tracer and builder enum info; the transformer enum wiring; the enum key parts in `frame_reads`/`key_facts`; the enum docs; and the 13 enum test files. An `IntEnum`-typed Reference is still not taken as a plain int key: the guard now tests `enum.Enum` directly. |
| 5c1d8ba … 5cdaf06 | The seven round-5 commits 4743ddc … e23959e, cherry-picked with `-x`. One conflict was resolved: `test_read_audit.py` at c04ca11 also carried L4's provider-pruning tests. The two that use the vector provider were dropped; the other three were kept. |
| ad64310, (this) | This note (its Suites section repaired in the second commit); `test_constant_key_reads` restated for a compiler without enums; an unused import removed from `test_read_audit.py`. |
| (review) | The stray wheel removed, and dead references to the removed blocks removed (see "Review fixes"). |

## Lines by block (`git diff --numstat 0cb1cb7 HEAD`)

The method is that of `devnotes/syntax-blocks.md` on `r5/reads-no-recorder`. Every added non-test line is
attributed to its enclosing definition, and each definition to one block. Test files are assigned by name.

Totals:
- Non-test: **6,723 added** and 31 deleted, in 21 files.
- Test: **5,877 added** and 2 deleted, in 53 files.

| Row | Non-test | Test |
|---|---:|---:|
| P1 row attribute read | 928 | 656 |
| P2 keyed `.loc[key, col]` / `.at` | 461 | 305 |
| P3 sub-table / prefix view | 458 | 43 |
| P4 `index.asof` / `searchsorted` (41 lines of `index_call`) | 242 | 182 |
| P5 membership | 132 | 64 |
| P6 index loops, extremes, ZIP (50 lines of `index_call`) | 758 | 437 |
| P7 admission/typing at load | 302 | 500 |
| T-core | 851 | — |
| T-key typing | 539 | — |
| T-fallbacks/audit | 576 | 453 |
| T-runtime | 715 | — |
| T-reports | 132 | — |
| T-build (provider pruning and install) | 135 | — |
| Scaffold (table cells only) | 207 | — |
| Table wiring in other files (transformer 53, helpers 27, scopes 11, builder 8, tracer 7) | 106 | 105 |
| Cross-block table tests (matrix, fuzz, probe, stress, runtime contract) | — | 3,132 |
| Config switches, license, devnote, packaging | 181 | — |
| **Total** | **6,723** | **5,877** |

Pandas tables: 3,281 lines in the forms and 3,442 in table infrastructure, scaffold, wiring and config. Every
non-test line on the branch serves tables.

Against the full syntax range (0cb1cb7..e23959e, 12,655 non-test lines), the branch keeps 53%. Its form rows
equal that range's, except P2 (−15: enum key parts), P3 (−1) and P7 (−8). The scaffold is 207 of 440 lines (the enum half
removed). The other rows are smaller only by the enum hooks.

## Review fixes

- **A stray file.** 40822d5 contains `pyflakes-4.1.0-py2.py3-none-any.whl` at the repository root.
  - How it got there: a `pip download pyflakes` run in this worktree while checking the edits, then committed by
    `git add -A`.
  - It is removed in the review commit. It stays in 40822d5's tree because history is not rewritten. **When the
    PR branch is cut, build 40822d5's content without that file in any commit.**
  - Checked: `git diff --name-only --diff-filter=A 0cb1cb7 HEAD` against the files the syntax range itself adds
    or changes (0cb1cb7..e23959e) leaves only this note and the wheel. Nothing else stray came in.
- **`test_item_locals_compiled.py`** is 0cb1cb7's own test, unchanged on this branch. It checks that a compiled
  Cell looping over an ItemSpace's items computes the live values, which is base behaviour, not the removed typed
  item locals. It is kept.
- **Mentions of the removed blocks:**
  - `frame_reads.py`:
    - a comment about a compiler-filled vector local is reworded;
    - `_vector_argument` (a list or array display passed to `asof`/`searchsorted`, kept on pandas) is live table
      logic, renamed `_several_values_argument`;
    - a docstring aside about reduction lowering is removed.
    - The other 8 matches are `enumerate`.
  - `helpers.py`: `_native_vectors`/`_native_streams` are removed from the built-in provider names, along with
    the `_native_streams` header case.
  - `key_facts.py` keeps `import enum` and the guard `not issubclass(type_, enum.Enum)`. It is live: without
    it, a Reference whose value is an IntEnum member, or an IntEnum class, would count as a plain int key part.

## Released SEC texts: generated sources

Owner decision: prepared tables stay **on** by default. The switch-off result below is kept as evidence that the
switch restores the base output exactly.

The released SEC texts use pandas in `Data`: they read CSVs into DataFrames and use `.index.max()`, `.loc`,
`reset_index` and masks. The table compiler therefore acts on them when prepared tables are on.

Released MYGA_US_SEC, translate-only, against 0cb1cb7 (eb7fcc4 + Collect):
- **`prepared_tables: False`** in the spec: `_mx_classes.py`, `_mx_classes.pxd`, `_mx_sys.pxd` and every other
  generated source are **byte-identical** to 0cb1cb7's. `_mx_admission.json` differs only by seven added table
  report fields (`table_reads_*`, `record_reads_untyped`, `row_*`), with no changed values.
- **Default (`prepared_tables: True`)**:
  - `Data`'s frame cells are renamed and bound as prepared tables, and their load-time reads are lowered.
  - `Projection` changes only by scaffold renames (`model_point` → `_mx_cell_model_point`, and the report
    frames).
  - Compiled in full and compared with the exported Python model, the values are equal: 145 values, every
    `Data` cell plus each point's reports and roll-forward checks, with 0 differences.

The other 18 released texts are not available here: they are in lifelib-products.

## Suites

Toolchain: Python 3.13.18, Cython 3.2.4, pandas 3.1.2, numpy 2.5.5, gcc 13.3, modelx f83a55a (Collect-capable).
Run at 5cdaf06, before the commit that adds this note.

- **Unit:** 563 passed, 7 skipped (`test_samples` targets).
- **Compiled and integration**, the CI step: 906 passed, 1 skipped (the free-threaded collect test), 2 failed.
  - `test_fuzz_vector_keys_compiled_equals_live`: SIGSEGV, the known garbage-collector crash. 59e8036 and
    `r5/reads-no-recorder` have it as well.
  - `test_constant_key_reads`: it asserted that an IntEnum member key compiles to the enum module constant, a
    feature of the removed enum block. Its part (1) is restated for this branch: the key is an object key checked
    at run time (`is_label`). Its held codes, KeyError and value comparisons with live are unchanged. Rerun after
    the change: it passes, as does `test_read_audit.py` (21 passed together).

Removed with their blocks: the 13 enum test files of L1, and the two vector-provider tests of `test_read_audit.py`.
L3 and L4 tests were never on this branch. The table tests are all kept.
