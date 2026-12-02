# Syntax features as a stack on Fast SEC (#63) without Collect (#64)

Record of milestone M0 (round 5, syntax-extension plan). This branch shows that the syntax features
of 59e8036 can be carried as stacked layers on Fast SEC (eb7fcc41) without Collect. It is kept as
evidence only: the owner chose to propose the features on top of Collect, on
`r5/syntax-stack-on-64` instead. This branch is not extended.

## What was re-stacked

The delta is 0cb1cb7f..59e8036 (6 commits). One of them, 083d900, carries almost all of it. It was
brought onto eb7fcc41 without the four Collect commits, and the result was split into four layers,
one commit each:

| Layer | Content |
|---|---|
| L1 | IntEnum definitions and the cell-wrapping scaffold (`enums.py`, the enum parts of `table_cells.py`, `runtime/table_cells.py`, the enum hooks) |
| L2 | Row and table reads (`frame_reads`, `key_facts`, `row_cells`, `read_notes`, `runtime/_tables`, the hooks, the `tables` extra) |
| L3 | Built-in reductions and n-argument min/max (`reductions`, `_float_sum_state.pxd`, `runtime/_native_streams.pxd`, `ordered_arguments`, the `native_math.math_member` helper) |
| L4 | Vector cells, typed item locals and the remaining riders (`powers`, rounded indexes, formula-local `import math`, comment edits) |

The layers are not a rewrite. They were assembled mechanically: every `-U0` hunk of the delta in a
shared file carries a layer label, and each new file belongs to one layer. Each lower layer's file
is a line subset of the final file, apart from the stubs listed below. L4 is the delta exactly,
except for the Collect lines (below) and the 16 tests that run the features through Collect.

## Layers

Toolchain: Python 3.13.18, Cython 3.2.4, pandas 3.1.2, numpy 2.5.5, gcc 13.3.
Stack: eb7fcc41 with upstream modelx fec516d. Baseline: 59e8036 with alexeybaran/modelx f83a55a.
The features need nothing beyond upstream modelx fec516d.

| Layer | Non-test lines (+/-, files) | Test files | Full unit suite, layer alone | Own compiled/integration, layer alone | Depends on |
|---|---|---|---|---|---|
| L1 | +1341 / -5, 12 | 13 | 480 passed, 7 skipped | 17 passed | #63 |
| L2 | +6859 / -35, 19 | 40 | 573 passed, 7 skipped | 745 passed, 1 failed (SIGSEGV, also at 59e8036) | L1 |
| L3 | +1393 / -39, 10 | 23 | 609 passed, 7 skipped | 22 passed | L2 |
| L4 | +3480 / -118, 17 | 45 | 680 passed, 7 skipped | see suite counts | L3 |

Suite counts at the top of the stack against 59e8036:

| Suite | Top of stack (#63 + fec516d) | 59e8036 (+ f83a55a) |
|---|---|---|
| unit (`modelx_cython/tests` without `compiled/`) | 680 passed, 7 skipped | 683 passed, 7 skipped |
| compiled + integration (CI `compiled` step) | 909 passed, 1 skipped, 1 failed | 976 passed, 1 skipped, 1 failed (the same SIGSEGV) |

The 3 extra unit tests at 59e8036 are Collect tests: the parser and tracer Collect tests, and
`test_tracer_export_contract`. The compiled counts at the top of the stack exclude the 16
Collect-tied tests and all of Collect's own tests.

## Ties between layers and how they were cut

1. `frame_reads` (L2) calls `CombinedCellsInfo._can_bind_native_result`, a property that came with
   the `space_results` rider. The 8-line property was moved to L2.
2. `enums.py` (L1) imports `reductions.formula_lines` and `untyped_entry`. L1 ships a 15-line slice
   of `reductions.py`, and L3 completes it.
3. `table_cells.py` serves enums, tables and vectors. It ships in three versions: L1 (465 lines),
   L2-L3 (603) and L4 (724). Each lower version stubs 2 lines that are not in the final file:
   the tuple in `renames()` and the `if name in ...` test in `rewrite_class()`.
4. `key_facts.py` lazily imports `vectors.ALIAS` (`ivec_get`). Those 4 lines are left out until L4.
5. `helpers.omit_unused_prepared_tables` (L2) reads `_SHIPPED_HEADERS`, which names
   `_float_sum_state` (L3). Without a stub it always gives up at L2, so one line is stubbed at L2.
   `_BUILTIN_PROVIDERS` names `_native_vectors`, `_native_streams` and `_mx_native_collect`; these
   are names only and were left as they are.
6. `ordered_arguments` and `native_math.math_member` (W1.8 min/max reporting) are needed by L3's
   `test_native_builtins_w18`. They were moved from the riders to L3.
7. `inline_entries`: the typed-item-local entries (D114 item 5, L4) share the `_Calls(...)` lines
   with `exact_reduction_guards` (L3). They are carried at L3, where they have no effect without
   `item_locals`.
8. `test_read_audit.py` (L2): ccf2983's additions import `vectors.PROVIDER`. L2 carries 083d900's
   version of the file. The `omit_unused_prepared_tables` tests first run at L4.
9. The formula pipeline in `transformer.py`, `admission.describe()` and `tracer.py` were split line by
   line, with no stubs (11 of the 46 transformer hunks are split).

Ties to Collect, cut:

- the five transformer hunks for the collect PXD cache, the `input_fields` declarations, the native
  collect field reads, the collect hook, and the numeric-cache reinitializer;
- the vector-cache branch of `__init__`, re-expressed so it emits identical statements;
- `config.collect_workers`;
- the Collect test in `test_tracer.py`;
- the edit to `test_native_collect.py`.

Left inert: admission's `collect_outputs` (`collect_leaves` is never set, even at 59e8036), and
comments that mention collect.

Collect-tied tests, not carried (16): see the Checkpoint A report. Twelve of them are integration
tests of L2. The direct-route coverage lost without them is mostly L2: the TableCell API, derived
row admission, scalar index-subscript errors, and the four-worker/publish properties.

## Generated-source equivalence

`mx2cy --translate-only` was run with both compilers on the same export.

- IP_UK_S and a synthetic model covering enums, row fields, reductions and an integer vector give
  identical generated packages.
- MYGA_US_S differs only in the copied `_numeric_cache.pyx` `reset()`, which comes from the Collect
  commit 6e7c883.

The lifelib models are the released ones (lifelib 0.17.5). The adjusted models in alexeybaran/lifelib
were not accessible. The released models exercise only L2.

## Surprises in 59e8036 itself

- Under the CI command (`--import-mode=importlib`), 20 integration and compiled test files do not
  collect: `forms_probe`, `table_matrix_formulas`, `reduction_cases` and `vector_live` are not
  importable. All counts above were run with those directories on `PYTHONPATH`.
- `integration_tests/test_table_fuzz.py::test_fuzz_vector_keys_compiled_equals_live`: on a fresh
  build, the compiled `checks.py` dies with SIGSEGV (3 of 3 runs under pytest, the same at L2, L4
  and 59e8036; 0 of 5 standalone reruns). The same run reports `v47__grid`: compiled raises
  `SystemError` ("_LocIndexer returned a result with an exception set") where live raises
  `FormulaError`.
