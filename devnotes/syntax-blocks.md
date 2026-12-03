# Syntax extension by functional block: compiler cost and switches

Round 5, on `r5/reads-no-recorder`. This note answers the coordinator's block-attribution request: A (cost per
block) and C (switches). B (sites per model) and D (PA_UK and Term_US profiles) are **not done**: they need the
19 committed SECH builds in the lifelib fork (`r5/myga-sec-readable` at bca1db76), and this session was refused
access to that repository. See "Not done" at the end.

## A. Lines added in `0cb1cb7..e23959e`, by block

The range covers the four syntax-stack layers (f0a4747 L1, 66945ce L2, 3f84d76 L3, c04ca11 L4) and the seven
round-5 commits on top (4743ddc … e23959e).

Totals: `git diff --numstat 0cb1cb7 e23959e`. A path is a test when it matches
`(^|/)tests?/|test_|integration_tests|conftest`.
- Non-test: **12,655 lines added** and 188 deleted, in 38 files.
- Test: **12,335 lines added** and 129 deleted, in 137 files.

### Method

1. Every added non-test line (`git diff -U0`, new-side line numbers) is attributed to its enclosing definition at
   e23959e. For Python files this uses `ast`: the outermost function or method that contains the line. For
   `.pyx`/`.pxd` files it uses the `cdef`/`def` heads and their indentation. Lines outside any definition count
   as `<module>`.
2. Each definition is assigned to one block, by name (a rule table per file), so every line falls in exactly one
   block.
3. A definition that serves two blocks goes to the one it mainly serves. Runtime functions of `_tables.pyx/.pxd`
   are assigned per function to the block that calls them (`asof_at` → asof, `contains_1` → membership,
   `row_*`/`field_f64` → row reads, `kcode`/`f64_1` → keyed reads, `zip_*`/`level_*` → loops). The general table
   machinery (`PreparedTable`, `_build`, `_decide`, `prepare`, `bind_*`) is in the runtime row.
4. Test files are assigned by file name. Table tests that exercise every form (matrix, fuzz, probe, stress,
   runtime contract) are in their own row PX, which has no non-test lines.
5. Collect: one non-test line serves Collect only, the `collect_outputs` admission entry. Seven more lines in
   shared code are comments that mention Collect; they stay in their blocks. The test is
   `test_native_collect.py` (6 lines).

### Top level

| Top level | Non-test lines | Test lines |
|---|---:|---:|
| Pandas tables (P1–P7, PX) | 3305 | 6126 |
| Shared infrastructure (S1–S5, R) | 3077 | 935 |
| Vectors (V) | 2838 | 1694 |
| Generators/reductions (G) | 1244 | 1379 |
| Other (E, L, O, D) | 2190 | 2195 |
| Collect / fast-SEC (C) | 1 | 6 |
| **Total** | **12655** | **12335** |

| Block | Non-test lines | Test lines | Files (non-test lines) |
|---|---:|---:|---|
| P1: Pandas tables: row attribute read (row cells, model_point()["x"] from .loc[label]) | 928 | 656 | row_cells.py 410, frame_reads.py 279, _tables.pyx 110, transformer.py 70, _tables.pxd 59 |
| P2: Pandas tables: keyed .loc[key, col] / .at read | 476 | 406 | frame_reads.py 325, _tables.pxd 94, _tables.pyx 57 |
| P3: Pandas tables: per-policy sub-table / prefix view (.loc[group]) | 459 | 72 | frame_reads.py 389, transformer.py 62, _tables.pxd 8 |
| P4: Pandas tables: index.asof / searchsorted (ordered lookups) | 292 | 182 | frame_reads.py 186, _tables.pyx 78, _tables.pxd 28 |
| P5: Pandas tables: key in index (membership) | 132 | 144 | frame_reads.py 104, _tables.pyx 17, _tables.pxd 11 |
| P6: Pandas tables: loops over an index, index extremes, ZIP over a prefix | 708 | 437 | frame_reads.py 538, _tables.pyx 117, _tables.pxd 53 |
| P7: Pandas tables: admission/typing at load (frame schema, frame cells and binding, masks) | 310 | 500 | table_cells.py 203, tracer.py 45, usage.py 39, frame_reads.py 23 |
| PX: Pandas tables: cross-block tests (matrix, fuzz, probe, stress; test lines only) | 0 | 3729 | — |
| S5: Shared: table-lowering core (holds, signatures, binding emission, pass driver) | 865 | 0 | frame_reads.py 752, transformer.py 84, holds.py 29 |
| S1: Shared: key typing (key_facts, receiver/value facts) | 589 | 0 | key_facts.py 426, frame_reads.py 163 |
| S2: Shared: fallbacks and strict/read audit | 576 | 935 | frame_reads.py 410, admission.py 166 |
| S3: Shared: reports (build reports, admission entries, CLI) | 191 | 0 | admission.py 92, cli.py 74, frame_reads.py 18, transformer.py 7 |
| R: Shared: table runtime support (PreparedTable build/decide/bind, runtime table_cells) | 719 | 0 | _tables.pyx 513, _tables.pxd 123, table_cells.py 83 |
| S4: Shared: build plumbing (provider pruning, helper install) | 137 | 0 | helpers.py 137 |
| V: Vectors: list-valued float/int cells (create, index write, append, sum/zip, vector caches) | 2838 | 1694 | vectors.py 2132, _native_vectors.pyx 320, _native_vectors.pxd 250, table_cells.py 81, tracer.py 33, builder.py 13, admission.py 9 |
| G: Generators/reductions: sum/any/all/max/min over generators or tuples, exact sum state | 1244 | 1379 | reductions.py 983, _float_sum_state.pxd 233, _native_streams.pxd 28 |
| E: Other: IntEnum labels and the cell-wrapping scaffold (L1) | 1171 | 1063 | enums.py 641, table_cells.py 440, _mx_sys.pxd 50, tracer.py 25, table_cells.py 15 |
| L: Other: typed item locals and riders (L4) | 236 | 161 | item_locals.py 197, inline_entries.py 39 |
| O: Other: compiler passes touched (powers, ordered arguments, native math, tracer, transformer, builder, ...) | 586 | 971 | helpers.py 182, transformer.py 139, powers.py 82, ordered_arguments.py 70, tracer.py 31, builder.py 24, native_math.py 21, space_results.py 12, scopes.py 11, formula_passes.py 9, held_arrays.py 5 |
| D: Other: config switches, docs, devnote, packaging, license | 197 | 0 | reads-no-recorder.md 127, config.py 29, LICENSE.lifelib.txt 21, releases.md 10, pyproject.toml 6, spec.md 4 |
| C: Collect / fast-SEC ties | 1 | 6 | admission.py 1 |
| **Total** | **12655** | **12335** | |

Notes on the rows:
- **P4** includes `index_call` (91 lines). It is the dispatcher for `X.index.asof/searchsorted` and also for
  `X.index.max()/.min()` and len/list/sorted/min/max of `X.index`. Those latter forms belong to P6 but share the
  function, so P4 is overstated and P6 understated by part of its 91 lines.
- **P6** includes index extremes (`.max()`/`.min()`, `max(a for a, s in T.index)`) and the ZIP over a prefix.
- **P7** includes the frame cells of a Data Space (`table_cells.py` frame binding, the `_mx_prepared_<name>`
  accessor), the tracer's `frame_schema`, `usage.py`'s pandas result types, and the mask decline (`_mask`).
- **S2** includes `admission.table_read_sites`, which is the audit's site scan.
- **E** is `enums.py`, the D103 cell-wrapping scaffold (`table_cells.RenameMembers` apart from its vector
  methods) and the enum schema check.

## C. Switching blocks off without source changes

The switches are spec keys (`TransSpec(data)` → `CompilerPolicy.resolve`), so they can be set in the spec file of
a build. Two also read environment variables. **None of these has been run for this analysis.**

| Block | Switch | Answer |
|---|---|---|
| Pandas tables, all of P1–P7 and the table core S5 | `prepared_tables: False` | **Yes.** `FrameReads` is not run, and neither are the subtable audit and the table reports. The docstring says it "restores the admission of the older table layer"; whether that path still builds at e23959e is untested. |
| Row reads P1: row-cell inlining only | `typed_table_reads: False` | **Partly.** It turns off inlining a row Cell into field reads (`transformer.py:730`). Row reads still lower through `FrameReads`. |
| P2, P3, P4, P5, P6, P7 individually | none | **No.** One switch covers them all (`prepared_tables`). |
| Strict audit S2 | `strict_tables` / `MX_CY_STRICT_TABLES=1`, `strict_lowering` / `MX_CY_STRICT_LOWERING=1` | These change only failure versus warning; they do not switch a block. Off by default. |
| `verify_inputs` | `verify_inputs: True` | A check mode; it switches no block. Off by default. |
| Vectors V | none | **No.** |
| Generators/reductions G | none | **No.** |
| Enums E, item locals L | none | **No.** |
| Native math (its lines here are in O) | `native_math: False` | Yes (it predates this range). |

## B and D: not done

**B. Lowered sites per block per model** needs the translate and admission reports of the 19 SECH builds
(`sech/harness` in the lifelib fork at bca1db76). **D. PA_UK and Term_US** needs those builds or their profiles.

This session has access only to `alexeybaran/modelx-cython`. Its request to add `alexeybaran/lifelib` was refused,
both earlier in round 5 and for this request. Per the brief, the step stops there and is not worked around.

Two ways to complete them:
- Grant this session access to the lifelib fork.
- Have the model worker, who has the builds, send for each model the per-cell counts already in the reports:
  - from `_mx_table_reads.json`, entries by `form`: L1/L2/L3 keyed and row reads, L6 asof, L8 walks, and so on;
  - from `_mx_admission.json`, `native_reductions`, `row_fields_inlined`, `native_enum_comparisons`, the vector
    cells (`return_type` F64Vec/I64Vec) and `slow_paths`.

  The mapping from report fields to the blocks above is direct: L-forms to P1–P6, admission counters to G, E and
  V.
