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

### Top level (revised after review)

The infrastructure first put in "Shared infrastructure" serves pandas tables only. Its importers at e23959e:
- `key_facts` is imported only by `frame_reads`.
- The table-lowering core, the fallbacks and audit, and the table runtime serve only the table pass.

Those rows are therefore now part of **Pandas tables** (rows T-…). "Cross-block" keeps only lines that at least
two of {tables, vectors, reductions, enums} need, and each is named below.

| Top level | Non-test lines | Test lines |
|---|---:|---:|
| Pandas tables: forms P1–P7, table infrastructure T-*, cross-block tests PX | 6,225 | 7,061 |
| Cross-block shared (cell-wrapping scaffold, shared report and build lines) | 597 | — |
| Vectors | 2,838 | 1,694 |
| Generators/reductions | 1,244 | 1,379 |
| Enums proper (test lines include the scaffold's tests) | 731 | 1,063 |
| Typed item locals and riders | 236 | 161 |
| Other passes (row O; the block each change serves is below) | 586 | 971 |
| Config, docs, devnote, packaging, license | 197 | — |
| Collect / fast-SEC | 1 | 6 |
| **Total** | **12,655** | **12,335** |

### Rows

| Row | Non-test | Test | Files (non-test lines) |
|---|---:|---:|---|
| P1 tables: row attribute read (row cells, `model_point()["x"]`) | 928 | 656 | row_cells.py 410, frame_reads.py 279, _tables.pyx 110, transformer.py 70, _tables.pxd 59 |
| P2 tables: keyed `.loc[key, col]` / `.at` | 476 | 406 | frame_reads.py, _tables.pyx/.pxd (`kcode`, `f64_1`, `code_*`) |
| P3 tables: per-policy sub-table / prefix view (`.loc[group]`) | 459 | 72 | frame_reads.py, transformer.py (prefix cells), _tables (`label_ll`) |
| P4 tables: `index.asof` / `searchsorted` | 242 | 182 | frame_reads.py (`_asof*`, asof statements, 41 lines of `index_call`), _tables (`asof_at*`, `search`, `prefix_range`) |
| P5 tables: `key in index` (membership) | 132 | 144 | frame_reads.py (`leave_Comparison`, `prefix_membership`), _tables (`contains_1`, `selects_rows`) |
| P6 tables: loops over an index, index extremes and builtins, ZIP over a prefix | 758 | 437 | frame_reads.py (walks, comprehensions, `zip_prefix`, extremes, 50 lines of `index_call`), _tables (`zip_*`, `level_*`, `max/min_*`) |
| P7 tables: admission/typing at load (frame schema, frame cells and binding, masks) | 310 | 500 | table_cells.py 203, tracer.py 45, usage.py 39, frame_reads.py 23 |
| T-core: table-lowering core (holds, signatures, binding emission, pass driver) | 865 | — | frame_reads.py 752, transformer.py 84, holds.py 29 |
| T-key typing (`key_facts`, receiver and value facts) | 589 | — | key_facts.py 426, frame_reads.py 163 |
| T-fallbacks/audit (guarded reads, `without_fallbacks`, read audit, site scan) | 576 | 935 | frame_reads.py 410, admission.py 166 (`table_read_sites`) |
| T-runtime (PreparedTable build/decide/bind, runtime table cells) | 719 | — | _tables.pyx 513, _tables.pxd 123, runtime/table_cells.py 83 |
| T-reports (`_mx_table_reads.json`, signatures, audit summary, `_record`) | 96 | — | cli.py 71, frame_reads.py 18, transformer.py 7 |
| T-build (omit an unused table provider) | 75 | — | helpers.py 75 (`omit_unused_prepared_tables`) |
| PX tables: cross-block tests (matrix, fuzz, probe, stress, runtime contract) | 0 | 3,729 | — |
| X-scaffold: cell-wrapping scaffold (D103 `_mx_cell_<name>` renames, `TableCell` properties) | 440 | — | table_cells.py 440 (`RenameMembers`, `rewrite_class`, `renames`, `enum_cells`) |
| X-reports: admission entries for every block | 92 | — | admission.py 92 |
| X-build: provider install and cimport graph | 65 | — | helpers.py 62 (`_known_native_edges` 39, `install` 21, `valid_identifier` 2), cli.py 3 (provider install) |
| V vectors | 2,838 | 1,694 | vectors.py 2,132, _native_vectors.pyx 320, .pxd 250, table_cells.py 81, tracer.py 33, admission.py 9, builder.py 13 |
| G generators/reductions | 1,244 | 1,379 | reductions.py 983, _float_sum_state.pxd 233, _native_streams.pxd 28 |
| E enums proper | 731 | 1,063 | enums.py 641, _mx_sys.pxd 50, tracer.py 25, runtime/table_cells.py 15 (`enum_member`) |
| L typed item locals and riders | 236 | 161 | item_locals.py 197, inline_entries.py 39 |
| O other passes | 586 | 971 | see "Row O" |
| D config, docs, devnote, packaging, license | 197 | — | devnote 127, config.py 29, license 21, docs 14, pyproject 6 |
| C Collect / fast-SEC | 1 | 6 | admission.py 1 (`collect_outputs`); test_native_collect.py 6 |
| **Total** | **12,655** | **12,335** | |

**Pandas tables total: 6,225** non-test lines. That is 3,305 in the seven forms and 2,920 in table-only
infrastructure.

Notes:
- **`index_call` (91 lines) is split by branch.**
  - P4 (41 lines): the `asof`/`searchsorted` repeatability guard; `int(X.index.asof(x))`; the `searchsorted`
    branch with its int-level check; asof as a key part; and the bare asof value.
  - P6 (50 lines): the header and docstring; len/list/tuple/set/sorted/min/max of `X.index`; column builtins and
    `tolist`; `level_extreme`; and the `max`/`min` branches.
- **The scaffold is cross-block.** `RenameMembers`/`rewrite_class` rename a zero-argument Cell to
  `_mx_cell_<name>` and give its public name a property. It does this for **frame cells** (tables), **enum-valued
  cells** (`enum_cells`) and **vector cells** (`vector_cells`; its vector-specific methods, 81 lines, are in V).
  `transformer.py` calls `module_renames` for every class.
- **T-reports and X-reports.** cli.py's added lines are the table reports and audit (tables), except three lines
  that install the helper providers (cross-block). The admission entries (`describe`, `slow_paths`,
  `expressions_*`, `cache_detail`) carry fields for all blocks: table reads, row inlining, reductions,
  enum comparisons, vector caches and powers.
- **Test lines are assigned by test file name.** The enum tests cover enums proper and the scaffold together.

### Floor of each table infrastructure row (estimates)

The floor is the lines needed if only **one** form were supported: keyed `.loc[key, col]` on a frame cell. The
rest grows with the number of forms. These are by-definition judgements, not measured by building a one-form
compiler.

| Row | Lines | Floor (est.) | Grows with forms (est.) | Basis |
|---|---:|---:|---:|---|
| T-core | 865 | ~500 | ~365 | The pass driver, holds and binding, and read signatures are needed by any form. The rest is per-form dispatch in `leave_Subscript`/`leave_Call`/`leave_SimpleStatementLine` and the prefix-cell plumbing. |
| T-key typing | 589 | ~400 | ~190 | Integer/text typing of key parts (`is_int`, `_Formula` facts) is needed by any keyed read. `int_label`, enum keys and extreme parts serve P3–P6. |
| T-fallbacks/audit | 576 | ~400 | ~175 | Guarded emission, `without_fallbacks`, edit detection (`_mutated`) and the audit with its site scan are needed for correctness with one form. `numpy_use`, `audit_subtables` and the argument checks grow with forms. |
| T-runtime | 719 | ~600 | ~120 | PreparedTable build, level coding, `_decide`, `prepare` and `bind_*` are needed by any form. Row-kind and other per-form decisions grow. |
| T-reports | 96 | ~60 | ~35 | The build report and the audit summary are fixed. Per-form fields are small. |
| T-build | 75 | 75 | 0 | Needed as soon as one table provider exists. |
| **Total** | **2,920** | **~2,035** | **~885** | |

### Row O: what each change serves (586 lines)

| File | Lines | Serves |
|---|---:|---|
| helpers.py | 182 | Independent of the blocks: native math helper calls (math module members, local math imports, unused math imports dropped). |
| transformer.py | 139 | Cross-block wiring: the pass pipeline calls `vectors.lower`, `NativeReductions`, `enums.Constants` and `type_item_locals`, and declares vector caches, enum storage and typed References in the `.pxd`. |
| powers.py | 82 | Independent: proofs for native `**` on scalars (native-return arithmetic, `float`-annotated locals), and the report of declined powers in loops. |
| ordered_arguments.py | 70 | Independent: typed built-in min/max and math clamps. It reports untyped calls through `reductions.untyped_entry`, so it depends on G. |
| tracer.py | 31 | V and E: traced vector shapes and their merge, enum information on traced values. |
| builder.py | 24 | Mixed: 6 tables (`_can_bind_native_result`), 4 vectors (return type, cache), 6 enums (Reference enum facts), 8 independent (declared lower bounds R-3-lower). |
| native_math.py | 21 | Independent: math calls through a module Reference. |
| space_results.py | 12 | Independent: native rounding of index arguments. |
| scopes.py | 11 | Tables: the table pass's generated walrus and except bindings are not scope effects. |
| formula_passes.py | 9 | G: an addressed reduction state stays a C variable. |
| held_arrays.py | 5 | Independent: documentation and the item-space guard of held arrays. |

### Dependencies between blocks (imports at e23959e)

Most imports between block modules are **function-level (lazy)**; only `reductions → admission` is at module
level. "X needs Y" below means X's code imports Y somewhere it runs.

| Block | Needs | Through |
|---|---|---|
| Tables (frame_reads, key_facts, row_cells, table_cells frame part) | Scaffold, Enums | `frame_reads → table_cells` (`data_frame_cells`); `table_cells → enums` |
| Tables | Vectors (lazy, one branch each) | `key_facts → vectors.ALIAS` (recognises `ivec_get`); `table_cells → vectors.TYPES/ALIAS` (vector-cell renames) |
| Tables | Item locals / inline entries | `frame_reads → inline_entries.allows_exact_receiver` |
| Vectors | Generators | `vectors → reductions._EMPTY`; `_native_vectors.pxd` cimports `_float_sum_state` |
| Vectors | powers (O) | `vectors → powers` |
| Enums | Generators | `enums → reductions.formula_lines / untyped_entry` |
| Generators | admission (X-reports) | `reductions → admission.untyped_entry` (module level) |
| Scaffold | Enums, Vectors | `table_cells → enums`; vector-cell renames |
| Item locals | none | — |

**Separable as they stand (no source change):**
- Generators alone, with admission.
- Item locals alone.
- Enums with Generators.
- Vectors with Generators.
- Tables only together with the scaffold and Enums. Vectors are needed lazily, by two branches.

The stack layering that was built and tested earlier matches this. L1 (enums + scaffold), L2 (tables), L3
(reductions) and L4 (vectors, item locals) each passed their suites stacked in that order; the ties found then
are recorded in `devnotes/syntax-stack-on-63.md` on branch `r5/syntax-stack-on-63`. The import graph shows two reverse ties that the layer order
absorbs:
- enums → reductions: the helper functions only;
- tables → vectors: lazy branches.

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
