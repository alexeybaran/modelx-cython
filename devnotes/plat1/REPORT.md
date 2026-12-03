# PLAT-1 report (short)

Machine: 4 cores, 16 GB, Python 3.13.18, Cython 3.3.2, gcc 13.3. Branch `claude/alm-plat1-s3l80l`
in alexeybaran/modelx-cython (base `9599e52`) and alexeybaran/modelx (base `cf0da32`).
Milestone 1 pins modelx-cython `dbca747` and modelx `cf0da32`.

## Delivered, by hash (modelx-cython)

| Hash | What |
|---|---|
| `8ce5e4c` | (f) tracer on `sys.monitoring`; object traces kept only when they add an observation; kept traces drop their receiver |
| `25392e7` | (d) `--jobs` parallel cythonize + `build_ext --parallel`; `-g0 -w` for model modules (`--debug-info`, `--c-warnings`); `--annotate`; trace/translate in a forked child on Linux |
| `4b79c6b` | (e) `--incremental` and phase timings. **Experimental and defective: see M1 below; not used in any measurement other than the incremental rows** |
| `eb7a971` | spec key `final_spaces` (opt-in, default off) |
| `dbca747` | out-of-range IndexError names the values passed (`_mx_out_of_range`) — **pinned** |
| `aa2867b` | item 7: spec key `native_kernels`, guarded C calls of declared Cython kernels through a Reference |
| `e10f164` | item 2: `SpecError` for a `spaces` entry naming no Space at its level (before the sample runs) |
| `8386340` | item 2: `modelx_cython.bind(compiled, source)` with `_mx_refs.json` checks; spec key `require_declared_ranges` |
| `af2cbe3` | strips modelx's stale-ItemSpace check from the compiled runtime; modelx patch under `modelx-patches/` |

modelx `143ca38`: item 3, an export raises `StaleItemSpaceError` when a Reference is set on a
Space whose ItemSpaces were made with the old value (conservative "raise"; live modelx recomputes).

Suites: modelx-cython 552 passed / 8 skipped at `af2cbe3` (snapshot run); modelx 2,296 passed,
1 failed at `143ca38` — `test_compare_statements_agains_asttokens_using_lifelib`, which depends on
the installed lifelib checkout (ALM branch) and fails on the base too.

## Measurements (trace + compile, wall; peaks sampled every 0.25 s)

| Route | Before (`9599e52`) | After | Notes |
|---|---|---|---|
| W1-size sample (core `bench/w1_build.py`, lifelib `721f2d7`) | 626 s; trace 229, translate ~75, cythonize 21, gcc 300; mx2cy process 4.29 GB, tree 6.85 GB | 259.5 s (`eb7a971` + `final_spaces`); trace 96, translate 76, cythonize 9, gcc 79; process 2.88 GB, tree 2.93 GB | C lines 961k → 914k |
| Compile-small (core `bench/parity.py build`, T=36, ranges 600, lifelib `60ccda7`) | 555 s; trace 141; tree 3.98 GB, process 1.69 GB | 223 s (`dbca747`); trace 48; tree 2.29 GB, process 1.04 GB | orchestrator's rebuild: 243 vs 596 s |
| Parity model (lifelib `721f2d7`) | 531 s; tree 4.0 GB | 222 s; tree 1.77 GB | |
| `--incremental` W1 (experimental) | full 288 s | one Run formula edited 242 s; library-only change 176 s | M1 applies |

Results: W1 runs 0-4 x 600 months bit-identical to the baseline build (22 arrays, 12,550 values),
also on the compile-small route with W1 bound; core fingerprint 0 / 2,780 differ; parity arrays
108 / 108 equal (exported vs compiled 9.1e-13 in both, as before). W1 run 0 median 14.4 → 13.9 s
(no run-time regression; `-O3` kept). Sample untraced 30 s vs traced 229 → 93 s.

Item (a): `final_spaces` −10% C and −12% gcc on the liability module; `-Wall` costs ~25% and
`-g` ~33% of gcc time there. Item (c), name-based reachability with the benches as roots: 74 of
677 Cells unreachable (11%), not implemented. Item 7 reproducer (`repro_kernel_calls/`, ns per
call): two doubles 44 → 10; ndarray Reference + index 139 → 110 (~95 ns is buffer acquisition);
element read of an int-keyed array Cell ~180 (not addressed). Item 2 on the core: `bind` sets 212
References; W1 results bit-identical to the core's own bind.

## User-visible behaviour changes

* Builds: no `.html` annotation, no `-g`, no C warnings by default; parallel by default.
* On Linux, `cli.main()` translating and compiling returns the child's exit status and prints
  its traceback instead of raising (review m4, unfixed).
* `SpecError` for a misplaced `spaces` entry (`e10f164`); out-of-range message text (`dbca747`).
* modelx `143ca38`: `StaleItemSpaceError` from exported models (see adopters).

## What adopters must change (items 2 and 3, not in Milestone 1)

* CORE-1 (with modelx `143ca38`): `model/compile.py` SAMPLE sets `m.Path.agg_runs/agg_months/
  agg_closes` and `m.Path.path_ids` after `Path[...]` items exist — move them before the run loop
  (it is also a latent staleness: `m.Path[0].collect_outputs()` reads the old settings).
* FW-1: set `Path.sba_keys` before making Path items.
* ABS-3: spec entry `s['spaces']['AbsWaterfall']` at the top level must name a top-level Space,
  else `SpecError`.
* Switching to `modelx_cython.bind`: replace the local `bind`; keep `load_bound`'s horizon check.

## Open items

* Review M1 (`--incremental` reuses modules whose cimported `.pxd` changed; fingerprint uses a
  constant version string) — unfixed; `--incremental` must be treated as experimental.
* Review m1-m8 unfixed: m1 suspended generators not logged under `sys.monitoring`; m2 tracer
  claims tool id 2 (clashes with cProfile) and calls `restart_events()`; m3 child killed by a
  signal exits silently; m4 `main()` return-vs-raise differs by path; m5 fork with BLAS threads
  undocumented; m6 tracer tests survive mutations; m7 `_mx_out_of_range` is `cdef inline`
  (per-module copies); m8 docs (incremental text, release-note wording on which process).
* modelx exporter bug: a Cell named `top` gets its parameters rewritten to `self.<param>`
  (`def _f_top(self, self.t)`), a SyntaxError on import; other names are fine. Not fixed.
* Not done: items 4 (compiled on free-threaded workers), 5 (derived Spaces inheriting child
  Spaces), 6 (helper inlining); (a) beyond `final_spaces`/`-w`, (b) one class for
  Actual/Valuation, (c) pruning; the dense element-read cache for int-keyed array Cells.
  Unverified: `final_spaces` with Collect workers / pickling; a C-compiler failure under
  `--parallel`; Python 3.12.

## Rerun

Tools used are in this session's `~/plat1/tools` (measure.py: process-tree RSS sampler;
build_w1.sh; w1_dump.py / npz_cmp.py / parity_dump.py for bit-identity). Route commands:
`python bench/w1_build.py DIR compile` and `python bench/parity.py build DIR` in lifelib
`devnotes/alm/core`, with `PYTHONPATH` set to a worktree of the modelx-cython commit under test.
