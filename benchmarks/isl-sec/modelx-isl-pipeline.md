# Three modelx conversions through one ISL pipeline

The unified implementation removes **200 physical lines** from the previous ISL compiler and planner. It keeps the generated Cython byte-identical on the complete SEC suite. Compared with the original commit it has **259 additional lines** and eliminates the remaining recursive helper calls in three reports.

The new two-way benchmark covered 12 US and 7 UK products, with 164,365 policies per pass. Across six pairs per model, the sum of product medians was **20.345 s for the commit loop** and **20.201 s for the unified ISL loop**. ISL took 0.7% less time on this host. The geometric mean of paired projection-only speedups was 1.010×.

## Compiler size

| Scope | Original commit | Previous ISL | Unified ISL | Change vs original | Change vs previous |
|:--|--:|--:|--:|--:|--:|
| modelx-cython | 8,366 | 8,836 | 8,636 | +270 | -200 |
| lifelib looptool | 2,788 | 2,777 | 2,777 | -11 | +0 |
| Total physical lines | 11,154 | 11,613 | 11,413 | +259 | -200 |
| Code lines | 7,508 | 7,881 | 7,693 | +185 | -188 |
| Generated Cython, separate | 41,861 | 40,955 | 40,955 | -906 | +0 |

Measured on top-level .py and .pxd files in modelx_cython and top-level .py files in the pinned looptool package. The code-line count excludes blanks, comment-only lines and Python docstrings. Third-party libraries, harnesses, tests and generated outputs are outside the production count. The extra production code over the original dropped from 373 to 185 code lines, a reduction of 50.4% in that difference.

### CPU-only scope

The complete directory totals above include two unchanged GPU emitters. They contribute 216 physical lines and 190 code lines to each version. Neither emitter runs in this benchmark. Removing those two modules from the count gives the following comparison.

| Scope | Original commit | Previous ISL | Unified ISL | Change vs original |
|:--|--:|--:|--:|--:|
| Physical lines excluding GPU emitters | 10,938 | 11,397 | 11,197 | +259 |
| Code lines excluding GPU emitters | 7,318 | 7,691 | 7,503 | +185 |

The exporter imports shared planner structures from `emit_cs.py`, so the count retains that file. Cython emits C++ for the report and C for the shared bindings. Both versions include the same arithmetic header. Its conditional CUDA code is disabled in this build. Generated C and C++ and repeated copies of the header are outside the production count.

### Where the changes went

| Changed compiler module | Original | Previous ISL | Unified ISL | Change vs previous |
|:--|--:|--:|--:|--:|
| `_isl.py` | — | 148 | 236 | +88 |
| `_isl_codegen.py` | — | 77 | — | -77 |
| `_isl_prefix.py` | — | 326 | 193 | -133 |
| `_reference_planner.py` | 73 | 71 | 72 | +1 |
| `loops.py` | 427 | 356 | 347 | -9 |
| `monthly_planner.py` | 336 | 393 | 371 | -22 |
| `prepared_loops.py` | 941 | 967 | 921 | -46 |
| `transformer.py` | 1212 | 1167 | 1165 | -2 |

The largest saving came from handling guarded predecessors, direct returns and cache-aware restarts in the same analysis. The shared ISL module grew because it absorbed the previous control-flow decoder and now owns the renderer. The two new production modules account for 429 physical lines. Existing files across the compiler and planner shrank by 170 lines versus the original.

## What the shared compiler does

Each front end translates its input into a domain of statement instances and a producer-to-consumer relation. Program.lower computes or verifies the schedule, checks every recorded dependency, selects the requested work, subtracts completed work and converts the ISL tree to ranges, branches and statement calls. The same renderer emits control flow for all three paths. A regression test instruments this entry point and verifies that each input reaches it.

- **Scalar Cells** use guarded index reads and the previous cache cursor. The compiler asks ISL for the exact additional work. Calls stay checked when it cannot establish a safe schedule or exact closure.
- **Keyed helpers** use one recognizer for a guarded unit predecessor, including memoized values and same-key helper calls. A backward probe finds the closest cached value or restart. The forward step uses the shared schedule and renderer. The final return stays outside the loop to avoid overflowing the largest signed key.
- **Monthly reports** supply a streaming clock with delays, phase order and dense-key position. This preserves history limits and avoids computing guarded phases prematurely. ISL checks the supplied order and constructs the loop tree. The adapters still own type inference, guard extraction, formula arithmetic, cache storage and modelx data binding.

The implementation does not claim to convert arbitrary dynamic Python recursion. The fixed report path rejects residual helper cycles. The two UK fund-date searches retain the benchmark’s early-exit adapter. The compiled loops make no calls to ISL at projection time.

## Fresh two-way benchmark

| Order | Commit, s | Unified ISL, s | ISL time change | Paired geomean | Projection geomean | ISL product wins |
|:--|--:|--:|--:|--:|--:|--:|
| Published, 3 pairs | 20.474 | 20.475 | +0.0% | 1.011× | 1.038× | 10/19 |
| Mirrored, 3 pairs | 20.448 | 20.396 | -0.3% | 0.978× | 0.986× | 7/19 |
| Pooled, 6 pairs | 20.345 | 20.201 | -0.7% | 0.996× | 1.010× | 11/19 |

The official order starts the first and third pairs with the commit implementation. The second block swaps the starting implementation in every pair. Each pooled time is the sum of 19 six-observation medians. The geometric means give each product equal weight, using within-pair ratios. Both methods include the same runs. The difference between the two blocks can also reflect shared-host load.

ISL finished first in 55 of 114 pairs. The faster paired median was the same across the two blocks for 12 of 19 products. ISL won every pair for US VUL. No product had six wins for the commit loop. Small differences on a shared virtual CPU are weak evidence of a persistent performance change.

### Per-product results

Times are six-run medians in seconds. Speedup is the median of the paired commit time divided by the ISL time. Values above 1× favor ISL. Because the medians are taken separately, dividing the displayed seconds can give a different ratio. Wins count pairs with shorter end-to-end ISL time.

| Product | Policies | Commit, s | ISL, s | End-to-end speedup | Projection speedup | ISL wins |
|:--|--:|--:|--:|--:|--:|--:|
| UK CI | 23,184 | 1.420 | 1.288 | 1.084× | 1.105× | 4/6 |
| UK IP | 2,850 | 1.833 | 1.932 | 0.962× | 0.944× | 2/6 |
| UK PA | 10,902 | 1.183 | 1.229 | 0.949× | 0.955× | 2/6 |
| UK Term | 23,324 | 1.161 | 1.146 | 1.006× | 0.977× | 3/6 |
| UK ULB | 9,396 | 0.755 | 0.680 | 1.078× | 1.277× | 4/6 |
| UK WOL | 10,642 | 1.235 | 1.177 | 1.004× | 1.021× | 3/6 |
| UK WP | 4,992 | 0.696 | 0.626 | 1.218× | 1.094× | 4/6 |
| US DIA | 4,368 | 0.943 | 0.978 | 1.045× | 1.044× | 4/6 |
| US FIA | 6,732 | 0.882 | 0.894 | 1.019× | 1.045× | 3/6 |
| US IUL | 1,944 | 0.626 | 0.689 | 0.909× | 0.910× | 2/6 |
| US MYGA | 6,272 | 0.772 | 0.907 | 0.814× | 0.796× | 1/6 |
| US RILA | 4,272 | 2.034 | 1.597 | 1.201× | 1.214× | 5/6 |
| US SPIA | 6,292 | 0.690 | 0.667 | 1.071× | 1.131× | 4/6 |
| US Term | 16,740 | 1.088 | 1.263 | 0.829× | 0.918× | 1/6 |
| US ULSG | 5,724 | 0.661 | 0.724 | 0.920× | 0.952× | 1/6 |
| US UL | 5,994 | 1.189 | 1.056 | 1.026× | 1.040× | 3/6 |
| US VA | 5,405 | 0.972 | 1.147 | 0.859× | 0.805× | 1/6 |
| US VUL | 4,464 | 1.102 | 0.974 | 1.137× | 1.137× | 6/6 |
| US Whole Life | 10,868 | 1.103 | 1.229 | 0.918× | 0.970× | 2/6 |

### Run-to-run variation

The range covers all six observed paired speedups for each product. It is descriptive, without a confidence level. The first two columns use three paired observations each.

| Product | Published | Mirrored | Paired range | Commit projection, s | ISL projection, s |
|:--|--:|--:|--:|--:|--:|
| UK CI | 1.127× | 1.040× | 0.855–1.304 | 1.122 | 1.035 |
| UK IP | 0.999× | 0.926× | 0.793–1.121 | 1.219 | 1.316 |
| UK PA | 0.831× | 0.965× | 0.685–1.432 | 0.991 | 1.038 |
| UK Term | 1.029× | 0.983× | 0.798–1.581 | 0.832 | 0.849 |
| UK ULB | 1.071× | 1.085× | 0.726–1.427 | 0.304 | 0.232 |
| UK WOL | 0.994× | 1.014× | 0.916–1.166 | 1.097 | 1.039 |
| UK WP | 0.995× | 1.227× | 0.812–1.462 | 0.375 | 0.351 |
| US DIA | 1.085× | 1.018× | 0.950–1.298 | 0.691 | 0.749 |
| US FIA | 1.065× | 0.973× | 0.767–1.325 | 0.659 | 0.629 |
| US IUL | 1.025× | 0.824× | 0.805–1.101 | 0.488 | 0.537 |
| US MYGA | 0.833× | 0.796× | 0.738–1.035 | 0.583 | 0.724 |
| US RILA | 1.157× | 1.245× | 0.730–1.632 | 1.747 | 1.394 |
| US SPIA | 1.298× | 0.971× | 0.865–1.665 | 0.569 | 0.546 |
| US Term | 0.851× | 0.808× | 0.721–1.136 | 0.612 | 0.759 |
| US ULSG | 0.913× | 0.927× | 0.774–1.152 | 0.494 | 0.514 |
| US UL | 1.297× | 0.918× | 0.528–1.337 | 0.904 | 0.778 |
| US VA | 0.865× | 0.854× | 0.732–1.014 | 0.756 | 0.900 |
| US VUL | 1.126× | 1.148× | 1.002–1.396 | 0.822 | 0.750 |
| US Whole Life | 0.837× | 0.999× | 0.692–1.327 | 0.885 | 0.954 |

## Validation and limits

- The reports matched all 1,549,052 in-horizon cash flows from 317 shipped policies, with 2,059,813 entries checked including padding. Each of 228 timed aggregates passed the exact equality assertion. Both fund-date searches and all eight source-adjustment checks matched.
- The 19 unified reports and both scans have acyclic generated helper call graphs. The original still had reachable cycles in US DIA, US SPIA and UK PA. The independent audit found every one of the 1,156 report phases and 33 auxiliary phases under loop control. It checked all 2,943 declared read intervals and independently derived offsets at 2,975 of 3,008 direct reads. The other 33 use computed indices and rely on the declared intervals.
- There were 44 focused scheduling and planner tests, 143 other compiler checks, 3 compiled scalar tests and 9 prepared integration tests. A separate deterministic comparison on 3,450 synthetic helper calls checked values, exceptions and cache state. The scalar tests cover forward and backward dependencies through index 100,000. The SEC benchmark measures prepared reports. It does not time ordinary scalar Cell calls.
- The unified code reproduced all 19 previous ISL report sources, both scans, 19 plans and 19 arithmetic headers byte for byte. This makes a compiler maintenance benefit plausible without suggesting that this refactor made the previous ISL kernels faster. Only the original commit and unified ISL implementations were timed.

## Reproduction

The original loop comes from [modelx-cython 4e18adeb](https://github.com/alexeybaran/modelx-cython/commit/4e18adeb0a3c9ec58f9567c3ee79e8a6ee4ec366). Inputs, full reports, default portfolio sizes and the unmodified timing worker come from [lifelib 7cd57ee9](https://github.com/alexeybaran/lifelib/commit/7cd57ee9bf14252b44d8ab38204b1b03dccec53f). The planner is pinned at [04ed423a](https://github.com/alexeybaran/lifelib/commit/04ed423a047a0e8154727513223024a58da04fbe) for the original compiler. The archived run used an auxiliary toolkit at `cac62ffa`. The [public reproduction](README.md) includes an independent export adapter and validates the resulting files against the original SHA-256 digests. It requires only the two public repositories.

The original binaries and verified export were reused. The new report extensions were compiled with the same settings and shared the original compiled data bindings. The standard compiler entry point regenerated every source used in this run byte for byte. Four original schedules were replayed as specified. ISL planned every report from its exported formulas without demand fallback.

Fresh workers ran on logical CPU 8 of an Intel Xeon Platinum 8370C with Python 3.12.16, Cython 3.3.2, GCC/G++ 14.2.0 and islpy 2026.2.2. Build flags were `-O3 -march=native -ffp-contract=off -g0 -fwrapv -fno-math-errno`. End-to-end timing begins at compiled module import and includes CSV input, binding, fund dates and projection through the first aggregate. It excludes interpreter and pandas startup, compilation, scheduling, book generation and equality checks.

The [reproduction package](README.md) includes the two patches for a clean build, a separate incremental patch for the earlier 7cd57ee benchmark kit, the reproduction script, generated Cython, source hashes, all individual samples, per-file counts, verification receipts and audit results. Start with README.md.
