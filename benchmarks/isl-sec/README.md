# Reproduce the 19-model SEC CPU comparison

Only the original compiled loop and the unified ISL compiled loop are timed. See the [report and per-product table](modelx-isl-pipeline.md), [228 measurements](results/both-orders.csv), [code sizes](results/size.csv) and [generated artifacts](results/generated).

## Check the published comparison offline

From the root of this checkout, use Python 3.12. This command needs only the standard library. It checks the saved evidence and recalculates the speedups for all 19 products.

```bash
python3.12 benchmarks/isl-sec/verify_results.py
```

The recorded sum of six-run product medians was **20.345 s for the original and 20.201 s for unified ISL**. The paired geometric mean was 0.996×. A rerun will have different wall times.

## Rebuild and benchmark from public sources

Use Linux x86-64, CPython 3.12 with venv and development headers, Bash, GNU patch, Git, GCC, G++, xargs, and taskset. The build uses local CPU instructions and needs a shell that allows `ulimit -s unlimited`. Allow several GB of free space and time for native compilation. Only GitHub and PyPI access are required. No CUDA toolkit, GPU, private repository, or prebuilt module is needed.

```bash
git clone --depth 1 --branch codex/unified-isl-sec https://github.com/alexeybaran/modelx-cython.git
cd modelx-cython
JOBS=3 bash benchmarks/isl-sec/reproduce.sh "$PWD/../sec-replay"
```

Use a new destination. Omit the argument to create a temporary directory. JOBS controls parallel builds. Timing starts only after all builds finish and uses one allowed logical CPU. Set CPU to select it manually. For example, if CPU 2 is allowed, use `CPU=2 JOBS=3 bash benchmarks/isl-sec/reproduce.sh`.

The script fetches the three original revisions, creates a clean virtual environment with [pinned packages](compiler/requirements.lock), and runs [run.sh](run.sh). That script applies the two source patches in disposable copies, runs the compiler tests, regenerates the exports, replays the four original benchmark schedules, builds and verifies both loops, and runs six pairs per product. It also reconstructs the previous ISL compiler by reversing the incremental patch, solely to reproduce code size and generated-source equality. The source checks run before timing. A failure stops the comparison. Product logs are under `sec-replay/work/<product>.log` with detailed compiler logs under the corresponding product directory.

The primary outputs are `work/results/order-comparison.csv`, `work/results/order-summary.json`, `work/results/both-orders.csv`, `work/results/size.csv`, `work/results/verification.json` and `work/results/audit.json`. To check a rerun later, pass its results directory to `verify_results.py`.

To qualify a working compiler against the recorded source and native output checks, set `ISLMC_CANDIDATE` to its absolute checkout path before running the build. The original and reconstructed compilers retain their pinned sources.

### Source revisions

| Purpose | Repository and revision |
|---|---|
| Original compiler | [modelx-cython 4e18adeb](https://github.com/alexeybaran/modelx-cython/commit/4e18adeb0a3c9ec58f9567c3ee79e8a6ee4ec366) |
| Models, inputs and timing worker | [lifelib 7cd57ee9](https://github.com/alexeybaran/lifelib/commit/7cd57ee9bf14252b44d8ab38204b1b03dccec53f) |
| Original planner required by that compiler | [lifelib 04ed423a](https://github.com/alexeybaran/lifelib/commit/04ed423a047a0e8154727513223024a58da04fbe) |
| Unified compiler with regression tests | [modelx-cython c23effff](https://github.com/alexeybaran/modelx-cython/commit/c23effffb5cdce4f4e0d171891e9ade2818e74b4) |
| Companion planner with regression tests | [lifelib 1298d14f](https://github.com/alexeybaran/lifelib/commit/1298d14fa34d3bc77ad1ba3a4a5f62767ff3ab11) |

The published planner branch is based on the benchmark revision. Its relevant planner files are identical to the clean patch applied to the earlier planner revision. The runner always checks out the original planner separately because the original compiler checks its Git HEAD. The published compiler and planner already include their patches. **Do not apply the patches again on these branches.**

### Export adapter and validation

The recorded run used an auxiliary toolkit for Cell reachability and sample construction. The public rebuild uses [a self-contained adapter](public_export/sec_build.py) that follows the references in the published Projection formulas from each report column and horizon. It traces those calls on the shipped policies. The original build module also imports a gather helper that only its recursive benchmark uses. The [unused entry point](public_export/gather_gen.py) raises if that route is ever invoked. The timing worker and portfolio construction are unchanged.

[validate_build.py](validate_build.py) compares 209 exported and translated binding files and 118 generated kernels, scans, plans and headers against the recorded digests. It also checks all 59 prior ISL files and compares per-file production counts and hashes. A digest mismatch is an error. The build still checks the actual native cash flows, date searches and aggregates independently. Rebuilds can produce different native binary hashes, paths and timings.

### CPU and GPU source accounting

Cython translates the report kernels to C++ and the binding modules to C. Both run on the CPU. The inherited arithmetic header contains a conditional CUDA section, disabled here. CUDA and ILGPU emitters are present in the upstream planner tree and pinned manifest. Neither is invoked by this comparison. Excluding those unchanged modules gives **7,318 original, 7,691 previous ISL and 7,503 unified ISL code lines**. The shared `emit_cs.py` module supplies types and planner structures used by the neutral schedule exporter. The [report](modelx-isl-pipeline.md) also preserves the original full-directory counts for comparison.

## One lowering pipeline

The public configuration is unchanged. These are the main implementation locations in modelx_cython.

- _isl.py contains Program.lower, the only conversion from a schedule to a loop tree. A program consists of an ISL set of statement instances and a producer-to-consumer relation. Given a legal order or constraints for computing one, it validates precedence across the full domain, computes the requested producer closure, subtracts the completed closure and omits any explicitly caller-owned work. The same decoder and renderer handle loops and branches for all three input forms. The planner also uses this pipeline to order the phases within a tick.
- loops.py extracts bounded scalar index relations from exported formulas with branch conditions. transformer.py supplies the formula bodies and cache writes. A request supplies the old and new prefix rather than generating a separate traversal of the cache.
- _isl_prefix.py recognizes guarded first-order helper recurrences using a single analysis for direct returns, conditional initial values, restarts and memoized suffixes. A backward probe locates the seed or an existing cache value. The common pipeline orders the missing forward steps. The last step stays in the return expression to avoid overflow at the largest signed key.
- prepared_loops.py supplies streaming timestamps, delayed boundary writes, dense dimensions and lazy phase exclusions. The fixed clock is a constraint imposed by history storage. The shared renderer also emits the control flow of typed helper bodies. It calls the corresponding emitter for each leaf.
- Formula extraction, type inference, guard analysis, cache layout and Cython body generation stay specific to their representations. The compiler still supports checked scalar calls for unsupported cases and a runtime demand path for general reports. All measured reports require fixed ISL plans. No timing includes a fallback.

## Manual reproduction with existing checkouts

The automatic command above is sufficient. For an offline build after installing the locked environment, use clean checkouts at the three original revisions listed above. Pass absolute paths to the same runner. The variables below point to the state **before** applying any patch.

```bash
cd /path/to/modelx-cython/benchmarks/isl-sec
export NEWROOT=/absolute/path/to/lifelib-7cd57ee9
export OLDMC=/absolute/path/to/modelx-cython-4e18adeb
export OLDPLAN=/absolute/path/to/lifelib-04ed423a
export WORK=/absolute/path/to/new-empty-work-directory
unset NEWTK
JOBS=3 bash run.sh
```

If the original auxiliary toolkit is already available locally, NEWTK can optionally point to its pinned `pilot/incumbent/src` tree. [verify_sources.py](verify_sources.py) checks that selection against the corresponding manifest. The default public route uses the two local adapter modules.

For a manual upgrade from the earlier 7cd57ee ISL kit, apply only `compiler/from-7cd57ee-kit.patch` in that compiler checkout. Its planner patch has not changed. This alternative installation path is unnecessary for a clean rebuild.

## Scope

- The model files, portfolio replication counts, settings, full result_cf columns, report horizon, freshly generated inputs, four recorded schedules and two fund-date adapters come from lifelib at 7cd57ee9. verify_sources.py checks repository blob IDs in results/revisions.json. The planner inputs were verified against the pinned 04ed423a files. The ISL patches use the same relevant planner source files.
- original.py uses the pinned CLI and sample with --translate-only. It replays the stock schedules for CI, IUL, RILA and US Term and injects the benchmark's ULB and WP scans before building the extensions. This avoids compiling a throwaway report. The same compiled modelx-cython class and system modules provide data binding for both variants. check.py verifies those modules have identical hashes.
- unified_report.py calls the production stage_prepared_loop entry point using the same exported formulas and all published planner settings. It does not read saved schedules. The ISL configuration rejects demand fallback and a cyclic fixed helper graph. The adapter scan_isl.py retains the two fund-date searches from the benchmark.
- scan_isl.py adapts the early exit in the benchmark's two fund-date searches to the zero-delay tick emitted by ISL. It explicitly rejects a different tick layout. This is a benchmark adapter and is specific to the two stock scans. It does not supply dates or a phase order. In verification, the benchmark compares the returned dates against the policy Cells.
- The independent audit checks the generated Cython AST for reachable helper cycles, each phase's placement under a loop, and ISL dependency ordering and history storage using the declared read intervals. It checks the original recorded plans and compares report column names and horizon. It does not prove all possible formula inputs, external helper behavior or the absence of recursion in all of modelx.
- reverse.py checks unmodified versus adjusted formulas on shipped reports for eight models. check.py checks both native reports against every shipped value, plus the aggregate and the two date searches. time_pair.py uses the supplied worker with the original three alternating pairs and one CPU. Each timed worker checks its aggregate exactly after timing. Physical point IDs and corresponding foreign keys are replicated once per product with benchmark.stage.
- The first block reports the median of three within-pair commit/ISL ratios. The combined comparison uses all six ratios. Absolute times and throughputs instead use each implementation's own median. Their quotient can differ from the paired result. Ratios above one favor ISL. The suite speedup uses sums of per-product median seconds. The equal-weight geometric mean gives every product one vote. No run is discarded. Preparation includes compiled import, CSV reads, setup and fund-date work where applicable. Projection covers the totals call. Compilation, scheduling, book generation, interpreter and pandas startup, and equality assertions fall outside the measured interval.

## Files

The results directory contains native Cython sources, plans and arithmetic headers, SHA-256 checksums, the two-route audit, verification receipts, environment, timing samples, summary and CSV tables. The generated files document the recorded run. The reproduction build makes new files from the pinned checkouts. Tests and patches for the compiler are in compiler/ with upstream license files. No native binaries or full repository archives are required from this run.

## Order sensitivity

The benchmark-prescribed order gives the first slot to the commit loop twice and to ISL once. After the standard pass, mirror.py repeats the same workload, CPU pin, book generation and stock timing worker, giving the first slot to ISL twice and the commit loop once. It checks the CSV digests against the first pass. The processes are fresh each time.

The first three pairs per model are preserved in timings.json, by-product.csv and all-runs.csv. Mirrored results are in mirrored.json. order-comparison.csv gives per-product results for each block and for the six balanced pairs pooled together. both-orders.csv contains all 228 observations. order-summary.json reports both blocks and the combined result. Time differences between blocks can reflect changes in host load as well as order. This check measures sensitivity and does not assign cause.


## Interpreting the evidence

Read modelx-isl-pipeline.md for the summary and results/order-comparison.csv for all model-level medians. In the CSV, loop means the original commit loop, and isl means the new unified implementation. For each product the six-pair speedup is the median of the six individual commit/ISL time ratios. The combined time for a variant is the sum of the 19 per-product six-run medians. The ratio of those sums can differ from the geometric mean of paired ratios.

measure.py counts each production file in the two packages once. The default build reconstructs all three source versions and benchmarks only the original and unified loops. The flags used to compile the untimed scalar and prepared integration fixtures are independent of the SEC benchmark flags.

- results/size.json and size.csv contain source counts, method and per-file hashes. Tests, benchmark scripts, generated files and third-party dependencies are outside the production count.
- results/same-code.json records hashes from this run. Each entry carries final (standard compiler), compiled_source (the actual translation unit, plan or header used in the build) and prior_isl (prior ISL version). All three match for this suite. A clean reproduction does not need previous generated files.
- results/isl-tests.log, compiler-tests.log, prepared-tests.log and scalar.log cover the focused scheduling tests, existing compiler unit tests and native integration tests. differential.log records independent comparisons of the three annuity helpers’ cache contents, result values and error cases using synthetic inputs.
- results/audit.json covers generated loop control, call graphs and interval checks. results/verification.json covers shipped values, binding hashes, dimensions and validation against original formulas. These checks cover the supplied portfolios and recognized recurrences. Unsupported arbitrary Python recursion remains outside the fixed-loop guarantee.
