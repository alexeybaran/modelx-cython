# ISL compiler and SEC handover

This handover preserves the generic compiler, the adjusted UK, US and Japanese SEC models, and the inputs needed to resume qualification. The reviewed compiler source commit is `3ef53061597c6be757c8bea72dc506d6c31ac55e`. Later commits on its handover branch carry reproduction instructions and evidence.

| Repository | Handover branch | Source commit |
| --- | --- | --- |
| [modelx-cython](https://github.com/alexeybaran/modelx-cython/tree/handover/isl-actuarial-alm-20261224) | `handover/isl-actuarial-alm-20261224` | `3ef53061597c6be757c8bea72dc506d6c31ac55e` |
| [lifelib UK and US](https://github.com/alexeybaran/lifelib/tree/handover/isl-sec-uk-us-20261224) | `handover/isl-sec-uk-us-20261224` | `afdeeda8d091b998651300234e7580bd03a69f1b` |
| [lifelib Japan](https://github.com/alexeybaran/lifelib/tree/handover/isl-sec-japan-20261224) | `handover/isl-sec-japan-20261224` | `82ec59db390e84269bb7f7aefa2569d27b4aeb26` |

The ordinary performance comparator is [upstream modelx-cython 14863cf](https://github.com/fumitoh/modelx-cython/commit/14863cf22196860031d519ac4d012602bc645d3b) running the [original SEC library at 5247f5d2](https://github.com/lifelib-dev/lifelib/commit/5247f5d2fb4448065dccabcc5bdb8d2f23dcd613). The older compiled-loop comparator [4e18adeb](https://github.com/alexeybaran/modelx-cython/commit/4e18adeb0a3c9ec58f9567c3ee79e8a6ee4ec366) has its own archived study. Python AST PoC 7 covers MYGA, ULSG and VA. [PoC 7 source](https://github.com/alexeybaran/lifelib/commit/04ed423a047a0e8154727513223024a58da04fbe)

The historical PoC 7 comparison found 1.51× combined throughput on those
three products. Most of the observed difference was in projection and
accumulation. The implementations also used different input preparation
and validation. [Matched results](evidence/poc7-matched.csv) · [PoC 7 evidence](evidence/poc7-evidence.zip)

## Build and validate

Clone the handover branches into separate directories with a third lifelib checkout called `lifelib-upstream` for the unadjusted reference.

```bash
git clone --branch handover/isl-actuarial-alm-20261224 https://github.com/alexeybaran/modelx-cython.git
git clone --branch handover/isl-sec-uk-us-20261224 https://github.com/alexeybaran/lifelib.git lifelib-uk-us
git clone --branch handover/isl-sec-japan-20261224 https://github.com/alexeybaran/lifelib.git lifelib-japan
git clone https://github.com/lifelib-dev/lifelib.git lifelib-upstream
git -C lifelib-upstream checkout --detach 5247f5d2fb4448065dccabcc5bdb8d2f23dcd613
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e './modelx-cython[live]' 'modelx==0.33.0' 'Cython==3.3.2' \
    'islpy==2026.2.2' 'libcst==1.9.0' 'numpy==2.3.5' 'pandas==2.2.3' \
    pytest wheel openpyxl psutil
export CC=gcc CXX=g++
export CFLAGS='-O3 -march=native -g0 -ffp-contract=off -fno-fast-math'
export CXXFLAGS="$CFLAGS"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The measured Linux toolchain used GCC 14.2 and CPython 3.12. Resize jobs for the machine's CPU and memory. Keep compilation and other CPU-heavy work off the timed worker's cores.

```bash
python lifelib-uk-us/benchmarks/sec/current.py --output build/uk-us --jobs 2 \
    --reference-library lifelib-upstream/lifelib/libraries
python modelx-cython/benchmarks/isl-sec/japan.py prepare lifelib-upstream build/jp-reference
python modelx-cython/benchmarks/isl-sec/japan.py adjusted build/jp-reference build/jp \
    --models lifelib-japan
```

The UK and US builder discovers `Projection.result_cf` columns and verifies its prepared report against the adjusted model and the independently supplied upstream model. Use `--plan-only` for schedule and source comparisons. The Japanese builder includes first-hit dates, reversed books, malformed rows and rebind. Its fixed and explicitly requested demand tests use the same reference. Monetary comparisons use `atol=1e-6` and `rtol=1e-10`. Rounding and summation order may differ within those tolerances. The tests check discrete outputs and errors against their model rules. [SEC benchmark guide](../isl-sec/README.md) · [Japanese benchmark guide](../isl-sec/JAPAN.md)

For generic report tests, including nested valuation and financing feedback, run from the compiler checkout.

```bash
python -m pytest -q modelx_cython/tests/test_{batched_feedback,report_validation,generic_numeric_contract,threshold_report}.py
```

Set `MODELX_ALM_CORE` to an independent checkout of `devnotes/alm/core` at [lifelib 13fa5e9](https://github.com/lifelib-dev/lifelib/commit/13fa5e9b5eed20600722169294ad027f0dda6463) to include 45 archived EBS solves and 270 stored observations. Full EBS asset repricing and DV01 integration are separate workloads. [Generic report guide](../../doc/source/generic-validation.md)

## Timing and evidence

Start the timer before a new model opens the physical CSV. Include data and assumption reads, report binding, projection, accumulation and construction of the labeled monthly and annual reports. Check both tables outside the timer. Report elapsed time, process CPU time, alternating pair order, CPU affinity, actual opened CSVs, build flags and binary hashes. Throughput is physical policies divided by elapsed seconds and by 1,000.

- The earlier qualified wheel recorded **10.75–77.87× elapsed gains** across 28 adjusted products on 9,988–10,010 physical policies per case. The archived results, hashes and native controls are separate from current results. The historical comparator includes UK, US and Japan. [Throughput](evidence/previous-release-throughput.csv) · [Qualification archive](evidence/qualification-evidence.zip) · [Frozen wheel](evidence/previous-compiler.zip)
- Ordinary controls measure the original models with both compilers. The portable harness stages actual CSVs and independent references for ordinary and prepared reports. The latest candidate source checks and archive rows have separate tables. [Portable SEC timing harness](ordinary/README.md) · [Archived ordinary throughput](evidence/ordinary-archive-throughput.csv) · [Current generation status](evidence/ordinary-generation.csv) · [Raw receipts](evidence/ordinary-evidence.zip)
- One-pair smoke runs passed for the portable ordinary-versus-prepared workflow on both UK Critical Illness and Japanese FX Whole Life. These small books check that the handover scripts run from independent source models through both report tables. [UK smoke](evidence/prepared-ci-uk-smoke.json) · [Japan smoke](evidence/prepared-fx-smoke.json)
- The current FX adapter restores the authored `target_month` behavior and uses a separate verified ISL first-hit scan for the stock report. On 9,996 physical policies, five pairs against the previous optimized report had elapsed medians of **3.887 s and 3.373 s**. Median paired changes were **−12.6% elapsed and +3.3% CPU**. Both complete report hashes matched in every pair. A separate earlier-adapter run on the same native kernels recorded **26.44× elapsed** against the upstream ordinary compiler. [Final matched pairs](evidence/timings-vector.json) · [Upstream pair](evidence/timings-upstream.json) · [Policy checks](evidence/fx-full-qualification.txt)
- The FX replay archive includes its original model runner, worker scripts, build specs, generated C/Cython, the 28-policy reference and the scaled book. Extract it and rebuild the three stages with their saved `setup.py`, compiler flags and ABI. The archive README gives the commands and expected results. Treat the archived pickle and generated sources as trusted fixtures. [FX source replay archive](evidence/fx-replay-source.zip)
- A 512-scenario by 720-month ALM control reduced median CPU time **6.25×** versus the frozen compiler for a report that exercises native power and scalar operations. This is an in-memory rebind-and-run benchmark. The reported projection workspace stayed at 16 bytes, separate from inputs and returned output. [Benchmark source](power_probe.py) · [Paired receipt](evidence/power-pairs-cpu.json)
- Independent review reproduced and verified fixes for constant-power rounding that changed a threshold payment, unreachable guard inference, and trace maxima entering dense report bounds. The installed compiler contains 15,935 physical lines including headers and notices, 108 fewer than the immediate prior wheel. [Independent tests](evidence/independent-compiler-tests.txt) · [Source counts](evidence/source-inventory.json)

## Continue qualification

1. Complete current-source ordinary builds across all 28 products. The archived ordinary controls use smaller calibrated books. Transfer a historical measurement only after checking generated sources, validated fixture inputs, effective flags and the measured binary. GCC can reset `-fno-math-errno` when a later `-fno-fast-math` is applied. Compare effective flags or rebuild both sides. Retain the ordinary Cell API and diagnose actual slow cases before adding lowering complexity.
2. Finish all-product adjusted CSV-to-report comparisons for the current compiler. Unchanged generated kernels can be linked to earlier controls with hashes and matching build inputs. Use roughly 10,000 physical policies for new end-to-end trials, alternate sides and compare full tables. Keep current, archive and historical PoC timings separate.
3. Retain the proven economic model formulas and validated Data preparation. Automatic dense scheduling now requires an authored key extent, and some validated model-level reuse hints remain. The next broadly useful reuse improvement is estimating the accessed ISL key footprint, then testing the cost estimate on current models before retiring existing hints.
4. Keep ISL responsible for static integer access relations, ordering and loop generation. The source analyzer still proves formula semantics and records effects. The ordinary compiler remains available for every Cell that can use its existing route. Prepared reports explicitly declare runtime operations, portfolio feedback and host solver boundaries. Use runtime operations or decline a fixed report when its dependencies cannot be proved. The scoped independent review found no outstanding P0 or P1 compiler defect. Broad performance requalification and further material source reduction remain open. [Architecture](../../doc/source/loop-architecture.md)
