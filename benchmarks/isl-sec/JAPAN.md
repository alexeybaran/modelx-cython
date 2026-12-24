# Japanese SEC cash-flow qualification

The nine unmodified `*_JP_SEC` exports from [lifelib 5247f5d2](https://github.com/lifelib-dev/lifelib/tree/5247f5d2fb4448065dccabcc5bdb8d2f23dcd613/lifelib/libraries/jplib/products) supply 214 policy records, 101,461 active policy-months and 109 report columns across products. The comparison covers `Projection.result_cf`. It includes the opening states, pre-issue records, maturity transitions, policy-level cash flows, zero padding and portfolio aggregation observable in those reports.

## Adjusted models

The `adjusted` mode builds all nine fixed reports on a separate lifelib checkout.
The comparison uses unchanged upstream CSVs and live modelx outputs generated
from upstream lifelib revision `5247f5d2`. The adjusted checkout must be based
on that same revision and contain the Japanese model changes. Keep the
unmodified checkout separate. This example uses the companion source patch
supplied with the qualification.

```bash
# From the compiler root with its dependencies installed
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
git -C "$LIB" worktree add --detach "$work/adjusted-models" 5247f5d2
git -C "$work/adjusted-models" apply "$JAPAN_PATCH"
python benchmarks/isl-sec/japan.py prepare "$LIB" "$work/reference"
python benchmarks/isl-sec/japan.py adjusted "$work/reference" "$work/reports" \
    --models "$work/adjusted-models"
```

Set `LIB` to the unmodified checkout and `JAPAN_PATCH` to the absolute path
of the supplied patch. If the adjusted checkout is already available, pass it
directly to `--models` and omit the two Git commands. For a subset, append
product names after the output directory and before `--models`. See the
environment requirements under Reproduction. Build on the target CPU.
The adjusted run uses GCC with `-O3 -march=native -ffp-contract=off -fno-fast-math`.
It regenerates the full export, checks every CSV against the reference
directory, then uses the same policy, portfolio, reordering, rejection and
rebind checks as the original workflow.

| Product | Adjustment |
| --- | --- |
| Annuity | Map sex to terminal ages in bulk. |
| Cancer | Scatter validated opening vintages by policy row and within-policy rank. |
| Endowment and Income Term | Unchanged model formulas and settings. |
| FX Whole Life | Reuse a reverse valuation at annual boundaries. Bind the original target date using a compiled Boolean scan. |
| LTC | Scatter opening cohorts, map grades in bulk and use the existing triangular survival recurrence. |
| Medical | Reuse age bands and one compensated stay expectation by band and coverage rules. |
| Term | Share survival weights by lapse duration and skip disabled reinstatement flows while validating opening vintages. |
| Whole Life | Carry active loan cohorts monthly and scan the annual balance separately for each entry year. |

The compiler treats an explicit month as a new time argument. A lookup
at a fixed date can reuse a result across projection months only if its
arguments and transitive reads are independent of current projection state.
A recursive prefix can retain other integer coordinates if every recursive
edge forwards those coordinates unchanged. For dense updates ISL checks
that shifted reads stay inside the preceding stored rows. The native loop
can then lift common factors out of elementwise arithmetic while retaining
checked execution for the original seeds and error replay.

The adjusted models assume their validated Data inputs. In particular,
Whole Life relies on the restriction on loan drawings before paid-up
conversion. FX counts and outflows use the original `target_month` Cell,
including an explicit date input. The FX benchmark checks the compiled
scan result against that Cell, uses the original validated projection
end in the financial formulas, and includes the end month in the search.
Full report checks include target timing, opening cohorts and malformed
inputs. Rebuild when changing table extents, formula definitions or
reference contracts.

## Upstream controls

The table below preserves the earlier run. The current driver also checks
Annuity in fixed mode using proved event observations and ordered prefixes.
The explicit demand and refusal controls remain available. Endowment and
Term now request additional bounded reuse. A fresh run writes the effective
workspace and reference results for each model.

| Model | Policies | Columns | Active values | Engine | Workspace bytes | Extra report settings |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Annuity | 30 | 11 | 126,071 | Explicit demand | Dynamic | None |
| Cancer | 25 | 17 | 274,091 | ISL | 6,192 | Cycle from 1 to 24 months |
| Endowment | 24 | 13 | 61,789 | ISL | 4,640 | Cache the annual loan balance using its declared key size |
| FXWholeLife | 28 | 13 | 195,546 | ISL | 4,608 | Bind the policy horizon and target month |
| IncomeTerm | 21 | 12 | 49,260 | ISL | 35,776 | Bounded term, guarantee, duration and first active month |
| LTC | 23 | 14 | 193,172 | ISL | 18,960 | Annual instalments from 2 to 10 and triangular survival cohorts |
| Medical | 22 | 11 | 146,751 | ISL | 3,968 | None |
| Term | 18 | 9 | 53,460 | ISL | 11,184 | None |
| WholeLife | 23 | 9 | 152,082 | Explicit demand | Dynamic | None |

In the historical measurement, the seven fixed reports account for 974,069 active values. Two independently requested native demand reports account for the remaining 278,153. All 1,252,222 values matched the reference, with both policy-order sums also matching. [The recorded results](japan-results.json) include hashes for compiler and generated sources and the fixed workspace size in bytes for one native execution. The workspace includes the exact-operand power cache and excludes the input snapshots and output arrays. A null value means the demand engine has no static workspace bound. Separate US and UK benchmarks time adjusted reports.

## Reproduction

Run from the compiler root in a Python 3.12 environment with the benchmark dependencies, modelx, pandas, islpy, Cython and a C++ compiler. Set `LIB` to a trusted checkout of the linked lifelib revision. Keep CSVs and exported formulas unchanged. The live reference generation can take several minutes. Only load pickles and Python exports from trusted sources.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
python benchmarks/isl-sec/japan.py prepare "$LIB" "$work/reference"
python benchmarks/isl-sec/japan.py isl "$work/reference" "$work/fixed"
python benchmarks/isl-sec/japan.py reject "$work/reference" "$work/rejections"
python benchmarks/isl-sec/japan.py demand "$work/reference" "$work/runtime"
```

Append product names such as `Term IncomeTerm` to select a subset within a mode. Every run creates a new directory per product. The qualification used previously captured live frames and full exports from the same upstream revision. The script can regenerate both with `prepare`. The stage reads the original typing declarations, infers the full ordered report and builds just the prepared native extension alongside the exported Python package. This isolates report generation from the performance of ordinary Cell compilation.

The unmodified qualification uses `-O1` for the large fixed programs and
`-O3` for the demand evaluator. Both disable fast math and floating-point
contraction. Compare demand builds at the same optimization level to isolate
the effect of resuming an interrupted loop. A smaller cache budget may reject
a run that now saves additional local values at the resume point. Check the
reported peak bytes as well as the time. Use ordinary Cells when demand
costs more than the direct calculation.

The harness compares repeated runs, the reversed input book, simple and compensated sums within `atol=1e-6` and `rtol=1e-10` and a fresh binding after malformed rows. Both the unmodified export and the native report must reject an invalid sex code and a negative issue age in policy zero. Host-side validation keeps the error message. Compiled projection refusals identify the policy, error flag and failing horizon Cell. Each successful product writes `result.json` with source and padded report hashes. Each expected fixed refusal writes `refusal.txt`. A fixed request never retries through demand.

After the final scheduling and reuse changes, the qualification compared each regenerated schedule, Cython source, arithmetic header and input helper against its earlier build. FXWholeLife changed from 53 to 52 phases. Its rebuilt extension passed the full comparison again, including both policy orders. The other fixed reports retained identical generated files.

The adjusted FX Whole Life model now retains the original `target_month`
Cell and its callers. The benchmark stages a fixed ISL threshold search
over `target_hit` and binds its per-policy result to the cash-flow report.
Verification compares the dates with the original Cell, including its
no-hit sentinel. Ordinary callers can still override `target_month`.
Binding the cash-flow report directly reads the policy Cell and honors
its supplied value. The benchmark selects the scan for the stock contract.
The fixed planner also derives the three Whole Life cohort axes from
their declared key extents. It verifies the same schedule without explicit
phase names in the benchmark contract.

## What the proof covers

* Counted scans trace the original integer update with ISL and use its exact closure to bound the exit index. The executable conditions, opening vintages, order of additions and compensation are unchanged. Only a fixed whole float used as a comparison bound can stand for an integer here. An unknown step, changed bound, intervening break or inexact proof cannot supply this index.
* The annual prefix analysis preserves different valuations before and on the opening date. ISL checks whether every path through the helper group returns to the same previous key. A remaining helper cycle or an unguarded predecessor prevents fixed lowering.
* Product settings live in [the benchmark](japan.py). The IncomeTerm bounds follow its upstream `spec_sec.py` and Data validation. The maximum term is 840 months, the guarantee is 24 or 60 months and the first active month is at most 120. Opening duration can run from 120 months before issue to month 898 of the longest term including guarantee runoff. Inclusive intervals provide conservative read bounds. The model still owns its discrete menus and all other validation.
* For these shipped portfolios the output width is the largest live frame length. A longer replacement book requires an adequate report capacity and must satisfy the checked assumptions. FX Whole Life evaluates the policy projection lengths and search starts during binding.
* Annuity observes surviving lives and policy shares on a transition date. The fixed request now enables verified capture at that date and uses ordered annual helper prefixes. A plain fixed request without that option remains a refusal control. WholeLife still has stateful runtime cohorts and a same-month paid-up conversion cycle. The two demand reports use runtime-keyed state, with different memory behavior from fixed rings. Neither result qualifies other ordinary reports, arbitrary replacement portfolios or full product integrations.

The same integer proofs apply to a settlement lag or an opening inventory balance. The [scan tests](../../modelx_cython/tests/test_counted_scans.py) exercise a policy-specific lag and a second calendar search inside its guard. The [prefix tests](../../modelx_cython/tests/test_isl_prefix.py) check conflicting helper keys and gaps between opening rules. An asset selection rule that changes the set of live positions still needs an explicit runtime operation.
