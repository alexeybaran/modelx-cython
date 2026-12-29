# Implementation and acceptance plan

M0 is open. The historical figures below help detect missing work. Remeasure each full reference implementation on the target laptop before using it for acceptance.

## 1. Required behavior and performance controls

### 1.1. Execution contracts

Run the following checks for every applicable delivery format, including in-memory Python, standalone Python, native clients, the CLI, dashboard and GPU-backed execution. A host may use a subset of its underlying interface. Inspect the artifact itself as well as each host. A dashboard that hides a callable endpoint does not enforce the report boundary.

| Contract | Positive test | Negative test |
|---|---|---|
| Live modelx | Query a Cell, inspect its predecessors and successors with `precs` and `succs`, overwrite a Cell value and check the affected dependents | Verify that a live edit cannot mutate an existing prepared snapshot |
| Recursive execution | Query **any Cell** of the resolved model with valid keys. Include an inherited Cell, an intermediate outside every report and a valid key absent from the sample. Compare each with the source model | Invalid keys receive the documented error. No report allowlist or profiling history may restrict valid Cell access. Reject a build that silently drops a Cell |
| Loop-enabled execution | Return **only preselected reports**, each with its declared parameters and output schema. Include a report whose ordinary recursive method consumes a series produced by a loop | Reject undeclared reports, unsupported parameters and arbitrary Cell requests, including a Cell already cached for a report. No hidden recursive access through a fallback, ABI or debug endpoint |

Only live modelx supports `precs` and `succs` tracing and Cell value overwrites. In both execution contracts outside live modelx, verify these operations are unavailable and attempts leave results unchanged. Rebinding declared inputs is a separate operation. Repeat with optional compiler sample profiling disabled and enabled. Profiling provides optimization evidence and never changes the public interface.

Conversion can cover just part of the calculation graph. A loop-enabled artifact retains its report-only boundary even when a particular report needs internal recursive calls or no loop runs for a given input. Record the expected and actual paths separately.

### 1.2. Full reference inventory

| Required family | Source and minimum scope | What to compare |
|---|---|---|
| Fast Python · 80 | [PR #2](https://github.com/alexeybaran/modelx/pull/2), `590313a9`. All 76 models, 888 policies, 5,001,184 values and four replicated books | Initial activation, rebinding, a new version after an edit, first request, warm execution and import of the finished package. Include the stock export control |
| Fast recursive · 55 | [PR #63](https://github.com/fumitoh/modelx-cython/pull/63), `eb7fcc41`, procedures at `acd28626`, Collect pair at `0cb1cb7f`. BasicTerm_SC, 12 US SEC products and DV01 Direct | 14 Direct cases with matched GC, 13 with end-of-book cleanup, 14 Direct on the Collect pair and 14 Collect. Check every projection, ItemSpace deletion, outputs and memory |
| Fast loop · 87 | [B](https://github.com/alexeybaran/modelx-cython/tree/3ef53061597c6be757c8bea72dc506d6c31ac55e), corrected C and K1. Each runs 19 US/UK and 9 JP products. Add two large K1 books and full nested DV01 | 293 columns, three date searches, masks, order, useful values and handoff to internal ordinary methods. Keep full and narrow DV01 reports separate |
| C++ CPU · 11 | [Full pilot](https://github.com/alexeybaran/lifelib/tree/1298d14fa34d3bc77ad1ba3a4a5f62767ff3ab11/devnotes/platform-study/gpu-pilot/backends/cpp) including preparation, schedules, generator and driver. Seven FP64 and four FP32 books | MYGA, ULSG, VA and DV01. Original small books, 100,000 policies and twins1050. Direct serial execution, ranges, skew and reductions |
| C++ CUDA · 16 | Same pilot, eight books per precision on a physical RTX 3070 | Three SEC products at 100,000 and 1 million policies each. DV01 at 1,050 in both precisions plus 10,500 in FP64 or 35,000 in FP32. Also check the 25 bp schedule, block boundaries, partial results and repeated runs |

These **249 IDs are a minimum**. Register distinct requests, rare branches, ordered and shuffled books, delivery formats, cold preparation and re-entry separately. Record the execution contract in each work manifest. Give a one-formula edit its own rebuild measurement so a million-policy batch cannot hide its cost. Time a first and a warm arbitrary Cell request separately from each selected report. Keep conversion, report preparation and data refresh visible. Run the negative tests before timing. A failed request cannot count toward throughput.

### 1.3. Historical reference points

| Scenario | Book | Historical result |
|---|---|---|
| Fast Python, one thread | Term UK / MYGA / ULSG / VA, respectively 42 / 42 / 36 / 23 policies | Activation 62 / 89 / 120 / 223 ms, re-entry 5.6 / 8.9 / 19.6 / 11.6 ms. Execution 644 / 1,711 / 1,530 / 1,561 ms |
| Fast recursive, 1 and 4 threads | MYGA 34,300, VA 8,000 | MYGA Direct with periodic GC 274.6 and 130.1 µs/projection, end-of-book cleanup 207.1 and 69.7. VA Collect 367.2 and 104.6 |
| Fast recursive, 1 and 4 threads | DV01, 1,050 × 40 | Direct 349.1 and 84.1 µs/projection, Collect 273.2 and 73.4. Check all 72 outputs |
| Loop B → C, one thread | MYGA 37,730, VA 15,272, Term US 67,476 | MYGA 15,443 → 15,712, VA 6,740 → 5,924, Term 28,559 → 28,174 policies/s |
| Loop K1, 1 / 2 / 4 threads | MYGA 99,960, Endowment JP 120,096 | 16,975 / 24,943 / 37,085 and 27,465 / 41,404 / 67,174 policies/s, respectively |
| C++ CPU, 8 threads FP64 | MYGA / ULSG / VA, 100,000 each | 115,969 / 136,898 / 55,735 policies/s |
| C++ CUDA, 1 million, RTX 3070 Laptop | Same three products in order | FP64 368,372 / 473,452 / 123,766, FP32 1,516,143 / 1,313,785 / 337,023 policies/s |
| C++ DV01, 1 bp | 1,050 on CPU and 10,500 on GPU | FP64 2,313 policies/s on eight CPU threads and 5,752 on GPU |

VA retained 87.89% of B's throughput in C. This would fail the new criterion even if the overall average improved. Historical runs used different book sizes and statistics, including best kernel times on CUDA. Do not infer scaling or set acceptance thresholds directly from these figures.

At 35,000 policies, historical GPU DV01 FP32 achieved 54,113 policies/s while only **17/36 DV01 and 17/36 CS01** results passed the strict per-entry check. Reproduce the failure and preserve the original timing and differences. Record the accumulation method, obtain independent numerical review, establish a correct fresh reference and compare speed separately with the original version. This row blocks full acceptance until resolved. Mixed precision requires a separately identified variant and an owner decision. Keep the original row visible.

## 2. Single-machine protocol

1. Use AC power, a fixed power profile, fan settings and GPU mode. Record OS, CPU, topology, memory, Python and GIL state after imports, compilers, floating-point flags, driver, CUDA, VRAM and power limit. Verify the device with an actual launch. In WSL, reconcile visible processors with the Windows topology. Unknown physical placement makes results provisional.
2. Pin nested sets of **1 / 2 / 4 / 8** physical cores, one logical processor per core. Reserve the 16 SMT contexts for a separate study. Use one process with at most p compute threads in total, including a computing caller. Limit BLAS and nested pools to one thread. Record useful work per worker, CPU time, migrations and idle time. Use one GPU submission thread. Stop competing workloads and builds. Run CPU and GPU measurements sequentially.
3. Keep standard and free-threaded CPython separate. Test one thread on both. For a serial-only driver, use the same external adapter on both sides to partition independent, complete ranges. Keep direct serial execution without the adapter as a separate control. For books shorter than eight policies, predeclare the same number of independent whole-book repetitions for all widths. Report time per complete book at the original N, with the multiplier in `work`. Retain single-request latency separately.
4. Warm up, then measure steady state. Record clocks, temperature and power limiting at both ends of each pair. On thermal throttling or drift, stop, cool down, retain the rejected observations and reason, and repeat the series. Predeclare a shuffled order with 10 AB and 10 BA pairs. Journal long campaigns and resume only with unchanged hashes and fresh A/A checks.
5. Match model, input order, requested outputs, cleanup policy and timer boundaries within a pair. `kernel` measures numerical work. `end_to_end` spans agreed input to consumed result, including book preparation, cleanup, transfers and synchronization. Give cold builds, cold starts, resident GPU runs and data updates separate IDs. Check actual path counters to detect reuse of a finished result.
6. Use source formulas or an independently verified interpreter as the oracle. Require exact keys, decisions, events, masks, bounds and order. For each monetary result use `abs(x-ref) ≤ atol + rtol × abs(ref)`. Approve tolerances per quantity, sensitivity and precision before running. Compare both the components of shocks and their differences. Hash inputs and receipts. Numerical outputs may differ within tolerance.

### 2.1. Decision per row

**The maximum throughput loss is 10%.** For equal work N, throughput equals `N / median(T)`. Candidate throughput divided by reference throughput must be ≥ 0.90. The median paired candidate/reference time ratio must also be ≤ 1/0.90, about 1.11111. Stable throughput of 90 against 100 policies/s passes, 89 fails. A percentage loss of speed differs from a percentage increase in time. Apply the same rule to conversions and first requests for equivalent work.

- Run independent comparisons against both the frozen full prototype and the last accepted milestone. Both may point to the prototype on first transfer. Run both series. Check each strong equivalent implementation separately. A slower adapter cannot reset the baseline. A gain elsewhere cannot compensate for a loss on one product, width or timer.
- At each width run 20 A/A pairs on the unchanged reference, 20 against the reference and 20 against the previous version. Record both timers on each side. For A/A require a median ratio in [0.98, 1.02] and the 15th smallest of 20 ≤ 1.05. Otherwise HOLD. For comparisons, a median above the limit or a throughput loss over 10% gives FAIL. A passing median with the 15th ratio above 1/0.90 requires a fresh full series. Record every smaller loss and investigate relative scaling deterioration over 5%.
- The minimum full campaign covers 233 CPU × 4 + 16 GPU = 948 combinations and 56,880 pairs including A/A. Estimate cost from a pilot and reserve measurement windows first. For local edits, run affected tests and five exploratory pairs. These do not qualify a change. At each milestone, verify all transferred cases and confirm the original controls are intact. Freeze the required subset before editing. The reviewer independently derives that subset from the plan and preserves the complete inventory with statuses. Final qualification always reads the full inventory.
- The [evidence checker](gate/README.md) requires seven groups and frozen hashes. Review inventory completeness, build identities, work performed, numerical accuracy, memory and code separately. Synthetic measurements cannot qualify a milestone. An unmeasured required row remains BLOCKED.

## 3. Milestone sequence

Each milestone must meet all new and previously accepted obligations. Measure the **full** original implementations at M0. Exercise every architectural boundary at M1 before scaling out. Mark remaining rows pending transfer with a due milestone. If a control is missing, continue independent experiments while withholding acceptance of dependent work.

| Milestone | Deliverable and benefit | Evidence required to advance |
|---|---|---|
| M0. Reproducibility | A separate store of full sources, data, environments, commands and raw results. Reproduce each figure independently of the new compiler | All 249 cases and additional contracts, full runs and input checks. Recover or explicitly requalify missing Direct evidence. Investigate DV01 FP32. Report run cost and variability. Pin the access tests in §1.1 and their expected results |
| M1. Architectural validation | One small model with inheritance, a replaceable input, a recursive series consumer and a reverse pass. Deliver a fast object, Python package and generated C++ for CLI, library, dashboard and CUDA | Start with the unchanged independent [native test](native/README.md). Exercise both public contracts and the live-only restrictions. Run full MYGA books across all five families in both C++ precisions. Check demand and reuse on DIA, memory, schedule and cancellation error in small differences on VA and DV01. Time each affected path separately |
| M2. Python and recursion | Quickly refresh a snapshot after editing. Distribute a package without modelx. Direct typed methods and Collect serve dynamic requests | Complete all 80 + 55 cases, including arbitrary Cell access beyond samples and reports. Resolve remaining discrepancies on additional mixed models. Repeat M1 after each change, measuring first call and book replacement separately |
| M3. Shared loops | One set of declarations and a common schedule for Python, C++ and GPU. Internal ordinary methods can read partial results without recomputing | Complete 84 SEC books and two large K1 books. Compare B, C and K1 from original models through approved adaptations. Check report-only access, bounds, memory, conditions, dates and conversion speed, including negative tests |
| M4. Nested work and devices | Batch scenarios, shocks and state transfers on a real GPU. Demonstrate an executable ALM feedback example | Full nested DV01 on 945 policies, separate narrow report, repeat Direct on 42,000 projections. Complete all 11 + 16 cases, including the known FP32 issue. Check VRAM limits, partitioning, errors and cancellation. All 249 transferred |
| M5. Delivery | Installable packages, a versioned library ABI, standalone program and interactive dashboard. Refresh inputs without rebuilding | Test native delivery on a clean host without Python and Python delivery separately without modelx. Check access boundaries on shipped artifacts, CPU and CUDA execution, repeated input, stale replies, cleanup guarantees, sustained load, full performance, memory, licenses and rollback |

### 3.1. Catch regressions before broad rollout

At M1 carry one product through the original implementation, new binding with the old evaluator, new evaluator on the old data, shared plan and full adapter. Keep temporary variants in the benchmark harness. Change one factor at a time. At each step test one thread, then 2/4/8, then the device. For a regression, separate addressing, cache checks, materialization, dispatch, pool entry, instrumentation, return transfers and cleanup. Compare generated machine code for the direct range and inspect work distribution. Repair a failing architectural boundary before adding another product. Remove temporary adapters once the experiment is complete.

### 3.2. Milestone report

Provide a table for each model, execution contract, precision and timer. Include N, unit, revisions, absolute throughput for the original prototype, previous build and candidate, both percentage deltas, variability and decision. Use separate rows for 1/2/4/8 and GPU. Attach the error log, worst ratios, p50/p95 latency, conversion from scratch and after an edit, build time, RSS, VRAM, cache size and reuse. Treat overall averages as context only.

Count physical lines of project-owned files at both Git revisions using identical categories. Owned code includes the core, adapters, templates, native runtime and required declarations. Report previous, added, removed and current lines plus bytes per component. Separate tests, harness, external and generated code. Report duplicate rules and retired implementations. Set a budget before work and explain growth through new behavior. If accounting boundaries change, recalculate both versions. Close with a working demonstration, reproduction command, open questions and promotion decision.
