# M1 experiment · one model, two execution contracts

> Historical baseline. Use [revision 6](M1_COMPLETION.md) for current scope, contracts, performance selection and review. Preserve these original definitions when replaying a control.

**Approved for the bounded experiment.** The owner accepted M0 with its blockers retained. The [scope freeze](M1_SCOPE.md) identifies the original approved version. See [implementation](m1/README.md) and [current status](STATUS.md). Only full workloads can qualify performance.

## First transfer

Run the [native checks](README.md#local-smoke-checks) unchanged. Then link the same C oracle, CLI and dashboard against generated C++17 behind `mx_project_v1`. Preserve the original five rows, four scenarios, worker counts, error cases and 1% fee. Check the displayed totals of 136.61 and 310.69 at monthly growth of −1% and +1%. Keep this fixed ABI separate from the recursive artifact.

Resolve one program from a live model. Base defines a 1% rate. Derived overrides the rate to 2% and inherits the fee and PV formulas. Bind opening, horizon H and monthly growth g as inputs. For months 1 through H compute closing balance from the previous balance times `1+g`, starting at opening. Charge the receiver's rate on closing balance. Set `pv(H)=0` and `pv(t)=(fee(t+1)+pv(t+1))/1.002`. An unrelated `audit(t)=opening+t` belongs to no report.

Profile only key 0 when profiling is enabled. Hold out Derived key 7 with opening 100, H=2 and g=0. Independently sum `opening × rate × ((1+g)/1.002)^t` for t=1…H. Expect both fees to equal 2, `pv(1)≈1.9960079840`, `pv(0)≈3.9880319202` and `audit(2)=102`. Rebind g to +1% and expect 4.0480316811 for the new PV while the original stays unchanged. Compare unrounded references.

## Access and execution checks

Run each row with compiler profiling off and on. Check results after every denied operation. Only live modelx permits tracing and Cell assignment.

| Surface | Must succeed | Must fail or remain isolated |
|---|---|---|
| Live | Evaluate PV, verify the fee dependency via `preds`, `precedents` and `succs` (plan term `precs`), overwrite fee(1) with 3 and observe PV ≈4.9860359122 | Existing snapshots retain their original results |
| Recursive | Compare every resolved Cell with live formulas before edits, including key 7's inherited fee and unrelated audit | Reject missing keys, out-of-domain months, tracing and writes. Reject incomplete Cell coverage at build time |
| Loop-enabled | Select only fee PV at preparation. Supply declared rows and growth, return ordered per-row PVs. Check H=0 gives zero without a fee read | Before evaluation reject unknown reports, extra parameters or fields, audit and even a cached fee. Deny tracing and writes through every binding, debug and fallback path |

Apply both derived contracts to separate fast in-memory objects, standalone Python packages imported after closing the model without modelx or compiler, native libraries with independent C and C++ clients, CLI and CUDA. Check manifests, exported symbols and actual calls. Exercise the report-only dashboard through HTTP and a real browser, including invalid requests and late replies across two sessions. Verify only current revisions display. Run native delivery on a clean Python-free host. A rare reachable Python callback must prevent native packaging with a source location and call chain. A callback confined to audit blocks only the recursive build.

Compare ordinary methods with a required forward loop feeding a private recursive PV consumer, then a scheduled reverse pass on the same fees. Keep report permissions fixed. For key 7 require two completed fee writes and two reads with no recomputation in each scheduled variant. Record expected and actual paths and consumed outputs. Reject reads of padding or unfinished values. A single writer owns each coordinate. Retain session storage through the last reader, borrow caller buffers only through completion and publish atomically after validation and device synchronization. On failure or cancellation preserve output sentinels and the previous revision. Check RSS, workspace, retained cache and VRAM at T and 10T and after 100 rebinds and cancellations.

## Comparison matrix for owner review

Use one planner for resolved identities, demand, scheduling, validity and storage ownership. Freeze the logical identities and contract before choosing placement. For each source variant, contract and schedule, compare the same logical plan across routes. Record the source, plan, toolchain and artifact hashes, planned and observed region owners, and output consumers. Keep profiling runs separate. Verify identical permissions and results with profiling off and on. A sample may select a different guarded implementation.

| Route | Recursive request for key 7 | Report for key 7 | Evidence that distinguishes this route |
|---|---|---|---|
| PY | Python method | Python fee loop | Run in memory and from an isolated export without a compiled model extension |
| CY | Cython-compiled method | Cython-compiled fee loop | Map the generated method and loop to the extension. Disable the shared C++ evaluator and require the same outputs |
| PY-CPP | Python binding to C++ method | Python binding to C++ loop | Record the C++ method and loop entry counts and output writes |
| CY-CPP | Cython binding to C++ method | Cython binding to C++ loop | Load the very same C++ binary as PY-CPP. Change only the binding |
| CPP | Native keyed method | Native range loop | Independent native clients consume the same C++ arithmetic without Python |
| CUDA | Required device recursion and a separate host-driven batching control | Device fee loop with an explicit handoff to its consumer | Require device writes, synchronization and consumption. Disable device launch and require a diagnostic |

Run the three report schedules above on the arithmetic fixture. The table identifies the fee producer for the two scheduled paths. The ordinary-method control uses private keyed calls and retains the same report boundary. Compare PY with CY to isolate compilation of the method or loop. Compare PY-CPP with CY-CPP for binding overhead. Verify both bindings fail when the shared evaluator is deliberately unavailable. Count crossings, Python callbacks, conversions and GIL transitions separately from throughput. Record code generation, rebuild, cold import, first and warm call costs. A Cython wrapper around the C++ loop provides no evidence for a Cython-generated loop.

### Recursive GPU execution is a separate proof

Run both [CUDA strategies](ARCHITECTURE.md#73-recursive-c-execution-on-cuda) with the same F0 recursive artifact and selectable placement. A cold singleton must complete independently. Use a fresh session for each cold request. Dispatch each of `pv(0)`, inherited `fee(1)` and unrelated `audit(2)` for unseen key 7 through both ABI and CLI. With profiling off and on this adds 24 cold requests across the two strategies and two clients. For device-recursive PV require actual nested C++ device calls into dependent computations. For host batching require host continuations and device-produced values consumed by the caller. Capture root, depth, completed device coordinates, output identity, synchronization and consumption. Check leaf requests independently. Use an explicit device stack as a separately labeled depth experiment. Host scheduling alone cannot pass the device recursion check.

Repeat with reversed and duplicate keys, a changed growth input, a warm miss and a cache hit. Compare live, independent arithmetic and CPU C++ results. Exercise H=0, invalid keys, exhausted depth or workspace, cancellation and a disabled kernel. Return a diagnostic with unchanged sentinels and prior publication on failure. Deny tracing and overwrites on both paths. Warm the report cache and reject all three Cell calls at every report binding. Measure host continuations, device work, transfers, stack high-water mark, VRAM and first-result latency separately. Keep these execution probes outside the packaging count.

### Three source variants

Use Base key 0 and Derived key 7, each with opening 100, H=2 and g=0. Request the report in order [7, 0], then [0, 7]. Compute the independent geometric sum above with exact rational inputs for each receiver and compare with live modelx before any edits. Also request H=0, change growth to +1%, then restore the original input. Keep the arithmetic fixture separate from the fixed native demonstration.

| ID | Change from the arithmetic fixture | Python-hosted expectations for PY, CY, PY-CPP and CY-CPP | Python-free expectations for CPP and CUDA |
|---|---|---|---|
| F0 | None | Both contracts succeed, zero callbacks | Both contracts succeed |
| F1 | Add a declared external Python callback only to `audit(t)` at key 7. It adds 3 to the value | A cold recursive `audit(2)` returns 105 with one callback. The report is unchanged and calls it zero times | Reject recursive packaging. Report packaging succeeds without the callback dependency |
| F2 | Instead add the same callback to opening at key 7 before the fee calculation | Both contracts use opening 103 for key 7. Call once per cold key 7 projection before entering the arithmetic region. Key 0 is unchanged | Reject both builds even when the sample only exercises key 0 |

Declare the callback opaque and supply it as an importable runtime dependency only on Python hosts. For F2 bind a fresh session with the increment changed from 3 to 5, using the same prepared package. At g=0 require the independent opening-105 answer (PV ≈4.1874335162) in place of the opening-103 answer (PV ≈4.1076728778). This catches a sample value embedded in generated code. Also test an exception before publication. An unsupported hybrid path stays BLOCKED. Record its call chain instead of silently replacing the requested route with PY.

### Proposed effort and owned-code budget

The minimum fixture matrix has 6 routes × 3 variants × 2 contracts × 2 profiling settings = 72 preparation checks. Expect 60 successful configurations and 12 explicit packaging rejections. Use the forward loop feeding a private recursive consumer as the baseline report schedule. For the 12 successful F0 report configurations add ordinary methods and the reverse pass for 24 more execution checks. These counts exclude build reuse, additional deliveries, precision and width sweeps, boundary cases, mutation tests and full controls. They are planning counts, not results.

| Work package | Proposed engineering days | Proposed added owned physical lines |
|---|---:|---:|
| Shared resolution, contract checks and planning | 4–6 | 1,000 |
| Python, Cython and both bindings | 3–5 | 700 |
| C++ runtime, generated ABI and CUDA path | 5–8 | 1,200 |
| Device recursion, depth guard and placement evidence | 2–4 | 400 |
| Delivery integration and declarations | 2–3 | 300 |
| Independent fixture tests, negative checks and review | 3–5 | Separate tests and harness, 1,400 |

Allow **19–31 person-days** and **3,600 owned lines** plus the separate test allowance for the fixture. Assume one implementer per interface, existing native clients, available toolchains and one review cycle. These estimates exclude the full product adapters, complete campaign and remediation. Estimate those separately from the frozen affected rows before implementation. For each applicable combination reserve 20 A/A and two independent 20-pair series. Measure build and run costs in a pilot before projecting elapsed time. Count templates and adapters once, list generated and third-party totals separately, and explain any budget revision to the owner. No permanent second emitter is approved by this experiment.

## GPU startup experiment

Keep the historical benchmark intact. Repeat the M0 diagnostic on a separate generated path from process launch to consumed result. Measure driver and context setup, code generation and module loading, input preparation, allocation, transfers, calibration, warm-up, synchronized calculation, output handling and teardown without double counting. Report any remaining unassigned time. Separate the first uncached launch from later fresh processes.

Before choosing persistence, compare fresh processes with a prebuilt device binary, a validated fixed launch configuration and a single useful pass. Change one factor at a time. Charge all work to the appropriate clock and verify all outputs. Never remove required work from a qualification timer. If startup still matters for repeated requests, compare the best one-shot implementation with an optional reusable session, including first request, subsequent requests, idle VRAM, invalidation and close. A reusable program does not require a resident process.

## Development and review sequence

1. Freeze the affected subset, input order, expected outputs, negative cases, per-quantity tolerances and comparable clocks with an independent reviewer. Start with F0 in memory and after isolated export. Verify the loop handoff to the recursive consumer before adding routes.
2. Run the tiny access matrix and F1/F2 boundary tests as each route lands. Stop on an incorrect result, hidden access or missing execution evidence. Keep Cython-specific code to the fixture until the method, loop and binding comparisons justify more.
3. Follow the [development schedule](DEVELOPMENT.md#benchmark-schedule). Time only a specific performance question during development. Start with five exploratory pairs on the affected implementation. Run the full transferred scope at milestone review. Keep the full inventory for final qualification.
4. Reproduce the worst result independently and return to the owner. No rollout follows automatically.

## Full controls and decision

| Workload | Required evidence |
|---|---|
| MYGA | All full books in Fast Python including stock export, Fast recursive Direct with matched and end-of-book cleanup, Fast loop B/C/K1 including the large book, C++ CPU and C++ CUDA in FP64 and FP32. Include the separate PoC 7 route P FP64 base with 11,200 policies and 16 fields. Isolate binding, evaluator, shared plan and full adapter one change at a time |
| DIA | Check conditional demand and reuse of both `lives_if` series and `lives_if_last`. Compare 48,294 active values, count additional evaluations against the historical 56 and reproduce the padding error as a negative control |
| VA | Verify actual fund counts, masks, order, forward and reverse dependencies, schedule, memory and small cash-flow differences. Compare each loop control separately |
| DV01 | Check state phase, base and shocked PVs and each small difference independently. Separate narrow (14 PVs) and full (168 PVs and 1,710 outputs) source reports, Direct and pilot schedules. Distinguish 1 bp from 25 bp. Apply the approved 0.5% relative limit to the 35,000-policy FP32 GPU 1 bp DV01 total over all 12 time-zero keys. Retain strict component failures as diagnostics. Evaluate CS01 separately. Verify source adjustments, stable rewrites and CS01 accumulation before proposing a precision variant |

Keep one [PoC 7 base per product](gate/README.md#poc-7) at all four widths through M4. Include VA when its CPU path transfers and ULSG when its path transfers. Preserve the original three warm passes and their process wall. Add a separately identified one-report control on identical ordered inputs with complete consumption before comparing end-to-end latency. Require both clocks for Dynamic Direct too. No supplemental B/C adapter can stand in for the immutable serial build.

Follow [MILESTONES §§1–3](MILESTONES.md) for each affected row. Time preparation, export/import, one edit, rebinding, first and warm Cell calls and each report separately. Exclude rejected requests. Run direct serial and pinned 1/2/4/8 physical cores, then synchronized RTX 3070 FP64 and FP32 with actual launch evidence, boundary sizes, resident work and transfers. Reject device fallback. Report kernel and end-to-end pairs, memory and owned code against both anchors. Any required throughput loss over 10% blocks promotion. Return the worst independently reproduced result and remaining gaps for owner review before expanding M1.
