# M1 architectural experiment

Follow the [current M1 plan](../M1_PLAN.md) and [startup instructions](../START_CODEX.md). The experiments here provide separate evidence. Keep the [public status](../STATUS.md) and private work records current.

## Native ISL handoff

Use [isl_cpp.py](isl_cpp.py) for the current C++ integration. The existing ISL planner resolves the report and specializes its calls. The native handoff checks the two execution plans against that request, binds one typed input layout and passes the scheduled operations to the existing C++ generator. A new input location is a runtime argument. Keep the previous product-bound drivers only for historical reproduction.

Use [isl_workers.py](isl_workers.py) for the Python bindings to the generated Cython workers. Bind either `Queries` or `Reports` to an image of the expected program and a runtime directory. Use `query(name, item, month)` for a single value, `batch(requests, workers=4)` for an ordered query batch or `reports(workers=4)` on the separate report binding. Both bulk calls default to one worker. The shared native reader supplies typed columns. The same range dispatcher serves C++ and Cython. Only the selected report and its declared item sum can be published from the report image.

Run `python -B -m unittest m1.test_isl_cpp m1.test_isl_workers` from `compiler-v3` for the public layout and binding tests. The complete build requires the authorized private planner, generator and control packages. Follow `integration/experiments/m1/isl_cpp/README.md` in the private toolkit. The experiment covers flat, zero-origin, zero-delay reports and declared scalar time queries. Additional ISL features need separate evidence before use.

## Shared loop decisions

[isl_rows.py](isl_rows.py) binds the verified planner's fast schedule, checked replay, ordered reductions, fixed helper call sites and dense operations to one resolved input. Construct the fast schedule after resolving prefetch. Resolve the checked schedule separately. Verify the receipt against its original pin before using it. Bind the selected sites to the exact loops and check every helper use, including multiple sites in the same group. A stale, incomplete or unsupported selection must stop generation.

Both emitters must preserve scalar seed keys, operand order, history writes and fault behavior. Keep conditional and position-dependent work scalar unless the planner proves the transformation. The private integration supplies the pinned planner and target renderers. The public flat-report command retains its existing scope. Run `python -B -m unittest m1.test_isl_rows m1.test_isl_cpp m1.test_isl_workers` from `compiler-v3` for the portable contract checks. Follow the private toolkit's `integration/experiments/m1/loop_decisions/README.md` for the integration tests.

### C++ and Cython replay experiment

The private toolkit's `integration/experiments/m1/loop_replay/README.md` describes the follow-up comparison. Prepare the helper sites, power slots and evaluation policy once. Specialize the fast and checked paths from that input. The simple monthly loop is eligible only when its phase order, active bounds, history writes and report bindings match the verified schedule. Use the structured schedule for delayed phases and dense rows.

The fast path checks status before publishing a month. On a failed tick, recompute that policy from its initial state with the checked schedule. Suppress the prefix already accumulated. Reject a demanded error without publishing partial output. Successful replay returns only the requested report. Test both outcomes with separate instrumented builds. Never time those builds.

Use `row_decisions(receipt, checked)` after verifying the receipt in both renderers. Checked execution can reuse a planner-proved positive-zero tail on an identical schedule with no speculative phases, prefetch or folds. Clear values and their fault flags together, including any history storage. A failed bound probe must leave the scalar operation able to run with its original status. Keep recurrences scalar during replay. Verify the same sites on each target and compare outputs on both normal and forced retries. The private toolkit's `loop_replay/checked_cython` adapter exercises the pinned Cython emitter.

Compare the two schedule groups separately at each width and on each clock. Keep the previous native worker as a regression control alongside ISL. A faster result elsewhere cannot cancel a loss. This study covers the native loop renderer with the existing input binder. It does not qualify a standalone host or change recursive admission.

## Financial experiment

1. Use [program.py](program.py) to inventory a live model and resolve explicit numeric roots, helpers, axes and external inputs. Each call keeps its receiver, argument expressions and active branch. Binding checks the program identity. Supply the rows for each policy in order.
2. [numeric.py](numeric.py) lowers the same program for dense C++ queries or a prepared report. [portable.py](portable.py) emits restricted Python and Cython versions. The general modelx Python export is a separate unrestricted control. A compiled artifact exposes only the declared roots and valid keys or only the selected reports. Solver use ends at preparation.
3. [results.py](results.py) packs a typed book and loads the [C ABI](results.h). Request one or several reports. Keep the returned columns and rebind a compatible book without rebuilding. A rejected binding blocks new requests until a valid book is bound. See [clients](clients/README.md) for the C++ CLI and local dashboard.

The first MYGA experiment calculates expenses and net cash flow. Its lower-level inputs still come from live preparation. Account for that work separately. These checks cover the selected arithmetic. Whole-model generation, recursive history, scaling and CUDA execution require their own evidence.

### Supplying financial inputs

Resolve the declared roots together. Each entry in a Cell's `occurrences` records one use of a producer, including the defining scope, actual arguments, guard and position in evaluation order. Two calls to the same producer can require different values. Keep the program identity with every bound row. A change to an input value can preserve the program identity, so the identity alone cannot validate a book or selector.

- For the Python and Cython experiment, `prepare_binding(program)` returns a row binder. Pass a receiver and its axis keys. The row supplies scalar references and a lazy input reader. Keep the receiver and its inputs unchanged over the binding lifetime. Rebind after edits, including changes inside mutable objects. Only the live model can overwrite a Cell or trace dependencies.
- For native C++, supply materialized columns to `numeric.pack` in contiguous month order, starting at zero. Key `values` by producer symbol. For a column with a second integer argument, also provide its fixed value in `input_keys` under that symbol for every row. The selected calculation checks the actual selector before reading. A missing or changing tag is invalid. Materializing the table is separate from running the calculation.
- A compiled dependency still needs a proved same-coordinate read. A finite boundary input can be indexed at a different checked coordinate. Neither case adds a public root or report. See [the executable examples](test_occurrences.py) for both contracts, opposite fault orders and recovery.

## Native Windows reproduction

Use x64 Visual Studio Developer PowerShell from `compiler-v3` with Python 3.12, the pinned modelx revision in [upstream.py](../upstream.py), Cython 3.3.2, setuptools, islpy 2026.2.2 and Node 22. The ISL tests require a compatible solver build. Keep temporary and generated files outside the checkout. The optional live test accepts `M1_MYGA_SOURCE` pointing to the stock model directory or uses a sibling lifelib checkout.

```powershell
$out = (New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid()))).FullName
$env:MX_PORTABLE_CYTHON = '1'
python -B -m unittest discover -s gate
python -B -m unittest discover -s m1 -t .
python -B -m m1.cy_build "$out/extensions"
python -B -m m1.cy_test "$out/extensions" --bindings
& ./native/check.ps1 "$out/native"
```

## Scalar fixture

The scalar fixture accepts the lambda subset in [planner.py](planner.py) with declared domains and receiver-specific Cells. Recursive preparation needs neither report metadata nor a sample. A report requires a root and a selected region.

Preparation resolves each formula once into scalar operations and derives guarded reads in expression order. Recursive bindings retain successful results per receiver and key. Rebinding starts a new snapshot. Reports create private workspaces per request. The Python evaluator keeps expression depth off the Cell stack. The single-input native host boundary requires uniform opening callbacks or a result callback on an independent root. Preparation rejects mixed, nested and repeated sites that would change meaning at this boundary.

For scheduled reports, demand checks start at the root and reject unused coordinates, including disconnected cycles. Set `model.spec["report"]["engine"] = "isl"` before preparation to derive phase order, delays and history with [affine.py](affine.py). The scalar executor admits zero-delay forward plans only. Its default graph route preserves the declared evaluation order and checks scheduled reads. No execution route imports the solver. The general affine solver accepts explicit producer offsets. A caller supplying indirect accesses must prove those offsets and preserve guarded demand separately. An affine order alone cannot justify unconditional work.

## Linux CI reproduction

Use a disposable Linux Python environment with modelx, Cython and setuptools, plus GCC with OpenMP, Node 22 and binutils. The functional workflow pins its source version. Keep generated files in a new directory outside the checkout. Save the displayed directory for later inspection.

```bash
out=$(mktemp -d)
echo "$out"
python -m pip install islpy==2026.2.2
python -B -m unittest discover -s m1 -t .
python -B -m m1.cy_build "$out/extensions"
python -B -m m1.cy_test "$out/extensions" --bindings
python -B -m m1 python recursive "$out/keyed" --profile
python -B -m m1 python report "$out/reports" --schedule forward
python -B -m m1 cpp report "$out/fixed"
bash "$out/fixed/check.sh" "$out/fixed/build"
node native/web/check.mjs "$out/fixed/build/dashboard"
node native/check-access.mjs "$out/fixed/build"
bash "$out/fixed/static-check.sh"
python -B -m m1 cpp-batch report "$out/batch"
g++ -std=c++17 -fPIC -shared -fvisibility=hidden -O2 -ffp-contract=off "$out/batch/generated.cpp" -o "$out/batch/report.so"
python -B -m m1 cpp recursive "$out/recursive"
g++ -std=c++17 -O2 -ffp-contract=off "$out/recursive/"*.cpp -o "$out/recursive/query"
"$out/recursive/query" Derived 7 100 2 0 audit 2
```

With Playwright and its Chromium runtime in a separate test environment, run `python -B m1/browser_check.py "$out/fixed/build/dashboard"`. It opens two headless browser contexts and delays an old HTTP response. Port 8080 must be available locally.

For an SM 8.6 CUDA host, expose the NVRTC shared library via `MX_CUDA_NVRTC` and the CUDA driver library directory via `MX_CUDA_DRIVER_DIR`. Put required runtime libraries on the loader path. The standalone client needs the driver and its embedded device code. Build-time NVRTC is unnecessary on the delivery host.

```bash
python -B -m m1.cuda_check "$out/device-checks"
python -B -m m1 cuda recursive "$out/device"
"$out/device/mx_cuda" --evidence device pv 0 Derived 7 100 2 0
"$out/device/mx_cuda" --evidence host pv 0 Derived 7 100 2 0
python -B -m m1 cuda report "$out/device-reports"
"$out/device-reports/mx_cuda" device fee_pv Derived 7 100 2 0
```

## Use the shared plan

```python
from m1.fixture import make
from m1.planner import prepare
from m1.runtime import bind

model = make("F0")
try:
    recursive = prepare(model, "recursive", profile=True)
    selected = prepare(model, "report", schedule="forward")
finally:
    model.close()

rows = {("Base", 0): (100, 2), ("Derived", 7): (100, 2)}
assert bind(recursive, rows).cell("Derived", 7, "audit", 2) == 102
values = bind(selected, rows).report("fee_pv", [("Derived", 7), ("Base", 0)])
```

For an isolated package use `m1.hosted.package(plan, destination, route, extensions=path, evaluator=library)`. Routes are PY, CY, PY-CPP and CY-CPP. CY requires the extension output directory and a compatible CPython ABI. Generate the identical library for both native bindings using `m1.hosted.evaluator(plan, path_to_so)`. Supply a callable at bind time for reachable Python callbacks. Native standalone builds reject them at preparation. Plans and executable artifacts are trusted local inputs. Content hashes check identity and do not authenticate a publisher.

## Execution decisions

- Bound rows use exact receiver and key membership. A key may be absent from the sample and still be valid. Native keyed clients supply their own rows. The fixed ABI uses the declared first receiver for compatibility with the original C client. The separate batch ABI accepts mixed named rows.
- An ordinary report evaluates private methods. The forward schedule hands a series to a recursive consumer. Reverse schedules evaluate the consumer in descending order. Only the preselected report is public in all three cases.
- For forward and reverse C++ reports, the planner checks the scalar guard classes and read offsets before eliminating readiness tags. A producer can use one scalar if no consumer needs a value after overwrite. Keep the checked implementation when the proof fails. For a terminal root that reads no Cells at zero horizon the planner can omit the empty producer stage. The fixed ABI gives each worker its own scratch space. Reuse is limited to proven dense schedules. Other schedules clear validity and storage between rows. More general guards, offsets or domains require renewed proof.
- Device recursion, host-directed batching and the explicit device stack are separate experiments. Never substitute a CPU answer for a device result. Separate fresh launches, warm misses and cache hits when recording latency.
