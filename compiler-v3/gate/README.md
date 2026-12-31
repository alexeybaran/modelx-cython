# Prototype evidence screen

Run from the handover root with Bash and Python 3.10+ (standard library). No metrics from actual hardware are bundled. The fixture only tests the checker.

```bash
python3 -B -m unittest discover -s gate
out=$(mktemp -d)
read -r I R < <(python3 -B gate/test_check.py --demo "$out/demo")
rc=0
python3 gate/check.py "$out/demo/synthetic_inventory.json" "$out/demo/synthetic_registry.json" \
  "$out/demo/synthetic_run.json" --inventory-sha256 "$I" --registry-sha256 "$R" \
  > "$out/result.json" || rc=$?
test "$rc" = 3
```

For a real campaign, use `python3 gate/check.py inventory.json registry.json evidence.json --inventory-sha256 "$I" --registry-sha256 "$R"` with externally frozen pins. Never relabel demo rows, use them as a reference, or derive the pins from submitted run data.

## Two independent inputs

1. Before development, enumerate the full workloads for each preserved prototype in `inventory.json`. Reconcile the inventory against independent source manifests and the coverage verifier. Pin its exact bytes with SHA-256 outside the campaign directory. The screen cannot discover a workload missing from this original inventory.
2. Before timing, freeze the stage-specific `registry.json` and its SHA-256 separately. The registry must cover exactly the inventory IDs. Keep the original targets frozen across milestones. Preserve separate measurements against the previous accepted build even when both references point to the same binary.

| File | Required JSON shape |
|---|---|
| Inventory | `{"kind":"measured","cases":{"CASE_ID":{"control":"fast_loop","precision":"fp64","unit":"policies","n":1000,"work":"…","target":"…"}}}` |
| Registry | `{"host":"…","cases":{"CASE_ID":{"previous":"…","candidate":"…"}}}` |
| Evidence | `{"kind":"measured","inventory_sha256":"…","registry_sha256":"…","code":{"previous":200,"added":20,"removed":30,"candidate":190},"pairs":[…]}` |

These snippets illustrate the shape only. Each ellipsis in a digest position denotes 64 lowercase hexadecimal characters. A case ID and unit are nonempty strings without outer whitespace. Use a unique ID per prototype, product, workload, precision and unit combination. Within each case, the unit and positive integer count `n` must remain fixed. Never divide sums across cases or substitute a different timing scope.

| Required control ID | Precision | p | A/A pairs per case | Comparison pairs per case |
|---|---|---|---:|---:|
| `fast_python` | fp64 | 1, 2, 4, 8 | 80 | 160 |
| `fast_recursive` | fp64 | 1, 2, 4, 8 | 80 | 160 |
| `fast_loop` | fp64 | 1, 2, 4, 8 | 80 | 160 |
| `cpp_cpu` | fp64 | 1, 2, 4, 8 | 80 | 160 |
| `cpp_cpu` | fp32 | 1, 2, 4, 8 | 80 | 160 |
| `cpp_gpu` | fp64 | 1 host submitter | 20 | 40 |
| `cpp_gpu` | fp32 | 1 host submitter | 20 | 40 |

All seven rows are mandatory. Run the complete corpus registered under each, including all designated models and workloads in both C++ CPU and GPU precisions. The synthetic minimum of seven cases exercises the matrix shape with 440 A/A pairs, 880 comparison pairs and 132 timer series. Missing hardware, baselines or cases block full qualification. Never compare throughputs in different units, even if their values happen to be close.

* `work` identifies the immutable workload contract including inputs, unit, count, independent oracle, formula and output contract, active domains, tolerances, requested coverage, reset policy, repetitions and timer boundaries.
* `host` identifies a fixed hardware, runtime, toolchain and measurement policy manifest. Include CPU topology, quota, affinity, GPU, driver, clocks, thermal and power policy. On the target laptop pin up to eight physical cores, one logical CPU per core. The 16 SMT contexts do not constitute 16 physical cores.
* `target`, `previous` and `candidate` identify build manifests. The candidate must differ from both references. Keep each prototype's full implementation and build parameters independently verifiable.
* `code` counts nonnegative physical lines of owned code across the stage. Include templates, adapters and required configuration. Count a changed line as a removal plus an addition. Attach component diffs, tests and generated-code totals separately.

## Interface checks before timing

Include the execution contract and its schema in `work`. Compare equivalent calls.
For recursive execution, verify access to every resolved Cell signature and include
previously unseen keys. For loop-enabled execution, freeze the selected reports and
test rejected requests for other Cells, even after a report cached those values.
Only live modelx exposes `precs` and `succs` tracing or permits Cell value overwrites.
Verify this boundary on the actual artifact, including its native symbols and host
bindings. A manifest alone cannot demonstrate it. Preserve these functional receipts
alongside the numerical oracle. Do not count rejected calls as throughput.

## Paired evidence

Use sequential fresh runs with nested pools disabled. Count a computing caller within p. Use sufficient independent work to exercise all p workers. First run A/A on the identical target binary. If unstable, diagnose the host before interpreting comparisons. Run twenty pairs per case, reference and worker count, with a predeclared shuffled order, ten each way. Every side records two nested timers. Five-pair pilots help local diagnosis only.

| JSON location | Fields |
|---|---|
| Pair | `case` is a registered ID. `ref` is `aa`, `target` or `previous`. `p` follows the table. `i` is unique from 1 through 20 within the series. `order` is `AB` or `BA`. `A` and `B` contain side records |
| Side | `host`, `build`, `work`, `control`, `precision`, `unit` and `n` match the pinned manifests. A is the chosen reference and B the candidate regardless of order. For A/A both use target |
| Side | `processes` equals 1. `worker_cpu_s` lists positive end-to-end CPU seconds for exactly p compute workers or one GPU submitter. `kernel` and `end_to_end` are finite positive wall seconds for identical work. End-to-end includes the kernel. Both GPU timers must wait for the relevant device work to finish and declare `device_complete: true` on the side record |
| Side | `receipt` is a unique digest of a per-run receipt covering run identity, workload, build, thread use, verified outputs and consumption. `correct` and `consumed` must both be JSON true |

Use independent numerical oracles at the approved tolerances for each precision. Check finite values, keys, events, masks, decisions and mandatory execution paths. Archive manifests, receipts and raw outputs. Inspect their contents and the original measurement process separately. The checker validates declarations and digest relationships. It cannot authenticate a benchmark, establish the completeness of the source inventory or detect a false declaration.

## Decision

Evaluate each case, timer, worker count and reference separately. Define throughput as n divided by median seconds. The primary performance criterion is a candidate/reference throughput ratio S of at least 0.90. The corresponding upper limit for the median paired time ratio is 1/0.90 (about 1.111111). Exactly 90% of reference throughput passes this criterion. At 89% it fails, and at 90.5% it passes. A single breach fails the screen. No average or gain elsewhere offsets it.

A/A requires median paired B/A time m in [0.98, 1.02] and 15th smallest ratio U ≤ 1.05. Unstable A/A invalidates conclusions even when other results look satisfactory. For comparisons, U > 1/0.90 alone holds the result for a fresh full series. Review relative CPU scaling m₁/mₚ < 0.95. Track every loss immediately, including stable losses within the limits. Scaling and small-loss warnings alone do not block this numerical screen.

Measured exits are 0 for SCREEN_PASS, 1 for HOLD or FAIL, 2 for invalid evidence or invocation. A valid synthetic campaign always returns 3 and status SYNTHETIC, with diagnostic arithmetic in `numerical_screen`. No output grants release approval. Corpus completeness, hardware, stronger per-workload requirements, memory, size and actual feature retention require independent review.

## PoC 7

Measured inventories must include the three base route P cases from lifelib revision `04ed423a047a0e8154727513223024a58da04fbe`. Pin the full source, preparation, schedule, generator, executable, driver and validated ordered inputs independently. Check the pinned work manifest and oracle before using the paired checker. The checker only validates declarations and receipt identities.

Use `cpp_cpu/poc7/P/{model}/{variant}/fp64/policies/{n}` with fields `revision`, `route` equal to `P`, and integer `outputs`. Every case has its own work hash and requires both clocks at each CPU width under the existing rules.

| Model | Base | Policies | Outputs |
|---|---|---:|---:|
| myga | myga-base | 11200 | 16 |
| va | base-2 | 6647 | 20 |
| ulsg | ulsg-base | 9000 | 15 |

## Exact edit preflight

From `compiler-v3`, run `python -B -m unittest discover -s gate -p test_edit.py`
to replay the diagnostic and its synthetic failures. The private edit runner imports
`gate.edit`. Call `validate_edit_preflight(receipt)` after consuming policy 14's
`expenses(15)` and `expenses(14)` and before starting the ordered batch. Keep the
artifact identities, recorded request details and monotonic events with the receipt.

Use `validate_edit_results(receipt, rows, expected_rows, warm_rows, prior_rows)` inside
the independent-check interval and `validate_edit_receipt(...)` for complete replay.
Each row is `(idx, point_id, t, expenses)` in receiver and month order. Supply the actual
cold and warm outputs and separately pinned independent ledgers for the edited and prior
formulas. The replay checks all 6,063 ordered rows against the SEC FP64 profile and derives
the elapsed intervals from named events. Keep source, books, raw outputs and receipts in
the controlled evidence store. Verify their file identities and the recorded execution
there. This preflight is diagnostic. Apply the separate comparison gate for promotion.
