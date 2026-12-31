> Historical record. The [current status](../STATUS.md) and [architecture](../ARCHITECTURE.md) supersede earlier recommendations.

# Original M0 assignment

Open the public project in Codex with the working directory set to `compiler-v3`. Make a separate authorised reference checkout available locally. Set `MX_REFERENCES` to the absolute directory containing its `restore.sh`. Paste the block below.

```text
Act as integration lead for a clean production redesign of the modelx compiler.
Read AGENTS.md, README.md, ARCHITECTURE.md, MILESTONES.md and DEVELOPMENT.md here.
Use the local machine. Keep all references, raw data and timings outside the public checkout.
Read the private README.md under MX_REFERENCES. If unset, look for an authorised sibling
checkout containing compiler-v3/restore.sh, trees.json and coverage.py. Never guess a baseline.

Use English for everything destined for GitHub, including code, comments, documentation,
commits, review threads, evidence, generated files and archive contents.
Keep the execution contracts distinct throughout preparation, export and deployment.
Recursive execution must answer any valid Cell query, including an unseen key and a Cell
outside every report. Loop-enabled execution exposes only preselected reports. Internal
recursion, cached intermediates and fallback must never expand that interface. Only live
modelx supports tracing precs/succs or overwriting Cell values. Compiler sample profiling
cannot confer those capabilities. Test allowed and forbidden operations on each target.

For a new reference environment, reproduce M0 using the following procedure. For the current approved scope see STATUS.md. Work through all independent tasks, then return one evidence-backed checkpoint.
1. Record the actual OS, CPU topology and affinity, GIL, compilers, CUDA, VRAM, power and
   thermal controls. Reserve 1/2/4/8 distinct physical cores. Use a single measurement queue.
2. Restore and validate the private package and full immutable checkouts, models, build
   tools, providers, schedules, drivers and input rows. Verify all required source hashes.
   Run the public and private test suites. Create STATUS.md and the transfer matrix from
   the prior decisions, measurements and architecture, with one owner and one test per claim.
3. Preserve the 249 historical IDs and verify the 238 active cases per MILESTONES.md. Register all additional mandatory
   scenarios. Find and verify the exact recursive Direct harness, expanded ordered books
   and raw receipts. If missing, document the search, prepare a separately named,
   independently checked full reconstruction and request an explicit baseline decision.
   Keep the historical 35k FP32 discrepancies and verify the approved time-zero DV01 aggregate per MILESTONES.md.
   Preserve all original controls. Keep unresolved rows BLOCKED.
4. Build repeatable adapters and collect independent numerical oracles, full receipts,
   cold preparation, edit-to-result latency, memory and paired kernel and end-to-end timers.
   Run A/A first. Estimate full cost from a pilot and queue resumable measurements on
   the laptop. Never invent measurements, mix clocks or relabel pilots. Pin the complete
   reference builds, work definitions, host and precision-specific tolerances for review.
   Use the independent coverage verifier before the paired checker. During M0 there is
   no new compiler yet. Do not fabricate a candidate or claim a comparison has passed.
5. Run the native delivery tests and draft the smallest M1 experiment spanning in-memory
   Python, standalone export, recursive consumer, shared partial loop, generated C++ ABI,
   CLI, dashboard and real CUDA, plus full MYGA, DIA, VA and DV01 checks per plan.
   Do not copy a prototype into the product or implement a broad framework in M0.

Use independent readers for semantics and measurement integrity. One writer per interface.
Use the concurrency limits in MILESTONES.md §2 for the single measurement queue.
Allow two single-core series alongside builds or four by themselves.
Keep four- and eight-worker runs on a quiet machine. Reproduce failures before changing the design.
At each checkpoint report what runs, commands, missing inputs, actual numbers
for 1/2/4/8 and GPU by precision, deltas vs both anchors where applicable, memory,
owned code added/removed and the next decision. Keep provisional results visibly separate.
Stop for owner review of M0 and later M1 before broad rollout. Do not push, merge, change
thresholds or release without permission. A single loss of throughput greater than 10%
in any required case, precision, width or timer blocks promotion. No averaging across cases.
```
