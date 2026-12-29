# First local Codex assignment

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

Start M0 now. Work through all independent tasks, then return one evidence-backed checkpoint.
1. Record the actual OS, CPU topology and affinity, GIL, compilers, CUDA, VRAM, power and
   thermal controls. Reserve 1/2/4/8 distinct physical cores. Use a single measurement queue.
2. Restore and validate the private package and full immutable checkouts, models, build
   tools, providers, schedules, drivers and input rows. Verify all required source hashes.
   Run the public and private test suites. Create STATUS.md and the transfer matrix from
   the prior decisions, measurements and architecture, with one owner and one test per claim.
3. Materialize the minimum inventory of 249 cases. Register all additional mandatory
   scenarios. Find and verify the exact recursive Direct harness, expanded ordered books
   and raw receipts. If missing, document the search, prepare a separately named,
   independently checked full reconstruction and request an explicit baseline decision.
   Reproduce the 35k DV01 FP32 failure and investigate a numerically valid repair.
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
Run no other heavy work during timing. Reproduce failures before changing the design.
At each checkpoint report what runs, commands, missing inputs, actual numbers
for 1/2/4/8 and GPU by precision, deltas vs both anchors where applicable, memory,
owned code added/removed and the next decision. Keep provisional results visibly separate.
Stop for owner review of M0 and later M1 before broad rollout. Do not push, merge, change
thresholds or release without permission. A single loss of throughput greater than 10%
in any required case, precision, width or timer blocks promotion. No averaging across cases.
```

