# Development workflow

## 1. Where to work

Use local Codex for development with access to the source tree, build tools, timers and RTX 3070. Keep project state in Git and reproducible runs. Use Chat to resolve disputed questions from a short evidence package, obtain an outside architecture review or compare alternatives. Record decisions in the repository before acting on them. For an independent review, give the reviewer the contract, facts and alternatives without disclosing the proposed verdict. Keep private models and measurements within their authorized environment. Write all GitHub content in English.

Appoint one integration lead. The lead selects the smallest testable transfer and runs the session to a checkpoint. Start each new session from repository state. For longer efforts use one working branch per milestone with short, isolated changes. Review a specific commit or a sealed working-tree manifest, including untracked owned files. Repeat affected checks after fixes.

The integration lead owns the [execution contracts](ARCHITECTURE.md) and [current M1 decisions](M1_COMPLETION.md). Live modelx and ordinary exported Python answer any valid Cell query. Only live modelx allows dependency tracing and Cell overwrites. Compiled queries are limited to the declared dense domain. Every loop-enabled package exposes only its selected reports, including when implemented entirely in Python.

### Repository ownership

Keep live evaluation and export in **modelx**. Keep the planner, compiler, generated runtime templates and compiler tests in **modelx-cython**. Use **lifelib** for authored products, the `devnotes/compiler-models` register and reviewed model variants. Use the private **benchmark toolkit** for the integration lock, workload selection, original controls, adapters, oracles, verification and campaign records.

Before changing a model, look up its source and execution mode in the lifelib register. Verify the four checkouts using the toolkit integration check. A newer upstream checkout starts a new validation record. Do not attach an older measurement to it. The [upstream suite pins](upstream.py) fix the functional controls independently of the working compiler changes.

## 2. Models and agents

These recommendations assume the named models are available in the local installation. Record actual model and effort settings in the run log. Evaluate the choices on comparable tasks using time to acceptance, review cycles and defects. Verify quality independently of the effort setting.

| Role | Initial choice | Assignment and expected result |
|---|---|---|
| Main session and integration lead | Astra 6.3 High | Work from the milestone and contracts. Deliver a reviewable diff, verifiable decision and report to the owner |
| Architecture boundaries and design decisions | Astra 6.3 High | Present two competing hypotheses, an experiment to distinguish them, the cost of change and rollback criteria |
| Local implementation | Sol 6.2 High | Own one module or adapter. Deliver an independent test and changes in size and runtime |
| Source search, test scaffolding, formatting or a straightforward reproducible failure | Sol 6.2 High | Provide verifiable paths and commands with a minimal change or findings |
| Independent semantic, numerical and resource review | Fresh Astra 6.3 Medium session | Provide a counterexample or tested hypothesis, risk assessment and remaining gaps |
| Performance investigation | Sol 6.2 High for collection, Astra 6.3 Medium for review | Preserve the agreed protocol, raw pairs, cost breakdown and independent reproduction |

If only one model is available, preserve reviewer independence through a separate context, a different method of computing expected results and separate permissions to modify tests. Check client capabilities using the [model descriptions](https://developers.openai.com/api/docs/models), [subagent documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents) and [AGENTS.md guidance](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

**Prescribe responsibilities.** Let the integration lead choose the number of agents for routine edits. For a complex transfer, start with two independent readers and one writer. One reader reconstructs behavior from the original. The other looks for gaps in the tests and hidden work. The writer edits one assigned tree. Give shared structures, formulas and ABI a single owner at a time. Assign explicit files, constraints and completion criteria. Parallel writers may use separate worktrees for disjoint contracts. Coordinate measurements through one queue under the [concurrency rules](MILESTONES.md#2-single-machine-protocol). Avoid recursive chains of agents.

## 3. Checkpoints and owner involvement

### Keeping work on the approved path

At each gate keep the existing milestone record and a private execution ledger. Issue a bounded assignment only for a frozen row. Identify the exact user request and its first consumed result. Name the strongest working control, the one change, independent expectation, negative test, dependencies, budget, rollback, clocks, writer and reviewers. Record the first failure, disposition and next action on that row. Carry unresolved work forward by ID. A reference run, fixture or private diagnostic cannot stand in for generated delivery.

Use the following decisions at every handoff.

1. A fresh architecture reviewer tests whether the proposed experiment can disprove the claim. A separate measurement reader verifies common work and the inventory. If either finds a missing criterion, revise the record before coding.
2. The writer runs a real positive example and a deliberate failure. The integration lead verifies the loaded artifact against all inputs, including private adapters and untracked files. Reopen any affected row after its dependencies change.
3. A single timing operator collects the earliest matched comparison. Both executable identities and clock boundaries must be present. A noisy first pair triggers the recovery procedure in the [current plan](M1_COMPLETION.md#measurement-and-cost). A reference-only observation never proves a candidate speedup or slowdown.
4. The independent readers sign the same sealed revision against the original goal and each criterion. Keep separate verdicts for functionality, integration and performance. Record missing or unattempted comparisons explicitly. Block expansion until all mandatory predecessors pass.
5. A departure records original criterion, new evidence, proposed change, affected rows, cost and decision maker. The lead can repair an implementation within contract. Only the owner may change scope, anchors, tolerance, performance gates, interfaces outside the agreed contract or budget. Put unrelated ideas in the backlog.

For revision 6 cap active implementation at the dense, PoC 7 and K1 transfers through Gate 1. Independent oracles, tests, measurement preparation and review may proceed in parallel. Stop at owner review before M2.

### Keep a working financial path throughout integration

Start each transfer with a runnable financial workload on its strongest verified implementation. Preserve it in the reference environment and keep product code independent. Use small fixtures to isolate faults. The integration result must show what happened to the actual workload.

Before implementation the lead writes a goal, acceptance criteria and an execution plan for **every step**, including controls and repairs. Name the measurable outcome in the goal. Give each criterion an ID, a pass condition, an independent source of truth and the applicable precision or performance limit. The plan names the owner, inputs, dependencies, commands, resource budget, evidence location and rollback point. Agree the criteria before seeing results. Use the [M1 decision table](M1_COMPLETION.md#goals-and-acceptance-criteria) as an example.

| Working path | One change | What stays fixed | First positive test | Proof of execution | Keep or revert |
|---|---|---|---|---|---|
| Record revision, input, book, build, worker and result. | Name the part being replaced and its successor. | Identify the unchanged binding, work, output order, ownership and clocks. | Predict one changed amount or key. Exercise the full report or an unseen query. | Identify an observable call, loaded artifact or stage cost that changes when the new part is disabled. | State the numerical profile, performance and memory requirements, owner and last working revision. |

1. Reproduce the original and establish noise. Confirm who owns every copy, allocation, wait, reduction and transfer, including preparation and consumption.
2. Challenge the comparison before building. The reviewer identifies the strongest omitted prototype and a result that would disprove the proposed mechanism. Reject a comparison that changes several independent costs, omits the primary output or compares two names for the same execution.
3. Integrate one change and run the positive path first. Compare ordered results within the approved precision and verify the work actually performed. If two implementations produce and invoke an identical executable, record retained execution. Measure preparation or dispatch separately if those changed. Identical binaries are never a numerical requirement.
4. Stop a losing path and preserve its evidence. Resume from the last working integration. Identify where the time or memory was lost before adding another change. A slower attempt cannot reset the anchor.
5. Once the primary path works, run relevant adverse checks and additional targets against that same change. Keep unrelated robustness work separate. Known wrong results, incorrect access and invalid measurements still block the affected claim.

### Independent assessment of each delivery

The reviewer starts from the goal and frozen criteria. First ask whether satisfying them would actually achieve that goal. If an important outcome is missing, identify the counterexample and return the plan for revision. Preserve the old version and state which evidence needs repeating. At delivery, reproduce the decisive observation independently and record one row per criterion.

Freeze derived tables with the source, including code counts, clock summaries and case classifications. Review the sealed copies. Recompute the totals from their component rows, require the categories to cover every selected ID exactly once, and check at least one measurement against its raw receipt. A newer summary cannot describe an older snapshot.

| Step and criterion | Expected outcome and limit | Observed outcome and evidence | Independent check | Verdict and consequence |
|---|---|---|---|---|
| Use the original IDs. | Identify the measurable condition. | Link the immutable input, actual run and consumed result. | Give the replay command or independent calculation. | Record PASS, FAIL, BLOCKED or NOT RUN. Name the missing proof, owner and next action where applicable. |

Conclude separately whether the **step goal** was achieved and whether the next step can start. PASS requires every applicable criterion and a demonstrated goal. Missing inputs or unresolved dependencies are BLOCKED. An unattempted check is NOT RUN. A successful investigation does not turn a failed test into a pass. The writer cannot approve their own delivery.

Lead each checkpoint with the working path, the change, the financial outcome and the decision. Apply all per-row gates independently against both required anchors.

### Operating procedure for each milestone

The integration lead owns delivery through review, including failed experiments, repairs, retests and evidence. The owner sets direction and reserved decisions. A result can be complete and unfavorable. A plan, a successful proxy, an agent's assertion or a partial benchmark is never the exit result.

1. **Plan backwards from the exit.** Reconcile the [stage obligations](MILESTONES.md#stage-coverage-and-cost) with the [register](TRANSFER.md), inherited failures and [prototype map](PROTOTYPES.md). Write a dated, versioned plan using the record below before production changes. Include a runnable example, the strongest alternative from each relevant prototype, the first cheap observation that would change direction and the full comparison proving the claim. Identify dependencies, writers, parallel work, budget, rollback and decision rights.
2. **Challenge before building.** Give a fresh architecture reader the problem, sources, constraints and proposed interfaces. Ask which stronger mechanism was overlooked, which design duplicates work, and what experiment could overturn the choice. Separately have a fresh verification reader derive the expected coverage, oracles, thresholds and work boundaries without the implementer's selection or expected verdict. Compare manifests by ID. Reconcile discrepancies, reserve a blind change to the model and one failure injection, record objections, revise and freeze the plan. Unresolved material challenges block dependent work.
3. **Execute independently through completion.** Once a milestone is authorized, assign one writer per interface. Give each the frozen task, source anchors, allowable files, preconditions, tests and required return evidence. Start eligible work concurrently. The lead integrates in dependency order, verifies each return locally and completes unfinished assignments. Reproduce failures on the original inputs before repair. Run unit and negative tests, real integration, package checks, functional CI, independent coverage and the complete required measurements. Do not return for routine choices between steps. Give progress updates without turning them into approval requests.
4. **Persist and resume.** Maintain a private ledger keyed by milestone revision, obligation, variant, phase and immutable run identity. Save command, environment, exit code, reason, receipts and next action after each job. Resume only matching work. After a change invalidate every dependent result, recheck unchanged artifact identities and repeat affected tests. Never splice arms across different builds. An interrupted job stays pending. Isolate external blockers, finish other authorized work and state the exact evidence needed to resume.
5. **Review the exact result independently.** Freeze the source tree including untracked owned files, binary and data hashes, manifests, failed runs and raw receipts. Give new readers facts and reproduction commands before sharing the lead's decision. Require the separate review products below. A reviewer who wrote a rule, oracle or fix cannot be its only reviewer. Independent reruns on the laptop enter the same measurement queue.
6. **Resolve and close.** For each finding name the affected claim, severity, reproducer, owner, response, patch identity, invalidated rows and independent retest. Return a revised build to the relevant reviewers. Reopen architecture review for a changed boundary or donor. Unresolved correctness, access, numerical, performance, coverage or provenance failures keep the affected exit blocked. Record dissent. Preserve the previous accepted baseline. Present one integrated result with all gaps, next decision and the next milestone's first disproof.

### Required planning record

Use one section per change in the milestone working record. Store sensitive details privately. Public records refer to stable IDs and decisions. The M1 [execution order](MILESTONES.md#m1-execution-order) is the starting backlog. Fill actual pins, assignments and estimates before execution.

| Field | Completion requirement |
|---|---|
| Identity and scope | Stage, revision, approved boundaries, obligations, input and output contracts, exact cumulative and supplemental IDs, excluded scope and prior unresolved rows |
| Claim and counterclaim | Measurable outcome, competing implementation, evidence from each source, assumption most likely to fail, negative control, expected observation and action on failure |
| Work and ownership | Dependency order, one writer per shared interface, disjoint assignments, integration point, blind holdout custodian, retirement and rollback plan |
| Resources | Gross implementation, required adapters, tests, templates and dependencies, expected effort by package, verification and repair allowances, pilot-based queue and memory estimates. Review at 80% of budget |
| Acceptance before code | Exact commands or harness work to create them, independent oracle, useful work, precision policy, expected failures, access matrix, CI, host and artifact pins, clocks, both anchors and thresholds |
| Completion ledger | Each row has a planned, running, passed, failed or blocked state with proof and responsible person. Distinguish experimental observations from qualification. Keep superseded attempts, deferred rows and decision history |

### Independent review products

| Reader | Required work beyond reading the change | Evidence returned |
|---|---|---|
| Architecture · Astra 6.3 High | Trace a held-out model edit from source to every relevant target. Compare against the strongest previous prototype and a simpler design. Check duplicate analysis, model-specific decisions, solver/runtime coupling and work shifted outside a timer. Review the next stage's hardest example | Annotated end-to-end trace, omission list by prototype, smallest counterexample, code to remove, alternative and conditions to retain or reverse the decision |
| Semantics and numerical results · Astra 6.3 Medium | Independently derive expected values and visit sets. Exercise unseen keys, private caches, invalid calls, adverse branches and changed input. Corrupt one value, mask, decision and order in separate runs. Check both public contracts and live-only operations | Reproducers, observed first difference, independent result and numerical profile per output, explicit limits of coverage |
| Measurement and resources · Astra 6.3 Medium | Reconstruct required membership and work from approved sources. Inspect loaded binary, placement, cleanup, clocks, missing runs, useful consumption, RSS, VRAM and code counts. Recompute both ratios from raw pairs. Independently rerun the worst result and challenge the best gain | Per-row discrepancies, raw receipt references, replay commands, cost and stability findings, separate recommendation against both anchors |
| Delivery · independent reviewer | Install from the proposed package in isolation, exercise an external client, malformed request, failed update, cancellation, rollback and retention. Verify package contents, licenses and unsupported paths | Actual files and processes used, working and forbidden operations, platform, version and rollback evidence |

Reviewers identify the evidence for each conclusion as source inspection, reproduced test, independent execution or qualified comparison. A static review can identify an error. It cannot certify an unexecuted result. Distinguish correctness of the implementation from suitability of the architecture. A new revision requires an explicit account of which conclusions still hold.

### Assignment and escalation

Use Sol 6.2 High for development, Astra 6.3 Medium for independent reviews and Astra 6.3 High for architecture. Start fresh assignments when changing roles. For final review use a fresh context independent of the plan author and implementation writers. Keep the integration lead responsible for interface decisions.

### Upstream functional controls

Run [the functional workflow](../.github/workflows/compiler-v3.yml) on changes here. It runs both upstream test suites at the public revisions recorded in [upstream.py](upstream.py) independently of the v3 smoke checks. Keep published-package jobs out of this workflow. Install each checkout in a temporary environment. Record source revisions, dependency resolution, pytest totals, skips and deselections. Reconcile both upstream Python package workflows on every pin update. Keep the original proposal and historical configuration checks separate.

From this directory, run `python upstream.py matrix standard` to list the 29 Linux and Windows jobs. With the indicated interpreter, run e.g. `python3.13 upstream.py integration 3.13`. The modelx suite uses the matching NetworkX version. On free-threaded Python, the modelx job disables the GIL and tests export. The compiler job leaves the setting unset to catch extensions that enable it. Run both with Python 3.14t using the respective suite names `modelx` and `compiler`.

**Native portability check.** Run the same compiler natively on Windows, Linux and macOS with the same model and declarations. Verify that it produces the same portable C++ source on each host, then build that source locally. Run the same recursive queries, selected reports, denied operations and numerical checks on each host. Record the source identity, toolchain and outcome per host. Windows is the local development machine. A pass there provides evidence for Windows alone. GitHub-hosted macOS runners are optional. Use an available native Mac for equivalent checks or record them as deferred without blocking local work or milestone review. A confirmed portability defect remains open until fixed in shared code.

The 12 macOS jobs are separate. Use the macOS workflow input when capacity exists. Record unavailable runners as deferred. Their availability never gates local work or milestone review. Investigate actual failures on any platform. Keep shared CI off the measurement laptop during timings.

Upstream tests exercise the original implementations. As each feature transfers, add a separate check of the new artifact against the same observable behavior and scoped rejection tests. Keep the unchanged upstream control. An upstream pass alone cannot qualify a transfer.

| Checkpoint | Automated work | Owner decision |
|---|---|---|
| M0 baseline review | Inventory, integrity checks, reproduction, gap analysis, run cost and expected access behavior for each target | Approve reference versions, tolerances and delivery scope. Approve replacements for missing series separately |
| After M1 | Complete the architecture challenges and generate the artifacts. Run full representative cases from every family. Independently test both execution contracts and live-only restrictions | Accept or return the architecture while few products depend on it |
| M2–M4 | Proceed through small changes, tests, independent review and reporting. Advance within approved scope after passing each milestone | Review any proposed change to semantics, public API, runtime dependencies, budget, precision or control set, and persistent conflicts between requirements |
| M5 | Build clean packages, deploy on test hosts, verify shipped interfaces, versions and rollback | Approve the release, target platforms, known limitations and external publication |

Avoid waiting for owner approval on individual functions. Automation cannot weaken tests, overwrite a control or change what counts as completed work. On failure, save a minimal example, isolate the cause, fix it and rerun. If disagreement persists after independent reproduction, present alternatives, cost, risks and the specific decision needed. Continue independent useful work.

## 4. Records and checks

Use the [project index](README.md#start-development) to place new decisions. Record product behavior and numerical rules in the architecture, stage gates in the milestone plan and execution procedures here. Keep selection records frozen. Put current findings and next decisions in the checkpoint, then archive superseded reviews under `history/`. Keep private plans, hardware details, rates and receipts outside the public checkout. Link to the owning record when another file needs its rule.

- Create `STATUS.md` at the start of development. Track revisions, milestone, obligations by ID, passed and blocked cases, last successful command, next experiment and decision owner. Use opaque identifiers for private data.
- For significant decisions record context, options evaluated on common criteria, choice, test, result link and conditions for reconsideration. Include error behavior, memory ownership and the expected execution path in each contract.
- Map every earlier idea to its source, disposition (transfer, replacement or deliberate rejection), feature, test, full workload, due milestone, owner and measurement. Record the reasoning for rejected ideas. Leave unverified entries open.
- On each change run affected unit tests and negative examples. At integration, verify separate installation, differential tests and code-size changes. At every milestone, run all obligations transferred to date, inspect artifacts and independently reproduce the worst result. Use shared CI for functional checks and the reserved laptop for performance acceptance.
- Run the [access tests](MILESTONES.md) on every applicable target. Include a successful out-of-sample recursive Cell call, a valid parameterized report, rejection of an undeclared report, and denial of an arbitrary Cell call in a loop-enabled artifact even if its value is cached. Verify tracing and Cell value overrides on the live model and their absence on all derived artifacts. Repeat with and without compiler profiling. Keep rejected calls out of throughput totals.
- Measure first and warm Cell access, selected reports, conversion and edit-to-verified-result time separately. At every milestone report kernel and end-to-end throughput, memory and owned code against both the fixed prototype and previous accepted build. Use 1/2/4/8 physical cores and actual synchronized RTX 3070 runs for each applicable precision. Any required row losing more than 10% throughput blocks promotion.
- To shorten AI-assisted iterations, keep small executable examples, the compiler's rationale for each Cell decision, schedules, memory layouts, JSON diagnostics and selective replay by ID. Reuse unaffected parsing and build artifacts. Check incremental results against a clean build.
- Review licensing and source provenance separately from numerical correctness. Keep complete prototypes in the reference environment. Extract a shared mechanism when two real consumers need it or an independent test establishes the need. Every temporary adapter has an owner and a removal condition.

## Benchmark schedule

A case identifies one implementation, workload and precision. A slot adds one CPU width or a device run. Keep the full inventory for audit. Select runs by the risk of the change.

| Trigger | Action | Decision |
|---|---|---|
| Documentation or test-only change | Run relevant checks and validate any changed manifests. | No laptop benchmark by default. |
| Local code edit | Run affected correctness tests and a small access fixture. For a performance hypothesis, start with one relevant case, width and precision. Start with one A/A pair for diagnosis, then AB and BA when stable. A noisy pair starts an investigation. Extend to five total comparison pairs only if informative. | Investigate a loss immediately. Neither a short sample nor a skipped row grants clearance. |
| Integration | Coalesce edits on the same path. Replay affected workloads and rotate a second product to catch specialization. Use the smallest representative book that exercises the path. | Expand on changed dependencies, numerical differences, noise or a suspected slowdown. Unknown impact requires review of the wider set. |
| Milestone | Freeze transferred scope before implementation. Independently verify coverage and run full paired checks on all transferred obligations. | Unverified required rows block acceptance. |
| Promotion | Run the complete frozen inventory on the reserved host. | Apply every per-row gate independently. |

For example, a CPU loop scheduling change starts with serial MYGA and the affected parallel width. Changes in conditional demand add DIA. Masks and ordering add VA. Precision or shock changes add DV01. A CUDA-only change starts on a real device. A planner change needs both execution contracts. For each selection record the reason, affected build and work hashes, wider checks deferred and the next trigger. Never substitute a representative for its full control.

Keep upstream functional CI separate from laptop timing. Reuse unchanged build artifacts by content hash. Batch pending experiments and cancel superseded exploratory work between observations. Resume interrupted runs only with matching host, inputs, build and measurement protocol. Keep measured history. Coordinate through one queue and reserve quiet windows for wide or device runs. Report pilot cost before scheduling a long campaign.
