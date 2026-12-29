# Development workflow

## 1. Where to work

Use local Codex for development with access to the source tree, build tools, timers and RTX 3070. Keep project state in Git and reproducible runs. Use Chat to resolve disputed questions from a short evidence package, obtain an outside architecture review or compare alternatives. Record decisions in the repository before acting on them. For an independent review, give the reviewer the contract, facts and alternatives without disclosing the proposed verdict. Keep private models and measurements within their authorized environment. Write all GitHub content in English.

Appoint one integration lead. The lead selects the smallest testable transfer and runs the session to a checkpoint. Start each new session from repository state. For longer efforts use one working branch per milestone with short, isolated changes. Review a specific commit and repeat the affected checks after fixes.

The lead owns two public execution contracts. In **recursive execution**, callers can query any Cell with valid keys, including Cells omitted from samples and reports. In **loop-enabled execution**, callers may obtain only preselected reports with their declared parameters. Conversion may cover just part of the graph. Internal recursive calls grant no external Cell access. Only live modelx supports `precs` and `succs` tracing or overwriting Cell values. Compiler sample profiling is optional and cannot change these permissions.

## 2. Models and agents

These recommendations assume the named models are available in the local installation. Record actual model and effort settings in the run log. Evaluate the choices on comparable tasks using time to acceptance, review cycles and defects. Verify quality independently of the effort setting.

| Role | Initial choice | Assignment and expected result |
|---|---|---|
| Main session and integration lead | Astra 6.3 High | Work from the milestone and contracts. Deliver a reviewable diff, verifiable decision and report to the owner |
| Architecture boundaries, numerical disputes, memory or throughput regressions | Astra 6.3 Extra High when available | Present two competing hypotheses, an experiment to distinguish them, the cost of change and rollback criteria |
| Local implementation | Sol 6.2 High | Own one module or adapter. Deliver an independent test and changes in size and runtime |
| Source search, test scaffolding, formatting or a straightforward reproducible failure | Sol 6.2 Medium | Provide verifiable paths and commands with a minimal change or findings |
| Independent numerical and resource review | Fresh Astra 6.3 High session, Extra High for difficult disputes | Provide a counterexample or tested hypothesis, risk assessment and remaining gaps |
| Performance investigation | Sol 6.2 High for collection, Astra 6.3 High for interpretation | Preserve the agreed protocol, raw pairs, cost breakdown and independent reproduction |

If only one model is available, preserve reviewer independence through a separate context, a different method of computing expected results and separate permissions to modify tests. Check client capabilities using the [model descriptions](https://developers.openai.com/api/docs/models), [subagent documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents) and [AGENTS.md guidance](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

**Prescribe responsibilities.** Let the integration lead choose the number of agents for routine edits. For a complex transfer, start with two independent readers and one writer. One reader reconstructs behavior from the original. The other looks for gaps in the tests and hidden work. The writer edits one assigned tree. Give shared structures, formulas and ABI a single owner at a time. Assign explicit files, constraints and completion criteria. Parallel writers may use separate worktrees for disjoint contracts. During measurements, reserve the laptop for one runner. Avoid recursive chains of agents.

## 3. Checkpoints and owner involvement

| Checkpoint | Automated work | Owner decision |
|---|---|---|
| M0 baseline review | Inventory, integrity checks, reproduction, gap analysis, run cost and expected access behavior for each target | Approve reference versions, tolerances and delivery scope. Approve replacements for missing series separately |
| After M1 | Generate the artifacts. Run full representative cases from every family. Independently test both execution contracts and live-only restrictions | Accept or return the architecture while few products depend on it |
| M2–M4 | Proceed through small changes, tests, independent review and reporting. Advance within approved scope after passing each milestone | Review any proposed change to semantics, public API, runtime dependencies, budget, precision or control set, and persistent conflicts between requirements |
| M5 | Build clean packages, deploy on test hosts, verify shipped interfaces, versions and rollback | Approve the release, target platforms, known limitations and external publication |

Avoid waiting for owner approval on individual functions. Automation cannot weaken tests, overwrite a control or change what counts as completed work. On failure, save a minimal example, isolate the cause, fix it and rerun. If disagreement persists after independent reproduction, present alternatives, cost, risks and the specific decision needed. Continue independent useful work.

## 4. Records and checks

- Create `STATUS.md` at the start of development. Track revisions, milestone, obligations by ID, passed and blocked cases, last successful command, next experiment and decision owner. Use opaque identifiers for private data.
- For significant decisions record context, options evaluated on common criteria, choice, test, result link and conditions for reconsideration. Include error behavior, memory ownership and the expected execution path in each contract.
- Map every earlier idea to its source, disposition (transfer, replacement or deliberate rejection), feature, test, full workload, due milestone, owner and measurement. Record the reasoning for rejected ideas. Leave unverified entries open.
- On each change run affected unit tests and negative examples. At integration, verify separate installation, differential tests and code-size changes. At every milestone, run all obligations transferred to date, inspect artifacts and independently reproduce the worst result. Use shared CI for functional checks and the reserved laptop for performance acceptance.
- Run the [access tests](MILESTONES.md) on every applicable target. Include a successful out-of-sample recursive Cell call, a valid parameterized report, rejection of an undeclared report, and denial of an arbitrary Cell call in a loop-enabled artifact even if its value is cached. Verify tracing and Cell value overrides on the live model and their absence on all derived artifacts. Repeat with and without compiler profiling. Keep rejected calls out of throughput totals.
- Measure first and warm Cell access, selected reports, conversion and edit-to-verified-result time separately. At every milestone report kernel and end-to-end throughput, memory and owned code against both the fixed prototype and previous accepted build. Use 1/2/4/8 physical cores and actual synchronized RTX 3070 runs for each applicable precision. Any required row losing more than 10% throughput blocks promotion.
- To shorten AI-assisted iterations, keep small executable examples, the compiler's rationale for each Cell decision, schedules, memory layouts, JSON diagnostics and selective replay by ID. Reuse unaffected parsing and build artifacts. Check incremental results against a clean build.
- Review licensing and source provenance separately from numerical correctness. Keep complete prototypes in the reference environment. Extract a shared mechanism when two real consumers need it or an independent test establishes the need. Every temporary adapter has an owner and a removal condition.
