# Loop compiler architecture and review

The unit of compilation is a requested report. The source model defines economics, event order and which values are observable. The compiler may reuse an intermediate only when it can establish the inputs, coordinates and lifetime of that value. An ordinary call such as `reserve(12)` remains available independently.

## Where the responsibilities sit

| Boundary | Responsibility | Evidence |
| --- | --- | --- |
| Model to report | Select the requested columns in source order. Resolve labels, policy selectors, quantities, opening and closing dates. Reject incompatible options. | `report_discovery.py`, `config.py`, `test_report_discovery.py` |
| Python expressions to typed operations | LibCST handles the export. The Python AST supplies control flow and expressions. Check signatures, integer coordinates, scalar origin, short-circuit semantics, partial operations and local bindings before a lowering can erase them. | `_monthly/calls.py`, `_monthly/model.py`, `_monthly/provenance.py`, `loop_compiler/frontend.py` |
| Source calls to dependencies | Represent finite call relations and their reachability with ISL. Track the actual iteration coordinates separately. A Cell that calls itself at an earlier date can have a legal instance order. | `_isl.FiniteRelation`, `_monthly/absint.py`, `loop_compiler/scheduling.py` |
| Dependencies to executable time order | Check domains, producer availability, clock offsets, phase order, keyed prefixes and finite history. Check the actual order again after specialization. Preserve the argument evaluation even when the resulting coordinate equals the current month. | `_isl.Program`, `_isl.Series`, `_isl_prefix.py`, `_monthly/schedule.py` |
| Scheduled work to reuse | Decide which reads are mandatory, which are conditional, and which can be repeated at another date. Propagate state and time dependencies across helper calls. Validate policy initialization and read sites after prefix lowering. | `_monthly/execution.py`, `test_isl_relations.py`, `test_monthly_semantics.py` |
| Native execution to results | Check the binding before conversion, own input snapshots, respect the chosen reduction contract, and report numerical and indexing failures. Ordinary summation and compensated summation are distinct contracts. | `prepared_loops.py`, `demand_loops.py`, `loop_compiler/runtime.py` |
| Valuation to financial decisions | Explicit operations own mutable transactions. The host supplies the required paths and actual solver. Check versions, path completeness, budgets, residuals and observed feasibility brackets before publishing a result. | `report_validation.py`, `test_report_validation.py`, `test_generic_remediation.py` |

The monthly path specializes a policy projection into an ordered stream with rings. The generic path accepts multi-axis integer domains, declared runtime operations and trials. They share ISL primitives, local assignment checks and input validation. Their expression and storage representations differ. A fixed monthly request never switches to the work stack on failure. Discovery and explicit monthly quantities both default to ISL. Choose `engine="demand"` explicitly to use the native work stack. The generic route always requires an ISL proof for the static component.

Both monthly engines enter through `_monthly/planner.py`. A specialization
key keeps the type and value of each constant. For example, `1`, `1.0` and
`True` can select different arithmetic, and `-0.0` keeps its sign.
The planner keeps computed recursive labels symbolic unless it can
prove a finite expansion, such as decreasing integer magnitude. For `reserve(t - 1, k + 1)`, the demand engine can evaluate the
changing integer key. A fixed plan needs a proven finite domain for that
state. The planner stops before creating more than 4,096 reachable Cell
instances per report, including specializations and helpers. This limit
applies before any runtime demand limits.

## Contracts across the two implementations

The author-facing schema is version 1. Both staging and the CLI reject unknown planner fields. The shared input binder verifies Series labels before discarding the index. Both formula paths check lexical bindings. The monthly path specializes policy references in their own scope. Generic calls retain the receiver operands separately from the resolved coordinates. An absolute alias can drop a coordinate while evaluating its expression still changes state or raises. The generic plan exposes those source locations and operands in `calls`. The scalar representation at each read accounts for Python and NumPy operations, including ordered integer reductions. The two lowerings still have distinct expression representations.

One host transaction can produce a typed tuple or a batch of observations. The compiler schedules the owner once per required event, checks batch indices with ISL, and allows subsequent Cells to observe the same result. This keeps a mutable ledger outside the generated projection. The [generic report guide](generic-validation.md) describes its limits and the binding checks.

ISL proves ordering for the supplied relations. It cannot infer which Python values have NumPy semantics, that a table's rows identify the same policies, or which assets a trading rule should sell. Those are separate contracts. There is no NetworkX pass, including for formula groups or generated-call auditing. The optional live modelx host has its own dependencies.

## How the compiler checks a loop

Consider an opening account at month −2, a withdrawal at month 0 and a later
reserve that consults a contingent rider. A lag of one month describes
how long to keep the account. It says nothing about whether the rider
will ever be read. The implementation separates three questions.

1. **Can the values be produced in time?** The front end specializes the
   formula and retains the producer, reader, key, guard, month relation and
   source position. ISL orders the integer instances and checks strict
   precedence. A direct load with a representable integer expression gets
   a second check from its executable coordinate in `_monthly/verify.py`.
   Data-dependent gathers keep a conservative envelope and native index
   checks. The time argument of a current read can itself raise.
   In fixed monthly plans, `boundary_demand` closes the active calendar
   over guarded opening and terminal reads before clipping the producer
   domain. A negative logical month can fall on a valid physical tick.
   For example, `closing(-1)` can supply `balance(0)`. That producer
   executes even when its value is loaded from the current slot.
   When a policy guard can reach an unseeded history read, ISL identifies
   the affected negative rows. The normal kernel marks those rows pending.
   A current or history read of a pending value triggers checked replay
   before publication. This avoids replaying entire policies for opening
   branches that never execute. Batched zero writes cannot bypass this check.
2. **Will the emitted control visit the right instances?** After slicing,
   `_isl_control.py` reconstructs a second ISL relation from the decoded
   ranges, strides, branches and statement coordinates. Lexical position
   distinguishes two calls inside one iteration. The relation must be
   bijective onto the selected domain. A lexicographic inversion relative
   to the checked schedule is rejected, even when the affected Cells have
   no financial dependence. Their workspaces might share a slot. Tests
   inject reordered, missing, duplicated and shifted calls after scheduling.
3. **Which failures affect the report?** Pure scalar work may be evaluated
   on first use. Some future demand is unknowable when a history slot has
   to be written. The fixed monthly kernel runs the planned stream and
   checks the failure flags before each publication. On a failure it
   restarts that policy in the same compiled schedule, with an error
   record beside each materialized value. A load propagates the producer's
   error along the actual branch. Requested quantities and optional
   decisions check their own records. Previously published ticks are
   skipped during replay, including when accumulating into a portfolio.
   A failed result cannot become a valid memo entry. Arithmetic failures
   also stop inner loops before an invalid predicate can repeat.

Cython specializes the normal and checked states from the same formulas.
The checked route increases generated code size, worst-case workspace and
execution time for policies with speculative failures. It relies on
terminating, deterministic expressions on owned numeric inputs. It cannot
replay an arbitrary Python call, external transaction, random draw or
mutable asset book. In a generic report such work must have an explicit
operation and lifetime. The generic scheduler rejects unsafe speculation
across a dynamic predicate. The fixed monthly diagnostic records failure
bits and a Cell identifier. It gives no universal Python traceback or
first-exception guarantee when several operations fail together.

## What to share and what to specialize

Use the shared report boundary, ISL relations, schedule validator, control
decoder, numeric input checks and reference tests as the integration points.
The monthly back end has an efficient rolling clock. The multi-axis back
end chooses among legal orders using proven live ranges and separates trial
invariants. Forcing both through a dense all-month workspace would discard
the monthly storage bound. Duplicating the calendar solver in each would
give the same financial rule different interpretations.

* **Openings and calendars.** A bounded negative start evaluates the
  original opening formulas and publishes from zero. A pure read before
  the first scheduled row uses its actual date. A missing recurrent seed
  raises a history error. Static windows retain their stride. Unit-step
  searches use ISL closure with independent symbols for nested scans.
  Keyed recurrences can have different terminal formulas before and on
  their first anniversary. There is no implicit zero or clamping rule for
  missing opening balances.
* **Reuse and financial precision.** The compiler can replace repeated
  policy-constant helper calls with one cache per proven key. It invalidates
  local value numbers on assignment and at branch or loop writes. Timed
  calls additionally compare the month. The one-entry power cache uses
  both evaluated binary64 operands. Zero bases and NaNs go through the
  arithmetic function. No economic periodicity is assumed. The cache
  starts empty on a new policy. The report copies individual amounts
  directly and sums portfolio amounts in policy order.
* **Operation identity.** A declared replacement of a Cell has its own
  producer domain. ISL orders transitions within each target partition
  and connects the results to the observing Cells through their actual
  reads. The regression tests permute scenarios, reverse dates, request
  the same transition twice and compare the individual event sequences.
  Pure substitutions also evaluate the receiver on the selected path.
* **Feedback and capital.** A representative test partitions the book by
  scenario, entity and currency. It advances a finite lot ledger in date
  order, settles a sale one period later, changes collateral, records a
  credit loss, feeds liquidity back into claims and applies reinsurance
  on the next date. It reconciles the ledger against independent cash
  and sale histories, changes the shock and repeats the base trial.
  Validate all required paths before aggregation. Product-specific
  trading rules, aggregation conventions and regulatory approval remain
  the responsibility of the model and its host.

## Review triggered by the findings

A new incorrect value, refusal, missing edge or large performance change should first produce a minimal counterexample and a comparison of the corresponding source, lowered operations and emitted execution. Check all consumers of the affected contract, including the explicit work stack where it shares a front end. Keep any product-specific scenario in the qualification data. The compiler should have no list of product names, currencies, policy types, ages or portfolio sizes.

| Finding | General rule and regression control |
| --- | --- |
| An FX initializer read a stale policy value through helpers | Compose through helper calls to the actual stored value. Order the resulting initializer relation with ISL and verify it. Change prior policy, row order and binding lifetime. |
| A guarded expression failed before its first use | Distinguish scheduling from successful-path demand. Preserve predicate evaluation and short circuits. A decision column becomes an additional root when the trace is requested. Vary the numeric kind, delay, horizon, optional trace and invalid branch. |
| The closing read caused a calculation after expiry | Preserve the horizon as an ISL parameter through projection. Use the reachable part of extra months. Check both a conditional expression and an early return. A lag window alone cannot describe a guarded calendar. |
| Identity coordinates dropped a validation call | Keep evaluation of computed arguments and check the result against the scheduled coordinate. Test the same formula with a valid and refused date. Do not truncate dynamic financial rates to integer keys. |
| A history declaration agreed with another summary but disagreed with its load | Carry the source month relation to the lowered load, including helper callers. Check it against the scheduled record and verify the order. Alter both the lag interval and the guard in negative tests. A trusted older external plan may supply less evidence. |
| Moving a scalar into a phase repeated an expensive reset-date solve | Use the actual month as the cache key. Inspect transitive callers before promoting a helper. Reuse cannot cross policy initialization or trial-dependent state. Test repeated anniversary and negative-date calls separately from the speed comparison. |
| A half-cent, a large identifier or Boolean cash-flow count changed | Check source scalar kind and conversion boundaries. Apply Python decimal rounding to Python floats, reject ambiguous NumPy rounding, and preserve integer identifiers across compatible bindings. Validate the same contract on rebind. |
| An invalid solver bracket or missing stress could be published | Normalize fixed-width evidence before computing differences. Verify ordered observations against an independent path registry before any aggregation. A missing path, failed trial and zero amount have distinct meanings. |

## What the timed controls changed

The first comparison had a faster combined time, yet one product took
about three times as long. Inspecting the generated work exposed a
general problem. A legal schedule alone gives no estimate of the number
of times a financial formula will run. A shifted closing date had made
a whole future-payment scan run even when exercise was impossible.

* Keep nonmandatory scalar scans at first use, including on a shifted
  calendar. A direct call requires a single use outside a loop, equal
  clock offsets and full coverage at the closing boundary. Other eligible
  scans have a readiness flag scoped to the current tick. Stored histories
  and published amounts remain on the verified schedule.
* A conditional lag of a stateless formula can be costly to materialize
  at every date. On shifted calendars a date-keyed helper avoids visiting
  an unused anniversary or an absent second life. On a common clock, a
  direct bounded lag can use a ring.
* Reusing the result of a scalar multiplication can cost more than doing
  the multiplication once in the normal schedule. When the inputs are
  immediate constants or current scalar values, multiple readers can share
  the scheduled value. The checked execution still propagates failures.
* An active cohort count can shrink. For a contiguous run of keys with a
  proven leading return of positive zero beyond the count, the normal
  kernel clears the remaining row, including its history copy. The proof
  excludes checked coordinates, deferred upper bounds, negative zero and
  intervening work. Replay evaluates each key separately. This preserves
  old cohort exits when a ring slot is reused.

These are cost choices on top of legality checks. The emitter has no
product or policy switches for them. An effectful decision or an opaque
helper cannot be speculated simply because the same calendar fits.

### Optional transformations

* The fixed planner can replace a strictly historical policy-date lookup
  with one rolling observation. It rechecks the date and reader month at
  use, then verifies the new stream from its source. The checked path carries
  failures to the original read. A date outside the observed interval cannot
  silently return the seed value.
* Policy-local binding limits the lifetime of wide tables to a single
  projection. Book scope retains them for many runs. Estimates use the ISL
  helper relation to include work reached through cheap wrappers. The selected
  tables never bypass input checks or alter the definition of their keys.
  An explicit `reuse_budget_bytes` also lets the planner retain a small
  history for a stateless helper with several direct date offsets. ISL
  derives the span on the projection clock. Each entry checks the actual
  date, resets between policies and records only successful evaluations.
* Ordered reduction fusion requires compatible eager inputs, guards and
  ranges. ISL verifies the interleaved schedule against a separate chain of
  dependences per reduction. Each output retains its accumulator and compensation.
  Independent original bodies remain available for checked replay.
* Runtime-keyed evaluation uses an explicit work stack and a memory resource
  scoped to one policy. Dense integer coordinates and complete sparse keys
  share the same type and alias requirements. Bounds on allocations, depth,
  retries and published keys are separate from a fixed-workspace proof.

## Qualification and limits

* Compare policy, column and month values before portfolio aggregates, including zero padding and early exits. Use the agreed absolute and relative tolerances for amounts, including differences due to rounding and accumulation order. Check policy identities and discrete outputs against their model rules. Keep model changes, data preparation, native bindings and build flags controlled. Inspect individual regressions alongside market totals.
* A valid fixed plan can still cover only a subset of the model. Inferring 293 ordered columns on 28 SEC exports demonstrates recognition. Separate native comparisons cover the adjusted US and UK cash-flow reports and all nine Japanese cash-flow reports. All nine adjusted Japanese reports use fixed ISL. The unmodified upstream Whole Life control uses the explicitly selected work stack. The two UK fund termination searches use separately verified threshold reports and host-side date rules. A successful cash-flow check does not qualify every ordinary report or every original product formula.
* Storage bounds for projection state include retained projection payloads. They exclude input snapshots, requested outputs, externally owned state, solver workspaces and concurrent workers. The demand work stack has per-policy allocation and work limits. Its peak depends on the requested keys. Dense and recurrent state still require representable domains. Unbounded histories, arbitrary Python effects, and openings without a finite domain do not have a general fixed-loop proof. Keep these operations explicit or decline that report.
* Monthly native arithmetic uses binary64 and signed 64-bit storage. The compiler does not implement arbitrary-precision Python arithmetic. Some decimal round operations call Python for exceptional precisions. Do not assume every numerical library has the same rounding, overflow or error policy.
* Versioned access records guard against missing or inconsistent lowering metadata. They are derived from the same source analysis. A separate generated-call audit and numerical reference comparison remain necessary. Never load external schedule files or native arithmetic headers from an untrusted source.
* Nested valuation, partitioned portfolio feedback and a replay of archived solver observations exercise the reusable interfaces. A live DV01 portfolio, EBS repricing from source, full capital aggregation and ordinary Japanese reports beyond these cash flows require their own product qualification. Keep the supplied adjusted models as controls before evaluating reversion of any technical changes.

For scenario and solver examples see {doc}`generic-validation`. For compiler settings see {doc}`spec`.

## Native binding review

The CLI fingerprints the original formulas, translated modules, generated
interfaces and report sources, Cython version and Python ABI. Its generated
setup script checks these inputs before compilation, including a separate
`--compile-only` run. Importing the report checks the embedded identifiers of
the loaded extensions and the monthly input helper. Keep that helper with
the exported package. The monthly binder uses public Space attributes and
checks the exact class before taking a snapshot. The projection kernel reads
only the numeric snapshot.

Standalone builds use the same sealing function. Pass the sources returned
by `stage_exported_report` directly to `create_setup`. The build checks
the arithmetic header, helper, plans, host and report sources together.
When a scan and report are both loaded, the second import checks their
identities. Copying the list into a new sequence or writing a separate
build script loses the build preflight. These checks assume trusted local
sources and binaries. They cannot attest to arbitrary live data or rules.

The explicit monthly demand engine stores a checkpoint for a top-level
constant-step range that may suspend on a Cell read. It restores the
iteration, stop and locals on a miss. Empty loops preserve the previous
checkpoint. Nested work and loops with reassigned parameters use checked
retries. Checkpoints count against the per-policy allocation limit.
The ordinary recursive path can be quicker for a sparse dynamic query.

The earlier experimental Japanese FX probe crashed while loading its shared
library. Loading that binary alone reproduced the fault before any model or
loop could execute. The native stack and disassembly traced it to a C++
static initializer that looked up a private glibc power function. When no
power call survived optimization, GCC turned the lookup into a tail call
from the loader. A standalone C++ reproducer failed with optimization and
succeeded with sibling calls disabled. The bundled arithmetic header now
calls the public `pow` function directly. Rebuilding the original generated
C++ with that header loaded and executed successfully. The synthetic formulas
remain outside qualification and the current planner rejects their floating
time coordinate.
