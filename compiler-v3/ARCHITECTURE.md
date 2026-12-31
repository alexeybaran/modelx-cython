# modelx compiler 3.0 · target architecture

Start with the [handbook and startup procedure](START_CODEX.md#primary-development-instructions) and [M1 execution plan](M1_PLAN.md). The [Guide 2.2 design](#guide-22-design) records the basis for dividing responsibilities between model formulas, configuration and the compiler.

## Native handoff decision

For each declaration, share one resolved ISL request, one scheduled plan and one demand plan across C++ and Cython. The two widths use the same compiled images. A shared physical reader binds the input data at run time. A shared dispatcher splits contiguous ranges between the caller and any helpers. Each backend emits its own formula bodies and uses its own language binding. Compiler decisions such as which pure helpers can bypass the cache belong to the common deployment, independent of the host language.

Validate a complete query batch against its declared roots, row identifiers and horizons before dispatch. Pack coordinates into typed arrays and return answers in request order. Bound dense state to the active item in each worker. For zero-delay scheduled reports, fold each month directly into the worker's private totals and accumulate the selected item sum in the same pass. Combine partial totals in worker order, keeping item results in input order. Check finite results before publication under strict floating-point semantics. Do not expose a query operation through a report image. Neither image offers live tracing or Cell overwrites.

Keep expensive math reuse and short history inside the generated calculation. A cached operation must preserve its original arguments, value and error flags. Select scalar history only where the schedule permits it. A change to a host adapter must preserve those generator decisions.

Keep the ISL report configuration as the source of truth. Resolve the authored calls, their constant arguments, dimensions and inputs once. Give the scheduled plan directly to the PoC 7 C++ generator. Derive the query plan from the same resolved request. Check the ordered specialized producers across the two plans before emitting either artifact. Read private integer extents from the owning Space's parameter sizes. Apply the report window and the current item's horizon to time keys.

The input adapter owns file decoding and the row identifier. Deployment selects the allowed recursive roots and any per-item sum of an already selected column. Neither can add a report column. Product names, a second schedule, an independently maintained field list and per-Cell copies of parameter sizes have no role in lowering. Keep frozen control inventories in the test harness.

## 1. Twenty design principles

1. **The model owns its formulas.** The author defines event conditions, the sign of a present value and the order of shocks. The compiler preserves these rules and identifies the operations it transformed.
2. **Rebuild around demonstrated capabilities.** Legacy export formats, CLI conventions, internal classes, bytecode and Cython signatures can stay in the benchmark environment. The new implementation has no compatibility obligation.
3. **Preserve the meaning of a call.** Receiver, keys, input version and observation point identify the same calculation across implementations.
4. **Resolve inheritance first.** Record the effective formula and the owner of each reference. An inherited method sees the overrides of its concrete Space.
5. **Separate the public interface from the internal schedule.** Ordinary Python export accepts any source-valid Cell. Compiled recursion admits the declared dense domain. Loop-enabled execution returns only selected reports. One report can combine keyed calls, forward loops, backward passes and reductions.
6. **Derive facts once.** Types, shapes, axis units, ranges, conditions and effects have a common representation. Record the justification for each decision.
7. **Keep profiling optional.** A sample can suggest a specialization. Only a proven property or a checked input contract can justify removing a guard. Dependency tracing through `precs` and `succs` and overwriting Cell values belong exclusively to live modelx.
8. **Declare ambiguous constraints.** For complex SEC and DV01 calculations the author can specify boundaries, events and relationships. The compiler need never guess their financial meaning from observed calls.
9. **Respect conditional demand.** Distinguish what might be needed, what a request requires and how outputs are formatted. An inactive branch must never raise an exception.
10. **Publish one completed value per memoizable coordinate.** Preserve separate occurrences of uncached calls. An internal method may consume a series produced by a loop. Keep padding and unfinished results out of the cache.
11. **Separate a program from its runs.** Formulas, books, scenarios, trial states and workspaces have different lifetimes. A new book within the same schema and specialization should need no rebuild.
12. **Make export optional.** Use the same prepared program in memory or save it for another process. The recipient need not repeat the analysis.
13. **Close the entire native execution path.** Every reachable operation from accepted input to result must run without Python. Diagnose missing capabilities at build time.
14. **Share the numerical implementation.** The library, CLI and dashboard host use the same model. CPU and GPU share arithmetic while retaining target-specific placement and scheduling.
15. **Protect single-thread speed separately.** Start with a direct range call that bypasses the worker pool and avoids dynamic dispatch on each iteration.
16. **Prove independent writes before parallelizing.** Partition policies, scenarios or child jobs after checking dependencies. All CPU work shares a limit of eight compute threads on eight physical cores.
17. **Account for memory.** Measure workspace per policy, worker, session and device. Materialize values when their consumers justify the expense.
18. **Apply numerical tolerances to financial results.** Match decisions, dates, keys, errors and output structure exactly. Guard indexing and allocation sizes. Avoid special arithmetic for implausible financial magnitudes.
19. **Test the most consequential assumptions early.** Run real cases through the full chain, including standalone deployment. Protect each transferred capability against its original performance target at every later milestone.
20. **Make each change verifiable.** Give every rule a single owner. Require a measurable benefit and a test with the optimization disabled. Engineers, Codex and CI should be able to replay a small change quickly.

**Status.** This document specifies a clean redesign and its acceptance criteria. Running a legacy prototype or a handwritten example alone cannot qualify a milestone. The [implementation plan](MILESTONES.md) defines the evidence needed before expanding the implementation.

## 2. What we are building

Authors work in live modelx, using ordinary Python formulas and compact declarations for inputs and reports. Preparation creates an independent snapshot with one of two execution contracts. The choice applies equally to an in-memory object, an exported Python package, a Python extension and a standalone native package.

| Capability | Live modelx | Recursive execution | Loop-enabled execution |
|---|---|---|---|
| Read a Cell by receiver, ItemSpace keys and arguments | Yes | Ordinary Python export accepts all valid calls. Compiled recursion accepts only declared Cells and dense key axes | No, even from a warm cache |
| Choose results at run time | Any valid call | Include unseen keys inside admitted axes and an off-report Cell | Only selected reports and declared parameters |
| Trace predecessors or successors through `precs` or `succs` | Yes | No | No |
| Overwrite a Cell value | Yes | No | No |

**Only live modelx may overwrite the value of a Cell at a key.** For example, assigning to `Projection[13].expenses[15]` is a live user override. It must be unavailable or rejected on every derived target, including ordinary exported Python, prepared in-memory Python, Cython, native CPU and CUDA execution, CLI and dashboard. Test this before and after a successful read or report, and verify that a denied write leaves the calculated answer unchanged. Profiling never grants write or dependency-tracing access.

A **source formula edit** changes the authored rule. In the MYGA edit experiment the developer changes the coefficient in `fee_by_amount(x)` from 0.1875 to 0.25 in an isolated source revision. Live modelx can activate that rule. Derived targets must prepare, export or rebuild the edited revision and calculate the new answer. The expected value is solely a check on the returned result. Injecting that value into a Cell, cache or report invalidates the experiment. Rebinding a declared input changes the input data and starts a fresh calculation.

Bind the public contract to the prepared program and verify the identity of the code actually loaded. A caller cannot switch a checked program to a different contract by changing a mode flag, selecting a profiling option or reusing a cached receiver. Apply the same checks to single calls and batches.

A **report** is a named result contract. It might return a scalar, a series, a state at selected dates, a portfolio total or several coordinated outputs. Each report defines allowed arguments, keys, dimensions and a result schema. The compiler requires neither a particular insurance product nor a table format. An output selection is legal only where the report declares it. Requests for unknown reports, internal Cells or undeclared output fields fail before evaluation. A general Cell name passed through a report parameter would break this contract.

The loop transformation applies to individual regions. A report can still depend on ordinary recursive calls outside those regions. Their results are private to the implementation. To inspect an intermediate Cell, use a separate recursive snapshot of the same model revision and inputs. To inspect actual predecessors or successors, or to set a Cell value, return to live modelx. Keeping a live model open alongside a prepared object never gives the prepared object these capabilities.

| Delivery | Purpose | Where Python runs | Deployment boundary |
|---|---|---|---|
| Fast in-memory object | Short edit and evaluation cycles, including reports without a disk export | Development process | Snapshot isolated from subsequent edits. Separate objects for the two execution contracts |
| Standalone Python package | Run a prepared model without modelx | Recipient's Python environment with stated model dependencies | Resolved inheritance, chosen contract and local caches. No compiler at run time |
| Python with a native extension | Accelerate hot paths while retaining dynamic formulas | Outside native regions | Direct methods and coarse blocks, with measurable crossings and private internal calls |
| Native package | C++ applications, dashboards, embedded libraries, servers or CLI | Build machine only when the source requires Python | All promised operations, including input handling, run without CPython, modelx, pandas, Cython or a Python service |
| GPU-enabled native package | Execute recursive Cell queries or selected reports with C++ and CUDA, including one-shot requests | Same as native CPU | Target device driver and declared platform libraries are allowed. The CPU package installs separately |

Always inventory the complete authored model before lowering. Publish the exact supported signatures and finite key axes for compiled recursion. An optional sample-restricted build can list only the observed Cells whose dependencies and dimensions are independently checked. Prove that all promised dependencies are implemented. Reject a missing declaration, a hole or an invalid argument before indexing, even in a forwarded call. Never spill to a dictionary or evaluate outside the declared domain. A report package closes only the selected reports and their dependencies. Apply its restrictions at every entry point.

### 2.1. Component boundaries

```mermaid
flowchart TD
    subgraph Prep["Preparation on the build host"]
        Live["Live modelx only · trace and overwrite Cells"] --> R["PR 2 resolution · effective receiver and source"]
        Live --> Export["Ordinary Python export · any valid Cell"]
        Decl["Input schemas, contract, reports and model facts"] --> R
        R --> P["Program · scoped operations, ordered keyed reads, guards and faults"]
        P --> Direct["Declared Cells · Dense methods from PR 63"]
        P --> Roots["Selected reports · root and demand analysis"]
        Roots --> Fixed["ISL monthly and multidimensional analysis"]
        Roots --> Demand["Private keyed calls or explicit demand stack"]
        Fixed --> Verify["Check access, control, lifetime and publication"]
        Demand --> Verify
        Direct --> Verify
        Verify --> L["Plan · methods, regions, handoff and ordered outputs"]
        L --> Spec["Placement, layout, resource limits and closure"]
        Profile["Optional profile"] -.-> Spec
        Spec --> PY["Python and Cython methods and loops"]
        Spec --> CPP["Shared typed native operations"]
        CPP --> CPU["C++ keyed evaluation and PoC 7 ranges"]
        CPP --> GPU["CUDA keyed recursion, host batches and pilot report kernels"]
    end
    subgraph Delivery["Independent artifacts with one public contract each"]
        PY --> Hosted["In memory or standalone Python"]
        CPU --> Bind["Python or Cython binding"]
        Bind --> Hosted
        CPU --> Native["Native library · CPU or CUDA package"]
        GPU --> Native
        Native --> Clients["ABI, CLI and dashboard host"]
        Hosted --> Surface{"Artifact contract"}
        Clients --> Surface
        Surface --> Cell["Compiled recursion · declared Cells and admitted dense keys"]
        Surface --> Report["Loop-enabled · declared reports only"]
    end
    subgraph Run["Private execution inside one binding"]
        Raw["Original inputs and scenario"] --> Session["Checked binding · build, book, request and trial identity"]
        Cell --> Session
        Report --> Session
        Session --> Work["Keyed calls, scheduled regions and nested tasks"]
        Work --> State["Owned scratch, readiness, reductions and barriers"]
        State --> Publish["Validate owned results · publish current complete group"]
    end
    Live -.-> Oracle["Independent live and arithmetic checks"]
    L -.-> Replay["Independent Plan replay and mutation tests"]
    Publish -.-> Compare["Verify results, actual work, memory and clocks"]
    Oracle --> Compare
    Replay --> Compare
```

Use Python for the initial build system so formula analysis and experiments remain easy to iterate on. C++17 is the first candidate for a shared native implementation of keyed methods and loops. Emit direct code with concrete types and layouts. Keep JSON traversal out of the calculation. A C ABI insulates clients from the C++ ABI. Thin bindings can expose the required Python interface.

**Python and Cython execution.** Both Python and Cython experiments use the same planner and support both contracts. Compiled Cython methods respect the same dense domain as C++. A loop-enabled artifact exposes only the selected reports. The Python emitter can execute planned loops directly. A Cython module can call the shared C++ loop or compile a selected loop body from the same plan. Only the second option tests the speed of Cython-generated loops. Record the actual implementation of each region. Neither route may rediscover dependencies, create independent cache rules or expand access. A Python-only operation can run outside a native region on a Python host. Repeated callbacks within a hot loop require explicit accounting.

**Python compatibility.** For Python-hosted delivery, test a typed native region called from ordinary Python alongside a thin Cython binding. Keep Python-dependent expressions in the host and identify every crossing. Check call counts, conversion cost, exception behavior, GIL requirements, packaging and incremental build time. Any reachable dependency on Python prevents a Python-free build of that contract.

**Role of Cython.** Keep the #63 compiler and the prepared CPU loop as independent performance references. First compare direct C++ methods with native caching and a Python wrapper against #63. If they fall short, isolate public call overhead, binding, storage and arithmetic. Compare a thin Cython adapter to the ordinary Python binding with identical C++ arithmetic. Separately test compiling a small planned region with Cython where Python dependencies or boundary costs warrant it. A second permanent formula generator requires an explicit decision with a demonstrated gain, maintenance budget and retirement criteria. Native deployment remains independent of Python in every case.

### 2.2. Ownership of rules and artifacts

| Owner | Authoritative output | Duplication or coupling to avoid |
|---|---|---|
| modelx adapter | Effective definitions, references, signatures and source locations | Requiring a round trip through exported classes |
| Formula analysis | Typed expressions, calls, effects and guards | Parsing expressions again in each emitter |
| Planner | Domains, required reads, order, carried state and exchange boundaries | Rediscovering dependencies in C++, Python and CUDA |
| Specialization | Implementations, layouts, vectorization, history and memory budget | Independent caching rules in the Python wrapper |
| Runtime | Instances, data, publication, memory and job control | Changing formula semantics with worker count |
| Model-specific adapter | Files, scenarios, key mapping, product calendars and output formatting | SEC or DV01 name checks inside the compiler |
| Verification tools | Independent expected results, measurements, diagnostics and reports | Using a generated answer as its own reference |

Two durable representations suffice. **Program** stores resolved definitions, expressions, contracts and provenance. **Plan** stores method bodies or report regions, reads and writes, typed operations and execution parameters. Targets share a logical plan. Physical specialization determines concrete placement, fast call signatures, block sizes and temporary storage. Discard transient analysis structures after the build. Version each format and reject unknown required fields. An independent small-case interpreter should be able to read a serialized plan without the compiler.

### 2.3. Integration rules for M1 review

The [prototype map](PROTOTYPES.md) gives the source and challenge for each choice. The target combines the ISL prototype's report conversion with Direct execution. The small M1 fixture is a test client. Its formula subset, horizon, common Cell set and manual order are unsuitable as production input requirements.

1. **Resolve once.** The adapter records concrete receivers, effective definitions, dynamic reference capabilities and source spans. Analysis normalizes arguments and operations once. Every read carries its caller, callee, key map, guard, effect and origin. Never substitute an adjusted helper based only on its name. Trace each optimized body back to its effective source and assumptions. Reject stale dependencies before reuse.
2. **Select closure independently.** Direct starts with the declared Cell roots and may use dense recursion with no report, sample or ISL dependency. A report begins with declared roots, including shape and ordering operations. Include internal methods in the closure, even when only a rare branch can call them. Both routes share typed operations and identity rules. A Python-dependent branch may stay on an explicitly hosted path. Reject an incomplete native closure before distribution.
3. **Choose control per region.** Model fixed monthly and general affine domains as instances and producer-to-consumer relations. Reuse the monthly specialization where it preserves delays, guards and boundary semantics. Use the multidimensional analysis for coupled axes, resource order or trial reuse. Split off indirect, data-dependent or unbounded parts as private methods or demand traversals. An ordinary method can consume a loop result. No branch may invent its own key semantics.
4. **Verify before committing to storage.** Independently compare extracted accesses with formula operations. A legal ordering of an incomplete graph is insufficient. Verify selected domains, visits, phases, branch-sensitive failures, dependence order, exchange barriers and one writer per coordinate. Determine last consumer including nested snapshots, reductions and borrowed outputs. Plan records logical lifetimes and required separation. Specialization proposes concrete slots, aliasing, materialization and placement. Verify them against Plan before emission. Keep full storage as the conservative comparison.
5. **Build and bind.** Lower typed operations and explicit verified control to each route. Specializations reference a common logical identity and carry separate target, toolchain, precision, layout and numerical assumptions. No target reparses source or infers order from a hint. Serialize enough control to replay without modelx, ISL, formula evaluation from text or an inherited emitter. A Python-free target must also close over data access, controllers and error paths. A compatible book replaces data and dependent state only.
6. **Observe and challenge.** Keep private verification counters for actual reads, occupied slots, fallbacks, useful launches, reductions and consumed outputs. Record per-Cell admission, observation source, cache policy, selected path and refusal reason. Cross-check actual work independently of admission. Expose no dependency tracing in prepared APIs. A separate interpreter checks serialized control. Live source and independent arithmetic check fidelity to the model. Compare warm and cold caches under the same binding policy.

**Worked dependency.** Suppose a requested reader at month `t` needs a producer at `t+k`. With clock `month + delay`, require `delay(reader) ≥ delay(producer) + k` for every active fixed edge. At equality order the producer first within that tick. A future read by one month requires either a terminal producer with a legal domain or the exact source guard. Never silently clip the final read. For a helper choosing `t` or `t−13`, retain both relations and the predicate. A history bound of 13 alone says nothing about same-tick ordering. Prove the slot stays live until the last use under the chosen order. Delay, history depth and occupied slots are different quantities. For a true backwards recurrence try the reverse direction, then a proven demand traversal if permitted. Reject contradictory required fixed constraints with the offending edge.

**Configuration precedence.** Contract and model semantics govern admissible work. A checked input declaration can refine unknown bounds. A target requirement can restrict which implementations qualify. Optional hints and sample history can only rank remaining choices. Reject conflicting required facts, unknown fields or impossible combinations before effects. Keep the schema small by separating these concerns.

| Author supplies when needed | Compiler derives and reports | Failure or change |
|---|---|---|
| Receiver, argument schema, axis units, available tables and legal input bounds | Effective calls, types, conditional domains, key maps and validated capacity checks | Prove capacity for every admitted key. Reject holes and out-of-domain requests before lookup. Widening the contract requires a new proof |
| Named output calls, axes, offsets, ordering, horizon and first-hit semantics | Required roots, exact active region or guarded demand, forward/reverse control, internal handoff | A change to a result selects a new closure even if code can be shared |
| Phase at an event, state fields, child and scenario bindings, resource effects and commit policy | Task order, snapshot dependencies, invariant data, barriers and reduction sequence | An unknown effect forbids speculation, reordering and unsafe sharing |
| Region policy `off`, `prefer` or `require`, required placement and numerical profile | Legal alternatives, selected path, reason for each split or refusal | A required ISL region fails if ISL is absent or cannot prove a legal implementation. Record private method use under `prefer` before any effect |
| Optional workspace, reuse or binding budgets, layout and partition preferences | Storage proof, bound scope, chosen physical layout, observed use and costs | A smaller budget may trigger a safe alternate plan before work. Never truncate the domain, lose an output or repeat an effect |

Keep proposal syntax illustrative. An author should not normally specify phase order, slot indexes, compiler temporaries, a tuned kernel or a product-specific compiler switch. Report required facts separately from model edits and optional tuning. The compatibility test is a renamed, independently edited model plus a different configuration using the same compiler revision.

### Guide 2.2 design

**Design basis for Guide 3.0.** Use the [M1 work order](M1_PLAN.md) to challenge this split before implementing a wider compiler.

The model defines what the answer means. A small, versioned configuration says which data, dimensions and results a build admits. The compiler proves how to execute those definitions. The runtime checks each actual book and request. A compiler developer should be able to remove the insurance examples and still explain every shared rule.

#### The boundary between formula, configuration and compiler

Use three questions in order. Does changing the rule change a financial answer or its timing within a projection? Put the rule in a named formula. Is it a fact an author or data provider can state and the loader can check? Declare it once. Configuration can describe bounds and encodings. It cannot change arithmetic, event meaning or aggregation. Does correct execution depend on it regardless of the model? The compiler or runtime owns it. When the answer is unclear, keep stock and compare one alternative at a time.

| Aspect | Formula in lifelib | Per-model configuration | Shared compiler and runtime |
|---|---|---|---|
| Scope and inherited names | Use normal Python names, defaults, local variables and overrides | Identify receiver and published roots. Declare a role for an ambiguous parameter. | Resolve each use in its defining scope. Preserve receiver, locals and builtin identity. A local called t cannot silently become the caller's month. |
| Key domains | Define which policy, fund and time the calculation uses | Name axes, types, finite labels, valid ranges, holes and actual counts. Distinguish capacity from legal keys. | Infer simple bounds. Check the rest before coercion, forwarding or lookup. Map sparse labels to dense positions. Check allocated and retained bytes. |
| Input binding | Keep business conversions and exceptional financial defaults explicit | State required headers, units, missing-data rules, order and variation permitted within one specialization | Decode original files or equivalent typed buffers. Reject bad types or counts. Rebind compatible content without a build, including a same-path replacement. |
| Time and conditional reads | Specify entry, maturity, anniversary, previous or next period and lazy branches | Declare horizon, event origins, endpoint convention and any bounded lead or lag the compiler cannot derive | Preserve actual arguments, read order, producer validity and last consumer. Prove schedule legality and suppress unneeded reads. Never infer demand from zero amounts. |
| Scans and recurrences | Own the predicate, direction, reset, base state and financial meaning of “never” | Select the output, scan range and permitted state, including how dates map to keys | Schedule a recognized recurrence or first match. Use a private checked method when simpler. Avoid guessing from Cell names. |
| Irregular and nested models | Define event cash flows, child state, valuation order, shock meaning and weights | Specify child axes, scenario identifiers, snapshots and output order | Reuse immutable inputs, isolate child state, prevent stale trial writes and group only compatible work. Keep requested order independent of execution order. |
| Arithmetic and precision | Own discount conventions, signs and business rounding. Name a stable equivalent formula only after a reproduced discrepancy. | Record units, required outputs and the approved profile per variant and measure | Preserve grouping and demanded reads. Use validated native operations and deterministic reductions where required. Compare against an independent oracle. Keep unresolved precision held. |
| Reports and interactive results | Define the measures and aggregation semantics | Declare aliases, selected series, validity masks, units, ordering, weights and grouping | Verify schema. Share eligible computation across requested outputs. Return typed results with explicit lifetime, views and cancellation. CSV is optional. |
| Speed and placement | Keep economic rules independent of threads and devices | Name the supported build and target, with a measured override only when justified | Generate direct reads, choose storage, parallelize, dispatch CPU or CUDA and account for copies. Keep scheduling heuristics and machine IDs out of authored formulas. |

#### How one program reaches two builds

##### Resolve once, in the correct scope

Inventory the effective formulas, inheritance and reference identities. Collect assigned names before resolving any expression. Track a local, parameter, model reference and builtin as distinct symbols even when spelled alike. Reject an ambiguous or unassigned read before evaluating any boundary input. Never turn a missing builtin and a present reference holding None into the same binding.

For each operation keep its typed operands, receiver, source location and ordered read occurrences. A read carries the producer, actual arguments in the defining scope, demand condition and possible failure. A small example shows why. When a caller uses month 1 and its helper assigns a local month 2, both the helper's argument and its branch use 2. A backend must consume that decision directly. Reconstructing it from an expression string risks using 1.

Treat reads of raw columns differently from calls that can fail. Validate structural requirements at binding. Compute a fallible expression only under its guard for the requested closure. A broken input calculation reachable only from report B must not spoil report A. If that distinction cannot be established, reject the specialization with the source location.

##### Choose storage from the request

**Recursive build.** Start with roots and checked domains. Prefer declared types, actual input extents and verified bounds over tracing. If facts remain missing, name them and allow a minimal sample to restrict the published Cell list. An observed key range alone proves no bound. Provide a pre-lookup guard for every exposed and forwarded access. Inline a private, pure fee helper when semantics allow. Otherwise prove an explicit finite mapping or reject that build. A floating amount cannot silently create an unbounded cache.

**Report build.** Start with the chosen outputs and walk backward to actual demand. Give the Integer Set Library (ISL) proven affine relationships, domains and offsets. Check its phase order, delay and lifetime solution independently. Keep conditional reads and non-affine exceptions explicit. For a first proof store distinct logical months with presence bits. Only then substitute scalar retention, a ring or a tile once the last required consumer is known. A stored zero is valid. A missing producer is a fault.

**Partial conversion.** The author selects results. The planner may use a checked private recursive method inside a report when a schedule cannot express it cheaply. A finite cap can limit work or storage. It cannot identify every legal dependency, guard or last use. Require a complete boundary of arguments, results, effects and cost. Compare the split with the full scheduled control and remove it if redundant. No new collect syntax, public hybrid mode or fallback access to Cells.

##### Generate the operation in its host

Bind a proven read at generation to a constant, typed field, bounded history access or native checked call. For example, a current-period count can become a direct state-field load. The prior-period version requires a different coordinate and a presence test. A variable fund key requires checked mapping. Carry explicit validity and first-fault behavior. Check a fallible result where demanded. Reuse that fact only for an unchanged copy under the same guard, type, precision and binding. Preserve ordered reads even when multiplied by zero. Sequence potentially failing operands explicitly in C++.

Generate from those operations directly into the retained phase interface. Keep the worker's grouping, arithmetic, reader and fold fixed for the comparison. The production compiler must derive its own bindings. Emit constants from authored formulas and derive field positions from verified layouts. Reject compiler branches that recognize a product or fee literal, hand-assigned slots, text patches and hard-coded phase counts. Use the existing narrow scalar compiler as a semantics witness. Retain one production resolver and one source of dependencies across targets. Avoid a universal intermediate language project.

Key the compiled artifact by program, declared contract, specialization, precision, backend and toolchain. Keep file paths and compatible book contents out of this identity. Identify each binding by the actual build and validated inputs. A request records the active program revision and loaded build, binding, scenario, parameters, request token and either the root with typed keys or the ordered report list. A cache entry belongs to a calculation in this context. A publication token additionally distinguishes two identical requests. A formula change invalidates affected code. A moved path or new compatible book opens new inputs with fresh caches. Selecting already shipped reports never requires a build. Fail an incompatible bind explicitly and prevent stale publication.

Keep the small versioned C interface. Return owned typed buffers with names, types, axes, units, masks and order. Compare a C++23 view with the existing C++ client without moving the whole toolchain. Python retains the owner for borrowed arrays. Publish a requested group only after every member succeeds. The dashboard accepts only the latest request token for the active revision and binding. A late result after an edit to the same book must be discarded. Release memory after work and views finish. No promise to keep an old session callable. Require separate evidence before adding a persistent service or a mandatory table library.

#### Decisions on actual model changes

| Case | First choice | Cheaper local alternative and decision test |
|---|---|---|
| MYGA expenses | Keep stock and the separate fee-edit control intact. Bind current values directly. Do not make authors remove backend dispatch. | A separate variant can share the in-force count after acquisition and maintenance if purity is proved. It changes the read count, so never substitute it for the two-read control. Verify inactive and active first-fault order. |
| DIA survival and premiums | Check premium coordinates, absence, padding and tie order in the binder. Keep the event definition and both lives in the model. | If sparse event queries resist scheduling, compare named payout and commutation survival helpers. Check before, at and after the event, never commuted and accelerated instalments. A carried value is not automatically the event value. |
| VA and VUL funds | Declare actual counts and ordered identifiers. Allow inactive padding and prove that only valid lanes are read. | Prefer small named withdrawal and fee-reset recurrences over duplicating account formulas for each layout. In a constructed case with the sole withdrawal in month eight a whole-year query in month two is already true. A running flag is false and cannot replace it. |
| ULSG grace and mortality | Keep the lapse rule and cap endpoint in the model. Use ordinary checked offsets and a key at the exact cap. | Trial a grace-expired helper under entry, previous-lapse and inclusive end guards before writing a general latch transformation. Test a changed endpoint and every birthday phase around the cap. |
| FXWholeLife Japan | Try a reverse scan with an explicit horizon and identical recurrence order. Keep the inclusive first-hit rule distinct from UK scans. | Trial the two historical balance helpers and one changed caller for dense suffix requests. Test 1, 11, 12 and 13 months and a single query. Retire the helper if the stock formulation is as clear and fast. |
| FIA and other terminal reads | Specify the required future month and terminal rule. Prove the producer exists even beyond the final public month. | Do not shorten the dependency to fit allocated history. A terminal-only case must fail if its producer is removed. |
| Nested DV01 and feedback | Define base case by key, requested shock order, child state and trial decisions. Declare state layout and identify the authored aggregation. | Keep precision rewrites separate from scheduling changes. Test a stable local expression against higher precision before extending a compiler rule. A base-last request or unequal weights cannot silently reuse the first case. |

##### How to choose the least costly owner

1. Reproduce the stock failure or measured bottleneck on a named book. Identify the smallest offending expression and its callers. Keep stock recursive execution available.
2. Compare unchanged stock with checked declarations, a supported private method and one local formula variant where appropriate. Measure required new shared rules, affected models, maintained functions, extra configuration, independent tests, memory, edit latency and consumed throughput. Remove each change in turn. A smaller number of edited formulas is a preference, not an acceptance target.
3. Prefer a small clear formula for isolated financial reasoning. Prefer a declaration for a verifiable fact. Invest in a shared rule when it prevents a correctness failure or handles the same mechanism in distinct models without name tests. Challenge it with renamed inputs and an independent counterexample. No optimization needs to speed every model. Unaffected models should pay no mandatory runtime cost.
4. Record each proposed model variant in the lifelib compiler register with source revision, parent, mode, changed Cells, owner, test and retirement condition. Separate optional speed, report conversion and precision edits. Promote no variant until its own equivalence and cost checks pass. Do not silently fall back to another variant.

**Repository boundaries.** Keep live semantics and unrestricted Python export in modelx. Put authored variants, declaration examples and the model register in lifelib. The modelx-cython compiler owns resolution, planning, generation, binding and shipped clients. The benchmark toolkit owns independent controls, workload definitions, raw observations and replay. Keep protected materials, generated references and machine evidence outside the public checkout.

## 3. Types, ranges and profiling

### 3.1. Why the prototypes used different techniques

**Recursion itself requires no sample trace.** The #63 compiler translates a broad collection of Python methods with open-ended calls and few explicit signatures. A sample is an inexpensive way to observe receiver classes, arguments and results. The monthly planner starts with a bounded report, a known axis and an allowed set of operations. It already has much of the information #63 tries to learn from calls.

Both approaches can use static analysis, explicit types, a real book at binding time and optional optimization profiles. A fixed loop often needs **stronger** dependency guarantees than a direct call. A single observed run cannot establish them. Sample profiling here means collecting compiler evidence about types, shapes or costs. Static analysis of possible reads and writes supports scheduling. Neither mechanism exposes modelx's runtime `precs` or `succs` facilities.

| Fact | Keyed method, including recursion | Scheduled loop |
|---|---|---|
| Argument and result types | Required for typed methods, cache keys and values. Python can retain an object representation | Required for operations, buffers, carried state, outputs and reductions |
| Valid key | Validate the declared domain at both entry and forwarded calls. Keep ordinary Python unrestricted. | Need an enumeration of required keys or a verifiable termination condition |
| Actual demand | Emerges from nested calls | Requires exact predicates, a bounded domain or a demand-driven traversal |
| Values and indices | Check indexing, detect cyclic requests and control stack depth | Also justify read order, lifetimes, parallel writes and array bounds |
| Cache strategy | Compiled queries use dense slots with readiness and checked finite mappings. Profiling cannot justify a fallback. | History and reuse determine whether to use a scalar, ring buffer, array or recomputation |
| Unknown dependency | Python method where allowed, a supported native keyed operation or a diagnostic | Reduce the region, prepare an input, traverse dynamically or decline that transformation |
| Independence | Required for concurrent calls sharing data | Required for every parallel axis and the merge of partial results |

### 3.2. One example, two implementations

```python
def balance(t):
    if t == 0:
        return opening()
    return balance(t - 1) * (1.0 + rate(t)) - payment(t)
```

Suppose `opening`, `rate` and `payment` return FP64, `t` is an integer, `0 ≤ t ≤ H`, and the tables cover 1 through H. The base case and induction step establish FP64 for `balance`. A recursive call to `balance(12)` checks the argument and decreasing step. A cache hit takes one lookup. A cold request descends to the base case or an earlier saved value. Deep recurrences can use an explicit work stack.

A selected report requiring the month-12 balance can compute months 0 through 12 in increasing order with one carried value. A full-series report also needs an output array. Reading `balance(t-12)` for `t >= 12` adds history. If a contract table determines the next date, a ring buffer needs a proven bound. If an early event returns zero without reading `rate(t)`, the loop must preserve the guard. A single sample book cannot rule out those events.

Distinguish four quantities. The **domain** defines legal calls. **Demand** identifies values required by the current request. **Capacity** describes a specific buffer. The **observed range** summarizes a past run. Observing months 0 through 11 might suggest a 12-slot window. Month 12 requires growth, a general implementation or a check against a real contract limit. Exceeding a cache size alone never invalidates a legal argument.

### 3.3. Derive facts once

1. Read field schemas, axes, shapes, Space parameters, declared outputs and external signatures. Normalize intervals to `[lo, hi)` with a named calendar. Track offsets and terminal points separately.
2. Resolve calls against receivers and include dependencies of every reachable branch. Identify standard functions through their bindings. A function named `sqrt` may be user-defined.
3. Infer expression, argument and local types for the supported Python subset. Start from inputs and base cases. Iterate type joins across mutually recursive groups until stable. Report the smallest missing declaration where ambiguity remains. Keep the analysis bounded to the supported language.
4. Record the origin of each assumption. Check declarations at the boundary, retain derivations for inferred facts, tie book facts to an input version and treat profile observations as hypotheses. When actual inputs contradict a contract, report the failing coordinates.
5. Derive possible and required reads, index transformations and time dependencies. Decide where an explicit schedule helps. A native keyed method can handle a dynamic index even when no fixed loop is available.
6. Specialize from guarantees. A profile may suggest a guarded fast path if the other path implements the same contract. In a standalone native build both paths must be native. In a report build neither path may widen the interface.

A Cell has a stable result type within a specialization. Join integers and floating-point values only when the required semantics survive. Indices, booleans, categories and amounts play different roles. Test negative indexing, floor division, remainder signs, `-(t == 0)`, conditional expressions, rounding including negative digits, powers and domain errors. Keep arbitrary dynamically dispatched objects in Python or require an explicit conversion contract.

### Financial integer arithmetic

**Owner decision.** Financial models are expected to stay within the supported integer range. Integer overflow handling is out of scope. Do not build special arithmetic, overflow branches or an overflow test campaign for model formulas. Retain ordinary index, buffer, shape and allocation bounds at runtime boundaries. Those protect memory and the validity of the request.

### 3.4. Evidence and proposed policy

A probe inspected the #63 analyzer's choices for Projection methods. Importing without calls provided a control with an empty history.

| Metric | Term US, one table | Term US, full scenario | MYGA US, one table | MYGA US, full scenario |
|---|---:|---:|---:|---:|
| Formulas observed | 51/64 | 64/64 | 109/160 | 160/160 |
| Result type more specific than `object` | 50 | 56 | 108 | 146 |
| Dense cache selected | 34 | 37 | 76 | 93 |

After import alone all 64 and 160 results remained `object`. These counts reveal how this analyzer depends on the sample. They establish neither speedup nor a general requirement to sample. Formula coverage also leaves branch coverage open. Some labels legitimately need a wider type because they admit strings, numbers or missing values.

With sample execution and instrumentation disabled, a separate check on 28 adapted SEC models produced 28 main plans, 293 columns and three additional date searches. Two regions with explicit outputs also bypassed table parsing. Generated Cython agreed with live modelx on 3,466 Term and 48,294 DIA values, with separate checks on totals. This demonstrates a limited code generation path. The input reader ran for all 31 plans and could invoke Data or read files. The planner still needed types and sizes.

**Decision for v3.** The build has no mandatory sample script. Keep the schema, optional profiling, calculation contract and independent verification workload separate. Implement the unprofiled path first. Add profiling where uncertainty has a measured cost. On the same inputs compare an explicit schema alone, a schema plus a short profile and a full sample. Measure preparation time, hot method types, memory and speed on held-out data. Test that observed calls alone can never justify an index bound, branch exclusion, parallel write or expansion of the declared domain.

## 4. From the author's model to an executable program

### 4.1. Lifecycle and proposed interface

The following names are provisional. The first end-to-end implementation must preserve the behavior even if the syntax changes.

```python
# Recursive execution. The compiled package publishes its admitted Cells and dense dimensions.
recursive = prepare(model)
a = recursive.bind(book_a)
value = a.Projection[0].net_cf(12)
other = a.Projection[7].premiums(6)
b = recursive.bind(book_b)
recursive.export("forecast_cells", target="python")

# Loop-enabled execution. Only the selected report is public.
reports = {
    "net": {"space": "Projection", "rows": "idx", "series": ["net_cf"]}
}
blocks = {
    "Projection": [{"time": ("t", "proj_len"), "series": ["net_cf"]}]
}
report_program = prepare(model, reports=reports, blocks=blocks)
r = report_program.bind(book_a)
series = r.run("net", rows=[0, 7])
report_program.export("forecast_reports", target="python")
report_program.build("dist", target="cpp", products=["library", "cli"])
```

Each preparation follows the useful property of PR #2. It creates a new independent object from a live model, including after formula edits, without an intermediate file. A program can carry default data. Equivalent preparations can share immutable analysis results for the same model revision. Each binding owns its state.

In recursive execution `a.Projection[7].premiums(6)` is legal inside its declared domain even if no sample ever called it and the report declaration omits it. In loop-enabled execution `reports` defines the entire output surface and `blocks` suggests regions to optimize. A simple declaration can specify both when the region is unambiguous. A loop build must select at least one report. Changing a region's implementation leaves its report contract intact. Passing `blocks` alone cannot create a recursive object with an implicit reporting interface.

The report call specifies batch demand before entering the hot path. Avoid creating a DataFrame or one Python object per policy along that path. The report instance has no public `Projection` accessor, including after a run that computed `net_cf(12)`. An unknown report such as `r.run("premiums")` fails even if the underlying calculation exists. A caller needing both interfaces instantiates two separate objects.

Python export saves the selected program, resolved bindings and dependencies. Importing the package creates a factory for instances with the same contract. Test after closing the source model and on a host without modelx. Include inheritance, calls from other formulas, ItemSpace deletion and recreation, two books and concurrent instances. Run positive and negative interface tests before and after export, including attempts to trace dependencies and overwrite Cell values.

### 4.2. Snapshot and name resolution

The snapshot contains the definition tree, formal parameters, input references, formulas with source locations, external provider methods and permitted effects. Parameterize code by keys so preparation need never enumerate all potential ItemSpaces. For constructors returning dynamic references, define the permissible names, types and ownership. Where that schema defies static analysis, use Python if the target allows it or require an explicit adapter. Never publish an incomplete instance after failure.

Distinguish a definition's identity, its binding to a receiver and the coordinate of a value. If `Derived` overrides `premiums`, its inherited `net_cf` runs in the context of `Derived`. Changing a relative reference invalidates its consumers even if the formula text stays the same. Preserve sharing within a snapshot and isolation across snapshots.

A live assignment such as `cell[0] = 20` has no equivalent in either prepared contract. Keep live overrides and their dependency history out of the snapshot and its cache. Document the difference when preparing a model with active overrides. Express a lasting adjustment as a declared model input or a new formula revision and prepare the model again. Avoid override masks in hot reads.

### 4.3. Choosing and scheduling regions

1. Start from the declared Cells for a compiled recursive artifact or from the selected reports for a loop-enabled artifact. Within the report closure, consider explicit region candidates. Identify reachable formulas, external inputs, policy and time scalars, dependencies, keys and predicates. Classify pure expressions, data preparation, external calls and effects.
2. Analyze mutually recursive groups. Distinguish a dependency cycle within a month from a valid read of a previous step. For each read establish that the producer is available under a legal order. Include terminals, initial state, negative offsets and series with different starting points.
3. For eligible report regions start with the ISL prototype's monthly and multidimensional analyses. Use ISL at preparation for domain, dependence, schedule construction and verification. Evaluate a direct acyclic order as a narrow shortcut only on the same facts with the same verifier. A failed proof cannot be bypassed by choosing that shortcut. Keep one planner and one Plan.
4. Assign each value a unique owner. Opaque fragments can retain an ordinary method call or use a bounded demand-driven traversal with an explicit stack. Compose the report from blocks with defined inputs. A fully native report may include recursive methods.
5. Decide which block results are needed immediately or later, which can be reduced and which need storage. Determine the last read and logical lifetime. Verify proposed physical slots separately. Record reuse decisions, barriers and parallel requirements in the plan.
6. Verify the plan independently. Each published output has exactly one valid write path. Every read has an initialized producer under its predicate. Conditions, failures and results match the contract. Replay a serialized plan in a fresh process with a different hash seed.

Three local policies control region selection. `off` disables the optimization for a comparison. `prefer` allows ordinary methods and requires an explanation for regions left unconverted. `require` specifies the outputs and implementation required by a test or deployment. None changes the public contract. Native closure and complete conversion to loops are independent requirements. Select a compatible implementation for a different input shape **before** the first effect. Never hide a formula error, partial write or device failure by rerunning a calculation.

### 4.4. Boundary between a method and a loop

A value's logical key includes the binding revision, receiver with its ItemSpace chain, Cell, normalized arguments, scenario and, when relevant, trial and state phase. Instance ownership and offsets can encode these fields without allocating a key object per month. Program records the source cache policy. Memoizable calls may share an equivalent completed coordinate. An uncached or effectful invocation retains its occurrence and order. Test two equal calls returning successive values and an inactive third call. The following interactions occur **inside** a report calculation. Internal publication never creates public Cell access.

| Situation | Execution rule |
|---|---|
| First read of a series | Determine the active range, compute in private memory, validate and publish completed ranges once |
| An internal method first needs a single month | Continue the pass if sufficient state exists. Otherwise preserve completed values and choose a compatible route before work begins |
| A Cell calls a loop-backed computation | Read shared storage or use a borrowed view. Avoid reentering the calculation through a public interface |
| Another thread needs the result | Prefer worker-local ownership. Shared entries have one writer. Prove acyclic waits or detect wait cycles across workers as well as self-recursion. Wake waiters on failure and cancellation and test a fresh retry |
| Error or cancellation | Discard incomplete writes, report the coordinate and stage and retain independent committed results |
| Table tail | Never publish padding zeros as Cell values. Apply the terminal rule separately |
| Release | Keep the buffer alive through its last reader. Release internal ownership when a value expires or an ItemSpace is deleted. Returned views must retain storage or use copies |

Six partially converted original SEC models recomputed 285,953 of 300,417 returned values. The 95.2% figure measures value count. Actual time loss needs a separate measurement. A useful DIA boundary covered `lives_if(t,1)`, `lives_if(t,2)` and `lives_if_last(t)`. Transferring 48,294 active values required only 56 further evaluations of these series. Publishing padding out to the table width caused 72 errors on 24 of 26 policies. Test these cases before integrating the complete SEC suite. Record repeated work at the boundary, elapsed cost and deliberate recomputation to limit memory separately.

### 4.5. Frequent edits and builds

| Change | Retain | Reconsider |
|---|---|---|
| Unrelated formula edited | Independent calculations, code and schemas | Changed node and its own consumers |
| Base Space method overridden | Independent and already overridden branches | Effective receivers, inherited calls and reverse dependencies |
| New book within the schema | Program, plan and binary | Binding, values and dependent tables |
| New curve | Compatible independent arrays | Dependent market keys, scenarios and results |
| Embedded constant, type, bound or calendar changed | Proven independent parts | Validity of the specialization. Select a compatible one or prepare a new one |
| Only CPU team size changed | Code and logical plan | Range partitioning, workspace and reduction order |
| Report selection changed | Shared definitions and independent analyzed regions | Public report schema, reachable closure, code and package manifest |

The analysis key covers canonical source, receiver, environment and rule versions. The plan key adds the execution contract, reachable definitions, report properties if applicable, schema, proven limits and numerical contract. The binary key adds generator, toolchain, flags, target architecture and ABI. Results carry their own data revision. Widen invalidation whenever a dependency is uncertain. Introduce persistent caching after demonstrating safe in-process reuse. In the interactive path retain only requested diagnostics.

## 5. Keeping configuration small for complex models

Ask the author for facts that the compiler cannot infer unambiguously. Keep performance hints optional. Attach declarations to a Space and apply inheritance rules that the compiler can verify. Record the original declaration, the effective defaults and the reasons for the resulting choices. Keep product conventions in the model.

```python
dia = {
    "time": ("t", "proj_len"),
    "series": {"l1": ["lives_if", 1], "l2": ["lives_if", 2],
               "last": "lives_if_last"},
}
valuation = {
    "time": ("t", "HORIZON"), "series": ["net_cf"],
    "backward": ["pv"], "scalar": ["liability_pv"],
}
actual = {
    "time": ("t", "HORIZON"), "series": ["net_cf"],
    "snapshot": {"policy_state": "snapshot_months"},
}
```

These declarations describe calculations within a report. Only the selected reports and their declared fields are visible to a caller of a loop-enabled artifact. An intermediate series or snapshot stays private unless the report includes it.

`series` accepts simple names or a mapping from output names to calls. Both forms lower to the same operations. Preserve explicit index shifts, including the +1 offset on two FXWholeLife outputs. An adapter can expand a simple declarative table. For complex tables the author supplies the mapping. Replacing an entire `result_cf()` requires agreement on semantics and every promised column. The public API has no product-specific `cashflow_report` operation. Capturing model state at selected dates is independent of type profiling.

### 5.1. Evidence from SEC configurations

In the full historical adaptation, 17 of 28 products had extra parameters. Two of the remaining 11 already had formula changes. Across 13 products, 67 definitions were added or modified. A separate experiment that minimized edits found the following distribution.

| Products | Requirements beyond the selected output and horizon | Examples |
|---:|---|---|
| 16 | No additional planner settings | MYGA US, Term US and others |
| 3 | Existing key dimensions | IP UK `(t,z)`, IUL US `(t,k)`, WholeLife JP `(t,s)` and `s` |
| 3 | Ranges checked on input | LTC JP `annuity_max=2…10` and the k axis. Cancer JP `cycle_months=1…24`. IncomeTerm JP `guar_m=24…60`, `t_entry=0…120`, `duration_mth_init=−120…898`, `term_m=12…840` |
| 1 | State captured at an event | Annuity JP |
| 2 | Actual element count | VA US `fund_sub_count_max`, VUL US `subaccount_count` |
| 3 | Additional scan and date conversion | ULB UK, WP UK and FXWholeLife JP |

In this narrower configuration, 19 products needed no new planner settings and nine did. Other models may have different minima. Nine declarations are easier to audit than product heuristics in the compiler. MYGA illustrates the distinction between capacity and demand. Its historical book produced a result width of 495 with a key capacity of 1,322 for `t`. Each policy's `proj_len()` determines its own domain. Check a new book before reusing a maximum observed on an old one.

The three extra scans have different calendar semantics.

- **ULB UK** finds the first `av_pp <= depletion_threshold` starting at `max(0,-duration)`. For an eligible step before maturity, convert the step to `hit+duration`.
- **WP UK** uses `units <= 1e-9`. The contract type and withdrawal determine the starting point. Require `0 ≤ hit < 1357`. Both UK models use `horizon+1` when there is no eligible event.
- **FXWholeLife JP** checks `target_hit >= 1` up to and including `proj_len()`. Return `proj_len()+1` if the goal is disabled or never reached.

The model supplies these distinctions. The common runtime implements a first-match scan and passes the resulting vector as input. Native builds require the date conversion to use supported operations or a native provider.

### 5.2. Measuring the cost of tuning decisions

Five earlier products selected cache keys explicitly and five specified a reuse budget. One product used both. In 72 paired observations, removing an individual hint slowed execution. Endowment JP went from 0.652 to 407.096 ms. A simple automatic alternative recovered nearly the original speed at the cost of increasing workspace from 12,096 to 327,584 bytes. For IP UK, isolate preparation of key arrays and fusion of sums. For LTC JP, inspect the triangular domain of `care_surv`.

In an experiment affecting 24 definitions, the sum of medians across 28 books rose from 44.85 to 80.82 ms. A configuration affecting 47 definitions went from 45.90 to 47.99 ms and still slowed IP UK by a factor of 1.66. Each configuration had its own control.

Minimize required settings. Remove a hint only after comparing the same graph and inputs, checking memory at 1, 2, 4 and 8 workers and assessing GPU feasibility. Start with simple rules for single use, reuse by a later phase and bounded history, plus an explicit budget. Require a separate experiment to justify a more elaborate automatic cost model.

## 6. Native C++ delivery without Python on the target machine

**Capped recursive execution.** For independent policies use one reusable parameterized Space per worker and parent by default. The cap limits live instances. A dense cache belongs to the active instance. Never allocate one for every policy. Hold immutable inputs, compact request keys and owned answers separately. Validate the batch without retaining receiver pointers, then evaluate contiguous requests in caller order.

- On reassignment invalidate old handles, nested children, readiness and fault state before binding the new policy. On failure withhold the partial result. Hits leave creation order intact. If more than one live context is necessary, size from simultaneous demand and reuse the oldest created slot. Refuse to overwrite an active victim.
- Recompute valid evicted keys on fresh recursive calls. Reject stale handles. Preserve all declared Cell and key checks. A cap cannot expose an internal Cell from a report-only build.
- Test alternating policies, unseen valid keys, nested invalidation when applicable, an active victim and a poisoned inactive branch. Count live instances, rebinds, hits, recomputation and peak memory. Distinguish a resident hit from a second traversal that recreates evicted contexts. Preserve the original first-answer and source-edit checks.

### 6.1. Native eligibility follows the public contract

A **compiled recursive** package must provide a complete native implementation of each declared Cell across its admitted domain. A valid Python key outside that domain is rejected. Ordinary Python export keeps unrestricted source-valid access.

A **loop-enabled** package exposes only the reports selected at build time, with their declared parameters and output schemas. Check the full dependency closure of each report. It may include direct recursive methods outside scheduled regions. Those methods remain internal. The package has no public Cell lookup, graph inspection, ad hoc report construction or recursive fallback on an unknown report. An unrelated Cell outside all selected reports can remain unsupported.

For each required root, follow the entire path from decoding inputs to returning a result or error. Include ItemSpace constructors, dynamic references, helpers, tables, validation, events, reductions, calendar conversions and output formatting.

| Operation | Permitted implementation | Admission condition |
|---|---|---|
| Pure expression or recursive read | Generated C++ host or CUDA device method, typed cache or explicit stack | Resolve all calls. Establish how evaluation terminates, which ranges it can access and how to handle memory exhaustion |
| Verified traversal | Generated CPU loop or device kernel | Satisfy read and write dependencies and check bounds |
| Immutable resource | Table, constant or index serialized at build time | Include every dependency in the key. The resource must remain valid after supported dashboard edits |
| Dynamic input | Application data, caller-supplied arrays or native preparation module | Validate version, units, sizes, shapes, categories, calendar, missing values and ownership |
| External function | Versioned native implementation with declared effects and a paired reference test | No Python callback. Specify supported targets and error behavior |
| Dependency on arbitrary Python | Build-time rejection of the affected artifact | Report the call chain, source location, unsupported operation and smallest viable replacement |

A fixed lookup table read with `pandas.read_csv` can be prepared during packaging. If users can load a new book at runtime, supply a supported decoder or a public input-buffer contract. The CLI must accept at least one real input and output format with a documented schema, without invoking a Python converter for every new book. Likewise, a curve edit must invalidate a table derived from the previous curve.

For dynamic selection from a finite set of functions, compile the allowed alternatives and validate the tag. Reject arbitrary imports by name. An unsupported operation on a reachable branch blocks delivery even when no sample exercised the branch. Only a guaranteed constraint can exclude it. A mandatory negative test puts a Python call behind a rare condition and expects rejection **before** packaging. Also test an unrelated unsupported Cell. It must block a full recursive build while leaving a report-only build eligible if it cannot reach that Cell.

### 6.2. Package contents

- **Model library.** Provide a C header with opaque handles and fixed-width numeric types, a shared library for the target platform and, where useful, a static library and thin C++ RAII wrapper. Keep internal classes and STL containers behind the ABI.
- **Standalone executable.** Link the same model object code with argument parsing, file or stream handling and diagnostic exit codes. Do not start a server or interpreter by default. Build each target artifact separately from the same sources. Python independence and fully static system linkage are separate properties.
- **Resources.** Include the applicable Cell signatures or report schemas, input schemas, units, axis IDs, category codes, table data, provider versions, precision choices, required libraries and licenses. Ship a ready-to-use directory. A fixed book may justify embedding resources in a single executable.
- **Manifest.** Record the execution contract and IDs for the model, program, plan, specialization, ABI and platform. Specify required CPU instructions, floating-point settings, size limits and accelerator requirements. Check the exact type and position of each field, even if the total byte count matches.
- **Developer kit.** Supply the generator version, a CMake project or equivalent, build commands, an embedding example, a test book, expected results and a mapping from errors to source locations. Keep these tools out of the production process.

**One implementation for Windows, Linux and macOS.** The compiler must run natively on all three systems. Use one compiler, one set of generated ISO C++17 sources and one CPU runtime. Do not introduce OS-specific implementations or select algorithms, formulas, cache semantics, scheduling or numerical behavior by operating system. Use standard language and library facilities. Keep toolchain selection, compiler flags, packaging and test launch commands in build and test configuration. Rebuild binaries for each target from the same sources. Include the toolchain, target ABI, macro definitions, language level and floating-point flags in the native build identity.

Use native Windows x64 with MSVC C++17 and precompiled CUDA on the development laptop. Evaluate C++23 views in host clients and optional C++17-compatible multidimensional views separately. Keep the C boundary stable and the CPU-only client independent of CUDA.

### 6.3. API lifecycle

The following names are provisional. Exercise the contract from two independent clients before freezing the ABI. A package implements exactly one of `cell` and `run`. Its description and public symbols must agree.

| Operation | Contract |
|---|---|
| `open` and `describe` | Open a package and return the ABI version, execution contract and applicable schemas. Reject incompatible builds or resources |
| `bind` | Create an immutable book. Borrow buffers only when the owner remains alive explicitly. Offer a copy for short-lived input |
| `prepare` | Bind static tables, indices and market arrays. Several isolated sessions may share one book |
| `cell` · recursive only | Resolve a Space path, ItemSpace keys, Cell name and arguments. Evaluate any admitted Cell on demand and return its typed result. No report registration is required |
| `run` · loop-enabled only | Accept a selected report ID and validate its declared parameters, such as rows, dates or scenario. Check book and request versions, work budget and output sink. Return the declared report or a structured error |
| `cancel` | Check cancellation between work blocks and major phases. A running GPU kernel may finish with its late result discarded |
| `release` | Release the result, session, book and model while accounting for in-flight calls. Memory is freed by the side that allocated it |

The minimal buffer ABI carries a pointer, length, type, layout and structure size. Add dimensions, strides and a missing-value mask for multiple axes. Check capacity, invalid overlaps and size arithmetic before writing. For an unknown result length, allow a size query or return a handle to a library-owned buffer. Report invalid requests, schema errors, domain violations, numerical errors, insufficient memory, cancellation and device unavailability. Catch C++ exceptions at the boundary. Select the first error by original request order and retain its complete record.

Neither interface exposes `precs` or `succs` tracing or Cell value overwrites. Those operations belong exclusively to live modelx. Changing a declared input creates a new binding or scenario.


### 6.4. Interactive dashboards

For a first browser client, use a native host process, a long-lived library and a thin transport layer. A desktop client can call the ABI directly. WebAssembly is a possible later target if all computation must run inside the browser. CPU and CUDA each need their own qualification.

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant H as Host
    participant M as C++ model
    participant W as Worker
    H->>M: Open package and bind book
    UI->>H: Scenario 31
    H->>M: Run selected summary report
    M->>W: Use prepared data
    UI->>H: Scenario 32
    H->>W: Cancel previous work if possible
    H->>M: Bind changes and request 32
    W-->>H: Late result 31
    H-->>H: Discard stale result
    M-->>H: Result 32 ready
    H-->>UI: Publish 32
```

Separate the model, immutable book, scenario and session caches. Request numbers are local to each client. Check data and model versions too. Ten slider positions should share a book and a worker pool. Coalesce frequent events, bound the queue, cancel superseded work and check versions before publication even if cancellation arrives late. A summary report returns only the aggregates it declares. An individual policy series requires a separately selected detail report or an explicit parameter in the report schema. A UI cannot ask a loop-enabled package for arbitrary underlying Cells. Streamed output carries a batch ID and an explicit completion signal. Never publish provisional pieces as a confirmed valuation.

Measure cold open, rebinding, a single rate change, selecting rows, two concurrent sessions and rapid repeated edits. Separate queueing, calculation, transfer, decoding and rendering times. For a **small interactive example**, the proposed first target is a warm p95 of at most 200 ms from the final edit to display. Freeze the actual request, book size, client and environment first. A full ALM book needs its own target, progress reporting and cancellation. There must be zero stale publications.

The [delivery example](native/README.md) includes a C++ library, an independent C client, a CLI and a [local page](native/web/README.md). Node.js handles transport only. One library performs the calculation without Python. The example uses a fixed synthetic book and handwritten code. Existing tests exercise HTTP responses and simulated DOM logic. Real browser rendering, generated model code, cancellation and a clean Python-free runtime remain qualification tasks.

### 6.5. Testing independence from Python

Build the package in CI with the compiler installed. Copy only declared artifacts into a minimal runtime containing the required system libraries. Leave out Python, modelx, Cython, the compiler and the source project. Disable networking for local calculations. Inspect dependencies and symbols, then run the CLI from a different working directory on two books. A separate program compiled against the published C header must load the library, change a scenario and verify the result. Permit loopback traffic only for the browser test. Record files opened and processes launched. An empty PATH, successful linking or absence of Python symbols alone cannot establish independence.

Test the public boundary in both directions. Query a valid, previously unobserved Cell with a fresh key in the recursive package. In the report-only package, verify that the same Cell has no public entry point, an unknown report fails before execution, and a request for an undeclared output cannot enlarge an existing report.

## 7. CPU and GPU parallelism

The primary qualification machine is a laptop with eight physical cores, 16 logical SMT threads and an NVIDIA GeForce RTX 3070. Require **1, 2, 4 and 8** CPU workers on distinct physical cores. Logical processors 0 through 7 may share cores. Record topology, allowed affinity and actual placement separately. Use the eight-worker series to measure scaling and repeated control runs to establish stability. Preserve historical 16-thread observations outside the required matrix.

### 7.1. CPU

At one worker, call the portfolio range directly. For parallel execution, use one pool or one OpenMP region per large range. Keep pool creation out of per-Cell, per-date, per-shock and nested projection work. Give each worker aligned state, buffers, an accumulator and an error record. Share the book and immutable market data. Check cache-line contention, page placement, preparation and copying costs separately.

Start with static ranges for uniform policies. The C++ prototype's dynamic queue assigns chunks of size `clamp(ceil(N/(8×W)),64,4096)` for N rows and W workers. Compare different orderings of the same short and long policies. In an earlier four-worker experiment, queueing helped the grouped book and hurt the alternating book. Let the driver select scheduling. Preserve original row IDs and error order after grouping. Compare queueing with static ranges and with partitioning by estimated duration.

For Python clients, establish array ownership before releasing the GIL over a large range of native work. Measure GIL-enabled and free-threaded Python separately. Include binding, ItemSpace disposal, source preparation and result packaging. Verify useful work per thread. For GIL-enabled Python, report limitations and actual CPU time. Eight processes do not count as eight threads.

### 7.2. GPU

Generate the shared arithmetic from the selected program and provide two drivers. The CPU keeps state local to each worker. Start the GPU comparison with one device thread per independent policy and serial months, using the published full-model configuration as a reference. For multidimensional calculations, a policy, snapshot and scenario may form one unit of work. Assign it according to the actual producer of its state. Test the prototype's 128-thread block size first and tune it empirically.

Lay inputs out by field, transfer an unchanged book once and inspect available memory before choosing a batch size. Measure local array costs and register spills. Group by horizon only if the benefit survives the cost of reordering. Inactive lanes still participate in required barriers. Reduce locally, then by block, then over partial results in a verifiable order. Record the original index, date, scenario, Cell and error code as one coherent record. Computing a minimum index separately from the identity of the failing formula can associate the wrong cause with the row.

Compare FP64 and FP32 separately. Use FP64 as the financial reference. Qualify FP32 for its own workload only after an independent comparison of every discrete decision and numerical checks at tolerances fixed in advance. A reduction in precision cannot count as a speed improvement. Preserve historical versions with incorrect decisions as negative controls, recording speed separately from correctness. A fast incorrect answer fails.

On the RTX 3070, synchronize before stopping each relevant timer. Measure execution on resident data, both transfer directions, end-to-end request time and a repeated scenario change. Separate context warmup. Check individual rows and totals. Exercise sizes 0, 1, 31, 32, 33, 127, 128 and 129, a partial final batch, the full portfolio and exhaustion of the configured memory budget. When the caller explicitly selects the GPU, report any inability to launch to both the caller and the checker. Never silently substitute the CPU. Device execution preserves the same report boundary as the corresponding CPU package.

### 7.3. Recursive C++ execution on CUDA

The recursive GPU package exposes the same `cell` operation as the CPU package. A caller can supply a single receiver, ItemSpace keys, Cell and arguments after preparation. No predefined report, known key set, minimum batch size or sample is required. Preserve the live model's conditional demand, inheritance, return type and errors. Neither tracing nor Cell assignment is available. Keep `cell` absent from every report-only binding even when its private implementation uses these methods.

Resolve native closure for **every** Cell, including dynamically selected callees, on the C++ host and device together. Record placement and required capabilities for each region. The host can validate requests, resolve keys, marshal inputs, control demand and publish results. For an explicitly device-required calculation, require its promised arithmetic to execute on the GPU. Reject incomplete required coverage at preparation. Distinguish an explicitly declared split between host and device from a fully device-evaluated formula graph. Never silently route an unsupported query to Python, omit it from the model or convert a requested GPU run into a CPU run. Test the standalone CPU package on a machine without CUDA libraries.

| Experiment | Where the recursion runs | Evidence and cost to test |
|---|---|---|
| Device-side evaluation | Dispatch a typed root on the device. A device method follows dependent Cell calls and memoizes completed values. Compare direct device calls with an explicit device stack where depth or storage requires it | Verify nested device evaluations and the selected branch. Measure stack depth, bytes per active request, local-memory spills, divergence and occupancy. Reject an unsafe depth or insufficient storage before publishing any result |
| Host-driven GPU batching | Generated C++ follows the demand graph. Group ready independent coordinates by device operation, launch even a singleton, then resume dependent calls after their results complete | Verify both host continuations and device-produced values. Count launches, synchronization points, transferred bytes, host scheduling time and batch waiting. Preserve request order and error identity |

Use the same logical queries, input versions and precision for both experiments and the direct CPU control. A batch is an internal scheduling choice. Never wait for a second caller to make progress. Keep incomplete coordinates private and prevent duplicate writers. Invalidate cached values when their inputs change. On device loss, cancellation or exhausted workspace, return the corresponding error and leave the previous published revision intact. Reuse of an earlier answer is a cache test and cannot demonstrate a device launch.

**Acceptance probes.** With profiling off and with only key 0 sampled, query the [M1 fixture](M1_EXPERIMENT.md) at unseen Derived key 7. In fresh sessions request `pv(0)`, inherited `fee(1)` and unrelated `audit(2)`. Verify each device result against the live model and independent arithmetic. Repeat in reordered groups with duplicate keys and after rebinding growth. Check the zero-horizon branch never touches a fee. Reject invalid keys, tracing and overwrites, and confirm unchanged valid results afterward. Exercise the same requests through the native ABI and CLI. Deny all three arbitrary queries in the report-only artifact, including after warming its fee cache.

Record the planned and observed route, root and region identifiers, cold or cached status, device launches, completed coordinates and which values the caller consumed. Synchronize before reading results. Disable the required kernel and require a diagnostic rather than a successful CPU answer. Compare cold single-query latency, warm misses, hits and independent batches separately, including host work, VRAM and both timers. A launch alone cannot establish that the device produced the returned value. Retain both strategies as experiments until correctness and full-workload cost justify a selection.

## 8. Nested projections, DV01 and feedback

### 8.1. Expressing nested work through reusable tasks

The author declares the parent projection, selected dates, named output state and its phase, child field bindings, explicit scenarios with a base key, and a final aggregation function. A first optimization may accelerate only `Valuation`. The remaining calls belong to `Actual` or `Outer`. A fully native package must also cover preparation and the controller. The narrow and full examples below are distinct declared reports for loop-enabled execution.

| Stage in Fumito's reference model | Data and required checks |
|---|---|
| Actual | 7 policies over 36 months. Verify the 11 → 12 transition, anniversary phase and actual cash flows |
| Snapshots | Dates 0, 12 and 24. Nine values per policy and date, 189 in total. For a shifted date distinguish opening state from state after the step |
| Valuation | 7 × 3 × 8 = 168 individual PVs. The inner horizon is 480. This model uses `pv(480)=0`, `liability_pv=-pv(0)` and base key −1 |
| Narrow report | Year 1 and the 5Y node. Two valuations per policy, 14 PVs, when the outer request proves these sufficient. Compare with the corresponding slice of the full matrix |
| Full report | 3 base PVs, 21 DV01 values, 21 CS01 values, 1,440 inner base cash flows, 36 actual cash flows and 189 state fields. Check all 1,710 values and separately verify the 168 PVs |

The model defines the sign of sensitivities, weights, CS01 calculation and shock sets. Pool flows before revaluation only with compatible weights per date and key and a permitted reduction law. Move the base key last and change the second policy's weights alone. Require correct individual valuation or refuse unsupported pooling before work. Test for state leakage by moving the base scenario to the end, changing curves and weights, injecting a failure midway and returning to the original book. Prepare market data once per complete key of relevant factors. Include policy or state in the key when either influences market preparation. Retain only the state needed to produce the selected outputs. A full backward series can require more memory than a reduction to one PV.

Qualify Fumito's dynamic version, version X with prepared references, the 42,000-projection Direct workload and the native pilot schedules separately. Their dimensions, dates, shocks and outputs differ. Speedups do not transfer across these workloads. In particular, a large-shock test cannot establish the accuracy of a one-basis-point sensitivity.

### 8.2. Asset and liability management

When a portfolio decision determines the next step, advance to the next exchange date, reduce the portfolio results, ask the controller for its decision and publish the chosen state. Every trial rate or strategy starts from the same committed state. Mutable caches and positions belong to one trial. Share market data only if its dependencies remain unchanged. The optimizer selects a result. Commit exactly one result per date. The model specifies how to handle nonconvergence. Native delivery also requires a controller that runs without Python.

Exercise two strategy variants, the rule that a later cash flow cannot cover an earlier shortfall, the first breach date, positions and BEL, rollback, prevention of double commits and a live W1 run. A saved log verifies decision replay. Measuring optimizer cost requires a live run. Policy computations up to the next barrier are independent only after checking writes and shared resources.

## 9. Operations, diagnostics and reliability

### Numerical acceptance

**Owner decision.** Judge every financial quantity against its independent reference within the agreed precision for that case, output and scale. Use the declared absolute, relative or aggregate rule. Differences inside the bound pass even if the floating-point bits differ. Binary identity and output hashes establish provenance and can help investigate a discrepancy. They do not determine numerical acceptance. When a required profile is undecided, record the observed errors and leave the claim blocked.

Keep exact checks for identities, ordered keys, domains, masks, discrete transitions and publication on success or failure. Check sensitivities directly. Agreement of two liability totals cannot establish agreement of their difference.

**Numerical policy.** For valid inputs the standard SEC check is elementwise `abs(x-ref) ≤ 1e-6 + 1e-10 × abs(ref)`. Preserve the stricter `3e-8 + 1e-10 × abs(ref)` bound in the three earlier pilots that used it. For Fumito's original DV01 workload check all 1,710 values with absolute error at most `3e-9`. Fix absolute and relative tolerances for scaled totals in advance. Set a separate error bound for the sensitivity itself near zero. FP32 requires a model-specific validation profile, for example independent checks of transitions and sensitivities against FP64. Reject nonfinite active values. Check fallible operations at their point of demand, preserving source evaluation order within a row. A later finite value can mask an earlier invalid division. Exercise the identical expression under an inactive guard. Deliberately corrupt one value, the ordering, a mask and a discrete decision in separate tests and confirm that each test fails.

**Diagnostics.** Provide a short human-readable message and a structured record. Include schema version, model, request, receiver path, formula and line, coordinates, basis for type and scheduling decisions, required and actual execution paths, rejection reason, bytes transferred, repeat counts and phase times. Count consumption of individual outputs to catch a benchmark that invokes the fast kernel and returns an answer from the slow path. Retain aggregates by default. Compiler diagnostics and performance counters do not expose runtime predecessor or successor graphs. Keep real policy data out of public logs and demonstrations.

**Delivery.** Separate author, build and runtime environments. Test clean standalone Python and CPU installations without CUDA, a separate GPU installation, independently built C and C++ clients, Linux and Windows, and both GIL configurations. Versioned schema migration obligations begin with the first stable v3 release. Maintain a dependency and license inventory, source provenance, a reproducible build, a warning log and evidence that the native runtime works without Python. Compare the previous and new deliveries on the same book, switch by version and support rollback to the last verified delivery with unchanged source data.

**Failures and memory.** Exercise empty requests, invalid input types, reordered fields with unchanged field count, a deleted ItemSpace, an unknown key, a new table under an old version, multiple worker failures and cancellation just before publication. Run C++ memory, undefined behavior and race checks separately from timings. Compare workspace, RSS and VRAM at horizons T and 10T and after 100 book changes and cancellations. Account for useful retained cache separately from leaks.

## 10. Decisions to test early

| Decision | Why test it now | Evidence that would change the design |
|---|---|---|
| Derive direct C++ methods and loops from one representation | Independent addressing rules tend to diverge | Generate one typed operation in the retained worker. Verify the linked reads and first failure, vary the inputs and compare the unchanged work |
| Share partial results through memory | Duplicate computation can erase gains even when isolated blocks are fast | If handoff dominates, enlarge the scheduled region and keep ordinary calls outside it |
| Use explicit bounds and a compact declaration language | A single sample cannot establish every required fact | Add an inference rule only for a recurring case, validate it on an unseen model and demonstrate that it removes a costlier manual mechanism |
| Provide a library, CLI and GPU path from the start | Discovering a Python dependency late can force changes to input formats and APIs | If changing a rate or another supported input requires Python, fix the boundary before expanding coverage |
| Preserve distinct recursive and report-only interfaces | A shared implementation can accidentally hide a valid Cell or expose a private intermediate | Require independent tests of unrestricted ordinary Python calls, bounded recursive calls and rejection of undeclared report requests on every delivery target |
| Keep full prototypes as independent mandatory controls | A weak intermediate baseline can hide loss of an original advantage | A failing mandatory case blocks promotion. Changes to tolerances and inventories require a separate owner decision |

These decisions establish component responsibilities and observable behavior. Select concrete data structures and the amount of reuse through measurements on complete prototypes. Continue with the [implementation and qualification plan](MILESTONES.md) and [development workflow](DEVELOPMENT.md).
