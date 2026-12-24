# Spec file reference

A *spec file* supplies translation parameters that cannot be observed from
the sample run, and lets you override inferred types.  By default `mx2cy`
reads `spec.py` in the current directory; use `--spec` to point to a
different file, or `--no-spec` to translate without one.

## File format

The file must contain a single Python **dict literal**.  It is read as
UTF-8 with {py:func}`ast.literal_eval`, so only literals are allowed —
no imports, expressions, or function calls.  Despite the `.py`
extension, the file is data, not an executable module.

```python
{"spaces":
     {"Projection":
          {"cells_param_size":
               {"t": 241},
           "cells":
               {"disc_factors":
                    {"return_type": "object"}}
           }
      }
 }
```

The dict mirrors the space tree of the model.  The top level corresponds to
the model itself, and each `"spaces"` key maps child space names to nested
dicts of the same shape:

```python
{"spaces":
     {"Parent":
          {"spaces":
               {"Child":            # Parent.Child
                    {"cells_param_size": {"t": 100}}}}}}
```

## Keys

### `infer_types`

Set `"infer_types": True` at the top level to enable Cython's aggressive
inference of C types for formula locals. This can speed up numerical
models that fit in native C types. Check formulas that use Python's
arbitrary-precision integers before enabling it. The default is `False`.

### `cpow`

Set `"cpow": True` to request C power semantics in translated formula
modules. For C doubles Cython then uses real `pow`. A complex power
followed by conversion back to a real number can otherwise change the
last bits of a market value adjustment or mortality graduation. This
option also applies strict floating-point build flags, disabling fused
multiply-add contraction on GCC and Clang. The default is `False`.

The CLI switch `--native-arithmetic` enables both `infer_types` and `cpow`.
Use this profile
after checking integer ranges, real power domains and handling of
overflow and exceptional inputs. With these directives C integers can
wrap, a negative integer exponent on an integer base can truncate, and
a negative base with a fractional exponent can return NaN. Validate
individual Cells as well as final report totals.

The translator preserves mixed integer and floating returns as Python
objects, including for Cells called only by an external script. For
proved integer powers with a variable or signed exponent it uses Python
dispatch. For example, `2 ** -t` has an integer result at month zero
and a floating result at month one. Include both branches in the sample.
Combining NumPy and Python integer arguments also requires preserving
the scalar class. The translator can therefore choose an object cache
even when the observed indices fit a fixed array.

Automatic typed views require safe uses throughout the formula graph.
A generator, an escaping method reference or a divisor that could be zero
can make NumPy scalar semantics observable. A forced view is a developer
assertion and should be tested against the source model.

Exported
Space methods with positional-only parameters (`/`) are rejected before
tracing because the generated calls can bind their arguments incorrectly.

### `inline_cache_entries`

By default, the compiler can inline the cache check when a formula calls
another numeric Cell on the same Space. A direct Space reference in
the same module can also read an element from a cached typed view in
place. This avoids copying the view on each read. Python subclasses keep
method dispatch so overriding a Cell still works. Locked caches, keyword calls
and scheduled recurrence groups retain their own access paths.

Set `"inline_cache_entries": False` at the top level to compare builds
with and without this optimization. Compare the same sample, spec and
report on each build. Turning it off reduces generated code size and may
help for rarely reused Cells. This flag leaves ISL scheduling unchanged.

### `spaces`

Maps child space names to the spec dicts of those spaces.  Spaces that are
not listed use no spec.

### `cells_param_size`

Declares the sizes of the per-cells cache arrays allocated for cells with
integer parameters.  A cells whose parameters are all integers and whose
values are numeric scalars (not arrays) is backed by a fixed-size C array
indexed by its parameters, so the translator must know each parameter's
maximum size at translation time.

The value is a dict that maps a parameter name — or a tuple of parameter
names for cells with multiple parameters — to the array size, or tuple of
sizes.  A size of `n` means the parameter takes values in `range(n)`:

```python
{"cells_param_size":
     {"t": 241,              # cells with parameter (t): t in range(241)
      ("i", "j"): (3, 6)}}   # cells with parameters (i, j)
```

The entry applies to every cells in the space with that exact parameter
tuple.

If the sample run passes an argument value equal to or larger than the
declared size, the size is automatically raised to the observed maximum
plus one, and the adjustment is logged at `INFO` level.  For parameter
tuples with no spec entry, sizes are derived entirely from the observed
maximum values.  Calling a compiled cells with an index outside the
declared range raises {py:exc}`IndexError`.

### `scalar_loops`

Use the top-level `"scalar_loops": False` setting to disable automatic
prefix filling for ordinary Cell calls. The default is `True`. The
`--log-level DEBUG` output includes eligible groups, integer bounds,
dependence maps, the emitted ISL program and reasons that candidates
were excluded. This option has no effect on a requested prepared report.

### `loop_axis`

The translator automatically schedules eligible recurrences among cached
scalar cells with one integer parameter. It uses the inferred C types and
the bounds from `cells_param_size`. ISL builds a schedule from guarded
integer index dependencies and emits the additional work for each cache
fill. Each loop contains only mutually recursive Cells or a single
self-recursive Cell. Calls to other producers go through their own cache.
For each possible entry Cell, ISL must prove that a single request needs
the whole prefix according to the guarded dependencies. A stride, a reset
or a reverse scan can leave gaps. When this proof fails, the translator
keeps ordinary checked calls.

Set `loop_axis` to the parameter name to allow the schedule to use typed
scalar references and space parameters. Scheduled cells can fill earlier
indices before they are individually requested, so these inputs must stay
constant for the lifetime of the space's caches.

```python
{"spaces": {"Projection": {"cells_param_size": {"t": 241}, "loop_axis": "t"}}}
```

### `prepared_loop`

#### Request a report on an unchanged export

The compiler includes the monthly planner, its arithmetic header and
`islpy` as a build-time dependency. Compiling an exported package
requires the compiler and the export's own Python dependencies, such as
pandas for a DataFrame report. Install `modelx-cython[live]` when the
host also needs modelx to open or export a live model. NetworkX is not
required by the compiler or the generated report.

To discover a monthly cash-flow table in an existing export, add the
following entry to the top level of the translation spec.

```python
{
    "prepared_loop": {
        "output": "Projection.result_cf",
        "planner": {"months": 120},
    },
}
```

The corresponding CLI request works alongside an existing spec and
sample. Run once with `--explain-report` to inspect the planned columns,
time offsets, policy selector, binding inputs and output size. This
executes the sample and planner in the translation workflow and leaves
the existing compiled package and setup file in place. Omit
`--explain-report` to translate and compile.

A specification with `prepared_loop.planner.kind="generic"` accepts the
same inspection flag without `--report`. The output is the complete
[generic plan](generic-validation.md#inspecting-the-plan).

Both monthly engines check local assignment across branches and possible
zero-iteration loops. Each reachable exit must return a numeric value or
raise. A floating helper parameter can be reassigned a floating result.
Incompatible changes of parameter type, floating subscripts and a loop
target that can retain a fractional value on an empty range are rejected.
Active masks are rejected before input rows are stacked. Mixed integer
and floating comparisons that would convert an integer outside the exact
binary64 range of −2⁵³ through 2⁵³ fail conservatively with error bit 1024.
Keep exact identifiers in integer comparisons.

The monthly subset supports a checked floating power assignment in a
limited `try` block with an `except OverflowError` handler. A power overflow
transfers control to the handler with the pre-assignment local intact.
Other errors, including zero raised to a negative exponent, are still
errors. General Python exception handling remains outside this subset.

```sh
mx2cy MyModel --sample sample.py --spec spec.py --report Projection.result_cf --report-months 120 --explain-report
```

Python code generating a spec can use
`modelx_cython.config.cashflow_report("Projection.result_cf", months=120)`
as the value of `prepared_loop`. The spec file itself contains literals.
Ordinary calls such as `mx_model.Projection[0].balance(12)` keep their
existing interface. Acceleration is requested separately through
`PreparedLoop` below.

The recognizer accepts a parameterless Cell in a top-level space with a
single positional policy selector. For example, a supported formula is

```python
def result_cf():
    ts = list(range(proj_len()))
    return pd.DataFrame({
        "death": [claims(t, DEATH) for t in ts],
        "opening": [balance(t) for t in ts],
        "closing": [balance(t + 1) for t in ts],
    }, index=pd.Index(ts, name="t"))
```

The range starts at zero, either implicit or explicit. Its exclusive
upper limit is a parameterless Cell. The index name matches the first
parameter of each selected Cell. Keys are nonnegative integer literals
or fixed integer References. The compiler recognizes the current month
and the closing month `t + 1`, subject to the scheduling and boundary
checks. The report is a binary64 array. Pandas remains available for
presentation through the original Cell.

Add `"columns": ["opening", "closing"]` alongside `output`, or repeat
`--report-column LABEL`, to request only those roots. The compiler keeps
the order of the source columns. Other expressions in unselected
columns are not evaluated by the prepared report. A selected guarded
expression, dynamic label, nonzero origin or unrecognized shift fails
with the source location. Use explicit quantities for other direct
outputs.

`months` bounds the output width. The monthly runtime checks each
policy's own horizon against this capacity. If omitted, discovery
accepts a constant integer horizon or the authored `cells_param_size`
for the single time parameter. A traced maximum never establishes the
capacity. Shorter policy rows have zero padding. Keep the policy
horizons when reconstructing frames or aggregating only active months.

An inferred report requires a fixed ISL schedule by default. To request
the runtime work stack explicitly use `"planner": {"engine": "demand",
"months": 120}` or `--report-engine demand`. A rejected fixed request
does not select another engine. No request retries valuation after a
financial or input error.

#### Binding a generated report

The compiler derives the schedule from the exported formulas and the
specialized references. Use the generated JSON for diagnostics. The public
spec no longer accepts external schedules, arithmetic headers or study pins.
The fixed planner verifies phases, delays, reads and storage before emission.
This option supports binary64 reports for a single unlocked top-level
space. Reports use a zero-based output array even when the first active
index is positive.

| Key | Value |
| --- | --- |
| `output` | Qualified name of the monthly report Cell to discover. |
| `columns` | Optional subset of source labels for `output`. |
| `space` | Name of the exported top-level space, such as `Projection`. Inferred from `output`. |
| `planner` | Options for generating the schedule during translation. |
| `data_ref` | Space ref that holds the compiled Data space. Defaults to `data`. |
| `row_count_cell` | Data cell whose result has one row per policy. Defaults to `model_point_table`. |

With the compiled package, bind once and reuse the report across runs.
A binding owns a snapshot of input buffers, including Fortran-contiguous
arrays. To see updated inputs, construct a fresh report after updating
the model and its input caches. Rows must stay aligned across all tables.
The runtime checks the policy count and table dimensions. A numeric pandas
Series must have distinct integer labels covering exactly `0..N-1`. Its
values are gathered in label order on every binding, including time curves.
A Series read with label `-1` fails with index error flag 1. A sequence
read with the same index selects the last element. A table that changes
between these lookup modes requires regeneration.
Select columns explicitly before binding a DataFrame. The compiler cannot detect
a permutation applied to just one anonymous input array. Ordinary Cell
calls continue to use their compiled entry points.

```python
from MyModel_cy import mx_model
from MyModel_cy._mx_prepared_loop import PreparedLoop, QUANTITIES, DECISIONS

report = PreparedLoop(mx_model.Projection)
totals = report.totals(1000)  # first 1,000 rows of a book with at least that many rows
values, decisions = report.shipped(include_decisions=True)
```

For inputs assembled from several sources, use optional monthly planner
settings to identify a snapshot and check alignment. Each value names a
Data attribute or a parameterless Data Cell. For example, a curve matrix
can have its own ordered list of policy identifiers.

```python
planner.update(
    input_version="revision",
    row_key="policy_ids",
    input_row_keys={"curve": "curve_policy_ids"},
)
```

Use an integer or string revision that changes whenever the inputs change.
Policy keys must be unique integers or strings. Each declared input must
have a policy axis and its keys must match the book in order. The binder
reads the revision and keys before and after copying the inputs. Keep the
source stable while binding and publish the new report only after the
constructor succeeds. Existing snapshots retain their values and expose
their original `input_version` and `row_keys`. Series used as key vectors
follow the same integer label order as Series used for amounts. For example,
labels `[1, 0]` and identifiers `["A", "B"]` yield rows `("B", "A")`.
Anonymous arrays still rely on
the caller for alignment. A fresh binding to an empty book supports
`shipped()` and zero totals. A positive count requires at least one row.

The requested count cannot exceed the loaded row count. For an intentional
benchmark repetition, pass `replicate=True` to either totals method. This
cycles in row order and never changes the stored snapshot.

`totals` returns a quantity-by-month array. `shipped` has an additional
leading axis for policy rows. `QUANTITIES` and `DECISIONS` give the column
names in schedule order. `totals` uses ordinary addition in book order.
Use `report.compensated_totals(count)` for Kahan accumulation in the
same order. This skips padding beyond each policy horizon. Choose the
method appropriate to the report. When the acceptance criterion is a
numerical tolerance, start with `totals` to avoid a per-policy output buffer
and compensation pass. Check the difference in each amount against the
reference. Decisions, dates, policy identity and contractual rounding
retain their own rules. The two methods can differ in the last bits.

For a report without a recognized DataFrame wrapper, provide explicit
quantities. In a recognized wrapper, the clock comes from the Cells'
arguments. The DataFrame's index label is display metadata.

```python
{
    "prepared_loop": {
        "space": "Projection",
        "planner": {
            "require_isl": True,
            "months": 120,
            "quantities": {"balance": "balance", "death_claims": ["claims", "DEATH"]},
        },
    },
}
```

`mx2cy` passes the exported formulas and the sampled Data layout to the
bundled planner in a separate build process. It writes the resulting
`_mx_prepared_plan.json` into the compiled package and uses the same
report API shown above. The planner obtains the specialized refs and
input field access from the sampled model.

Specify `months` and `quantities` in the planner mapping. Quantity values may
name a Cell, such as `"balance"`, or give a Cell and its extra arguments,
such as `["claims", "DEATH"]`. String arguments name space refs.
`axis` defaults to `"t"` and `horizon_cell` defaults to `"proj_len"`.
The optional `start_cell` names a parameterless Cell for the inclusive
first index. The horizon is exclusive. This option requires a fixed
schedule without delayed phases. For example, a quarterly report can
use `axis="k"` and bounds from two quarter-index Cells. Entries outside
the active interval remain zero. With an explicit quantity request,
`opening_months=12` permits a policy start as early as −12. The default
limit is zero. Negative dates execute the original Cell formulas and
populate history. Reporting and compensated accumulation still start at
month zero or the later policy start. A start outside the declared range
is rejected. A start does not create an initial balance. The model
must define its own seed.

For a fixed monthly report, `workspace_budget_bytes` bounds one worker's
projection storage, including the checked replay. A smaller budget raises
`MemoryError` on binding. Read `PreparedLoop.workspace_bytes` for the
compiled size. The state is allocated once per report invocation and
reused across policies. Input snapshots, prefetched assumptions, returned
arrays, accumulation buffers and concurrent workers have separate costs.
The dynamic work stack returns `None` for this property and cannot accept
a fixed workspace budget.

The exported space must have one item parameter. Version 1 of the
planner contract rejects unknown fields. Explicit quantities and
discovered reports default to `engine="isl"`. Translation fails if the
fixed proof is unavailable. **Migration** requires setting
`engine="demand"` on older requests that relied on an automatic retry.
Remove `require_isl` or give it a Boolean value consistent with the engine.

A fixed report with one scalar float64 or Boolean quantity, a zero-based
calendar and no delayed phases can declare `first_at_or_below="net"` or
`first_at_or_above="net"` where `net` is the quantity name. The generated
method takes a contiguous int64 vector of starts in policy order and a
finite scalar threshold. Boolean comparisons use zero for false and one
for true.

```python
dates = report.first_at_or_below(np.zeros(n, dtype=np.int64), 0.)
# For a report configured with first_at_or_above on a Boolean quantity.
dates = event_report.first_at_or_above(np.zeros(n, dtype=np.int64), 1.)
```

When the report declares a `row_key`, external starts and bound overrides
must supply their own corresponding identifiers. The binder checks them
against the snapshot before using the values. For example, when
`start_ids` is the ordered ID column of the same table as `starts`, use
`report.first_at_or_below(starts, 0., row_keys=start_ids)`. For external
bounds use `PreparedLoop(space, bound_values_override=values,
override_row_keys=bound_ids)`.

The checked schedule computes earlier history, tests each eligible value
from the inclusive start, and stops at the first hit per policy. It returns
the zero-based month or `-1` for no hit. A negative start is invalid. To
supply independently derived policy bounds, name a bound integer Cell in
`bound_override`. For example, with `bind_horizon=True` set
`bound_override` to the horizon Cell name. Construct
`PreparedLoop(space, bound_values_override=values)` with one integer per
policy. Omitting the argument reads the bound Cell as usual. Any financial
rule mapping a search result to a valid projection length belongs to the
caller.

`input_counts` optionally lists policy-independent integer Data inputs to
fold into the schedule. The report verifies those counts when it binds its
Data space. `dense_phases` optionally lists monthly Cells with one extra
integer key. Each uses the existing `cells_param_size` extent for that key.
The Cell must be defined throughout that extent because the schedule
evaluates the whole row each month.
The fixed planner can also choose this representation automatically when
a recurrence reads multiple keys and the key has an authored extent in
`cells_param_size`. An observed trace maximum can size an ordinary cache.
It cannot establish the domain of an automatically scheduled report.
The generated plan lists these choices in `inferred_dense_phases`.

For a cohort that can only have entered by the current month, use
`triangular_phases` instead. The domain is `0 <= k < width` and `k <= t`.
It requires a zero-delay ISL plan. The formula still defines opening
balances and the handling of past dates. Reads outside the declared key
domain fail. For a variable history window, use inclusive
`policy_bounds` on a parameterless integer policy Cell. An example of
planner options for a cohort model is

```python
{
    "policy_bounds": {"annuity_max": [2, 10]},
    "triangular_phases": ["care_surv"],
}
```

Declare bounds supported by the policy contract. The compiler uses them
when sizing history. The report checks each actual policy value at
initialization and sets the policy-bound error flag (128) on a violation.
It never clamps a key to a convenient limit. Both options require ISL.

Use `dense_input_axes` to take the width of the first extra key from
a verified positive count. Additional finite labels are specialized.
For example, the VA report uses the following planner settings.

```python
{
    "input_counts": ["fund_sub_count_max"],
    "dense_input_axes": {
        "sa_pos": "fund_sub_count_max",
        "sa_pos_at": "fund_sub_count_max",
    },
    "require_isl": True,
}
```

The scalar, keyed, monthly and generic front ends submit an iteration domain and producer-to-consumer
dependencies to `modelx_cython._isl.Program.lower`. The compiler verifies the
complete execution order before subtracting cached or deferred work. It decodes
the resulting ISL tree into ranges, branches and statement calls. The compiler
reconstructs the lexical execution order from the control tree, checks
coverage and order with ISL, and renders the validated loops.

- Scalar Cells request a larger prefix of their bounded cache. The compiler
  computes the exact dependencies of both the requested and completed
  prefixes. If ISL cannot prove the closure, the checked Cell path remains.
- Guarded single-key recurrences with a unit predecessor can resume at
  a cached value or a restart. Helpers may pass the current or prior key
  through several calls, including arithmetic expressions. Every recursive
  path must reach the same prior value. Immutable trailing integer labels
  supplied as literals or References can specialize a recursive helper
  into one function per observed label. A changing second coordinate
  requires a different schedule.
  ISL checks the lower boundary, consistent lags and absence of same-key
  cycles. The generated probe follows the original seed guards, conditional
  returns and supported short-circuit paths before requesting earlier
  values. The separate final step avoids computing the maximum key plus one.
- A prepared report uses one streaming clock so its history buffers stay
  bounded. ISL solves delays and same-tick precedence. The report supplies
  that order to the same lowering pass, with zero writes at the boundaries
  and guarded scalar phases eligible for first-use evaluation. If a
  materialized history fails, the same native stream replays with
  per-slot diagnostics before publishing a result. Only requested
  values and their executed dependencies propagate errors.

Each new monthly phase records its `reads` as triples of producer name,
minimum offset and maximum offset relative to the consumer month. The
planner also records `accesses` with source positions, the generating
helper, and inferred month maps where available. These maps preserve
integer strides and guards. A direct unchanged dense key can use an
equal-key relation. Other reads can require a conservative whole row.
Intervals bound storage and summarize offsets. The compiler checks
the lowered helper reads, initializer order, history capacity and
schedule before emitting loops.

The planner calls the installed ISL scheduling code during translation.
Both engines use the same type and binding analysis. The compiled
projection has no ISL calls. A finite specialization budget applies
before scheduling. Where implicit promotion can change a calculation,
specify an intentional conversion in the source or use ordinary Cells.
Binding distinguishes Python integers, Booleans and floats even when
their values compare equal.

A fixed report must have an acyclic native helper graph after keyed
prefix lowering. Decision column order can vary between schedules.
Match columns using `DECISIONS`. A trace asks for additional integer and
Boolean results. An invalid decision at a date outside a selected cash
flow's own guard can therefore fail a trace request.

The runtime checks the input kind, shape and signed integer range before
conversion. The monthly target uses binary64 and signed 64-bit coordinates.
Bind floating data as binary64 explicitly. Narrow floats, masked values
and sequences that would silently round a large integer to a float are
rejected. Contiguous and strided arrays are copied in logical index order.
A dynamic real argument cannot be silently truncated to a time coordinate.
For `round(value, digits)`, Python floats and NumPy scalars may differ.
An ambiguous NumPy origin is rejected. Use `float(value)` only if the
model intends Python rounding. The runtime checks any required Python
input origin again on binding. Numerical error flags include 4 for an
invalid or overflowing power, 256 for a checked mathematical domain or
overflow error, 512 for an evaluated coordinate that disagrees with its
scheduled current read, and 1024 for an out-of-range conversion to an
integer, signed division overflow or an unsafe integer-to-float promotion.
A Boolean sum can behave differently for NumPy and Python scalar inputs.
The compiler tracks the kind of a Boolean selected by `min`, `max` or
`abs` and checks the source scalar category again when it affects the result.
Monthly reports accept signed 64-bit integers, binary64 floats and Booleans.
An unsigned or narrower NumPy integer input can change wraparound or
mixed-type promotion. Such a binding is refused, even when all sample
values fit. Use an explicit conversion in the source only when its arithmetic
is the intended one. Keep intermediate integer amounts in the signed
64-bit range.

`memoized_keys` optionally lists Cells to cache per policy in a fixed
schedule. Eligible Cells use integer keys covered by `cells_param_size`.
Independent monthly helpers can also cache their extra keys for the most
recently requested month. Calls outside the declared extent evaluate the
Cell directly.

`bind_horizon` evaluates the original horizon Cell once per policy when
binding a report. A bound horizon lets the monthly schedule use a frame
length that depends on a search over projected balances. The initial search
uses the ordinary compiled Cells and is part of report preparation.
`bind_policy_cells` provides the same binding for a list of parameterless
integer Cells, such as a date shared by the frame length and the report.

`bind_monthly_inputs` optionally lists floating-point monthly assumptions
that the fixed schedule can evaluate independently of projected state.
The report prepares these input series when it binds the book and reuses
them in subsequent runs. It evaluates missing values and requests outside
the bound series on demand. The cost of this preparation belongs to the
fresh binding.

`bind_keyed_inputs` uses the same binding for a floating-point Cell with a
single integer key sized by `cells_param_size`. The calculation must depend
only on the key and fixed policy inputs.

Set `binding_scope="policy"` on a fixed report to prefetch one policy's
assumptions into that invocation's workspace and reuse the space on the
next row. The default `"book"` pays once at binding for reuse across runs.
`binding_budget_bytes` caps the double arrays for the selected scope. The
fixed workspace limit also includes policy-local tables. Neither limit
covers the original model, source data conversions or result arrays.

`reuse_budget_bytes` opts into additional policy-local memoization.
The estimator ranks safe integer-key tables by syntactic work, call sites
and distinct key capacity. The budget applies to estimated additional
table bytes. Explicit `memoized_keys` requests are separate and must resolve.
Check `report.reuse.decisions` in the generated plan for the reasons and
`workspace_bytes` on the binding for the complete native allocation.

Set `fuse_reductions=True` to request a shared pass over a dense row.
This requires at least two compatible scalar reductions, matching
iteration bounds and compatible guards. Separate accumulators retain
each output's original order, including compensation. The checked path
uses the original bodies. See `report.ordered_groups` for the groups.
Measure the benefit with the intended input mix and binding scope.

With `capture_events=True`, the fixed planner looks for a one-argument
state read at an integer policy date or a difference of two such dates.
ISL must prove that every guarded read refers to a nonnegative, strictly
earlier period. A new state holds the observation at that date, checked
at use, and the entire schedule is regenerated and verified. The option
requires at least one eligible read and a projection starting at zero.
The generated plan records its source, date, reader and location.

Choose `engine="demand"` to emit a native work stack when Cell keys depend on values
computed during projection.
It evaluates the required Cells on demand and caches their results for the
current policy. This also handles numeric `range` and `while` loops inside
Cells, such as a scan of a policy's subaccounts. The generated plan has
`"mode": "demand"` for this case. `QUANTITIES`, `shipped()` and `totals()`
use the same report interface. `DECISIONS` is empty because a work-stack
plan has no fixed set of decision phases per month.

This mode needs a C++17 compiler. The `demand_limits` mapping sets positive
per-policy limits for `keys` (1,000,000), `retries` (1,000,000), `depth`
(100,000) and `bytes` (268,435,456). The byte cap covers dynamic cache and
stack allocations, including growth overlap. It excludes allocator overhead,
the fixed state, input snapshots and output arrays. A cycle is a valuation
error. Exceeding a resource limit raises `MemoryError` with the row and
limit name. After a run, `demand_stats()` reports keys, probes and retries
summed across rows and the largest per-policy depth and allocation.
These limits do not bound arbitrary work inside one Cell.

### `cells`

Maps cells names to per-cells settings.  Currently one setting is defined:

`return_type`
: Overrides the return type inferred from the sample run.  A
  `return_type` setting takes effect only when the sample run collected
  type information for the cells; for a cells the sample never called
  it is ignored and the return type is `object` (only the
  `"memoryview"` setting logs a warning when ignored).  One of:

  * `"bool"`, `"int"`, `"float"`, `"str"` — declare the corresponding
    scalar type (`int` and `float` map to C `long long` and `double`).
  * `"object"` — fall back to a generic Python object.  Useful when the
    inferred type is too narrow, for example when a cells returns a NumPy
    array that consumers use as a whole array.
  * `"memoryview"` — force a typed-memoryview return type for a cells
    that returns a real-valued NumPy array.  This overrides the automatic
    usage analysis (see {ref}`memoryview-analysis`).  Translation fails
    with an error if the cells does not return a real-valued array; the
    setting is ignored with a warning if the sample run collected no type
    information for the cells.

```python
{"cells":
     {"disc_factors": {"return_type": "object"},
      "arr_whole": {"return_type": "memoryview"}}}
```

(deprecated-keys)=
## Deprecated keys

`cells_params`
: Older form of `cells_param_size`, wrapping each size in a nested dict
  under a `"size"` key.  Still accepted, but `cells_param_size` takes
  precedence when both are present:

  ```python
  {"cells_params":
       {"t": {"size": 241},
        ("i", "j"): {"size": (3, 6)}}}
  ```

(memoryview-analysis)=
## Return types of array-valued cells

A Cell returning a NumPy `float64` or `int64` array can use a
typed memoryview such as `const double[:]` for fast element access.
Whole-array operations such as array arithmetic and calls to NumPy
methods need the original Python object.

`mx2cy` follows element reads through local bindings and sampled scalar
helpers. It keeps object semantics when a NumPy comparison can participate
in arithmetic. For example, `(a > 0) + (a > 1)` can return a NumPy Boolean
for a NumPy scalar and an integer for a Python scalar. A comparison used
only as a truth test can still use a direct typed read. When a sampled
NumPy scalar helper feeds a comparison, the compiler retains the
original scalar and its NumPy promotion rules. It logs unsafe uses at
`INFO` level.

The analysis cannot see external scripts. Use `"return_type": "object"`
when such a script needs the whole array. An explicit
`"return_type": "memoryview"` overrides the usage check.
