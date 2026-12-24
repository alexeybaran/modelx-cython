# Validating prepared projections and capital reports

Use a generic prepared report for selected numerical outputs from an exported
model. Ordinary calls such as `reserve(12)` keep their existing behavior.
The compiler uses ISL to schedule the declared integer domains and guarded
reads. The host chooses the scenarios, validates the financial assumptions,
calls any external solver and decides how to combine the outputs.

## Binding a projection

A scalar trial input can vary between runs. For example, this planner
configuration requests the final month of a four-month cash ledger whose
`Book.balance(t)` Cell reads `opening` and `stress`.

```python
prepared_loop = {
    "planner": {
        "kind": "generic",
        "axes": {"t": 4},
        "inputs": {
            "opening": {"source": "Book.opening", "trial": True},
            "stress": {"source": "Book.stress", "trial": True},
        },
        "outputs": {"end": {"cell": "Book.balance", "at": {"t": 3}}},
    }
}
```

For a Cell calling an external mutable ledger, also declare its factory.
Each evaluation starts with a fresh ledger. The compiler orders the ledger's
calls by month. The model author defines its opening, settlements, order of
events and closing cash. A partitioned ledger must give all other coordinates
in `partition_by`. Shared mutable resources across multiple operations,
conditional mutations and undeclared simultaneous decisions are unsupported.

```python
prepared_loop["planner"]["operations"] = {
    "advance": {
        "source": "Book.new_ledger",
        "factory": True,
        "axis": "t",
        "writes": ["cash"],
    }
}
```

There are two ways to attach an operation. When the operation replaces a
Cell, the Cell owns the event coordinates. For example, a consumer of
`market(1-s).balance(2-t)` observes the ledger for partition `1-s` at
date `2-t`. ISL orders that ledger from its first declared date through
the last required event. Repeated reads observe the same transition.
The factory receives the ordered partition key and the callable receives
the Cell arguments. A bare callback such as `advance(t, net)` instead runs
at the enclosing Cell's coordinates. Its arguments are payload. A mutable
callback needs one unconditional site. Declare a separate Cell for an
independently ordered process. A runtime guard or index that prevents a
proof of the required mutations causes a compilation error.

### Several observations from one event

Use `fields=["f64", "i64"]` for a transaction returning a tuple such as
cash and remaining units. Read the components with literal indices in
consumer Cells. Use `batch="P"` for a homogeneous NumPy vector with one
element for each of `P` positions. A positive fixed width also works.
For example, a model can define the following two Cells.

```python
def positions(s, t):
    return settle(t, rate, paid(s, t))

def value(s, p, t):
    return positions(s, t)[p]
```

Declare the event owner when a Cell returns a direct operation call.
This preserves its payload arguments, including trial inputs. Here
`Book.settle` is a factory taking a scenario index and returning a
callable that receives the three payload values.

```python
prepared_loop["planner"]["operations"] = {
    "settle": dict(source="Book.settle", owner="Book.positions",
                   factory=True, axis="t", writes=["units"], partition_by=["s"],
                   batch="P", type="f64")
}
```

Declare `P` as a parameter and use it as the extent of axis `p`.
A replacement Cell is also allowed. Use the qualified Cell as the operation
key and omit `owner`. A batch must have exactly the declared shape and dtype.
The report copies each vector so the host can reuse its buffer. ISL must
prove the index range. Request scalar consumer Cells as outputs. The budget
includes batch payloads held in projection slots. It excludes Python object
overhead, temporary copies and the host's state. Factories must isolate
individual runs. A failed run releases its resources but cannot undo
external writes. Test the complete ledger against a reference, including
trial failure and a repeated base case.

After compilation, use the generated `PreparedReport` class.

```python
report = PreparedReport(model)
try:
    closing_cash = report.run(trial={"opening": 60., "stress": 5.})["end"].item()
    reads = report.plan()["trial_reads"]
finally:
    report.close()
```

The host should compare retained and recomputed results under the same
trial sequence, including a failed trial and a repeat of the first trial.
Use `trial_cache="recompute"` in the planner to request a separate plan
without retention. The workspace budget covers projection slots and cached
outputs. Account separately for the original book, input snapshots, boxed
objects, returned arrays, solver allocations and simultaneous workers.

For a standalone export with reachable ItemSpaces, use
`modelx_cython.report_export.export_for_reports(model, path)` with a fresh
destination. Pass the exported package and its model to
`stage_exported_report`, then build the returned sources with `create_setup`.
The export records which Space constructors are inert before modelx replaces
them with static templates. Treat the export and its evidence as one package.
A live bind checks the actual Space formulas on every bind. Express
scenario-specific assumptions as indexed report inputs when the original
Space constructor would select them dynamically.

With `binding_versions`, the binder checks each configured source revision
before and after copying data. A failed bind preserves the previous
workspace. For concurrent updates, use immutable snapshots, a read lock,
or a unique revision for every committed change.

## Inspecting the plan

Run `mx2cy MyModel --spec spec.py --sample sample.py --explain-report`
before compiling, or read `report.plan()` after binding.

* `contract_version`, `compiler_version`, `source_sha256`, `formula_signatures`
  and `reference_targets` identify the source used for generation. The
  `calls` records distinguish evaluated receiver expressions from the
  coordinates read by the schedule. Unknown schema fields fail staging.
* `runtime_sha256` identifies the installed runtime and numerical binding
  helpers. Importing a prepared extension against a different runtime fails.
  Rebuild the extension and deploy both together after updating those helpers.
* `coordinate_arithmetic` lists the operand and intermediate bounds needed
  for each dynamic read, combined across all its uses. The `mixed` flag
  indicates a proof involving multiple inputs.
* `regions` groups connected Cells by how they execute. Each entry lists
  its incoming Cell reads, declared operations, retained values and Cells
  with possible failures. The modes distinguish typed native statements,
  scalar objects, guarded on-demand helpers and operation sites. Native
  statements may still call Python builtins. The mode describes storage
  and evaluation, without promising GIL-free execution.
  `native_power_sites` identifies Cells whose proven binary64 bases and
  signed integer exponents call the native power helper. The helper
  preserves zero-to-negative and finite overflow errors. `boxed_power_sites`
  identifies Cells that still use Python exponentiation, for example when
  an intermediate may be complex. A Cell can appear in both lists.
* `domain`, `dependencies` and `order` describe one ISL schedule across
  region boundaries. This permits a portfolio decision to feed the next
  month's projection. Inspect `statements` for the source Cell names.
* `layouts` compares legal orders by estimated projection buffer bytes
  at the declared parameter limits. `selected_layout` indexes the
  chosen order. Symbolic dimensions without tight constraints can make
  `workspace_upper_bytes` very large. Use `report.memory_stats()` for the
  actual binding. The budget includes retained report copies, record field
  slots, declared batches and owned numeric snapshot buffers. It excludes
  Python object headers, allocator overhead, independent input snapshots
  and solver memory. With fixed extents and no explicit trial cache choice,
  the planner can recompute invariant work to meet the budget. An explicit
  retain request remains binding. Inspect `trial_cache` and `slot_layout`.
* `operation_sites` records the executable calls for each declaration.
  An operation outside the selected report has an empty list of sites.
  A ledger call can change a balance even when its return value is unused.
* `space_signatures` and `formula_signatures` record reachable templates,
  including parameters and defaults used by replaced Cells. Regenerate
  after changing them. Live binding checks the saved signatures.
  `space_export_evidence` records the manifest digest for verified exports.

### Comparing projection storage

For a small validation book, build one plan with the default
`storage="compact"` and one with `storage="full"`. Full storage uses a
distinct address for every coordinate of each materialized Cell. It still
evaluates only scheduled work and retains guarded evaluation. Compare
both reports with ordinary Cell values at each requested coordinate.
Keep an independent reference, since both plans use the same formula
analysis. Full allocation can be impractical for long projections.

Set `check_slots=True` in either planner to tag every write with its
logical coordinates. Each read verifies its domain, occupancy and identity.
An unwritten or overwritten slot stops the report. Tags take eight bytes
per coordinate and eight bytes for occupancy per slot, and count against
the workspace budget. These checks are off by default. Retained values
keep their tags across trials. A rebind starts with a fresh workspace.

## Numerical and binding checks

The compiler checks several conditions before a report can be used.

* Integer parameters bound to literals have that exact value during ISL
  analysis. Parameters bound to model references remain symbolic. Use
  `constraints` to document bounds that must hold again at each bind.
  A trial cannot replace a frozen integer parameter. A declared trial must
  reach at least one requested coordinate under the static analysis.
  A runtime predicate may still skip the read for a given scenario.
* Numeric array comparisons that feed arithmetic can yield NumPy Boolean
  scalars. Their addition can differ from Python Boolean addition. The
  compiler keeps scalar provenance on affected paths. For an intended event
  count, use explicit integer conversions in the model. The default `f64` input and operation contracts
  require Python floats or float64 values. Declare integer inputs and
  operations as `i64`, even if each current value fits exactly in a double.
  Subsequent multiplication or addition may lose a decision bit. Convert
  float32 or mixed data explicitly in the model and validate thresholds
  against that model. Declare identifiers as `i64` and inspect `report.plan()["result_types"]`.
  Simple forwarding Cells, integer local updates and compatible branches
  retain the integer kind. A local must be assigned on every path reaching
  its use. Complex or recursive types can still need an explicit declaration.
* A declared `i64` input range bounds the values at the source. For
  expressions such as `benefit(age[t] + 1)`, the compiler also uses the
  guarded ISL domain to bound the operands and each intermediate. Binding,
  rebinding and trial updates check the original integer dtypes and
  promotion rules before running the projection. An unsigned byte of 255
  fits its declared range, but adding one can wrap to zero while the
  schedule requires 256. This binding fails even in full storage. If the
  calculation should use wider arithmetic, change the source data and
  verify the revised ordinary model before compiling it.
* A scalar operation or tuple field declared as `bool` or `i64` retains
  the distinction between Python and NumPy arithmetic where it can affect
  values, including the original NumPy integer width. Integer results must
  fit signed 64-bit storage. An `f64` field accepts Python floats and NumPy
  float64, preserving their division behavior. A batch requires exactly
  the declared NumPy dtype. This contract applies to initial binding,
  rebinding, trial overrides and callback results.
* A supported NumPy array snapshot preserves the constructor's promotion
  across members before indexing. A tuple keeps its individual members.
  Selected paths can require object storage for scalar kinds, including
  comparisons used only as guards and arguments to declared operations.
  A masked member of a nested list or tuple is rejected before conversion.
* Series are gathered by unique integer labels covering `0..N-1` before
  conversion. Other Series indices, nested Series and DataFrames require
  explicit preparation. Row alignment across anonymous arrays is the
  caller's responsibility.
* Optionally set `binding_versions={"Book.data_version": "2026Q1",
  "Book.trade_rule_version": "v3"}` to pin data or runtime rules. Values
  must be nonempty strings. Binding and rebinding check these attribute
  paths even for a host without live modelx. The host must change the
  tokens when the corresponding inputs or implementation change.
* Binding a live modelx model compares reachable formula signatures and
  resolved template references with the export. It also checks selected Cells and
  ItemSpaces for explicit point inputs. A point override requires a declared
  boundary or ordinary modelx evaluation. The check is conservative across
  coordinates. It runs at binding and rebind, without evaluating Cells or
  creating new items. An export cannot recover an override lost earlier.
  Changing formulas requires regenerating the package. Call `rebind()` after
  changing model data. If rebinding fails, the old snapshot remains active.
  These checks run at bind time. Hosts without live source metadata rely on
  the staged export and declared version tokens. Validate published results
  separately for finite values, complete paths and solver success.

## Check the solver evidence

The optional functions in `modelx_cython.report_validation` run on the host.
Use this module directly. The old `loop_compiler.validation` alias has been retired.
An external solver chooses trial amounts. Keep its full receipt,
including method, tolerances, stop reason, iteration counts, market version
and financial evidence. A status of `"converged"` is necessary for both checks.

For an equation, recompute the residual at the reported root. The tolerance
here measures the residual in the equation's units.

```python
from modelx_cython.report_validation import checked_root

root = checked_root(4.0, status="converged", iterations=3,
                    max_iterations=20, residual=0.0, tolerance=1e-8)
```

For a discontinuous feasibility search, test both endpoints of the reported
bracket. Here a book funded at 59.875 fails, while 60 succeeds. The tolerance
measures the width in funding currency units. Every observation is a
distinct amount and a Python Boolean. Convert numerical library status
values according to their documented meaning.

```python
from modelx_cython.report_validation import checked_boundary

funding = checked_boundary(
    60., status="converged", trials=3, max_trials=10,
    lower=59.875, tolerance=.125,
    observations=[(40., False), (59.875, False), (60., True)],
    verify_below=[40.],
)
```

The check rejects missing endpoints, repeated amounts, inconsistent
feasibility, exhausted budgets without convergence and invalid numerical
results. It normalizes fixed-width integer evidence to Python integers
before arithmetic and compares the bracket width exactly at the supplied
precision. Noninteger evidence must be finite and exactly representable
as a Python float. Each optional verification point must be distinct, observed and
strictly below the bracket. The check cannot prove global monotonicity or
rule out an earlier unsampled feasible interval. Models with nonmonotone
actions need a suitable search policy. A boundary at a feasible domain
minimum with no infeasible lower point needs its own acceptance rule.

## Require complete paths before combining results

Define the expected paths independently of returned data. Use a version
that identifies the rules and frozen book. Include the valuation date,
entity, block, strategy, outer node and inner stress in the key where
needed. Pass individual observations before converting them to a mapping,
since a mapping can discard duplicates.

```python
from modelx_cython.report_validation import PathRegistry, PathResult

registry = PathRegistry("book1/rules1", (("A", 12, "base"), ("A", 12, "stress")))
rows = [
    PathResult(registry.version, ("A", 12, "stress"), funding),
    PathResult(registry.version, ("A", 12, "base"), 40.),
]
values = registry.validate(rows)
binding = max(values, key=values.get)
```

The result follows registry order, giving deterministic ties in this maximum.
A zero is a valid observation. Absent, duplicate, unexpected, stale, failed,
inapplicable and nonfinite observations prevent aggregation. Supply
`PathResult(version, key, status="failed")` when a required path fails.
Keep diagnostic subsets outside the complete report.

The host chooses the appropriate aggregation for each risk. A reserve
maximum, a diversified capital requirement and a weighted tail measure
require different calculations. These checks provide no regulatory approval
or automatic calibration. The executable examples in
`modelx_cython/tests/test_report_validation.py` exercise stateful replay and
incomplete path detection.

## Replaying the optional funding fixture

The validation tests use pytest and the installed compiler dependencies.
The stateful replay test compiles a tiny exported unit and needs a C compiler.
This test module works without the optional live modelx host. The separate
`test_generic_*.py` differential suites use `modelx-cython[live]`.

With a trusted lifelib checkout at
`13fa5e9b5eed20600722169294ad027f0dda6463` and its Python solver dependencies
available, run the external acceptance case from the compiler checkout.

```bash
export MODELX_ALM_CORE=/path/to/lifelib/devnotes/alm/core
python -m pytest -q modelx_cython/tests/test_report_validation.py::test_archived_funding_receipts
```

The test runs the supplied Bermuda solver against 270 archived trial
observations from 45 searches. It checks trial order, bracket endpoints,
binding paths, values and the refusal of an incomplete report. It does
not reprice assets, reproject policies or measure the performance of a
new valuation. Without the separate fixture the test is skipped.
