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

### `loop_axis`

The translator automatically schedules eligible recurrences among cached
scalar cells with one integer parameter. It uses the inferred C types and
the bounds from `cells_param_size`. Formula branches still determine the
value at each index, and reads of future indices can delay the calling
cell's computation. Dependencies the translator cannot schedule use the
usual checked cell calls.

Set `loop_axis` to the parameter name to allow the schedule to use typed
scalar references and space parameters. Scheduled cells can fill earlier
indices before they are individually requested, so these inputs must stay
constant for the lifetime of the space's caches.

```python
{"spaces": {"Projection": {"cells_param_size": {"t": 241}, "loop_axis": "t"}}}
```

### `prepared_loop`

An optional top-level mapping compiles a lifelib version 1 monthly schedule
into the model package. Use the schedule produced from the same formulas
and specialized refs as the exported model. The schedule specifies the
typed phases, delays, history windows, keyed functions, and report columns.
This option supports binary64 reports for a single unlocked top-level
space with a zero-based horizon.

| Key | Value |
| --- | --- |
| `space` | Name of the exported top-level space, such as `Projection`. |
| `plan` | Path to the prepared schedule JSON, relative to the spec file or absolute. Supply this or `planner`. |
| `planner` | Options for generating the schedule during translation. |
| `arithmetic_header` | Path to the schedule producer's native arithmetic header, such as `pyrt.h` from lifelib 04ed423a. |
| `source_sha256` | SHA-256 of the UTF-8 text of the original exported `_mx_classes.py`, with newlines normalized to LF. |
| `refs` | Map of specialized space refs to the scalar or tuple values used when preparing the plan. |
| `data_ref` | Space ref that holds the compiled Data space. Defaults to `data`. |
| `row_count_cell` | Data cell whose result has one row per policy. Defaults to `model_point_table`. |
| `attribute_inputs` | Names of Data attributes used by the schedule. The other fields are parameterless Data cells. |

With the compiled package, bind once and reuse the report across runs.
The binding owns the input buffers obtained from the compiled Data space.
Keep the Data inputs fixed for its lifetime and bind again after replacing
or updating them. Normal Cells calls continue to use their compiled entry
points.

```python
from MyModel_cy import mx_model
from MyModel_cy._mx_prepared_loop import PreparedLoop, QUANTITIES, DECISIONS

report = PreparedLoop(mx_model.Projection)
totals = report.totals(1000)  # cycles through the loaded rows in book order
values, decisions = report.shipped(include_decisions=True)
```

`totals` returns a quantity-by-month array. `shipped` has an additional
leading axis for policy rows. `QUANTITIES` and `DECISIONS` give the column
names in schedule order.

To generate the plan during `mx2cy` translation, provide a local lifelib
checkout at commit `04ed423a047a0e8154727513223024a58da04fbe`. The
planner requires Python 3.9 or later.

```python
{
    "prepared_loop": {
        "space": "Projection",
        "planner": {
            "reference_checkout": "../lifelib",
            "months": 120,
            "quantities": {"balance": "balance", "death_claims": ["claims", "DEATH"]},
        },
    },
}
```

`mx2cy` passes the exported formulas and the sampled Data layout to the
reference planner in a separate build process. It writes the resulting
`_mx_prepared_plan.json` into the compiled package and uses the same
report API shown above. The planner obtains the specialized refs and
input field access from the sampled model. Its arithmetic header comes
from the checkout by default.

Specify `months` and `quantities` in the planner mapping. Quantity values may
name a Cell, such as `"balance"`, or give a Cell and its extra arguments,
such as `["claims", "DEATH"]`. String arguments name space refs.
`axis` defaults to `"t"` and `horizon_cell` defaults to `"proj_len"`.
The exported space must have one item parameter. Apply model-specific
formula changes in the source model before exporting it for translation.

`input_counts` optionally lists policy-independent integer Data inputs to
fold into the schedule. The report verifies those counts when it binds its
Data space. `dense_phases` optionally lists monthly Cells with one extra
integer key. Each uses the existing `cells_param_size` extent for that key.
The Cell must be defined throughout that extent because the schedule
evaluates the whole row each month.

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

The planner can emit a native work stack when Cell keys depend on values
computed during projection.
It evaluates the required Cells on demand and caches their results for the
current policy. This also handles numeric `range` and `while` loops inside
Cells, such as a scan of a policy's subaccounts. The generated plan has
`"mode": "demand"` for this case. `QUANTITIES`, `shipped()` and `totals()`
use the same report interface. `DECISIONS` is empty because a work-stack
plan has no fixed set of decision phases per month.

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

A cells whose sampled return value is a real-valued NumPy array is normally
given a typed-memoryview return type (`const double[:]`, for example),
which makes element access from other compiled cells fast.  A memoryview,
however, supports only element access; whole-array operations (arithmetic,
NumPy methods, passing the array to functions) need the value as a regular
object.

`mx2cy` analyzes how each array-returning cells is used *inside the model*
and automatically falls back to an `object` return type when a use other
than element access is found; the decision is logged at `INFO` level.  Uses
in external scripts cannot be seen by this analysis.  If your own code
consumes an array-returning cells as a whole array and the compiled model
hands you a memoryview, set `"return_type": "object"` for that cells;
conversely, `"return_type": "memoryview"` forces the memoryview even when
the analysis would fall back.
