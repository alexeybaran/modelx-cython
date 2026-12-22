# Generic ISL prepared reports

The opt-in generic planner compiles selected exported modelx Cells to an iterative Cython report. The compiler extracts dependencies from the formulas. ISL orders the integer iterations and generates loop control. The report owns its prepared inputs and workspace. Ordinary modelx Cells use their existing entry points.

## Build and run

Use Python 3.9 or later and the normal modelx-cython build prerequisites. The generic planner ships with modelx-cython and uses the installed ISL dependency. The lifelib research checkout is optional for testing the legacy monthly planner.

Export a model and provide a normal modelx-cython trace sample. Add the generic planner to the compiler specification.

```python
{
    "prepared_loop": {
        "planner": {
            "kind": "generic",
            "parameters": {
                "months": "Assumptions.months",
                "policies": "Assumptions.policy_count()",
            },
            "axes": {"t": "months", "p": "policies"},
            "domains": {"Projection.reserve": {"t": "months + 1"}},
            "inputs": {
                "initial_balance": "Assumptions.balance",
                "rates": {"source": "Assumptions.rates", "shape": ["months"]},
            },
            "outputs": {
                "reserve": {"cell": "Projection.reserve", "at": {"t": 0}},
                "cashflows": "Projection.cashflow",
            },
        },
    },
}
```

```bash
mx2cy Portfolio --sample sample.py --spec spec.py
```

```python
from Portfolio_cy import mx_model
from Portfolio_cy._mx_prepared_loop import PreparedReport

report = PreparedReport(mx_model)
results = report.run()
audit = report.plan()
memory = report.memory_stats()
report.close()
```

Report values are NumPy arrays in inherited ItemSpace parameter order followed by Cell parameter order. Coordinates supplied through `at` remove that axis from the result. A scalar result is a zero-dimensional array. Each run returns fresh output arrays. Call `rebind()` after the source inputs change. A failed rebind preserves the previous binding.

### Specification

| Field | Contract |
|---|---|
| `parameters` | Read-only nonnegative signed 32-bit integers. Values can be literals, model paths or explicit zero-argument accessors ending in `()`. A parameter name also binds the corresponding identifier or `self` reference in a reachable formula. |
| `constraints` | Optional integer comparisons and Boolean combinations on parameters. The compiler uses these facts to prove bounds and the binder checks them on every rebind. |
| `axes` | Keys identify Cell and inherited ItemSpace parameters. Use an extent or a mapping with `start` and `stop` or `start` and `extent`. Bounds use integer constants and report parameters with addition and subtraction. An axis defaults to a start of zero and can include a negative base shock key. |
| `domains` | Qualified Cell paths with per-axis overrides. This is useful for a terminal PV point or a child projection using a different horizon. |
| `inputs` | Map formula references to data paths. Use a qualified key when different Spaces bind the same name differently. Array inputs have a declared shape. Field access such as `paths()["mortality"][t]` can bind to the key `paths.mortality`. |
| `types` | Qualified Cell result types from `f64`, `i64` or `bool`. The compiler infers simple integer and Boolean results from source expressions and defaults other scalar Cells to `f64`. Input types use the same names. |
| `outputs` | Map report names to qualified Cell paths or to a Cell with a map of fixed index selections. Name each requested snapshot separately, or express it as an indexed Cell. |
| `operations` | Declare callable references with a `source` model path, optional `factory`, named `reads` and `writes`, and an `axis` for serialized state changes. |

Dense arrays accept tuple subscripts or nested subscripts. Read-only binding copies and validates arrays once. An `i64` input can declare a closed `range`, such as `[1, 12]`. The binder verifies that every input value lies in that interval. The analyzer can use the interval for a conservative access such as `benefit(t - lag[t])`. The compiler proves that all possible producer coordinates are inside the domain. The execution uses the actual lag.

### Trial inputs and operations

Declare a scalar input with `"trial": True` to allow a funding solver to evaluate candidates with `report.run(trial={"opening_assets": amount})`. Prepared data buffers stay bound. The compiler identifies calculations independent of trial inputs and callbacks, retains their required results, and reuses them on later runs. Projection state and owned operation state are initialized for each run. A failed trial restores the default bindings.

An external operation can be a Python function or a compiled callable. When `factory` is true, the bound function is called at the start of each report to create a fresh callable. A mutable operation needs a factory, one unconditional call site with a single ordered axis, and exclusive ownership of resources it writes. For example, a trading operation can own an opaque position book and return the scalar cash effect at each date. The contract assumes callbacks access the resources they declare. Use a host-level funding solver to supply candidate inputs and interpret trial results.

## Verification and benchmark

Run the differential tests and the existing shared scheduler tests from the compiler checkout.

```bash
python -m pytest -q modelx_cython/tests/test_generic_loops.py \
    modelx_cython/tests/test_isl_program.py modelx_cython/tests/test_scalar_isl.py
python benchmarks/isl-sec/verify_results.py
```

The generic tests cover nested valuation, a forward projection followed by a backward PV, mutual recursion, monthly portfolio feedback, ordered reductions, bounded history, invalid dependencies, and adaptive trial reuse. The SEC command verifies the saved 19-product evidence. The SEC package also provides a separate native rebuild procedure.

The benchmark builds an example through the standard CLI and tests a single generated binary at five horizon and policy-count combinations. It compares all values against an independent iterative reserve calculation. Each result records raw timings and separate input, projection workspace and output bytes.

```bash
python benchmarks/isl-generic/run.py /absolute/path/to/new-work-directory
```

The compiler design and current supported subset are described in [DESIGN.md](DESIGN.md).
