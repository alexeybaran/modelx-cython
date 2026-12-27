# Opt-in loop requests

The loop interface can describe and run a request against an existing
model. `auto` uses the model's existing methods while native kernels
undergo qualification.

```python
from modelx_cython.loops import prepare

query = prepare(model.Projection[2], targets=["total_cf"], mode="auto")
plan = query.explain()
values = query.run()
```

`targets` is a nonempty list of unique public names relative to the given
model or Space. Dots separate path components. Each target must be
callable without arguments. On the host route, each `run()` resolves
and calls the targets in order against the current model. Both the host
and native routes return a dict keyed by target name. An error stops the
request and propagates to the caller.

`explain()` reports the mode, ordered targets, route, reason, and
coverage (`selected` of `total`). It can be called before any model
attributes are read.

| Mode | Behavior |
|---|---|
| `off` | Run on the given host with the reason `disabled`. |
| `auto` (default) | Run on the given host with the reason `no_qualified_kernel`. |
| `require` | Bind and run a matching native root. A request without a matching root raises `RuntimeError` on `run()` before accessing the host. |

## Translation spec

To request loops during translation, add a top-level `loops` key to
the {doc}`spec`:

```python
{"loops": {"targets": ["Projection.total_cf"], "mode": "require"}}
```

In the spec, target names are relative to the model. With `require`, the
compiler checks the exported source, spec, and sample before changing
outputs and backups. The current native build accepts a flat export with
one Space and a sample that imports its model and calls the selected root
directly. For an export package named `Pricing`, the sample is:

```python
from Pricing import mx_model
mx_model.Projection.total_cf()
```

The call must start with a fresh model and reach the required Cells.
Translation uses the public signatures, return types, and caches from
U0's actual trace. The source, spec, and sample must remain unchanged
through the sample. With `auto`, translation
reports the fallback and continues through the ordinary compiler. Without
a declaration or with `off`, the ordinary compiler runs without a loop diagnostic.

A native build uses the usual public Cell call, such as
`model.Projection.total_cf()`. The package entry point takes the exact
generated Space instance and its local root name:

```python
query = prepare(model.Projection, targets=["total_cf"], mode="require")
values = query.run()
```

The first native slice handles a single scalar result, a statically
bounded one-dimensional recurrence, and an ordered sum. The usual
`cells_param_size` entries declare the cache bounds. Array inputs require
a contiguous, read-only NumPy array with a stable immutable `bytes`
owner. `run()` checks the current bindings before entering the kernel.

## Native reports

An admitted table root builds a native module alongside the original Python
export as part of the ordinary CLI build. Use the same `loops` declaration
to select the root. The CLI also builds its ordinary Cython package.

A report request takes a fresh ItemSpace from the original Python export.
It returns the labeled table for that item. For a full book, prepare the
base Space and call `totals(count)` with the number of physical rows. The
native reduction visits those rows in order and returns a compensated sum.
It validates the bindings on every fresh ItemSpace and releases each item
it acquires, including when binding or a Cell raises.

```python
one = prepare(model.Projection[0], targets=["result_cf"], mode="require")
result = one.run()["result_cf"]
del model.Projection[0]
book = prepare(model.Projection, targets=["result_cf"], mode="require")
total = book.totals(len(model.Data.model_point_table()))["result_cf"]
```

The report path requires the GIL, stable inputs, and exclusive use of the
export during the request. An ItemSpace with populated Cell caches, a
removed or replaced ItemSpace, and a book factory with outstanding items
are rejected before policy calculations. Public Data methods keep their
ordinary behavior, including their caches.

Repeated calls on a prepared request reuse the static analysis of the
export sources. Each call checks the native module, report manifest, and
export source digests again, and checks the live classes, owners and
input values before calculation. References on the prepared Space and
its reachable exported owners must retain their original primitive
types or bindings. References used as fixed values by the plan must
retain the same value.

Rebuild report sidecars from earlier experimental versions with the
current CLI. A sidecar with an earlier book ABI raises
`report_book_abi` when selected.

## Optional dependency

`pip install "modelx-cython[loops]"` adds islpy 2026.2.2 as a build-time
dependency on Python 3.10 or newer. On platforms without an islpy wheel,
pip may attempt a source build. Ordinary translation and loading a
compiled model use the base installation.
