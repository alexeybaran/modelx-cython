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
compiler must admit the request from the exported source and spec before
running the sample or changing outputs and backups. The source and spec
must then remain the same through the sample. With `auto`, translation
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

## Optional dependency

`pip install "modelx-cython[loops]"` adds islpy 2026.2.2 as a build-time
dependency on Python 3.10 or newer. On platforms without an islpy wheel,
pip may attempt a source build. Ordinary translation and loading a
compiled model use the base installation.
