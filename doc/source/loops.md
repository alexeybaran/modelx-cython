# Opt-in loop requests

The loop interface can describe and run a request against an existing
model. This release reports that no loop kernels are qualified, so an
`auto` request uses the model's existing methods.

```python
from modelx_cython.loops import prepare

query = prepare(model.Projection[2], targets=["total_cf"], mode="auto")
plan = query.explain()
values = query.run()
```

`targets` is a nonempty list of unique public names relative to the given
model or Space. Dots separate path components. Each target must be
callable without arguments. `run()` resolves and calls them in the given
order and returns a dict keyed by target name. Each call to `run()`
resolves names against the current model. An error stops the request
and propagates to the caller.

`explain()` reports the mode, ordered targets, route, reason, and
coverage (`selected` of `total`). It can be called before any model
attributes are read.

| Mode | Behavior |
|---|---|
| `off` | Run on the given host with the reason `disabled`. |
| `auto` (default) | Run on the given host with the reason `no_qualified_kernel`. |
| `require` | Raise `RuntimeError` on `run()` before accessing the host. |

## Translation spec

To request loops during translation, add a top-level `loops` key to
the {doc}`spec`:

```python
{"loops": {"targets": ["Projection.total_cf"], "mode": "auto"}}
```

In the spec, target names are relative to the model. The `loops` declaration
must be present and unchanged before the sample runs. With `auto`, translation
reports the fallback and continues through the ordinary compiler. With
`require`, translation reports the refusal and exits before running the
sample or changing outputs and backups. Without a declaration or with
`off`, translation uses the ordinary compiler without a loop diagnostic.

## Optional dependency

`pip install "modelx-cython[loops]"` adds islpy 2026.2.2 as a build-time
dependency on Python 3.10 or newer. CI exercises the extra on standard CPython
3.12 on Linux and macOS. Those platforms have islpy wheels for this version.
On platforms without an islpy wheel, pip may attempt a source build.
The installed tests on Windows and free-threaded CPython use the base
installation. Ordinary translation, compiled models, and the loop request
interface run with that installation on every supported platform.
