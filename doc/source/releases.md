# Release Notes

## v0.1.1.dev1 (development)

This branch targets Python 3.10 and newer. It supports both the modelx
0.33.0 export protocol and the new `_self` receiver. Existing exports can
be translated without the live modelx host. Install the optional `live`
extra to export or edit models.

Rebuild the entire compiled package after upgrading. Cache flags now occupy
one byte, including the flags accessed atomically in locked Spaces. Legacy
exports with a Cell parameter named `val` are corrected in memory for sample
tracing. Compare their compiled results against the live model because the
old export itself could store values under incorrect keys.

The ordinary compiler traces uncached Cells, handles incompatible parameter
defaults and separates a cached Cell's public argument type from local
reassignments in its formula. Small scalar recurrences can use an
incremental ISL schedule. The `scalar_loops` and `inline_cache_entries`
options independently control these two ordinary execution optimizations.

Use {doc}`cli` and {doc}`spec` to request a prepared report, inspect the
schedule and select any required runtime engine. Requesting a prepared
report leaves ordinary Cell calls available.

Prepared reports default to a verified static plan. Explicitly set
`engine="demand"` for the budgeted runtime work stack. Generating arbitrary
external plans and supplying arithmetic headers through the model spec
are no longer supported. Historical study pins live in the benchmark.
Use `--native-arithmetic` for the optional ordinary compilation directives.
Reports require `replicate=True` to cycle beyond the input row count.

For a Python export that should retain its original methods,
`modelx_cython.report_export.stage_exported_report` stages the native
report separately. It returns the Cython source paths relative to the
package parent. Build them with the same strict floating-point flags used
by the CLI. Import checks the host source digests. Package the original
Python sources together with the report.

## v0.1.0 (5 September 2026)

This release supports the two export options that
[modelx v0.33.0](https://github.com/fumitoh/modelx/releases) adds to
`Model.export`: Space classes that declare `__slots__`, which is how modelx
exports a model by default from that version, and Spaces exported as
*locked*, so that the compiled model can be called from several threads on a
free-threaded build of Python.

### Exports that declare `__slots__`

From v0.33.0, modelx declares `__slots__` on the Space classes it generates,
and the `use_slots` parameter of `Model.export` defaults to `True`.  The
tracer now reads the References of a traced Space from the slots along its
MRO as well as from its `__dict__`, so `mx2cy` translates either style of
export, and the `__slots__` statement is dropped from the classes that
become `cdef` classes, whose attributes are C struct fields rather than
named slots.  The two styles translate to the same Cython sources.

With modelx-cython v0.0.9 and earlier, tracing such an export fails on the
first Space of the model, and the model has to be exported with
`export(path, use_slots=False)`
([#40](https://github.com/fumitoh/modelx-cython/issues/40)).

### Locked Spaces and free-threaded Python

modelx v0.33.0 also adds the `locked_spaces` parameter of `Model.export`,
which exports the Spaces that threads share with a model-wide lock: their
cells calculate each cached value at most once, and a cache hit is returned
without taking the lock.  `mx2cy` now translates such classes, keeping the
double-checked locking of the export:

* the `_has_` flag of a cells cached in a typed variable or a C array is
  read through `_mx_load_flag` and written through `_mx_store_flag`, an
  acquire load and a release store on a free-threaded build and plain
  accesses elsewhere, so that a thread that sees the flag set without
  holding the lock also sees the value stored before it;
* the dict of a dict-cached cells is created in `__init__` rather than on
  first use, which several threads could otherwise do at once;
* the generated `setup.py` sets the Cython directive
  `freethreading_compatible`, so that importing the compiled package on a
  free-threaded build (`python3.13t`, `python3.14t`) does not re-enable the
  GIL.

Unlocked Spaces translate exactly as before.  {doc}`freethreading` describes
how to export, compile and run such a model, and what the compiled model
guarantees.  modelx-cython v0.0.9 and earlier cannot compile a locked
export.

### Benchmark

[Model Points Per Second](https://claude.ai/code/artifact/54f9f8b4-285a-4c24-9b1d-39a74d43d5db)
measures both changes on lifelib's `BasicTerm_SC`, comparing modelx v0.32.0
with modelx-cython v0.0.9 against the commits released here:

* the pure-Python export runs 1.26&times; faster with `__slots__`;
* through `mx2cy` that change is worth nothing (&minus;0.8%, inside the
  noise), because cythonization turns the cache variables into `cdef` fields
  either way &mdash; but the compiled model runs 14.3&times; the export;
* exported with `locked_spaces` and compiled, the model reaches 5.38&times;
  on eight threads of a free-threaded CPython 3.14, or 78,309 model points a
  second.

### Requirements

Cython v3.2.0 or later is now required, for the `freethreading_compatible`
directive, and the declared minimum Python version is 3.8.  Python versions
up to 3.14 are listed in the package metadata.

## Earlier releases

Releases before v0.1.0 are listed on the
[GitHub releases page](https://github.com/fumitoh/modelx-cython/releases).
