# Command reference

Installing modelx-cython makes the `mx2cy` command available as an
executable script.  The command can also be invoked as
`python -m modelx_cython`.

## Synopsis

```text
usage: mx2cy [-h] [--sample SAMPLE] [--spec SPEC | --no-spec] [--setup SETUP]
             [--translate-only | --compile-only] [--log-level LOG_LEVEL]
             [--report SPACE.CELL] [--report-column LABEL] [--report-months N]
             [--report-engine {isl,demand}] [--explain-report] [--native-arithmetic]
             model_path

Translate an exported modelx model into Cython and compile it.
```

`mx2cy` reads the exported model package at `model_path`, translates a copy
of it named `<model_path>_cy` into Cython source, and compiles the copy in
place.  The original package is never modified.

## Positional arguments

`model_path`
: Path to an exported modelx model to translate into Cython.  The
  translated copy is created next to it, with `_cy` appended to its name.
  If a package with that name already exists, it is renamed with a
  `_BAK1` suffix first; an older `_BAK1` backup is deleted (only one
  backup is kept).

## Options

`--sample SAMPLE`
: Path to a sample file to run for collecting type information
  (default: `sample.py`).  The script is executed as `__main__` with the
  parent directory of `model_path` prepended to `sys.path`, while every
  cells call in the model is traced.  The script must run the model in a
  single thread: the tracer is installed for the thread that runs the
  script only.  See {doc}`tutorial`.

`--spec SPEC`
: Path to a spec file for setting parameters (default: `spec.py`).  The
  file must contain a single Python dict literal; see {doc}`spec`.
  Mutually exclusive with `--no-spec`.

`--no-spec`
: Skip the spec file (default: `False`).  Without a spec, cache array
  sizes are derived solely from the argument values observed during the
  sample run.

`--setup SETUP`
: Path to a setup file for Cython (default: `setup.py`).  During
  translation, `mx2cy` *writes* a generated setup script to this path;
  during compilation it runs the script with
  `python <setup> build_ext --inplace`.  With `--compile-only`, an
  existing (possibly hand-edited) setup script is used as is.

`--translate-only`
: Perform translation only (default: `False`): trace the sample, rewrite
  the copied sources and generate `.pxd` files and the setup script, but
  do not compile.  Mutually exclusive with `--compile-only`.

`--compile-only`
: Perform compilation only (default: `False`): skip tracing and
  translation, and just run the setup script on a previously translated
  package.  Mutually exclusive with `--translate-only`.

`--log-level LOG_LEVEL`
: Logging level: `NOTSET`(0), `DEBUG`(10), `INFO`(20), `WARNING`(30),
  `ERROR`(40), `CRITICAL`(50) (default: `WARNING`).  Either the name or
  the number is accepted.  At `INFO` level, mx2cy reports type-inference
  decisions, such as cells whose observed types vary between calls, spec
  sizes overridden by larger observed argument values, and array-returning
  cells that fall back to an `object` return type.

## Exit status

`mx2cy` exits with status 0 on success.  When compilation runs, the exit
status of the `setup.py build_ext --inplace` subprocess is returned.

## Files

`sample.py`
: Sample script that exercises the model (input; the name can be changed
  with `--sample`).

`spec.py`
: Spec file with translation parameters (input; the name can be changed
  with `--spec`; optional with `--no-spec`).

`setup.py`
: Cython build script (generated; the path can be changed with
  `--setup`).  It sets the Cython directive `freethreading_compatible`,
  so that importing the compiled package on a free-threaded build of
  Python does not re-enable the GIL (see {doc}`freethreading`); the
  directive does nothing on a build with the GIL.

`<model>_cy/`
: The translated and compiled package (output).

`build/`
: Working directory created by setuptools during compilation.

## Selecting a prepared cash-flow report

```sh
mx2cy MyModel --report Projection.result_cf --report-months 360 --explain-report
mx2cy MyModel --report Projection.result_cf --report-months 360 --report-column net_cf
```

Both commands use the existing sample and spec. Use a month capacity
supported by the model. The first command runs the sample and prints
the plan without replacing or building the compiled package. The second
builds a report limited to the selected column. Replace the example
Cell and label with ones present in the export.

| Option | Effect |
| --- | --- |
| `--report SPACE.CELL` | Discover a direct monthly DataFrame report in the export. |
| `--report-column LABEL` | Repeat to select several columns. Their order follows the source. |
| `--report-months N` | Check each policy horizon against the output capacity. |
| `--report-engine isl` | Require the default fixed schedule. A planning error stops translation. |
| `--report-engine demand` | Explicitly request the native work stack and per-policy cache for runtime keys. |
| `--explain-report` | Inspect discovered monthly columns, timing and bindings or a generic spec's regions, dependencies, storage and schedule. Leaves the compiled package untouched. |
| `--native-arithmetic` | Enable Cython type inference, C power and strict floating-point build settings. Check the numerical contract before use. |

These options require translation. See {doc}`spec` for policy bounds,
timing constraints, direct quantity specifications and the Python API.
