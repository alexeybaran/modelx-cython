# modelx-cython: Cythonize modelx models

## Unified ISL CPU benchmark

See the [SEC report workflow and archived comparisons](benchmarks/isl-sec/README.md). The monthly planner is bundled. The compiler uses ISL for dependency analysis and scheduling. Exported models can run without NetworkX or the live modelx host. Install `modelx-cython[live]` if you also open or export live models.

## Generic ISL prepared reports

Select modelx Cell outputs and compile their dependencies into an opt-in native report. See [cash-flow report discovery](doc/source/spec.md#prepared_loop), [generic reports and capital validation](doc/source/generic-validation.md) and the [compiler architecture review](doc/source/loop-architecture.md).

**Important:**
modelx-cython is currently highly experimental and is released only for early adopters with advanced software engineering skills to explore its capability.

[modelx]:(https://github.com/fumitoh/modelx)

## What is modelx-cython?

modelx-cython is a Python package for cythonizing exported [modelx] models.

![modelx Ecosystem](https://raw.githubusercontent.com/fumitoh/modelx-cython/main/doc/source/images/modelx-ecosystem.png)

## Usage

Suppose `model` in the code below is a modelx Model.
The code creates a pure-Python model of `model` as a Python package named "Model_nomx" in the current directory.

```python
>>> model.export("Model_nomx")
```

Place a `sample.py` beside the exported package. It should import the export
and exercise representative Cell calls, key ranges and result types. Supply
a [spec file](doc/source/spec.md) named `spec.py` when you need explicit
cache sizes, arithmetic options or a prepared report.

From that directory, run `mx2cy Model_nomx` with a spec or use the following
command for sample-only translation.

```sh
mx2cy Model_nomx --no-spec
```

This will create a Python package named "Model_nomx_cy", next to the original "Model_nomx".

## Command

See the [report selection options](doc/source/cli.md#selecting-a-prepared-cash-flow-report). The following command runs the sample and displays the report plan without compiling it.

```sh
mx2cy MyModel --report Projection.result_cf --report-months 360 --explain-report
```

```
usage: mx2cy [-h] [--sample SAMPLE] [--spec SPEC | --no-spec] [--setup SETUP] [--translate-only | --compile-only]
             [--log-level LOG_LEVEL] [--report SPACE.CELL] [--report-column LABEL]
             [--report-months N] [--report-engine {isl,demand}] [--explain-report]
             [--native-arithmetic] model_path

Translate an exported modelx model into Cython and compile it.

positional arguments:
  model_path            Path to an exported modelx model to translate into Cython

options:
  -h, --help            show this help message and exit
  --sample SAMPLE       Path to a sample file to run for collecting type information (default: sample.py)
  --spec SPEC           Path to a spec file for setting parameters (default: spec.py)
  --no-spec             Skip the spec file (default: False)
  --setup SETUP         Path to a setup file for Cython (default: setup.py)
  --translate-only      Perform translation only (default: False)
  --compile-only        Perform compilation only (default: False)
  --log-level LOG_LEVEL
                        Logging level: NOTSET(0), DEBUG(10), INFO(20), WARNING(30), ERROR(40), CRITICAL(50) (default:
                        WARNING)
```

## See Also

* [modelx GitHub Repository](https://github.com/fumitoh/modelx)
* [modelx Documentation](https://docs.modelx.io)
* [modelx Blog](https://modelx.io/allposts)

## How to Install

Install this development version from the repository root with Python 3.10
or newer. Use the `live` extra if you also want to open and export modelx
models.

```sh
python -m pip install .
# Or install the optional live host in the same step
python -m pip install '.[live]'
```

## Requirements

The compiler depends on Cython 3.2+, setuptools, LibCST, MonkeyType, NumPy and
islpy 2024.2+. Install the dependencies of your exported package and sample
separately. Building native modules requires a C compiler. Monthly reports
also need a C++ compiler with C++17 support for the demand engine.

The test matrix covers exports from modelx 0.33.0 and the development
exporter with `_self` receivers. Both ordinary and slotted Spaces are
supported. To share a compiled model across threads on free-threaded
Python, export with `locked_spaces`. Rebuild all extensions together after
upgrading the compiler. See the [installation guide](doc/source/installation.md).

## License

Copyright 2023-2026, Fumito Hamamura

modelx is free software; you can redistribute it and/or
modify it under the terms of
[GNU Lesser General Public License v3 (LGPLv3)](https://github.com/fumitoh/modelx-cython/blob/master/LICENSE.txt).

