# Installation

## Installing modelx-cython

Use Python 3.10 or newer. From the repository root, install the compiler
with the following command.

```console
$ python -m pip install .
```

Installation provides the {doc}`mx2cy <cli>` command. Install any additional
packages used by your export and sample in the same environment.

## Requirements

To open or export live models, install the optional host dependency instead.

```console
$ python -m pip install '.[live]'
```

The optional host requires [modelx](https://github.com/fumitoh/modelx) 0.33.0
or newer. The base compiler and generated reports work without modelx and
NetworkX. CI exercises both the 0.33.0 export protocol and the development
exporter that names the receiver `_self`. Both slotted and ordinary Spaces
are supported. Use `locked_spaces` for shared access on free-threaded Python
(see {doc}`freethreading`).

For older exports with a Cell parameter named `val`, the compiler corrects
the generated cache temporary in memory while tracing the sample. The
original files remain unchanged. Re-export with a recent exporter before
using that Python export as an independent reference, or compare against
live modelx. A newer export can use `self` as an ordinary formula parameter.
Prepared reports currently reserve that name and reject such formulas.
Rebuild all compiled modules together after upgrading because the internal
cache flag layout changed.

The base installation includes these dependencies.

* [islpy](https://documen.tician.de/islpy/) v2024.2+ — for integer domains,
  dependency analysis, scheduling and loop generation
* [Cython](https://cython.org/) v3.2.0+ — for compiling the translated
  models; the generated build script sets the `freethreading_compatible`
  directive, which older Cython versions do not know
* [setuptools](https://setuptools.pypa.io/) — for building the extension
  modules
* [libcst](https://libcst.readthedocs.io/) — for parsing and transforming
  the model source code
* [MonkeyType](https://monkeytype.readthedocs.io/) — for tracing runtime
  types
* [NumPy](https://numpy.org/) — for handling array-valued cells

## C compiler

The Python build tools must be able to locate a C compiler. Monthly reports
also compile C++ code. The demand engine requires C++17 support.

* **Windows**: Microsoft Visual C++ (install
  [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/)).
  Run `mx2cy` from a command prompt where the MSVC environment is set up
  (for example, a *Developer Command Prompt*), or let setuptools locate the
  compiler automatically.
* **Linux**: gcc (for example, `sudo apt install build-essential` on
  Debian/Ubuntu)
* **macOS**: clang (install the Xcode command-line tools with
  `xcode-select --install`)

If you only want to translate a model without compiling it, pass
`--translate-only` to `mx2cy`; no C compiler is needed in that case.
