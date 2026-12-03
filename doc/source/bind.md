# Compile small, run large

Compiling is the expensive step: the sample is traced, and every Cell of the model is translated
and compiled, whatever the size of the model's data. The code that comes out depends on the
model's structure and on the types the sample saw, not on the size of its inputs. So one model
can be compiled from a *small* version of itself -- a short horizon, a few model points, a small
book -- and run on the inputs of any model of the same structure, bound to it when it is loaded.

## 1. Declare the ranges for the largest model

The ranges of the integer arguments of cached Cells (a month, a policy index) are what the sample
cannot give for a larger model: declare them in the spec, for the largest model the compiled
package will run ({doc}`spec`, `cells_param_size`), and ask the compiler to refuse a range left
to the sample:

```python
{"require_declared_ranges": True,
 "cells_param_size": {"t": (-1, 601)},              # every Space: months -1 to 600
 "spaces": {"Path": {"spaces": {"Run": {"cells_param_size": {"d": 2147483647}}}}}}
```

With `require_declared_ranges`, `mx2cy` stops before compiling and lists every argument of a
cached Cell, as `Space.Cell(argument)`, whose range is not declared. A `spaces` entry must name a
child Space of the level it is written at: an entry written at the wrong level is an error
naming the entry and where a Space of that name is, before the sample runs.

## 2. Compile the small model

Export the small model and compile it as usual, with a sample that visits every branch of every
Cell on the small data (types depend on the branch taken, not on the size of the data):

```console
$ mx2cy Small_nomx --sample sample.py --spec spec.py
```

The compiled package records what the sample saw in each Reference in `_mx_refs.json`.

## 3. Bind the large model's inputs

```python
import modelx_cython
from Large_nomx import mx_model as large        # an exported model of the same structure
from Small_nomx_cy import mx_model as compiled  # the compiled small model

modelx_cython.bind(compiled, large)             # before anything is calculated
compiled.Projection.pv(0)                       # the large model, compiled
```

{py:func}`modelx_cython.bind` sets every Reference of every static Space of the compiled model that
holds data (anything but a Space, a module or a class) from the same Space of the source model,
and returns the number set. ItemSpaces copy their References from the static Spaces when they
are created, so binding the static Spaces binds the whole model. It refuses, with a
{py:exc}`modelx_cython.BindError` naming every offending Reference:

* a model that has made ItemSpaces already (they would keep the References they were made with):
  bind first;
* a Space or a data Reference of the source that the compiled model does not have (the two
  models differ in structure);
* an array of another dtype or number of dimensions than the sample's (its shape is free: a
  longer horizon is a longer array);
* a number of another kind than the sample's: a float where the sample had an integer, an
  integer or a float where it had a bool (an integer is a float);
* a value that a typed Reference of the compiled model cannot hold.

A run that leaves a declared range raises {py:exc}`IndexError` naming the Cell, the argument, the
value and the range, for example `Path.Run.cash: argument index out of range. Expected t in
[-1, 601), got t=611. The range is fixed when the model is compiled: declare it in
'cells_param_size' in the spec and rebuild, or sample the required indices.`; the error's
`_mx_cell` attribute is the Cell's name.

## Measured

The lifelib ALM core compiles one package from its 36-month parity model with ranges declared
to 600 months, and runs its 600-month, 5,000-instrument W1 model on it with W1's inputs bound:
the build takes 223 s on four cores (555 s before the build changes of this release) with a peak
of 2.3 GB for all its processes, `bind` sets 212 References in about a millisecond, and W1's
results are bit-identical to those of W1 bound by the core's own binding function.

## Changing inputs after calculating

A compiled model does not compute values again when an input changes: its inputs are bound
before anything is calculated, and other inputs are bound on a new instance of the model
(`type(mx_model)()`). An exported model (modelx 0.33 and later) raises `StaleItemSpaceError` when
a Reference is set on a Space whose ItemSpaces were made with the old value; the compiled model
keeps the behaviour documented here, as `mx2cy` removes that check from the runtime it compiles
(its values are C fields the check could not reach).
