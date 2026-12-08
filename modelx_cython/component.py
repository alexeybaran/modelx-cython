"""A compiled package used as a component of another model (experimental, ALM fork).

A :class:`Component` holds one instance of a compiled model, its inputs bound from a mapping
(:func:`~modelx_cython.binding.bind_mapping`), and *step inputs*: arrays indexed by month that
the host writes one month at a time (a credited rate the host computes from its own state). The
block's Cells read them as ordinary array References, so the compiled code is unchanged.

Rules that keep the block's cached values right:

* ``step(t, **values)`` writes month ``t`` of each step input, then returns the declared outputs
  of month ``t``. After the first month stepped (any month: a host may never step month 0),
  months are stepped in order: month ``t`` needs ``t-1`` stepped.
* Writing a month again with another value (the host recomputed it after its own input
  changed) discards the block's values: a fresh instance is bound to the same inputs, the step
  inputs keep months before ``t`` and forget the later ones. Values of earlier months are then
  computed again on demand from the kept history, so they equal the first computation.
* ``rebind(**inputs)`` replaces bound inputs on a fresh instance and forgets the history.

A Component pickles as (package, Space, inputs, step-input lengths, outputs), without values or
history, so a live model that holds one as a Reference exports as usual (the exported model
unpickles a fresh Component, importing the compiled package by name).
"""
import importlib
import math

import numpy as np

from .binding import bind_mapping


class StepOrderError(RuntimeError):
    """A month stepped before the months it depends on."""


class Component:

    def __init__(self, package, space, inputs, step_inputs, outputs):
        self.package = package
        self.space_name = space
        self.inputs = dict(inputs)
        self.step_lengths = dict(step_inputs)
        self.outputs = tuple(outputs)
        self.resets = 0
        self._history = {name: np.full(n, np.nan) for name, n in self.step_lengths.items()}
        self._stepped = None
        self._new_instance()

    def _new_instance(self):
        module = importlib.import_module(self.package)
        self.model = type(module.mx_model)()
        bound = dict(self.inputs)
        bound.update(self._history)
        bind_mapping(self.model, {self.space_name: bound})
        space = self.model
        for part in self.space_name.split('.'):
            space = getattr(space, part)
        self.space = space
        self._outs = [getattr(space, name) for name in self.outputs]

    def step(self, t, **values):
        if self._stepped is None:
            self._stepped = t - 1
        if t > self._stepped + 1:
            raise StepOrderError(f'{self.package}: month {t} stepped before month {self._stepped + 1}')
        if t <= self._stepped:
            # a month written before only as NaN (never stepped) is set without a reset
            changed = any(not _same(self._history[k][t], v) and not math.isnan(self._history[k][t])
                          for k, v in values.items())
            if changed:     # the host recomputed month t with other inputs
                for arr in self._history.values():
                    arr[t:] = np.nan
                self._stepped = t - 1
                self.resets += 1
                self._new_instance()
        for k, v in values.items():
            self._history[k][t] = v
        if t > self._stepped:
            self._stepped = t
        return tuple(f(t) for f in self._outs)

    def rebind(self, **inputs):
        self.inputs.update(inputs)
        for arr in self._history.values():
            arr[:] = np.nan
        self._stepped = None
        self._new_instance()

    def __reduce__(self):
        return (Component, (self.package, self.space_name, self.inputs, self.step_lengths,
                            self.outputs))


def _same(a, b):
    return a == b or (isinstance(a, float) and math.isnan(a) and isinstance(b, float) and math.isnan(b))
