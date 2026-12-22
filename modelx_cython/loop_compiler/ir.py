# SPDX-License-Identifier: LGPL-3.0-only
"""Typed calculation and storage records for the prepared report compiler."""

from dataclasses import dataclass, field

import islpy as isl


@dataclass
class Tensor:
    identifier: str
    bounds: tuple
    dtype: str
    domain: isl.Set

    @property
    def starts(self):
        return ("0",) * len(self.bounds)

    @property
    def widths(self):
        return tuple(stop if start == "0" else f"({stop} - {start})"
                     for start, stop in zip(self.starts, self.bounds))

    def allocation_widths(self, slots):
        return tuple(width if width == slot else f"min({width}, {slot})"
                     for width, slot in zip(self.widths, slots))

    def offset(self, indices, slots=None):
        slots = self.widths if slots is None else slots
        result = "0"
        allocation = self.allocation_widths(slots)
        for start, width, size, stride, index in zip(self.starts, self.widths, slots, allocation, indices):
            address = index if start == "0" else f"(({index}) - {start})"
            if size != width:
                address = f"(({address}) % {size})"
            result = f"({result} * {stride} + ({address}))"
        return result


@dataclass
class Cell(Tensor):
    name: str
    args: tuple
    scope: tuple
    formula: object
    location: str
    lower: tuple = ()

    @property
    def starts(self):
        return self.lower
    native: list = field(default_factory=list)
    locals: set = field(default_factory=set)


@dataclass
class Input(Tensor):
    source: str


@dataclass
class Output:
    cell: Cell
    name: str
    at: dict
    domain: isl.Set
