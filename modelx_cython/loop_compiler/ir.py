# SPDX-License-Identifier: LGPL-3.0-only
"""Typed calculation and storage records for the prepared report compiler."""

from dataclasses import dataclass, field
from typing import Optional

import islpy as isl


@dataclass
class Tensor:
    identifier: str
    bounds: tuple
    dtype: Optional[str]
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
        result = None
        allocation = self.allocation_widths(slots)
        for start, width, size, stride, index in zip(self.starts, self.widths, slots, allocation, indices):
            # A unit ring has one address even for negative logical dates.
            # The caller still evaluates the index (it may raise).
            if size == "1":
                continue
            address = index if start == "0" else f"(({index}) - {start})"
            if size != width:
                address = f"(({address}) % {size})"
            result = f"({address})" if result is None else f"({result} * {stride} + ({address}))"
        return result or "0"


@dataclass
class Cell(Tensor):
    name: str
    args: tuple
    scope: tuple
    formula: object
    location: str
    lower: tuple = ()

    native: list = field(default_factory=list)
    locals: set = field(default_factory=set)
    local_types: dict = field(default_factory=dict)

    @property
    def starts(self):
        return self.lower


@dataclass
class Input(Tensor):
    source: str


@dataclass
class Output:
    cell: Cell
    name: str
    at: dict
    domain: isl.Set

    @property
    def shape(self):
        return tuple(width for arg, width in zip(self.cell.args, self.cell.widths) if arg not in self.at)
