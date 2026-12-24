# SPDX-License-Identifier: LGPL-3.0-only
"""Exact arithmetic required when a runtime coordinate selects an ISL edge.

A range declaration constrains values. It says nothing about the arithmetic
performed on a NumPy scalar at the call site. Compute a sufficient interval
for every operand and intermediate over the actual guarded reader domain.
The binding checks the original scalar types against that contract, before
materializing any producer or selecting a compressed address.
"""

from dataclasses import dataclass, field


@dataclass
class CoordinateProof:
    sources: set = field(default_factory=set)
    bounds: list = field(default_factory=list)

    def record(self, requirements, domain):
        if not self.sources or not self.bounds or domain.is_empty():
            return
        low = min(pair[0].intersect_domain(domain).min_val().to_python() for pair in self.bounds)
        high = max(pair[1].intersect_domain(domain).max_val().to_python() for pair in self.bounds)
        if low < -(2**63) or high >= 2**63:
            raise ValueError("Coordinate arithmetic may exceed int64")
        # Multi-input expressions also need safe cross-dtype promotion.
        for key in self.sources:
            previous = requirements.get(key, {})
            requirements[key] = dict(low=min(low, previous.get("low", low)),
                                     high=max(high, previous.get("high", high)),
                                     mixed=previous.get("mixed", False) or len(self.sources) > 1)
