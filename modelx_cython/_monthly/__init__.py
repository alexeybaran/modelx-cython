# SPDX-License-Identifier: MIT
# Adapted from lifelib 1298d14f, copyright (c) 2022 lifelib Developers. See LICENSE.txt.
"""In-process neutral planner for the version 1 monthly report format.

Derived from lifelib's gpu-pilot/looptool with the typed key and strict
inference rules from authoring-trial/lower and end-to-end-trial/compiler.
Only the typed expression, access analysis and schedule export are used.
The worker imports this package directly, without staging or patching code.
"""


def validate_policy_bounds(bounds, integer_cells):
    """Check the same domain contract at source analysis and after serialization."""
    if not isinstance(bounds, dict):
        raise ValueError("policy_bounds must map integer Cells to inclusive bounds")
    for name, limits in bounds.items():
        if (name not in integer_cells or not isinstance(limits, (list, tuple)) or len(limits) != 2
                or any(type(n) is not int or not -2**63 < n < 2**63 for n in limits)
                or limits[0] > limits[1]):
            raise ValueError(f"{name}: expected a used integer policy Cell and ordered integer bounds")
