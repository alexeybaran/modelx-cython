# SPDX-License-Identifier: LGPL-3.0-only
"""Host checks for scenario aggregation and externally solved valuations.

Supply an independently declared registry, including the book, valuation node,
strategy and scenario in each key as appropriate. Validate observations before
building a result map. A checked numerical result still needs financial review.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real
from typing import Hashable, Optional


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    # Fixed-width NumPy integers overflow in abs(min_int) and subtraction.
    # Normalize before performing arithmetic or comparing signed and unsigned
    # inputs. Never silently round a wider scalar into a different observation.
    if isinstance(value, Integral):
        return int(value)
    number = float(value)
    if not isfinite(number) or number != value:
        raise ValueError(f"{label} must be a finite number representable as float64")
    return number


@dataclass(frozen=True)
class PathResult:
    """One observation. Failed and inapplicable paths must carry their status."""

    version: str
    key: Hashable
    value: Optional[Real] = None
    status: str = "ok"


@dataclass(frozen=True)
class PathRegistry:
    """The required ordered paths for a particular rule and data version."""

    version: str
    keys: tuple

    def __post_init__(self):
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("A path registry requires a version")
        if isinstance(self.keys, (str, bytes, set, frozenset)):
            raise TypeError("Supply an ordered sequence of path keys")
        object.__setattr__(self, "keys", tuple(self.keys))
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise ValueError("Required paths must be nonempty and unique")

    def validate(self, rows):
        """Return values in registry order, or fail before any aggregation."""
        required = set(self.keys)
        received = {}
        for row in rows:
            if not isinstance(row, PathResult):
                raise TypeError("Expected PathResult observations before mapping or aggregation")
            if row.version != self.version:
                raise ValueError(f"Path {row.key!r} has a different version {row.version!r}")
            if row.key not in required:
                raise ValueError(f"Unexpected path {row.key!r}")
            if row.key in received:
                raise ValueError(f"Duplicate path {row.key!r}")
            if row.status != "ok":
                raise ValueError(f"Incomplete path {row.key!r} with status {row.status!r}")
            received[row.key] = _finite(row.value, f"Path {row.key!r}")
        if len(received) != len(required):
            missing = [key for key in self.keys if key not in received]
            raise ValueError(f"Missing required paths {missing!r}")
        return {key: received[key] for key in self.keys}


def _check_solve(value, status, count, cap, tolerance):
    if status != "converged":
        raise ValueError(f"Solver did not converge (status {status!r})")
    if (isinstance(count, bool) or not isinstance(count, Integral)
            or isinstance(cap, bool) or not isinstance(cap, Integral)
            or int(cap) <= 0 or not 0 <= int(count) <= int(cap)):
        raise ValueError("Invalid or exceeded solver budget")
    tolerance = _finite(tolerance, "Tolerance")
    if tolerance < 0:
        raise ValueError("Solver tolerance must be nonnegative")
    return _finite(value, "Solver result"), tolerance


def checked_root(value, *, status, iterations, max_iterations, residual, tolerance):
    """Check a continuous equation against the application's residual tolerance."""
    value, tolerance = _check_solve(value, status, iterations, max_iterations, tolerance)
    if abs(_finite(residual, "Residual")) > tolerance:
        raise ValueError("Solver residual exceeds tolerance")
    return value


def checked_boundary(value, *, status, trials, max_trials, lower, tolerance,
                     observations, verify_below=()):
    """Validate an observed infeasible/feasible bracket from an external solve.

    Each observation is a distinct (amount, feasible) pair. Optional verification
    amounts must be actual additional observations below the selected bracket.
    A signed residual may guide a discontinuous search. Only the predicate
    determines feasibility. This check cannot prove global monotonicity.
    """
    value, tolerance = _check_solve(value, status, trials, max_trials, tolerance)
    lower = _finite(lower, "Lower bracket")
    # A mixed integer/float subtraction can round an actual width to zero.
    if lower >= value or Fraction(value) - Fraction(lower) > tolerance:
        raise ValueError("Invalid bracket or width exceeds tolerance")
    seen = {}
    for amount, feasible in observations:
        amount = _finite(amount, "Trial amount")
        if amount in seen:
            raise ValueError(f"Duplicate trial amount {amount!r}")
        if type(feasible) is not bool:
            raise TypeError("Each trial requires an explicit Boolean feasibility result")
        if feasible != (amount >= value) or lower < amount < value:
            raise ValueError("Trial contradicts the reported feasibility boundary")
        seen[amount] = feasible
    if len(seen) != int(trials) or lower not in seen or value not in seen:
        raise ValueError("Trial count or observed bracket endpoints disagree with the solve")
    verified = set()
    for point in verify_below:
        point = _finite(point, "Verification point")
        if point >= lower or point not in seen or point in verified:
            raise ValueError("Verification requires distinct observed points below the bracket")
        verified.add(point)
    return value
