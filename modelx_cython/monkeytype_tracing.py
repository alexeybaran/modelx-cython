# SPDX-License-Identifier: LGPL-3.0-only
"""Value observations for the standard MonkeyType tracer."""
from dataclasses import dataclass
from typing import Any, Callable

from monkeytype.util import get_func_fqname


@dataclass(eq=False)
class CallTrace:
    """Keep the observed values until modelx has merged their types and ranges."""

    func: Callable
    arg_vals: dict
    loc_vals: dict | None = None
    ret_val: Any = None
    yield_val: Any = None

    @property
    def funcname(self):
        return get_func_fqname(self.func)
