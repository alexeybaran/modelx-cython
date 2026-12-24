# Copyright (c) 2023-2025 Fumito Hamamura <fumito.ham@gmail.com>

# This library is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation version 3.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library.  If not, see <http://www.gnu.org/licenses/>.

"""Translation settings for mx2cy. See doc/source/spec.md for the public schema."""

from modelx_cython.report_contract import validate_report
from modelx_cython.consts import MODULE_PREF, SPACE_PREF


def cashflow_report(output, *, months=None, columns=None, engine="isl", **planner):
    """Build the opt-in prepared_loop spec for a top-level monthly report.

    The translator discovers columns on the exported Cell. `months` is a
    checked capacity, never a sampled length. Request the runtime-keyed
    evaluator explicitly with `engine="demand"`.
    """
    if months is not None:
        planner["months"] = months
    spec = {"output": output, "planner": dict(planner, engine=engine)}
    if columns is not None:
        spec["columns"] = columns
    return _report_spec(spec)


def _report_spec(spec):
    output = spec["output"]
    path = output.split(".") if isinstance(output, str) else ()
    if len(path) != 2 or not all(s.isidentifier() for s in path):
        raise ValueError("prepared_loop.output must name a top-level report such as Projection.result_cf")
    if spec.get("space", path[0]) != path[0]:
        raise ValueError("prepared_loop.space conflicts with output")
    planner = spec.get("planner", {})
    if not isinstance(planner, dict) or planner.get("kind", "monthly") != "monthly":
        raise ValueError("prepared_loop.output requires a monthly planner")
    if "quantities" in planner:
        raise ValueError("Choose either prepared_loop.output or explicit planner.quantities")
    engine = planner.get("engine", "isl")
    fixed = engine == "isl"
    if planner.get("start_cell") is not None:
        raise ValueError(f"{output}: inferred reports start at month zero. "
                         "Use explicit planner.quantities for a start_cell contract")
    result = dict(spec, space=path[0], planner={"engine": engine, "require_isl": fixed, **planner})
    validate_report(result)
    return result


class TransSpec:
    """Validate report settings and resolve exported class names into nested specs."""

    SPACES = "spaces"
    SPACE_PARAMS = "space_params"
    CELLS = "cells"
    LOOP_AXIS = "loop_axis"
    CELLS_PARAM_SIZE = "cells_param_size"
    CELLS_PARAMS = "cells_params"   # deprecated
    SIZE = "size"   # deprecated
    RET_T = "return_type"
    RET_MEMORYVIEW = "memoryview"   # RET_T value forcing memoryview emission
    PARAM_T = "param_type"

    def __init__(self, data: dict) -> None:
        self._data = data
        for key, default in (("infer_types", False), ("cpow", False),
                             ("inline_cache_entries", True), ("scalar_loops", True)):
            flag = data.get(key, default)
            if type(flag) is not bool:
                raise ValueError(f"{key} must be True or False")
            setattr(self, key, flag)
        report = data.get("prepared_loop")
        if report is not None:
            if not isinstance(report, dict):
                raise ValueError("prepared_loop must be a mapping")
            if "output" in report:
                report = _report_spec(report)
            else:
                validate_report(report)
        self.prepared_loop = report

    def get_spec(self, object_path: str):
        """Follow exported module and class prefixes, ignoring system modules."""
        data = self._data
        for part in object_path.split(".")[1:]:
            if part.startswith((MODULE_PREF, SPACE_PREF)):
                name = part.split("_", 2)[2]
                data = (data.get(self.SPACES) or {}).get(name) or {}
        return data
