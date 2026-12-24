# SPDX-License-Identifier: LGPL-3.0-only
"""Closed author-facing report contracts, shared by CLI and direct staging."""

VERSION = 1
THRESHOLD_OPERATORS = {"first_at_or_below": "<=", "first_at_or_above": ">="}
_GENERIC = {
    "kind", "version", "binding_versions", "parameters", "axes", "constraints", "domains", "trial_cache", "storage", "check_slots",
    "workspace_budget_bytes", "inputs", "outputs", "operations", "types",
}
_MONTHLY = {
    "kind", "version", "axis", "engine", "require_isl", "months", "horizon_cell",
    "start_cell", "opening_months", "quantities", "policy_bounds", "input_counts",
    "dense_phases", "triangular_phases", "dense_input_axes", "memoized_keys",
    "bind_monthly_inputs", "bind_policy_cells", "bind_keyed_inputs", "bind_horizon",
    "input_version", "row_key", "input_row_keys", "workspace_budget_bytes",
    "reuse_budget_bytes", "binding_budget_bytes", "binding_scope", "demand_limits", "capture_events", "fuse_reductions",
    *THRESHOLD_OPERATORS, "bound_override",
}
_COMMON = {"space", "row_count_cell", "data_ref"}


def _mapping(value, path):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{path} must be a mapping with string keys")
    return value


def _fields(spec, allowed, path, required=()):
    unknown = _mapping(spec, path).keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {path} fields: {', '.join(sorted(unknown))}")
    missing = set(required) - spec.keys()
    if missing:
        raise ValueError(f"Missing {path} fields: {', '.join(sorted(missing))}")


def validate_planner(options, kind):
    _fields(options, _GENERIC if kind == "generic" else _MONTHLY, f"{kind} planner")
    version = options.get("version", VERSION)
    if type(version) is not int or version != VERSION:
        raise ValueError(f"Unsupported planner version {version!r}")
    if options.get("kind", kind) != kind:
        raise ValueError(f"Expected planner.kind={kind!r}")
    if kind == "monthly":
        if len(THRESHOLD_OPERATORS.keys() & options.keys()) > 1:
            raise ValueError("Select one first-hit comparison per report")
        engine = options.get("engine", "isl")
        for name in ("reuse_budget_bytes", "binding_budget_bytes"):
            if name in options and (type(options[name]) is not int or options[name] < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if "binding_scope" in options:
            if options["binding_scope"] not in ("policy", "book") or not any(
                    options.get(name) for name in ("bind_monthly_inputs", "bind_keyed_inputs")):
                raise ValueError("binding_scope requires bound inputs and a 'policy' or 'book' scope")
        for name in ("capture_events", "fuse_reductions"):
            if name in options and type(options[name]) is not bool:
                raise ValueError(f"{name} must be a Boolean")
        if "demand_limits" in options:
            limits = options["demand_limits"]
            _fields(limits, {"keys", "bytes", "depth", "retries"}, "demand_limits")
            if engine != "demand" or any(type(v) is not int or not 0 < v < 2**63 for v in limits.values()):
                raise ValueError("demand_limits requires engine='demand' and positive integer limits")
        if engine == "demand":
            incompatible = set(options).intersection({
                "memoized_keys", "bind_keyed_inputs", "bind_monthly_inputs", "reuse_budget_bytes",
                "dense_phases", "triangular_phases", "dense_input_axes", "capture_events", "binding_budget_bytes", "fuse_reductions"})
            if incompatible:
                raise ValueError(f"Fixed options {sorted(incompatible)} cannot be used with demand")
        if engine not in ("isl", "demand"):
            raise ValueError("planner.engine must be 'isl' or 'demand'")
        if options.get("require_isl", engine == "isl") is not (engine == "isl"):
            raise ValueError("Choose planner.engine explicitly, consistent with require_isl")
        return
    for name in ("parameters", "axes", "types", "domains", "inputs", "outputs", "operations"):
        _mapping(options.get(name, {}), f"planner.{name}")
    for path, expected in _mapping(options.get("binding_versions", {}), "planner.binding_versions").items():
        if (not all(part.isidentifier() for part in path.split("."))
                or not isinstance(expected, str) or not expected.strip()):
            raise ValueError("binding_versions must map attribute paths to nonempty version strings")
    for name, spec in options.get("inputs", {}).items():
        if isinstance(spec, str):
            continue
        _fields(spec, {"type", "source", "shape", "trial", "range"}, f"input {name}", {"source"})
        if type(spec.get("trial", False)) is not bool:
            raise ValueError(f"{name}: trial must be a Boolean")
    for name, spec in options.get("outputs", {}).items():
        if isinstance(spec, str):
            continue
        _fields(spec, {"cell", "at"}, f"output {name}", {"cell"})
        _mapping(spec.get("at", {}), f"output {name}.at")
    for name, spec in options.get("operations", {}).items():
        _fields(spec, {"source", "reads", "writes", "axis", "type", "factory", "partition_by",
                       "fields", "batch", "owner"}, f"operation {name}", {"source"})
        if type(spec.get("factory", False)) is not bool:
            raise ValueError(f"{name}: factory must be a Boolean")
        if "owner" in spec and (not isinstance(spec["owner"], str)
                                or not {"fields", "batch"}.intersection(spec)):
            raise ValueError(f"{name}: owner requires a named record or batch Cell")
        if "axis" in spec and not spec.get("writes"):
            raise ValueError(f"{name}: an ordering axis requires mutable state")
        for field in ("reads", "writes"):
            resources = spec.get(field, ())
            if (not isinstance(resources, (tuple, list))
                    or any(not isinstance(key, str) or not key for key in resources)
                    or len(set(resources)) != len(resources)):
                raise ValueError(f"{name}: {field} must list distinct resource names")


def validate_report(spec):
    _mapping(spec, "prepared_loop")
    if "planner" not in spec:
        raise ValueError("prepared_loop requires a planner. External schedules and arithmetic headers "
                         "are unsupported. Request an ISL plan from the exported Cells.")
    options = _mapping(spec["planner"], "planner")
    kind = options.get("kind", "monthly")
    if kind not in ("generic", "monthly"):
        raise ValueError(f"Unknown planner.kind {kind!r}")
    if kind == "generic":
        _fields(spec, {"planner"}, "generic prepared_loop")
    else:
        _fields(spec, _COMMON | {"planner", "output", "columns"}, "monthly prepared_loop")
        if "output" not in spec and "space" not in spec:
            raise ValueError("A monthly report requires a space or output")
        if "columns" in spec and "output" not in spec:
            raise ValueError("prepared_loop.columns requires an output")
    validate_planner(options, kind)
