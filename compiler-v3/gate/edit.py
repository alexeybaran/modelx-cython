"""Check the Guide 2.1 MYGA edit receipt and independently replay consumed rows."""

import math
from numbers import Real

from .check import digest, require


ROW_COUNT = 6063
PROFILE = {"atol": 1e-6, "rtol": 1e-10}
CHANGED = (13, 14, 15)
CONTROL = (13, 14, 14)
PRIOR_EXPENSE = 4.458333333333333
EDITED_EXPENSE = 4.520833333333333
EVENTS = (
    "source_save_begin", "source_save_end",
    "first_request_begin", "first_request_consumed", "control_request_consumed",
    "pre_batch_check_completed", "off_report_consumed",
    "requested_batch_begin", "requested_batch_end", "requested_outputs_consumed",
    "warm_batch_begin", "warm_batch_end", "independent_check_begin", "independent_check_end",
)


def _object(receipt, field):
    value = receipt.get(field)
    require(isinstance(value, dict), f"Missing or invalid {field}")
    return value


def _finite(value):
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _within(value, reference):
    return _finite(value) and abs(value - reference) <= PROFILE["atol"] + PROFILE["rtol"] * abs(reference)


def validate_edit_preflight(receipt):
    """Verify identities and the first two consumed requests before running a batch."""
    require(receipt.get("schema") == "m1r6-edit-v1" and
            receipt.get("arm") in ("live", "stock", "sampled", "declared") and
            receipt.get("mode") in ("fresh", "previous-loaded"), "Unknown edit receipt or run type")
    require(receipt.get("precision") == "fp64" and receipt.get("profile") == PROFILE,
            "Expected the SEC FP64 comparison profile")
    require(receipt.get("fallback") is False, "Missing execution path or fallback observed")

    source = _object(receipt, "source")
    require(isinstance(source.get("relative_file"), str) and source["relative_file"] and
            source.get("only_change") == ["return 0.1875 * x", "return 0.25 * x"], "Wrong source edit")
    _check_identity(source, "source", needs_prior=True)
    _check_identity(_object(receipt, "artifact"), "artifact", receipt["mode"] == "previous-loaded")
    if receipt["mode"] == "previous-loaded":
        require(_within(receipt.get("previous_value"), PRIOR_EXPENSE), "Wrong previous-loaded expense")

    for field, coordinate, expected in (
        ("first_request", CHANGED, EDITED_EXPENSE), ("control_request", CONTROL, 0.0)
    ):
        idx, point_id, t = coordinate
        request = _object(receipt, field)
        args = request.get("args")
        require(type(request.get("idx")) is int and request["idx"] == idx and
                type(request.get("point_id")) is int and request["point_id"] == point_id and
                request.get("cell") == "expenses" and isinstance(args, list) and len(args) == 1 and
                type(args[0]) is int and args[0] == t, f"Wrong Cell or key in {field}")
        require(_within(request.get("value"), expected), f"Incorrect amount in {field}")


def _check_identity(identity, label, needs_prior):
    prior = identity.get("prior_sha256")
    edited = identity.get("edited_sha256")
    require(digest(edited) and identity.get("loaded_sha256") == edited, f"Stale or missing loaded {label}")
    require((digest(prior) and prior != edited) if needs_prior else prior is None,
            f"Invalid prior {label} identity")


def validate_edit_results(receipt, rows, expected_rows, warm_rows, prior_rows):
    """Compare consumed rows to independent prior and edited expense ledgers."""
    count, max_error = 0, 0.0
    previous = (-1, 0, 0)
    receivers, controls = set(), {}
    for count, (actual, expected, warm, prior) in enumerate(
        zip(rows, expected_rows, warm_rows, prior_rows, strict=True), 1
    ):
        idx, point_id, t, reference = expected
        key = (idx, point_id, t)
        next_month = key == (previous[0], previous[1], previous[2] + 1)
        next_receiver = key == (previous[0] + 1, previous[1] + 1, 0)
        require(all(map(_finite, key)) and 0 <= idx < 14 and (next_month or next_receiver),
                f"Invalid oracle receiver or order at row {count}")
        previous = key
        receivers.add(idx)
        for label, row in (("batch", actual), ("warm batch", warm), ("prior oracle", prior)):
            require(len(row) == 4 and tuple(row[:3]) == key and all(map(_finite, row[:3])),
                    f"Wrong {label} receiver or key at row {count}, expected {key}")
        require(_finite(reference) and _finite(prior[3]), f"Invalid oracle amount at {key}")
        for label, value in (("batch", actual[3]), ("warm batch", warm[3])):
            require(_within(value, reference), f"Incorrect {label} expense at {key}")
            max_error = max(max_error, abs(value - reference))
        if key in (CHANGED, CONTROL):
            controls[key] = prior[3], reference

    require(count == ROW_COUNT and len(receivers) == 14 and controls.keys() == {CHANGED, CONTROL},
            "Incomplete ordered expense outputs")
    prior, edited = controls[CHANGED]
    prior_control, control = controls[CONTROL]
    require(_within(prior, PRIOR_EXPENSE) and _within(edited, EDITED_EXPENSE) and
            _within(prior_control, 0.0) and _within(control, 0.0), "Wrong independent edit or control amount")
    require(_within(_object(receipt, "first_request").get("value"), edited) and
            _within(_object(receipt, "control_request").get("value"), control),
            "First or control result differs from the independent oracle")
    return {"rows": count, "max_abs_error": float(max_error), "reference_prior": float(prior),
            "reference_edited": float(edited), "reference_control": float(control)}


def _clocks(receipt):
    measurement = receipt.get("measurement")
    require(measurement in ("functional", "timed"), "Unknown measurement type")
    events = receipt.get("events")
    require(isinstance(events, list), "Missing ordered clock events")
    times, previous = {}, 0
    for event in events:
        require(isinstance(event, dict) and "ns" in event, "Incomplete clock event")
        name, ns = event.get("name"), event["ns"]
        require(isinstance(name, str) and name and name not in times, "Invalid or duplicate clock event")
        if measurement == "timed":
            require(type(ns) is int and ns >= previous, f"Nonmonotonic clock at {name}")
            previous = ns
        else:
            require(ns is None, f"Unexpected functional clock at {name}")
        times[name] = ns
    require(tuple(name for name in times if name in EVENTS) == EVENTS,
            "Missing or reordered source, request, batch or check events")
    if measurement == "functional":
        require(receipt.get("save_to_ns") is None, "Unexpected functional clock summary")
        return None
    saved = times["source_save_end"]
    first, outputs, checked = "first_request_consumed", "requested_outputs_consumed", "independent_check_end"
    intervals = {name: times[name] - saved for name in (first, outputs, checked)}
    require(receipt.get("save_to_ns", intervals) == intervals, "Clock summary differs from recorded events")
    return {
        "save_to_first_consumed": intervals[first],
        "save_to_outputs_consumed": intervals[outputs],
        "save_to_independent_check": intervals[checked],
        "warm_batch": times["warm_batch_end"] - times["warm_batch_begin"],
    }


def validate_edit_receipt(receipt, rows, expected_rows, warm_rows, prior_rows):
    """Replay the edit preflight, clocks and raw outputs for diagnosis."""
    validate_edit_preflight(receipt)
    clocks = _clocks(receipt)
    batch = _object(receipt, "batch")
    require(batch.get("rows") == ROW_COUNT and batch.get("ordered") is True and
            batch.get("roles") == ["idx", "point_id", "t", "expenses"], "Wrong batch output contract")
    stats = validate_edit_results(receipt, rows, expected_rows, warm_rows, prior_rows)
    return {**stats, "clock_ns": clocks}
