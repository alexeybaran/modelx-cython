# SPDX-License-Identifier: LGPL-3.0-only
"""Input binding for generated reports."""

import operator
import sys

import numpy as np


def resolve(model, source):
    if not isinstance(source, str):
        return source
    value = model
    for step in source.split("."):
        if step.endswith("()"):
            value = getattr(value, step[:-2])()
        else:
            value = getattr(value, step)
    return value


def parameter(model, source):
    value = resolve(model, source)
    result = operator.index(value)
    if isinstance(value, (bool, np.bool_)) or not 0 <= result <= 2**31 - 1:
        raise ValueError(f"Invalid report integer parameter {source!r}")
    return result


def size(shape):
    result = 1
    for dimension in shape:
        if not 0 <= dimension <= sys.maxsize:
            raise ValueError(f"Invalid report extent {dimension}")
        result *= dimension
    if result > sys.maxsize // 8:
        raise OverflowError("Report allocation exceeds the addressable size")
    return result


def check_workspace_budget(limit, required):
    if limit is not None and required > limit:
        raise MemoryError(f"Prepared report needs {required} bytes for workspace and cached outputs, "
                          f"exceeding workspace_budget_bytes={limit}")


def bind(model, source, shape, dtype, limits=None, *, boolean_provenance=False):
    return bind_value(resolve(model, source), source, shape, dtype, limits,
                      boolean_provenance=boolean_provenance)


def bind_value(value, source, shape, dtype, limits=None, *, boolean_provenance=False):
    size(shape)
    source_value = value
    value = np.asarray(value)
    if value.shape != shape:
        raise ValueError(f"Report input {source!r} has shape {value.shape}, expected {shape}")
    accepted = {"float64": "fiu", "int64": "iu", "uint8": "b"}
    if value.dtype.kind not in accepted[dtype]:
        raise TypeError(f"Report input {source!r} has incompatible dtype {value.dtype}")
    if dtype == "int64" and value.dtype.kind == "u" and value.size and int(value.max()) > 2**63 - 1:
        raise OverflowError(f"Report input {source!r} exceeds int64")
    if dtype == "float64" and value.dtype.kind in "iu" and value.size:
        if int(value.min()) < -2**53 or int(value.max()) > 2**53:
            raise OverflowError(f"Report input {source!r} cannot be converted exactly to float64")
    snapshot = np.array(value, dtype=dtype, order="C", copy=True).reshape(-1)
    if dtype == "uint8" and boolean_provenance:
        # Keep the source scalar kind in the second bit. Python bool and
        # NumPy bool have different arithmetic, including addition.
        if isinstance(source_value, (np.ndarray, np.bool_)):
            snapshot |= 2
        elif isinstance(source_value, (list, tuple)):
            scalars = np.asarray(source_value, dtype=object).reshape(-1)
            snapshot |= np.fromiter((2 if isinstance(item, np.bool_) else 0 for item in scalars),
                                    dtype=np.uint8, count=snapshot.size)
    if limits is not None and snapshot.size:
        if int(snapshot.min()) < limits[0] or int(snapshot.max()) > limits[1]:
            raise ValueError(f"Report input {source!r} violates its declared range {limits}")
    return snapshot


def boolean_scalar(value):
    return np.bool_(value & 1) if value & 2 else bool(value)


def operation_value(value, name, kind, *, boolean_provenance=False):
    """Validate the scalar result promised by a declared runtime operation."""
    if kind == "bool" and isinstance(value, (bool, np.bool_)):
        return value if boolean_provenance else bool(value)
    if kind == "i64" and isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        result = operator.index(value)
        if not -2**63 <= result < 2**63:
            raise OverflowError(f"Operation {name!r} result exceeds int64")
        return result
    if kind == "f64" and isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    raise TypeError(f"Operation {name!r} must return a {kind} scalar")


def operation_instance(instances, factory, key, name):
    """Create one operation per active partition in the current report run."""
    if key not in instances:
        operation = factory(*key)
        if not callable(operation):
            raise TypeError(f"Operation factory {name!r} must return a callable for partition {key}")
        instances[key] = operation
    return instances[key]


def selection(value, extent, start=0):
    if not start <= value < extent:
        raise IndexError(f"Output index {value} is outside {start} <= index < {extent}")
    return value
