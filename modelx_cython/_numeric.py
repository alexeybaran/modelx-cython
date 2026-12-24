# SPDX-License-Identifier: LGPL-3.0-only
"""Checks at the boundary between model inputs and native numeric buffers.

Also staged next to prepared monthly reports. Keep this module independent of
the compiler and modelx so exported reports can run with just NumPy.
"""

import math
import operator
import sys

import numpy as np


def reference_key(value):
    """Preserve scalar type and signed zero in compiled and rebound constants."""
    if type(value) in (bool, int):
        return type(value).__name__, value
    if type(value) is float and math.isfinite(value):
        return "float", value.hex()
    if type(value) is tuple and all(type(item) is int for item in value):
        return "inttuple", value


def is_series(value):
    """Inspect the original lookup semantics before converting to a buffer."""
    pandas = sys.modules.get("pandas")
    return pandas is not None and isinstance(value, getattr(pandas, "Series", ()))


def indexed_source(value, source, *, nested=False, identifiers=False):
    """Resolve label lookup before converting a dense zero-based input.

    A pandas Series is indexed by label, unlike a list or a NumPy array.
    Only the permutation of 0..N-1 has an exact representation in the
    current input domains. Do not sort arbitrary labels or guess a key.
    pandas remains optional for exported books.
    """
    pandas = sys.modules.get("pandas")
    if pandas is None or not hasattr(pandas, "Series"):
        return value
    if isinstance(value, pandas.DataFrame):
        raise ValueError(f"Report input {source!r} needs explicit column and row indexing")
    if isinstance(value, pandas.Series):
        index = value.index
        if (nested or index.dtype.kind not in "iu" or not index.is_unique
                or (not identifiers and not isinstance(value.dtype, np.dtype))):
            raise ValueError(f"Report input {source!r} requires a Series with unique "
                             "integer labels 0..N-1")
        # get_indexer preserves the correspondence to source labels. Validate
        # the permutation again on every bind, including a changed row order.
        order = index.get_indexer(pandas.RangeIndex(len(value)))
        if np.any(order < 0):
            raise ValueError(f"Report input {source!r} requires integer labels 0..N-1")
        return value.to_numpy(copy=False)[order]
    if isinstance(value, (tuple, list)):
        for item in value:
            if isinstance(item, (tuple, list, pandas.Series, pandas.DataFrame)):
                indexed_source(item, source, nested=True)
    return value


def scalar_origin(value):
    """Classify the original scalar or indexed elements before array conversion."""
    value = indexed_source(value, "scalar origin")
    if type(value) in (bool, int, float):
        return "python"
    if isinstance(value, (np.ndarray, np.generic)):
        return "numpy"
    if type(value) in (list, tuple) and all(scalar_origin(item) == "python" for item in value):
        return "python"
    return "unknown"


def check_scalar_origin(value, name, expected):
    """Changing from Python to NumPy Boolean dispatch can change payments."""
    # Exported Cython array Cells can return typed views. Scalar
    # extraction from those views would otherwise hide the NumPy owner.
    origin = scalar_origin(value)
    if origin == "unknown" and isinstance(getattr(value, "base", None), np.ndarray):
        origin = "numpy"
    if origin != expected:
        raise ValueError(f"Data input {name!r} requires {expected} scalar origin for Boolean arithmetic")
    return value


def check_rounding_input(name, value):
    """A rebind must still satisfy the origin used in the rounding proof."""
    if scalar_origin(value) != "python":
        raise ValueError(f"Data input {name!r} must contain Python scalars for round(value, digits)")
    return value


def source_scalars(value):
    """Preserve scalar classes even in a list containing arrays and lists."""
    if isinstance(value, np.ndarray):
        yield from value.flat
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from source_scalars(item)
    else:
        yield value


def _check_masks(value, source):
    """NumPy can silently drop masks when stacking nested input rows."""
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple, np.ma.MaskedArray)):
                _check_masks(item, source)
    elif np.ma.is_masked(value):
        raise ValueError(f"Report input {source!r} contains masked values")


def numeric_array(value, source):
    """Check what NumPy promotion can hide before accepting its common dtype."""
    _check_masks(value, source)
    array = np.asarray(value)
    if array.dtype.kind == "f":
        if array.dtype.itemsize != 8:
            raise TypeError(f"Report input {source!r} has dtype {array.dtype}. "
                            "Bind float64 data explicitly to preserve comparison semantics")
        if isinstance(value, (list, tuple)):
            # [2**53 + 1, 0.] has dtype float64 *after losing a bit*. To
            # validate a mixed sequence inspect the original elements.
            for item in source_scalars(value):
                if isinstance(item, (int, np.integer)) and abs(int(item)) > 2**53:
                    raise OverflowError(f"Report input {source!r} cannot be converted exactly to float64")
                if isinstance(item, np.floating) and item.dtype.itemsize != 8:
                    raise TypeError(f"Report input {source!r} contains {item.dtype}, expected float64")
    return array


def monthly_array(value, name, dtype=None, *, label_lookup=None):
    """Check a sampled or rebound monthly input with its original scalar types."""
    if label_lookup is not None and is_series(value) != label_lookup:
        raise ValueError(f"Table {name!r} changed between positional and label lookup")
    try:
        value = indexed_source(value, name)
        array = numeric_array(value, name)
    except (TypeError, OverflowError) as error:
        raise ValueError(str(error)) from error
    kind = array.dtype.kind
    # An int64 buffer cannot model wraparound in narrower dtypes, or the
    # binary64 result of combining uint64 and int64. Validate the original
    # types too, since np.asarray([np.uint8(255), 0]) has dtype int64.
    def check_integer(dt):
        if dt.kind == "u" or (dt.kind == "i" and dt.itemsize != 8):
            raise ValueError(f"Data input {name!r} has dtype {dt}. Monthly integer arithmetic "
                             "requires signed 64-bit integers. Convert in the Data source "
                             "only if that preserves the intended arithmetic.")

    check_integer(array.dtype)
    if isinstance(value, (tuple, list)):
        for item in source_scalars(value):
            if isinstance(item, np.integer):
                check_integer(item.dtype)
            # Exact input values can still dispatch differently after
            # promotion in a later addition, power or threshold test.
            boolean = isinstance(item, (bool, np.bool_))
            integral = boolean or isinstance(item, (int, np.integer))
            if (kind == "f" and integral) or (kind == "i" and boolean):
                raise ValueError(f"Data input {name!r} mixes scalar kinds. "
                                 "Choose a consistent type in the Data source")
    if not array.size:
        return array
    # Booleans share an integer buffer, but can have different NumPy
    # arithmetic. Validate source dispatch before accepting the storage.
    if dtype == "bool" and kind != "b":
        raise ValueError(f"Expected Boolean input for {name}")
    if dtype == "i64" and kind != "i":
        raise ValueError(f"Expected signed 64-bit compatible integers for {name}")
    if dtype == "f64" and kind != "f":
        raise ValueError(f"Expected binary64 compatible data for {name}")
    return array


def policy_count(value, rows, *, replicate=False):
    if type(replicate) is not bool:
        raise TypeError("replicate must be a Boolean")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Expected an integer policy count")
    result = operator.index(value)
    if result < 0:
        raise ValueError("Negative policy count")
    if result and not rows:
        raise ValueError("The book is empty")
    if result > rows and not replicate:
        raise ValueError("Policy count exceeds book size. Use replicate=True for explicit replication")
    return result


def _read(data, name):
    value = getattr(data, name)
    return value() if callable(value) else value


def _identifier(value, name):
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    raise ValueError(f"Expected an integer or string identifier in {name!r}")


def _row_labels(values, name, rows):
    """Resolve keys in the same logical row order as their indexed values."""
    values = indexed_source(values, name, identifiers=True)
    if isinstance(values, (str, bytes)) or len(values) != rows:
        raise ValueError(f"Expected {rows} policy keys in {name!r}")
    return tuple(_identifier(value, name) for value in values)


def auxiliary_input(values, name, row_keys, supplied_keys):
    """Verify an external policy vector against the bound input identity."""
    if row_keys is None:
        if supplied_keys is not None:
            raise ValueError(f"Cannot check {name} keys without a declared row_key")
    elif supplied_keys is None or _row_labels(supplied_keys, name, len(row_keys)) != row_keys:
        raise ValueError(f"Expected {name} keys in the bound policy row order")
    return values


def snapshot_identity(data, rows, version, row_key, input_row_keys):
    """Read immutable book identity without guessing labels of anonymous arrays."""
    revision = _identifier(_read(data, version), version) if version else None

    def labels(name):
        return _row_labels(_read(data, name), name, rows)

    keys = labels(row_key) if row_key else None
    if keys is not None:
        if len(set(keys)) != rows:
            raise ValueError(f"Duplicate policy key in {row_key!r}")
        for field, name in input_row_keys.items():
            if labels(name) != keys:
                raise ValueError(f"Policy row order for {field!r} differs from {row_key!r}")
    return revision, keys
