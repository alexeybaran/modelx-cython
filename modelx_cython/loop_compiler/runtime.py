# SPDX-License-Identifier: LGPL-3.0-only
"""Input binding for generated reports."""

import ast
from copy import deepcopy
from hashlib import sha256
from inspect import Parameter
import operator
from pathlib import Path
from textwrap import dedent
import sys

import numpy as np

from .. import _formula_semantics, _numeric
from .._numeric import indexed_source, numeric_array, source_scalars

# Stamp the runtime when it is imported. A long-lived worker may retain
# older code in memory after the package on disk has been updated.
_RUNTIME_ID = sha256(b"".join(Path(path).read_bytes() for path in (
    __file__, _numeric.__file__, _formula_semantics.__file__))).hexdigest()


def formula_signature(function, *, exported=False):
    """Hash source structure independently of location, docstrings and modelx's self prefix."""
    if isinstance(function, str):
        function = ast.parse(dedent(function)).body[0]
        if isinstance(function, ast.Expr):
            function = function.value
    if not isinstance(function, (ast.FunctionDef, ast.Lambda)):
        raise ValueError("Cannot verify live Cell formula. Regenerate the report")
    body = [ast.Return(function.body)] if isinstance(function, ast.Lambda) else function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    args = function.args
    if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
        raise ValueError("Unsupported live Cell signature. Regenerate the prepared report")
    signature = [arg.arg for arg in args.args[int(exported):]]

    class Unbind(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return ast.Name(id=node.attr, ctx=ast.Load())
            return self.generic_visit(node)

    if exported:
        # Avoid mutating the source tree used by the front end.
        body = [Unbind().visit(stmt) for stmt in deepcopy(body)]
    parts = [ast.dump(n) for n in [*args.defaults, *body]]
    return sha256(repr((signature, parts)).encode()).hexdigest()


def space_signature(parameters, defaults, item_space=False):
    """Use literal type and representation so True, 1 and 1.0 differ."""
    return dict(parameters=list(parameters or ()),
                defaults=[_formula_semantics.constant_key(value) for value in defaults],
                item_space=item_space)


def check_binding_versions(model, versions):
    for path, expected in versions.items():
        value = resolve(model, path)
        if not isinstance(value, str) or value != expected:
            raise ValueError(f"{path}: expected binding version {expected!r}, received {value!r}")


def check_live_inputs(model, formulas, aliases=None, space_signatures=None,
                      export_evidence=None, package=None):
    """Reject live Cell inputs that formula-only code would silently discard.

    Inspect existing spaces and keys only. Calling a Cell or opening a new
    ItemSpace here would change the model we are trying to validate.
    """
    if not type(model).__module__.startswith("modelx."):
        module = type(model).__module__
        if module.endswith("._mx_model"):
            if module != f"{package}._mx_model":
                raise ValueError("Expected the exported model packaged with the prepared report")
            if export_evidence is None and any(spec["item_space"] for spec in (space_signatures or {}).values()):
                raise ValueError("ItemSpace construction is unverified. "
                                 "Re-export with export_for_reports or bind the live model")
        return
    # Inspect templates only. Entering a dynamic Space could execute user code.
    for path, target in (aliases or {}).items():
        try:
            actual = resolve(model, path)
            expected = resolve(model, target) if target else model
        except AttributeError as exc:
            raise ValueError(f"{path}: missing live reference. Regenerate the report") from exc
        if actual is not expected:
            raise ValueError(f"{path}: live reference no longer points to {target}. Regenerate the report")
    owners = {(): [model]}

    def spaces_at(path):
        if path not in owners:
            try:
                spaces = [owner.spaces[path[-1]] for owner in spaces_at(path[:-1])]
            except KeyError as exc:
                raise ValueError(f"{'.'.join(path)}: missing live Space. Regenerate the report") from exc
            expected = (space_signatures or {}).get(".".join(path))
            if expected is not None:
                for space in spaces:
                    if space.formula is not None and not _formula_semantics.inert_space_formula(space.formula.source):
                        raise ValueError(f"{space.fullname}: cannot verify dynamic Space construction. "
                                         "Declare scenario-indexed data for a static Space or use ordinary Cells")
                    params = space.formula.signature.parameters if space.formula is not None else {}
                    defaults = [p.default for p in params.values() if p.default is not Parameter.empty]
                    if (list(params) != list(space.parameters or ())
                            or any(p.kind != Parameter.POSITIONAL_OR_KEYWORD for p in params.values())
                            or space_signature(space.parameters, defaults, space.formula is not None) != expected):
                        raise ValueError(f"{space.fullname}: live Space parameters or defaults differ "
                                         "from the export. Regenerate the prepared report")
            owners[path] = spaces + [item for space in spaces for item in space.itemspaces.values()]
        return owners[path]

    for name in space_signatures or ():
        spaces_at(tuple(name.split(".")))
    for name in formulas:
        *path, member = name.split(".")
        for owner in spaces_at(tuple(path)):
            cell = owner.cells[member]
            if isinstance(formulas, dict):
                source = getattr(cell.formula, "source", None)
                if not source or formula_signature(source) != formulas[name]:
                    raise ValueError(f"{cell.fullname}: live formula differs from the export. "
                                     "Regenerate the prepared report")
            single = len(cell.parameters) == 1
            for key in cell.keys():
                args = (key,) if single else key
                if cell.is_input(*args):
                    raise ValueError(f"{cell.fullname}{args!r} has a live point input. "
                                     "Bind the value explicitly or use the live Cell")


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
        if isinstance(dimension, (bool, np.bool_)) or not 0 <= dimension <= sys.maxsize:
            raise ValueError(f"Invalid report extent {dimension}")
        # Multiplying by a NumPy scalar can silently switch the product to
        # fixed-width arithmetic before the address-space check.
        result *= operator.index(dimension)
    if result > sys.maxsize // 8:
        raise OverflowError("Report allocation exceeds the addressable size")
    return result


def slot_bytes(capacity, fixed, count, stride):
    """Count every owned slot, including its fixed-width numeric payload."""
    return capacity * (fixed + count * stride)


def snapshot(members, name):
    value = np.array(members)
    if value.ndim != 1 or value.dtype.kind not in "biuf" or value.itemsize > 8:
        raise TypeError(f"{name}: expected a vector of numeric scalars up to eight bytes each")
    return value


def checked_float(value, name):
    """Reject loss of integer identity at a dynamically typed output."""
    if isinstance(value, (int, np.integer)) and int(value) != float(value):
        raise OverflowError(f"{name}: integer result cannot be published exactly as f64. Declare i64")
    return value


def check_workspace_budget(limit, required):
    if limit is not None and required > limit:
        raise MemoryError(f"Prepared report needs {required} bytes for workspace and cached outputs, "
                          f"exceeding workspace_budget_bytes={limit}")


def bind(model, source, shape, dtype, limits=None, *, boolean_provenance=False, numeric_provenance=False, key_range=None):
    return bind_value(resolve(model, source), source, shape, dtype, limits,
                      boolean_provenance=boolean_provenance, numeric_provenance=numeric_provenance,
                      key_range=key_range)


def bind_value(value, source, shape, dtype, limits=None, *, boolean_provenance=False, numeric_provenance=False, key_range=None):
    size(shape)
    value = indexed_source(value, source)
    source_value = value
    value = numeric_array(value, source)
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
    # Exact conversion at entry cannot guarantee the same arithmetic later.
    # For example 100000001**2 rounds in a double, changing a cash-flow gate.
    if dtype == "float64" and (value.dtype.kind in "iu" or (
            isinstance(source_value, (list, tuple)) and any(
                not isinstance(v, (float, np.floating)) for v in source_scalars(source_value)))):
        raise TypeError(f"Report input {source!r} requires float64 values. "
                        "Declare integer data as i64 or convert in the source model")
    check_coordinate_kind(source_value, source, key_range)
    snapshot = np.array(value, dtype=dtype, order="C", copy=True).reshape(-1)
    if limits is not None and snapshot.size:
        if snapshot.min().item() < limits[0] or snapshot.max().item() > limits[1]:
            raise ValueError(f"Report input {source!r} violates its declared range {limits}")
    if dtype == "uint8" and boolean_provenance:
        # Keep the source scalar kind in the second bit. Python bool and
        # NumPy bool have different arithmetic, including addition.
        if isinstance(source_value, (np.ndarray, np.bool_)):
            snapshot |= 2
        elif isinstance(source_value, (list, tuple)):
            scalars = source_scalars(source_value)
            snapshot |= np.fromiter((2 if isinstance(item, np.bool_) else 0 for item in scalars),
                                    dtype=np.uint8, count=snapshot.size)
    if numeric_provenance:
        # Indexing a numeric ndarray returns a NumPy scalar. Python sequences
        # can mix Python and NumPy scalars, which an ordinary ndarray erases.
        if isinstance(source_value, (list, tuple)):
            return np.fromiter(source_scalars(source_value), dtype=object, count=snapshot.size)
        if isinstance(source_value, (np.ndarray, np.generic)):
            # A callback can distinguish e.g. np.int32 and np.int64. We still
            # validate the declared report type and range before binding.
            if value.dtype != snapshot.dtype:
                return np.array(value, order="C", copy=True).reshape(-1)
            return snapshot
        return np.array(source_value, dtype=object, copy=True).reshape(-1)
    return snapshot


def boolean_scalar(value):
    return np.bool_(value & 1) if value & 2 else bool(value)


def operation_value(value, name, kind, *, boolean_provenance=False, numeric_provenance=False):
    """Validate the scalar result promised by a declared runtime operation."""
    if kind == "bool" and isinstance(value, (bool, np.bool_)):
        return value if boolean_provenance else bool(value)
    if kind == "i64" and isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        result = operator.index(value)
        if not -2**63 <= result < 2**63:
            raise OverflowError(f"Operation {name!r} result exceeds int64")
        return value if numeric_provenance and isinstance(value, np.integer) else result
    if kind == "f64" and isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        if isinstance(value, np.floating) and value.dtype.itemsize != 8:
            raise TypeError(f"Operation {name!r} returned {value.dtype}, expected float64")
        if isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53:
            raise OverflowError(f"Operation {name!r} cannot be converted exactly to float64")
        if isinstance(value, (int, np.integer)):
            raise TypeError(f"Operation {name!r} returned an integer. Declare i64 or return float64")
        if numeric_provenance and isinstance(value, np.floating):
            return value
        return float(value)
    raise TypeError(f"Operation {name!r} must return a {kind} scalar")


def operation_record(value, name, fields):
    """Validate one event before disclosing any of its scalar observations."""
    if not isinstance(value, tuple) or len(value) != len(fields):
        raise TypeError(f"Operation {name!r} must return a tuple with {len(fields)} fields")
    return tuple(operation_value(item, f"{name}[{i}]", kind,
                                 boolean_provenance=True, numeric_provenance=True)
                 for i, (item, kind) in enumerate(zip(value, fields)))


def operation_batch(value, name, kind, count):
    """Own the result even when a host library returns a reused work buffer."""
    dtype = {"bool": "bool", "i64": "int64", "f64": "float64"}[kind]
    if type(value) is not np.ndarray or value.dtype != dtype or value.shape != (count,):
        raise TypeError(f"Operation {name!r} must return a {dtype} ndarray of shape ({count},)")
    result = value.copy()
    result.flags.writeable = False
    return result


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


def checked_integer(value):
    """Enforce the signed ABI for Python integers, preserving NumPy dispatch."""
    if type(value) is int and not -(2**63) <= value < 2**63:
        raise OverflowError("Prepared integer arithmetic exceeds int64")
    return value


def check_coordinate_kind(value, source, requirement):
    """Check every input dtype that can participate in dynamic key arithmetic."""
    if requirement is None or type(value) is int:
        return
    if isinstance(value, (list, tuple)):
        kinds = {item.dtype if isinstance(item, np.generic) else np.dtype(type(item))
                 for item in source_scalars(value) if type(item) is not int}
    else:
        kinds = {np.asarray(value).dtype}
    lo, hi = requirement["low"], requirement["high"]
    for dtype in kinds:
        # Test NumPy's actual promotion rules. Weak Python integer promotion
        # varies by version. Mixing uint64 and signed operands can yield a
        # float, even when each individual operand is representable.
        promoted = np.result_type(dtype.type(1), 1)
        if requirement["mixed"] or len(kinds) > 1:
            promoted = np.result_type(promoted, np.int64)
        if (dtype.kind not in "iu" or promoted.kind not in "iu"
                or lo < np.iinfo(dtype).min or hi > np.iinfo(dtype).max):
            raise TypeError(f"{source!r}: {dtype} cannot prove exact coordinate arithmetic "
                            f"over [{lo}, {hi}]. Use signed int64 at the source")


def runtime_identity():
    """Include the actual imported binding implementation in generated reports."""
    return _RUNTIME_ID


def check_runtime(identity):
    if identity != runtime_identity():
        raise ImportError("Prepared report runtime changed. Rebuild the report and runtime together.")
