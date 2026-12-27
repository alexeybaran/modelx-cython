"""Request-local inputs and the registry of exact generated host types."""

from dataclasses import dataclass
from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader
import sys

from ._ir import Unsupported


def _ultimate_owner(array):
    import numpy as np

    owner = array
    while type(owner) is np.ndarray and owner.base is not None:
        owner = owner.base
    while type(owner) is memoryview and owner.readonly:
        owner = owner.obj
    return owner


def bind_input(value, kind, dtype, shape, target, site):
    """Check source representation and lifetime before any formula runs."""
    if kind == "scalar":
        expected = {"bool": bool, "i64": int, "f64": float}[dtype]
        if type(value) is not expected:
            raise Unsupported("input_scalar_type", target, site=site)
        if dtype == "i64" and not (-(1 << 63) <= value < (1 << 63)):
            raise Unsupported("input_scalar_range", target, site=site)
        return value

    import numpy as np

    expected = np.dtype({"bool": np.bool_, "i64": np.int64, "f64": np.float64}[dtype])
    if type(value) is not np.ndarray or value.dtype != expected:
        raise Unsupported("input_array_dtype", target, site=site)
    if value.ndim != len(shape) or any(n < need for n, need in zip(value.shape, shape)):
        raise Unsupported("input_array_shape", target, site=site)
    if not value.flags.aligned or not value.flags.c_contiguous or any(
        stride <= 0 for stride, size in zip(value.strides, value.shape) if size
    ):
        raise Unsupported("input_array_stride", target, site=site)
    if value.flags.writeable or type(_ultimate_owner(value)) is not bytes:
        raise Unsupported("input_array_owner", target, site=site)
    return value


def check_host(target, site):
    """Reading U0 cache flags needs exclusive access to the host."""
    if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        raise Unsupported("host_concurrency", target, site=site)


@dataclass(frozen=True)
class _Bound:
    entry: object
    host: object
    inputs: tuple


@dataclass(frozen=True)
class _Entry:
    host_type: type
    target: str
    bind_inputs: object
    kernel: object
    build_id: str

    def bind(self, host):
        if type(host) is not self.host_type:
            raise Unsupported("native_host_type", self.target)
        return _Bound(self, host, self.bind_inputs(host))

    def run(self, bound, *, trace=None):
        if type(bound) is not _Bound or bound.entry is not self:
            raise TypeError("bound request belongs to a different loop entry")
        return self.kernel(bound.host, bound.inputs, trace)


_entries = {}


def register(host_type, target, bind_inputs, kernel, build_id):
    """Install the generated hooks after the extension finishes defining them."""
    name = host_type.__module__
    module = sys.modules[name]
    path = vars(module).get("__file__", "")
    spec = vars(module).get("__spec__")
    if not (
        path.endswith(tuple(EXTENSION_SUFFIXES))
        and spec is not None and isinstance(spec.loader, ExtensionFileLoader)
        and bind_inputs.__module__ == name == kernel.__module__
        and type(build_id) is str and len(build_id) == 64
    ):
        raise RuntimeError("invalid generated loop entry")
    local = target.rsplit(".", 1)[-1]
    key = id(host_type), local
    if key in _entries:
        raise RuntimeError(f"duplicate generated loop entry: {target}")
    _entries[key] = _Entry(host_type, target, bind_inputs, kernel, build_id)


def find(host, targets):
    """Resolve one root without accessing a property or method on the host."""
    if len(targets) != 1:
        return None
    host_type = type(host)
    entry = _entries.get((id(host_type), targets[0]))
    if entry is not None and entry.host_type is host_type:
        return entry
    return None
