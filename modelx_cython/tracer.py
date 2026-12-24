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

# Portions of this source file are derived from MonkeyType,
# a Python library for generating static type annotations from runtime types.
# Refer to the original license and copyright included with this library.

"""Trace a modelx sample and collect argument ranges, types and space parameters.

MonkeyType dispatches profile events and resolves functions. Modelx keeps
concrete values to infer array dimensions, element types and integral bounds.
"""

import inspect
import itertools
import logging
import numbers
import opcode
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from types import CodeType, FrameType, MemberDescriptorType
from typing import Any, Dict, Iterator, Optional

import numpy as np
from monkeytype.tracing import (
    CallTraceLogger,
    CallTracer,
    CodeFilter,
    get_func,
    RETURN_VALUE_OPCODE,
    YIELD_VALUE_OPCODE,
)

from modelx_cython.consts import (
    BASE_MODEL,
    FORMULA_PREF,
    MX_ASSIGN_REFS,
    MX_MODEL_MOD,
    MX_RECEIVER,
    MX_SELF,
    MX_SPACE_MOD,
    MX_SYS_MOD,
    SPACE_PARAMS,
    SPACE_PREF,
    is_user_defined,
)
from modelx_cython.monkeytype_tracing import CallTrace

_RETURN_OPCODES = {RETURN_VALUE_OPCODE}
if "RETURN_CONST" in opcode.opmap:  # Python 3.12 and 3.13
    _RETURN_OPCODES.add(opcode.opmap["RETURN_CONST"])

_logger = logging.getLogger(__name__)


@dataclass
class ReturnTypeInfo:
    """Return type observed for a traced cells method."""
    value_type: type
    is_array: bool = False
    ndim: int = 0


class RuntimeCellsInfo:
    """Merge runtime observations for one Cell or Space call.

    Preserve NumPy scalar dispatch and mixed integer arguments as objects.
    Keep the largest observed integral arguments for bounds analysis. String
    subclasses can share a string argument. The return merger logs each
    incompatible pair of observations once.

    Attributes
    ----------
    fqname : str
        Fully qualified dotted name of the traced method.
    name : str
        Bare method name (e.g. ``_f_foo``).
    module : str
        Dotted name of the module defining the method.
    arg_types : dict of str to type
        Merged argument types, excluding ``_self``.
    max_args : dict of str to int
        Largest value observed for each integral argument.
    ret_type : ReturnTypeInfo
        Merged return type information.
    """
    name: str
    module: str
    arg_types: Dict[str, type]  # without _self
    max_args: Dict[str, int]
    ret_type: ReturnTypeInfo

    def __init__(self, traces):
        observed = traces
        if not isinstance(observed, _CallObservations):
            observed = _CallObservations(traces[0])
            for trace in itertools.islice(traces, 1, None):
                observed.add(trace)
        first = observed.first
        self.fqname = first.funcname
        self.name = first.func.__name__
        self.module = first.func.__module__
        self.arg_types = {}
        self.max_args = {}
        for arg, values in observed.arguments.items():
            kind = next(iter(values))
            integral = [issubclass(tp, numbers.Integral) for tp in values]
            if all(integral):
                self.max_args[arg] = max(values.values())
            if len(values) == 1:
                self.arg_types[arg] = object if issubclass(kind, np.generic) else kind
            elif all(issubclass(tp, str) for tp in values):
                self.arg_types[arg] = str
            else:
                self.arg_types[arg] = object
                if any(integral) and not all(integral):
                    arg_types = ", ".join(f"{tp.__name__} {value}" for tp, value in values.items())
                    _logger.info(f"varying types given to argument '{arg}' in {self.fqname}: {arg_types}")
        self.ret_type = observed.result
        for kind, (left, right, args) in observed.diagnostics.items():
            _logger.info("varying %s returned from %s:%s for %s and %s for %s", kind,
                         self.fqname, left, _arg_expr(first.arg_vals), right, _arg_expr(args))

    def has_args(self):
        return bool(self.arg_types)


def _arg_expr(args):
    return ", ".join(f"{k}={str(v)}" for k, v in itertools.islice(args.items(), 1, None))


class _CallObservations:
    """Merge each trace once and retain only observations used for inference."""

    def __init__(self, first):
        self.first = first
        self.arguments = {}
        self.result = None
        self.diagnostics = {}
        self.add(first)

    def add(self, trace):
        for arg, value in itertools.islice(trace.arg_vals.items(), 1, None):
            kind = type(value)
            values = self.arguments.setdefault(arg, {})
            if kind not in values or issubclass(kind, numbers.Integral) and value > values[kind]:
                values[kind] = value
        value = trace.ret_val
        current = (ReturnTypeInfo(value.dtype.type, True, value.ndim) if isinstance(value, np.ndarray)
                   else ReturnTypeInfo(type(value)))
        previous = self.result
        if previous is None:
            self.result = current
        elif previous != current:
            self.result = self._join(previous, current, trace.arg_vals)

    def _join(self, left, right, args):
        if left.is_array != right.is_array:
            def describe(t):
                return ("array of " if t.is_array else "") + t.value_type.__name__
            self.diagnostics.setdefault("array and non-array types", (describe(left), describe(right), args))
            return ReturnTypeInfo(object)
        if left.ndim != right.ndim:
            self.diagnostics.setdefault("array dimensions", (left.ndim, right.ndim, args))
            return ReturnTypeInfo(object)
        for family in (numbers.Integral, numbers.Real):
            if issubclass(left.value_type, family) and issubclass(right.value_type, family):
                return ReturnTypeInfo(family, left.is_array, left.ndim)
        key = "array types" if left.is_array else "types"
        self.diagnostics.setdefault(key, (left.value_type.__name__, right.value_type.__name__, args))
        return ReturnTypeInfo(object, left.is_array, left.ndim)


class RuntimeValueInfo:
    """Runtime type and, for model objects, a qualified class name."""

    def __init__(self, value, mx_class=""):
        self.type_ = type(value)
        self.mx_class = mx_class

    @classmethod
    def init_mxobj(cls, value, module):
        klass = value.__class__
        if klass.__module__.partition(".")[0] == module:
            return cls(value, mx_class=f"{klass.__module__}.{klass.__qualname__}")
        return cls(value)


class RuntimeRefInfo(RuntimeValueInfo):
    """Runtime type information for a ref observed during tracing."""


class RuntimeParamInfo(RuntimeValueInfo):
    """Runtime type information for an itemspace parameter value."""


def replace_first_name(dotted_name: str, name: str):
    """Replace the first component of a dotted name."""
    _, dot, rest = dotted_name.partition(".")
    return name + dot + rest


def instance_attrs(obj: Any) -> Iterator[tuple]:
    """Yield dict attributes and assigned slots once, including inherited slots.

    Read slot descriptors by their stored names to handle name mangling.
    """
    attrs = getattr(obj, "__dict__", {})
    seen = set(attrs)
    yield from attrs.items()
    for klass in type(obj).__mro__:
        for name, member in vars(klass).items():
            if not isinstance(member, MemberDescriptorType) or name in seen:
                continue
            seen.add(name)
            try:
                yield name, getattr(obj, name)
            except AttributeError:  # slot never assigned
                pass


class MxCallTracer(CallTracer):
    """Capture argument and return values for calls in one model package."""

    def __init__(
        self,
        module: str,
        logger: CallTraceLogger,
        max_typed_dict_size: int,
        code_filter: Optional[CodeFilter] = None,
        sample_rate: Optional[int] = None,
    ) -> None:
        super().__init__(logger, max_typed_dict_size, code_filter, sample_rate)
        self.module = module
        self._functions = {}

    def handle_call(self, frame: FrameType) -> None:
        module = frame.f_globals.get("__name__")
        if not module or module.partition(".")[0] != self.module:
            return
        # Code equality ignores the owning module. Identical formulas in
        # sibling spaces can observe different argument and return types.
        code = frame.f_code
        key = module, id(code)
        func = self._functions.get(key)
        if func is None:
            func = get_func(frame)
            if func is None:
                return
            self._functions[key] = func
        if self.sample_rate and random.randrange(self.sample_rate) != 0:
            return
        if frame in self.traces:  # resuming a generator
            return
        names = code.co_varnames[:code.co_argcount]
        values = frame.f_locals
        args = {name: values[name] for name in names if name in values}
        self.traces[frame] = CallTrace(func, args)

    def handle_return(self, frame: FrameType, arg: Any) -> None:
        trace = self.traces.get(frame)
        if trace is None:
            return
        # A yield suspends the frame. An exceptional unwind has no return value.
        last_opcode = frame.f_code.co_code[frame.f_lasti]
        if last_opcode == YIELD_VALUE_OPCODE:
            trace.ret_val = arg
            return
        if last_opcode in _RETURN_OPCODES:
            trace.ret_val = arg
        del self.traces[frame]
        self.logger.log(trace)


def _is_space_method(qualname: str) -> bool:
    return qualname.startswith(SPACE_PREF) and qualname.count(".") == 1


def is_uncached_cells_code(code: CodeType) -> bool:
    """Identify public formulas by excluding nested helpers and cache wrappers.

    Cached methods delegate to ``_f_<name>`` on a miss. Only the formula
    needs tracing. Python 3.10 lacks co_qualname, so flush also checks
    that the function belongs directly to a space class.
    """
    name = code.co_name
    qualname = getattr(code, "co_qualname", None)
    return (
        (qualname is None or _is_space_method(qualname))
        and name.isidentifier()
        and is_user_defined(name)
        and not code.co_flags & inspect.CO_NESTED
        and code.co_argcount >= 1
        and code.co_varnames[0] in (MX_RECEIVER, MX_SELF)
        and FORMULA_PREF + name not in code.co_names
    )


class MxCodeFilter:
    """Trace formulas, ref assignments and itemspace calls in modelx exports."""

    _files = (MX_MODEL_MOD + ".py", MX_SPACE_MOD + ".py")

    def __init__(self):
        # Limit the lifetime of cached code objects to this sample run.
        self._public = cache(is_uncached_cells_code)

    def __call__(self, code: CodeType) -> bool:
        if not code.co_filename.endswith(self._files):
            return False
        name = code.co_name
        return (
            name.startswith(FORMULA_PREF)
            or name in (MX_ASSIGN_REFS, "__call__")
            or self._public(code)
        )


class MxCallTraceLogger(CallTraceLogger):
    """Merge sample calls into cells, ref and itemspace parameter information."""

    def __init__(self, module: str, new_model_name: str = None) -> None:
        super().__init__()
        self.module = module
        self.new_name = new_model_name
        self._observations = {}
        self.cells_info = {}
        self.ref_info = {}
        self.modules = []
        self.param_info = {}

    def log(self, trace: CallTrace) -> None:
        name = trace.funcname
        if name in self._observations:
            self._observations[name].add(trace)
        else:
            self._observations[name] = _CallObservations(trace)

    def flush(self) -> None:
        """Read refs from the first receiver and publish the merged calls."""
        for fullname, observations in self._observations.items():
            owner, _, name = fullname.rpartition(".")
            first = observations.first
            if name == MX_ASSIGN_REFS:
                receiver = next(iter(first.arg_vals.values()))
                for attr, value in instance_attrs(receiver):
                    if is_user_defined(attr):
                        self.ref_info[f"{owner}.{attr}"] = RuntimeRefInfo.init_mxobj(
                            value, self.module
                        )
                continue
            if is_user_defined(name) and not _is_space_method(first.func.__qualname__):
                continue
            info = self.cells_info[fullname] = RuntimeCellsInfo(observations)
            if info.module not in self.modules:
                self.modules.append(info.module)

        self._observations.clear()
        self._get_params()
        if self.new_name:
            self._update_model_name()

    def _update_model_name(self):
        """Point generated declarations at the translated package."""
        def rename(name):
            return replace_first_name(name, self.new_name)

        self.modules[:] = [rename(module) for module in self.modules]
        for key in list(self.cells_info):
            info = self.cells_info.pop(key)
            info.module = rename(info.module)
            self.cells_info[rename(key)] = info

        for values in (self.ref_info, *self.param_info.values()):
            for info in values.values():
                if info.mx_class:
                    info.mx_class = rename(info.mx_class)

        for key in list(self.ref_info):
            self.ref_info[rename(key)] = self.ref_info.pop(key)
        # Parameters remain accessible under both original and translated names.
        self.param_info.update({rename(k): v for k, v in self.param_info.items()})

    def _get_params(self):
        members = vars(sys.modules[f"{self.module}.{MX_MODEL_MOD}"]).values()
        base_cls = getattr(sys.modules[f"{self.module}.{MX_SYS_MOD}"], BASE_MODEL)
        model_cls = next(v for v in members if isinstance(v, type) and issubclass(v, base_cls))
        self.model = next(v for v in members if isinstance(v, model_cls))
        for space in self.model._mx_spaces.values():
            self._walk_space(space, {})

    def _walk_space(self, top_space, params):
        """Keep the most complete set of inherited parameters for each space."""
        for space in top_space._mx_walk():
            cls = space.__class__
            if params:
                key = f"{cls.__module__}.{cls.__name__}"
                if len(self.param_info.get(key, ())) < len(params):
                    self.param_info[key] = params

            if not hasattr(space, "__call__"):
                continue
            space_name = cls.__name__[len(SPACE_PREF):]
            names = getattr(sys.modules[cls.__module__], f"{SPACE_PARAMS}_{space_name}")
            for key, itemspace in space._mx_itemspaces.items():
                args = key if isinstance(key, tuple) else (key,)
                next_params = params.copy()
                for name, arg in zip(names, args):
                    next_params[name] = RuntimeParamInfo.init_mxobj(arg, self.module)
                self._walk_space(itemspace, next_params)


@contextmanager
def trace_calls(
    module: str,
    logger: CallTraceLogger,
    max_typed_dict_size: int,
    code_filter: Optional[CodeFilter] = None,
    sample_rate: Optional[int] = None,
) -> Iterator[None]:
    """Trace a sample, restoring the previous profiler before flushing."""
    old_trace = sys.getprofile()
    sys.setprofile(
        MxCallTracer(module, logger, max_typed_dict_size, code_filter, sample_rate)
    )
    try:
        yield
    finally:
        sys.setprofile(old_trace)
        logger.flush()
