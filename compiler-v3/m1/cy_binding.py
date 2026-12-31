"""Load a contract-specific native evaluator for a Python-hosted artifact."""

import ctypes as ct
import os
from pathlib import Path


_COMMON_TYPES = (
    ct.c_char_p, ct.c_int64, ct.c_double, ct.c_uint32, ct.c_double, ct.c_char_p,
)
_RESULT_TYPES = (ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint32))
_STATUSES = {1: "ABI mismatch", 2: "invalid request", 3: "capacity", 4: "numerical"}


def _open_library(path):
    image = ct.CDLL(str(path))
    if os.name == "nt":
        from _ctypes import FreeLibrary
        from weakref import finalize

        # ctypes function objects keep the image alive until they are collected.
        finalize(image, FreeLibrary, image._handle).atexit = False
    return image


class NativeExecutionError(RuntimeError):
    def __init__(self, status):
        self.status = status
        super().__init__(f"native evaluator status {status} ({_STATUSES.get(status, 'unknown')})")


class _CtypesCall:
    def __init__(self, symbol, report):
        symbol.argtypes = _COMMON_TYPES + (() if report else (ct.c_int32,)) + _RESULT_TYPES
        symbol.restype = ct.c_int
        self._symbol = symbol
        self._report = report

    def __call__(self, receiver, key, opening, horizon, growth, name, month):
        value = ct.c_double()
        stats = (ct.c_uint32 * 4)()
        args = (receiver, key, opening, horizon, growth, name)
        if not self._report:
            args += (month,)
        status = self._symbol(*args, ct.byref(value), stats)
        return status, value.value, tuple(stats)


class _Backend:
    def __init__(self, call, report, evidence):
        self._call = call
        self._report = report
        self._evidence = evidence

    @property
    def _mx_contract(self):
        return "report" if self._report else "recursive"

    def __call__(self, receiver, key, opening, horizon, growth, name, month):
        if not -(1 << 63) <= key < (1 << 63) or not 0 <= horizon < (1 << 32):
            raise ValueError("key or horizon is outside the native ABI range")
        if month is not None and (self._report or not 0 <= month < (1 << 31)):
            raise ValueError("month is outside the native ABI range")
        if "\0" in receiver or "\0" in name:
            raise ValueError("native identifiers cannot contain NUL")
        status, value, stats = self._call(
            receiver.encode("utf-8"), key, opening, horizon, growth, name.encode("utf-8"),
            -1 if month is None else month,
        )
        if self._evidence is not None:
            # Expected release and reacquire from the GIL-enabled CPython call path.
            self._evidence.append((receiver, key, name, month, status, stats, 2))
        if status:
            raise NativeExecutionError(status)
        return value


def load(library, contract, *, evidence=None, _driver=_CtypesCall):
    """Return a callable evaluator and optionally append native execution evidence.

    Evidence entries contain receiver, key, name, month, status, the four native
    counters and the expected GIL transitions on GIL-enabled CPython, derived from
    the binding call path. Each entry is one native crossing with two UTF-8
    encodings and five (Cell) or four (report) numeric ABI arguments.
    """
    if contract not in ("recursive", "report"):
        raise ValueError(f"unknown execution contract {contract!r}")
    report = contract == "report"
    symbol = "mx_report_v1" if report else "mx_cell_v1"
    library = Path(library).resolve(strict=True)
    handle = _open_library(library)
    try:
        target = handle[symbol]
    except AttributeError as exc:
        raise OSError(f"{library} is missing {symbol} for the {contract} contract") from exc
    return _Backend(_driver(target, report), report, evidence)
