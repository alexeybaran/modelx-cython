"""Call the shared evaluator directly through its C ABI."""

from ctypes import cast, c_void_p
from libc.stdint cimport int32_t, int64_t, uint32_t, uintptr_t
from ._binding import load as _load


ctypedef int (*cell_call)(const char *, int64_t, double, uint32_t, double,
                         const char *, int32_t, double *, uint32_t *) noexcept nogil
ctypedef int (*report_call)(const char *, int64_t, double, uint32_t, double,
                           const char *, double *, uint32_t *) noexcept nogil


cdef class _DirectCall:
    cdef object _symbol  # Retain the CDLL through its function object.
    cdef cell_call _cell
    cdef report_call _report

    def __cinit__(self, symbol, bint report):
        cdef uintptr_t address = cast(symbol, c_void_p).value
        self._symbol = symbol
        if report:
            self._report = <report_call>address
        else:
            self._cell = <cell_call>address

    def __call__(self, bytes receiver, int64_t key, double opening, uint32_t horizon,
                 double growth, bytes name, int32_t month):
        cdef const char *receiver_str = receiver
        cdef const char *name_str = name
        cdef double value = 0.0
        cdef uint32_t stats[4]
        cdef int status

        stats[:] = [0, 0, 0, 0]
        with nogil:
            if self._report != NULL:
                status = self._report(receiver_str, key, opening, horizon, growth,
                                      name_str, &value, stats)
            else:
                status = self._cell(receiver_str, key, opening, horizon, growth,
                                    name_str, month, &value, stats)
        return status, value, (stats[0], stats[1], stats[2], stats[3])


def load(library, contract, *, evidence=None):
    """Load the same contract-specific binary as the ctypes binding."""
    return _load(library, contract, evidence=evidence, _driver=_DirectCall)
