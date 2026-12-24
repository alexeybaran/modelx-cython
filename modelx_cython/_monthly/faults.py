# SPDX-License-Identifier: LGPL-3.0-only
"""Cold error propagation for the side-effect-free, fixed monthly projection.

Running a row to populate its rolling history is not a request for its
value. On a checked failure, replay the identical ISL schedule with an
error alongside each materialized value. Only a load propagates the error.
History and error slots have identical lifetimes. Cython specializes away
the extra loads and stores in the normal (State) instantiation.
"""


def declarations(fields, phases, conditional, ring_rows, local_inputs=()):
    yield 'cdef struct Fault:'
    yield '    i64 flags, cell'
    yield 'cdef struct State:'
    yield from fields
    yield 'cdef struct Replay:'
    yield from fields
    for cell in phases:
        name = cell['name']
        if name in conditional:
            continue
        shape = f'[{cell["dense"]["width"]}]' if 'dense' in cell else ''
        if name not in ring_rows:
            yield f'    Fault current_{name}{shape}'
        if 'ring_size' in cell:
            yield f'    Fault history_{name}[{cell["ring_size"]}]{shape}'
    yield from """
cdef struct Workspace:
    State running
    Replay checked""".splitlines()
    if len(local_inputs) > 1:
        yield '    State initial'
    for (_, name), width in local_inputs:
        yield f'    double assumption_{name}[{width}]'
    yield from """
ctypedef fused Eval:
    State
    Replay

cdef inline void propagate(Replay *s, Fault f) noexcept nogil:
    s.err |= f.flags
    if not s.cell_error:
        s.cell_error = f.cell

cdef inline Fault capture(Replay *s) noexcept nogil:
    cdef Fault f
    f.flags = s.err
    f.cell = s.cell_error
    s.err = 0
    s.cell_error = 0
    return f
""".splitlines()
