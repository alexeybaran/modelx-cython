"""Private, immutable hand-off from the loop planner to the emitter."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Site:
    module: str
    cls: str
    cell: str
    key: tuple
    line: int
    column: int = 0


class Unsupported(Exception):
    """The selected request cannot be lowered before execution."""

    def __init__(self, reason, target, key=(), site=None):
        self.reason = reason
        self.target = target
        self.key = key
        self.site = site
        super().__init__(f"{reason}: {target} {key!r} at {site!r}")


@dataclass(frozen=True)
class Expr:
    tag: str
    type: str
    args: tuple
    site: Site


@dataclass(frozen=True)
class Stmt:
    tag: str
    args: tuple
    site: Site


@dataclass(frozen=True)
class Input:
    id: int
    kind: str
    dtype: str
    shape: Tuple[int, ...]
    owner: str
    path: Tuple[str, ...] = ()
    scope: str = "request"


@dataclass(frozen=True)
class Storage:
    kind: str
    slots: int
    shape: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Walk:
    result: str
    resume: Tuple[Stmt, ...]
    live: Tuple[Tuple[str, str], ...]
    max_depth: int


@dataclass(frozen=True)
class Cell:
    id: int
    axes: Tuple[str, ...]
    type: str
    body: Tuple[Stmt, ...]
    storage: Storage
    site: Site
    walk: Optional[Walk] = None


@dataclass(frozen=True)
class Root:
    target: str
    cell: int


@dataclass(frozen=True)
class Guard:
    kind: str
    args: tuple
    site: Site


@dataclass(frozen=True)
class Output:
    cell: int
    read: Optional[Expr]
    key: tuple
    shape: Tuple[int, ...]
    reduction: str
    label: Optional[str] = None
    dtype: Optional[str] = None


@dataclass(frozen=True)
class Report:
    space: Tuple[str, ...]
    parameter: str
    index_name: str
    max_rows: int
    pandas_ref: Tuple[str, ...]
    row_table: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Thunk:
    id: int
    path: Tuple[str, ...]
    axes: Tuple[str, ...]
    type: str
    shape: Tuple[int, ...]
    site: Site


@dataclass(frozen=True)
class Plan:
    roots: Tuple[Root, ...]
    inputs: Tuple[Input, ...]
    cells: Tuple[Cell, ...]
    control: Tuple[Stmt, ...]
    guards: Tuple[Guard, ...]
    outputs: Tuple[Output, ...]
    report: Optional[Report] = None
    thunks: Tuple[Thunk, ...] = ()


def _tree(*nodes):
    for node in nodes:
        if isinstance(node, (Expr, Stmt)):
            yield node
            yield from _tree(*node.args)
        elif isinstance(node, tuple):
            yield from _tree(*node)

# Expr arguments:
# const(value), param(position), local(name), cur/hist(cell_id, indices),
# index(input_id, indices), select(test, then, otherwise), op(operator, *values).
# Scalar types are bool, i64 and f64. A bare index retains source array
# semantics until float conversion or a typed Cell return.
# Operators: +, -, *, /, float, ==, !=, <, <=, >, >=, and, or, not.
#
# Stmt arguments:
# let(name, value), if(test, then, otherwise), return(value),
# range(name, start, stop, step, body), call(cell_id, indices).
# Names for locals/iterators are strings scoped to the current body.
# Expr/Stmt branches and indices are tuples and the range bounds are Exprs.
#
# The root's sole indexed read is identified by Output.read. At this read,
# run control on a scratch cursor, initially zero, through its outer range.
# Increment the cursor after each complete outer iteration. In control,
# param(0) is the original requested index and param(1) is the cursor.
# Guard('domain', (cell_id, start, stop), site) gives exact visited keys.
# Input.kind='array' denotes a direct reference slot named by owner, with
# shape describing the minimum admitted lengths checked before execution.
#
# Report control starts with let(length, host(...)), followed by ordered
# column ranges and emit(output_id, row, value). Report inputs use
# input(input_id), and memoized public thunks use host(thunk_id, indices).
# lookup(thunk_id, indices) acquires its zero-axis array1/array2 thunk
# before evaluating the indices, then reads and converts the element to f64.
# pyint is an exact Python integer in report expressions and storage.
# box(value) changes an i64 to pyint; narrow(value) consumes a proven
# signed-64-bit pyint after evaluating it with Python integer semantics.
# attribute(path) reads a string slot in a lazy failure message.
# checked_power(local, power_expr, message) translates OverflowError to
# ValueError from None, evaluating the message only on that path.
# A Walk prefix can end at recur(indices). Its resume block sees the
# predecessor value as local(walk.result), plus the frame's keys and live locals.
# Guard('dense_walk', (cell, weight, shift, prefix_reads), recur_site) certifies
# a recurrence suffix in each bounded row. At each suffix point the same prefix
# reads run in source order, then (row-1, col+shift) is multiplied by weight at
# col+shift. A successful recurrence in the row witnesses the suffix.
# Guard('dense_fold', (consumer, walk, mode, read_site, weights), range_site)
# certifies the fold reads (row, iterator) in order. Ready mode can read the
# already completed row. Build mode must check readiness before reusing data.
# Each (cell, site) in weights admits an unchecked address, with a cold fallback
# at the original read site. The fold keeps the original lazy control flow.
# Guard('shared_folds', (builder, members), range_site) gives late folds with
# identical nonempty demand, and independent f64 updates after their Walk read.
# Each member is (consumer, range_site, state_locals, weight_read, weight_test).
# The state locals start from dominating constant lets. An optional weight read
# runs under its original nonzero test and may be reused only when ready.
# Only the original late demand can consume the partial state or publish a Cell.
