"""Exercise the shared Cython report emitter with a changing diagonal domain."""

import importlib
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from modelx_cython.loops._emit_table import emit_table
from modelx_cython.loops._ir import (
    Cell, Expr, Guard, Input, Output, Plan, Report, Root, Site, Stmt, Storage, Thunk, Unsupported, Walk,
)


N = 9
SITE = Site("report_fixture._mx_classes", "_c_Space", "total", (), 1)


def expr(tag, dtype, *args):
    return Expr(tag, dtype, args, SITE)


def stmt(tag, *args):
    return Stmt(tag, args, SITE)


def integer(value):
    return expr("const", "i64", value)


def op(symbol, dtype, *operands):
    return expr("op", dtype, symbol, *operands)


def plan():
    p = expr("param", "i64", 0)
    q = expr("param", "i64", 1)
    t = expr("local", "i64", "t")
    z = expr("local", "i64", "z")
    n = expr("local", "i64", "n")
    acc = expr("local", "f64", "acc")
    fzero = expr("const", "f64", 0.0)
    limit = op("+", "i64", p, integer(2))
    seed = expr("host", "f64", 1, (p,))
    rate = expr("host", "f64", 2, (q,))
    sick = expr("cur", "f64", 1, (p, z))
    alive = expr("cur", "f64", 2, (t,))
    adjustment = expr("host", "f64", 3, (t,))
    control = (
        stmt("let", "n", expr("host", "i64", 0, ())),
        stmt("range", "t", op("-", "i64", n, integer(1)), integer(-1), integer(-1),
             (stmt("emit", 0, t, alive),)),
        stmt("range", "t", integer(0), n, integer(1), (
            stmt("emit", 1, t, op("+", "f64", alive, adjustment)),
        )),
    )
    body = (
        stmt("if", op("or", "bool", op("==", "bool", p, integer(0)),
                      op("==", "bool", q, integer(1))), (stmt("return", seed),), ()),
        stmt("let", "weight", op("float", "f64", q)),
        stmt("recur", (op("-", "i64", p, integer(1)), op("-", "i64", q, integer(1)))),
    )
    resume = (stmt("return", op("+", "f64", op("*", "f64", expr("local", "f64", "prior"), rate),
                               expr("local", "f64", "weight"))),)
    cells = (
        Cell(1, ("x", "y"), "f64", body, Storage("table", N * (N + 1), (N, N + 1)), SITE,
             Walk("prior", resume, (("weight", "f64"),), N)),
        Cell(2, ("x",), "f64", (
            stmt("let", "acc", fzero),
            stmt("range", "z", integer(1), limit, integer(1), (
                stmt("let", "acc", op("+", "f64", acc, sick)),
            )),
            stmt("return", acc),
        ), Storage("table", N, (N,)), SITE),
    )
    guards = (Guard("axis_domain", (1, ((0, N), (1, N + 1)), None), SITE),)
    thunks = (
        Thunk(0, ("horizon",), (), "i64", (), SITE),
        Thunk(1, ("seed",), ("x",), "f64", (N,), SITE),
        Thunk(2, ("rate",), ("y",), "f64", (N + 1,), SITE),
        Thunk(3, ("adjustment",), ("x",), "f64", (N,), SITE),
    )
    outputs = tuple(Output(0, None, (), (N,), "column", name, "f64") for name in ("amount", "adjusted"))
    return Plan((Root("Space.total", 0),), (), cells, control, guards, outputs,
                Report(("Space",), "id", "month", N, ("pd",)), thunks)


def dense_plan():
    report = plan()
    diagonal, first = report.cells
    p = expr("param", "i64", 0)
    q = expr("param", "i64", 1)
    z = expr("local", "i64", "z")
    t = expr("local", "i64", "t")
    zero = expr("const", "f64", 0.0)
    seed, _, recur = diagonal.body
    limit_read = expr("hist", "i64", 5, ())
    bound = stmt("if", op(">", "bool", q, limit_read), (stmt("return", zero),), ())
    weight = expr("hist", "f64", 4, (op("-", "i64", q, integer(1)),))
    prior = expr("local", "f64", "prior")
    diagonal = replace(diagonal, body=(bound, seed, recur),
                       walk=Walk("prior", (stmt("return", op("*", "f64", prior, weight)),), (), N))
    _, fold, _ = first.body
    iterator, start, stop, step, _ = fold.args
    boxed_stop = expr("box", "pyint", stop)
    sick = expr("hist", "f64", 1, (p, z))
    cohort = expr("local", "f64", "cohort")
    acc = expr("local", "f64", "acc")
    block = (stmt("let", "cohort", sick), stmt("let", "acc", op("+", "f64", acc, cohort)))
    first = replace(first, body=(first.body[0], replace(fold, args=(iterator, start, boxed_stop, step, block)),
                                 first.body[2]))
    rate = expr("hist", "f64", 4, (z,))
    a = expr("local", "f64", "a")
    weighted = stmt("let", "acc", op("+", "f64", acc, op("*", "f64", a, rate)))
    nonzero = op("!=", "bool", a, zero)
    late_fold = replace(fold, args=(iterator, start, boxed_stop, step, (
        stmt("let", "a", sick),
        stmt("if", nonzero, (weighted,), ()),
    )))
    late = replace(first, id=3, body=(first.body[0], late_fold, first.body[2]))
    rates = Cell(4, ("y",), "f64", (stmt("return", expr("host", "f64", 2, (p,))),),
                 Storage("table", N + 1, (N + 1,)), SITE)
    maximum = Cell(5, (), "i64", (stmt("return", integer(N)),), Storage("scalar", 1), SITE)
    initial, backwards, output = report.control
    _, _, end, _, _ = output.args
    forward = stmt("range", "t", integer(0), end, integer(1), backwards.args[-1])
    weighted_output = stmt("range", "t", integer(0), end, integer(1), (
        stmt("emit", 1, t, expr("hist", "f64", 3, (t,))),
    ))
    guards = (
        Guard("dense_walk", (1, 4, -1, (limit_read,)), recur.site),
        Guard("dense_fold", (2, 1, "build", SITE, ()), fold.site),
        Guard("dense_fold", (3, 1, "ready", sick.site, ((4, rate.site),)), late_fold.site),
        Guard("shared_folds", (2, ((3, late_fold.site, ("acc",), rate, nonzero),)), fold.site),
    )
    return replace(report, cells=(diagonal, first, late, rates, maximum),
                   control=(initial, forward, weighted_output), guards=report.guards + guards)


def build_report(tmp_path_factory, report, name):
    folder = tmp_path_factory.mktemp(name)
    source = emit_table(report, trace=True)
    (folder / f"{name}.py").write_text(source, encoding="utf-8")
    setup = "import numpy\nfrom Cython.Build import cythonize\nfrom setuptools import Extension, setup\n"
    setup += (f"setup(ext_modules=cythonize([Extension({name!r}, [{name + '.py'!r}], "
              "include_dirs=[numpy.get_include()])]))\n")
    (folder / "setup.py").write_text(setup, encoding="utf-8")
    completed = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                               cwd=folder, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    sys.path.insert(0, str(folder))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(folder))


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    return build_report(tmp_path_factory, plan(), "native_report")


class Host:
    def __init__(self, n, failure=()):
        self.n = n
        self.failure = failure
        self.calls = []
        self.bias = 0

    def horizon(self):
        self.calls.append(("horizon",))
        return self.n

    def seed(self, t):
        self.calls.append(("seed", t))
        return float(t + 1 + self.bias)

    def rate(self, z):
        self.calls.append(("rate", z))
        if "rate" in self.failure:
            raise ValueError("first")
        return 0.25

    def adjustment(self, t):
        self.calls.append(("adjustment", t))
        if "adjustment" in self.failure:
            raise ValueError("later column")
        return float(-t)


def test_dense_and_shared_folds_preserve_lazy_demands(tmp_path_factory):
    class SelectiveRate(Host):
        def rate(self, z):
            self.calls.append(("rate", z))
            if z in self.failure:
                raise ValueError(f"rate {z}")
            return 0.25

    report = dense_plan()
    dense = replace(report, guards=tuple(g for g in report.guards if g.kind != "shared_folds"))
    fallback = replace(dense, guards=tuple(g for g in dense.guards if not g.kind.startswith("dense_")))
    variants = [
        build_report(tmp_path_factory, report, "native_shared"),
        build_report(tmp_path_factory, dense, "native_dense"),
        build_report(tmp_path_factory, fallback, "native_dense_scalar"),
    ]
    for n, bias, throws in ((0, 0, ()), (1, -1, (1,)), (2, 0, ()), (N, 0, ()),
                            (N, 0, (N - 2,)), (N, 0, (N,))):
        hosts, traces, results = [], [], []
        for variant in variants:
            host, trace = SelectiveRate(n, throws), []
            hosts.append(host)
            traces.append(trace)
            host.bias = bias
            if throws and n > 1:
                with pytest.raises(ValueError, match=f"rate {throws[0]}"):
                    variant.run_rows(host, trace=trace)
            else:
                length, columns = variant.run_rows(host, trace=trace)
                assert length == n
                results.append(columns)
        for columns in results[1:]:
            np.testing.assert_array_equal(columns, results[0])
        assert all(host.calls == hosts[0].calls for host in hosts)
        assert all(trace == traces[0] for trace in traces)

    traces, results = [], []
    for variant in variants:
        book, trace = Book([SelectiveRate(N), SelectiveRate(2), SelectiveRate(N)]), []
        length, values = variant.run_rows(book, trace=trace, count=3)
        assert length == N
        traces.append(trace)
        results.append(values)
    for values in results[1:]:
        np.testing.assert_array_equal(values, results[0])
    assert all(trace == traces[0] for trace in traces)


def test_diagonal_and_order(native):
    def reference(t, z):
        if t == 0 or z == 1:
            return float(t + 1)
        return reference(t - 1, z - 1) * 0.25 + float(z)

    for n in (0, 1, 2, N):
        expected = [sum(reference(t, z) for z in range(1, t + 2)) for t in range(n)]
        host, trace = Host(n), []
        length, columns = native.run_rows(host, (), trace)
        assert length == n and len(columns) == 2
        assert list(columns[0]) == expected
        assert list(columns[1]) == [value - t for t, value in enumerate(expected)]
        assert [event[1] for event in trace if event[0] == "output"] == [0] * n + [1] * n
        assert ("horizon",) == host.calls[0]
        points = [event for event in trace if event[0] == "point" and event[1] == 1]
        needed = set()
        ordered = []
        walked = []

        def visit(t, z):
            if (t, z) in needed:
                return
            if t and z > 1:
                walked.append(("walk_demand", 1, (t, z), (t - 1, z - 1)))
                visit(t - 1, z - 1)
                walked.append(("walk_read", 1, (t - 1, z - 1)))
            needed.add((t, z))
            ordered.append((t, z))

        for t in reversed(range(n)):
            for z in range(1, t + 2):
                visit(t, z)
        assert [item[2] for item in points] == ordered
        assert [item[3] for item in points] == [reference(t, z) for _, _, (t, z), _ in points]
        assert [event for event in trace if event[0].startswith("walk_")] == walked
        if n == 0:
            assert host.calls == [("horizon",)]


def test_preserves_first_error_and_releases_work(native):
    host, trace = Host(5, ("rate", "adjustment")), []
    with pytest.raises(ValueError, match="first"):
        native.run_rows(host, (), trace)
    assert not any(event[0] == "adjustment" for event in host.calls)
    assert not any(event[:2] == ("output", 1) for event in trace)
    assert host.calls[-1] == ("rate", 2)
    with pytest.raises(ValueError, match="later column"):
        native.run_rows(Host(5, ("adjustment",)))
    assert native.run_rows(Host(5))[0] == 5
    host = Host(N + 1)
    with pytest.raises(RuntimeError, match="horizon"):
        native.run_rows(host)
    assert host.calls == [("horizon",)]


class Book:
    def __init__(self, items):
        self.items = items
        self.registry = {}
        self.calls = []

    def __call__(self, key):
        self.calls.append(("create", key))
        assert not self.registry
        self.registry[key] = self.items[key]
        return self.registry[key]

    def __delitem__(self, key):
        self.calls.append(("delete", key))
        del self.registry[key]


def test_native_book_order_compensation_and_scratch(native):
    items = [Host(n) for n in (3, 0, N, 3)]
    for item, bias in zip(items, (1e16, 0, -1e16, 1)):
        item.bias = bias
    expected = np.zeros((N, 2))
    compensation = np.zeros_like(expected)
    reference_trace = []
    for item in items:
        n, columns = native.run_rows(item, trace=reference_trace)
        adjusted = np.column_stack(columns) - compensation[:n]
        updated = expected[:n] + adjusted
        compensation[:n] = (updated - expected[:n]) - adjusted
        expected[:n] = updated

    book, trace = Book(items), []
    end, totals = native.run_rows(book, trace=trace, count=len(items))
    assert end == N and totals.dtype == np.float64 and totals.flags.c_contiguous
    np.testing.assert_array_equal(totals, expected)
    assert trace == reference_trace
    assert book.calls == [(action, key) for key in range(len(items)) for action in ("create", "delete")]
    assert not book.registry

    end, totals = native.run_rows(book, count=0)
    assert end == 0 and totals.shape == (0, 2)


def test_native_book_validates_before_demand_and_deletes_on_error(native):
    first, second = Host(3), Host(2, ("rate",))
    book = Book([first, second])

    def validate(item):
        assert item is next(iter(book.registry.values()))
        assert not item.calls
        book.calls.append(("validate", int(item is second)))
        return ()

    with pytest.raises(ValueError, match="first"):
        native.run_rows(book, count=2, validate=validate)
    assert book.calls == [(action, key) for key in range(2) for action in ("create", "validate", "delete")]
    assert not book.registry

    book = Book([Host(3)])
    with pytest.raises(ValueError, match="incorrect number"):
        native.run_rows(book, count=1, validate=lambda item: (1,))
    assert book.calls == [("create", 0), ("delete", 0)] and not book.items[0].calls


def table_read_plan():
    row = expr("local", "i64", "t")
    length = expr("local", "i64", "n")
    index = expr("host", "pyint", 3, ())
    exponent = expr("host", "f64", 5, ())
    power = op("**", "f64", expr("host", "f64", 4, ()), exponent)
    # Production checked powers have already evaluated their operands.
    bound_power = op("**", "f64", expr("local", "f64", "base"), expr("local", "f64", "exponent"))
    message = expr("format", "str", ("past the largest float: ", expr("attribute", "str", ("explanation",))))
    cell = Cell(1, ("t",), "f64", (
        stmt("if", expr("host", "bool", 6, ()), (
            stmt("let", "base", expr("host", "f64", 4, ())),
            stmt("let", "exponent", exponent),
            stmt("checked_power", "factor", bound_power, message),
            stmt("return", expr("local", "f64", "factor")),
        ), (stmt("return", power),)),
    ), Storage("table", N, (N,)), SITE)
    vector_key = op("min", "pyint", index, integer(0))
    control = (
        stmt("let", "n", expr("host", "i64", 0, ())),
        stmt("range", "t", integer(0), length, integer(1), (
            stmt("emit", 0, row, expr("lookup", "f64", 1, (vector_key,))),
            stmt("emit", 1, row, expr("lookup", "f64", 2, (integer(-1), integer(-1)))),
            stmt("emit", 2, row, expr("cur", "f64", 1, (row,))),
            stmt("emit", 3, row, op("chain", "bool", ("<=", "<"), integer(-1), index, integer(2))),
        )),
    )
    types = ("f64", "f64", "f64", "bool")
    outputs = tuple(Output(0, None, (), (N,), "column", str(i), dtype) for i, dtype in enumerate(types))
    paths = (("horizon",), ("tables", "vector"), ("tables", "matrix"), ("index",),
             ("base",), ("exponent",), ("checked",))
    thunks = tuple(Thunk(i, path, (), dtype, (), SITE) for i, (path, dtype) in enumerate(zip(
        paths, ("i64", "array1", "array2", "pyint", "f64", "f64", "bool"),
    )))
    return Plan((Root("Space.total", 0),), (), (cell,), control, (), outputs,
                Report(("Space",), "id", "month", N, ("pd",)), thunks)


@pytest.fixture(scope="module")
def native_tables(tmp_path_factory):
    return build_report(tmp_path_factory, table_read_plan(), "native_tables")


class TableHost:
    def __init__(self, vector, matrix=None, *, index=-1, base=4.0, exponent=0.5,
                 checked=False, after_vector=None):
        self.tables = self
        self.calls = []
        self.array = vector
        self.grid = np.arange(6.0).reshape(2, 3) if matrix is None else matrix
        self.key = index
        self.power_base = base
        self.power_exponent = exponent
        self.guard_power = checked
        self.after_vector = after_vector

    def horizon(self):
        return 2

    def vector(self):
        self.calls.append("vector")
        return self.array

    def matrix(self):
        self.calls.append("matrix")
        return self.grid

    def index(self):
        self.calls.append("index")
        if self.after_vector is not None:
            self.after_vector()
        return self.key

    def base(self):
        return self.power_base

    def exponent(self):
        return self.power_exponent

    def checked(self):
        return self.guard_power

    @property
    def explanation(self):
        self.calls.append("explanation")
        return "scenario"


def test_lookup_uses_live_array_layout_and_numpy_fallback(native_tables):
    swapped = np.arange(6.0).astype(np.dtype("float64").newbyteorder("S"))
    unaligned = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    unaligned[:] = (1, 2, 3)
    for vector in (np.arange(6.0), swapped, np.arange(6.0)[::2], unaligned, np.arange(6, dtype=np.int64)):
        for matrix in (np.arange(6.0).reshape(2, 3), np.asfortranarray(np.arange(6.0).reshape(2, 3))):
            host = TableHost(vector, matrix)
            n, columns = native_tables.run_rows(host)
            assert n == 2 and list(columns[0]) == [float(vector[-1])] * n
            assert list(columns[1]) == [float(matrix[-1, -1])] * n
            assert list(columns[3]) == [True] * n
            assert host.calls == ["vector", "index", "matrix"]

    vector = np.arange(6.0)
    host = TableHost(vector, after_vector=lambda: vector.resize(3, 2))
    with pytest.raises(TypeError) as reference:
        float(vector.reshape(3, 2)[-1])
    with pytest.raises(TypeError) as compiled:
        native_tables.run_rows(host)
    assert str(compiled.value) == str(reference.value)
    assert host.calls == ["vector", "index"]


def test_lookup_preserves_receiver_order_and_python_width_keys(native_tables):
    class IndexingArray(np.ndarray):
        def __getitem__(self, key):
            assert key == -(1 << 90)
            return 7.5

    huge = -(1 << 90)
    host = TableHost(np.arange(3.0).view(IndexingArray), index=huge)
    _, columns = native_tables.run_rows(host)
    assert list(columns[0]) == [7.5, 7.5]
    assert list(columns[3]) == [False, False]

    with pytest.raises(IndexError) as reference:
        np.arange(3.0)[huge]
    with pytest.raises(IndexError) as compiled:
        native_tables.run_rows(TableHost(np.arange(3.0), index=huge))
    assert str(compiled.value) == str(reference.value)
    assert compiled.value.__context__ is None

    def index_failure():
        raise ValueError("after receiver")

    host = TableHost(np.empty(0), after_vector=index_failure)
    with pytest.raises(ValueError, match="after receiver"):
        native_tables.run_rows(host)
    assert host.calls == ["vector", "index"]


def test_native_power_python_exceptions_and_lazy_message(native_tables):
    for base, exponent in ((4.0, 0.5), (-0.0, 3.0), (float("nan"), 2.0), (0.25, 1000.0)):
        host = TableHost(np.ones(1), base=base, exponent=exponent)
        _, columns = native_tables.run_rows(host)
        expected = np.repeat(base ** exponent, 2)
        np.testing.assert_array_equal(columns[2], expected)
        np.testing.assert_array_equal(np.signbit(columns[2]), np.signbit(expected))
        assert "explanation" not in host.calls

    host = TableHost(np.ones(1), base=1e200, exponent=2.0)
    with pytest.raises(OverflowError):
        native_tables.run_rows(host)
    assert "explanation" not in host.calls
    host.guard_power = True
    with pytest.raises(ValueError, match="past the largest float: scenario") as compiled:
        native_tables.run_rows(host)
    assert compiled.value.__suppress_context__
    assert host.calls[-1] == "explanation"

    host = TableHost(np.ones(1), base=0.0, exponent=-1.0, checked=True)
    with pytest.raises(ZeroDivisionError):
        native_tables.run_rows(host)
    assert "explanation" not in host.calls


def test_native_book_preserves_numpy_exception(native_tables):
    book = Book([TableHost(np.array([1.7e308])), TableHost(np.array([1.7e308]))])
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow encountered in add"):
        native_tables.run_rows(book, count=2)
    assert book.calls == [("create", 0), ("delete", 0), ("create", 1), ("delete", 1)]


def wide_plan():
    row = expr("local", "i64", "t")
    key = expr("param", "i64", 0)
    source = expr("input", "pyint", 0)
    base = expr("host", "pyint", 1, ())
    divisor = expr("host", "pyint", 2, ())
    previous = expr("cur", "pyint", 1, (row,))
    power_of_two = expr("const", "pyint", 1 << 64)
    difference = op("-", "pyint", source, base)
    choose = expr("select", "pyint", op("==", "bool", key, integer(0)), source,
                  expr("const", "pyint", -(1 << 63)))
    cell = Cell(1, ("t",), "pyint", (stmt("return", choose),), Storage("table", N, (N,)), SITE)
    exact = op("+", "pyint", integer((1 << 63) - 1), integer(6))
    after_subtraction = expr("narrow", "i64", op("-", "pyint", exact, integer((1 << 63) - 1)))
    multiplied = op("*", "pyint", op("-", "pyint", previous), power_of_two)
    quotient = op("//", "pyint", multiplied, divisor)
    ratio = op("%", "pyint", quotient, integer(59))
    shifted = op("+", "pyint", op("abs", "pyint", previous), integer(1))
    result = op("+", "f64", shifted, expr("const", "f64", 0.5))
    control = (
        stmt("let", "n", expr("host", "i64", 0, ())),
        stmt("range", "unused", integer(0), expr("const", "pyint", -(1 << 100)), integer(1),
             (stmt("eval", expr("host", "f64", 3, ())),)),
        stmt("range", "unused_reverse", integer(0), expr("const", "pyint", 1 << 100), integer(-1),
             (stmt("eval", expr("host", "f64", 3, ())),)),
        stmt("range", "t", expr("box", "pyint", integer(0)), difference, integer(1), (
            stmt("emit", 0, row, result),
            stmt("emit", 1, row, op("float", "f64", ratio)),
            stmt("emit", 2, row, op("float", "f64", after_subtraction)),
            stmt("emit", 3, row, op("==", "bool", previous, expr("const", "f64", float(1 << 53)))),
        )),
    )
    outputs = tuple(Output(0, None, (), (N,), "column", str(i), dtype)
                    for i, dtype in enumerate(("f64", "f64", "f64", "bool")))
    thunks = tuple(Thunk(i, (name,), (), dtype, (), SITE) for i, (name, dtype) in enumerate(
        (("horizon", "i64"), ("base", "pyint"), ("divisor", "pyint"), ("undemanded", "f64")),
    ))
    inputs = (Input(0, "scalar", "pyint", (), "value"),)
    return Plan((Root("Space.total", 0),), inputs, (cell,), control, (), outputs,
                Report(("Space",), "id", "month", N, ("pd",)), thunks)


@pytest.fixture(scope="module")
def native_wide(tmp_path_factory):
    return build_report(tmp_path_factory, wide_plan(), "native_wide")


def test_emit_refuses_integer_true_division():
    report = wide_plan()
    numerator = op("+", "pyint", integer(9007199254740991), integer(2))
    divided = op("/", "f64", numerator, integer(3))
    report = replace(report, control=report.control[:1] + (stmt("eval", divided),))
    with pytest.raises(Unsupported, match="unproven_integer_division"):
        emit_table(report)


class WideHost:
    def __init__(self, value, divisor):
        self.value = value
        self.denominator = divisor
        self.calls = []

    def horizon(self):
        self.calls.append("horizon")
        return 2

    def base(self):
        self.calls.append("base")
        return self.value - 2

    def divisor(self):
        self.calls.append("divisor")
        return self.denominator

    def undemanded(self):
        raise AssertionError("iterated an empty range")


@pytest.mark.parametrize("value", [(1 << 53) - 1, 1 << 53, (1 << 53) + 1, 1 << 63, -(1 << 100), 1 << 100])
def test_wide_arithmetic_narrowing_and_history(native_wide, value):
    host, trace = WideHost(value, -3), []
    length, columns = native_wide.run_rows(host, (value,), trace)
    operands = [value, -(1 << 63)]
    assert length == 2
    assert list(columns[0]) == [abs(operand) + 1 + 0.5 for operand in operands]
    assert list(columns[1]) == [float((-operand * (1 << 64) // -3) % 59) for operand in operands]
    assert list(columns[2]) == [6.0, 6.0]
    assert list(columns[3]) == [operand == float(1 << 53) for operand in operands]
    assert [event[3] for event in trace if event[:2] == ("point", 1)] == operands
    assert host.calls == ["horizon", "base", "divisor"]


def test_wide_first_error_and_item_release(native_wide):
    value = int("123456789012345678901234567890123456789")
    first, failing, last = WideHost(value, -3), WideHost(value, 0), WideHost(value, 3)
    book = Book([first, failing, last])
    retained = sys.getrefcount(value)
    with pytest.raises(ZeroDivisionError, match="integer division or modulo by zero"):
        native_wide.run_rows(book, (value,), count=3)
    assert book.calls == [("create", 0), ("delete", 0), ("create", 1), ("delete", 1)]
    assert not book.registry and not last.calls
    assert sys.getrefcount(value) == retained

    value = 1 << 2000
    host = WideHost(value, 0)
    with pytest.raises(OverflowError, match="int too large to convert to float"):
        native_wide.run_rows(host, (value,))
    assert host.calls == ["horizon", "base"]
    assert native_wide.run_rows(WideHost(1 << 100, -3), (1 << 100,))[0] == 2
