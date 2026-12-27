"""Exercise the shared Cython report emitter with a changing diagonal domain."""

import importlib
import subprocess
import sys

import pytest

from modelx_cython.loops._emit_table import emit_table
from modelx_cython.loops._ir import Cell, Expr, Guard, Output, Plan, Report, Root, Site, Stmt, Storage, Thunk, Walk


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


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    folder = tmp_path_factory.mktemp("report-emit")
    source = emit_table(plan(), trace=True)
    (folder / "native_report.py").write_text(source, encoding="utf-8")
    setup = "from Cython.Build import cythonize\nfrom setuptools import setup\n"
    setup += "setup(ext_modules=cythonize(['native_report.py']))\n"
    (folder / "setup.py").write_text(setup, encoding="utf-8")
    completed = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                               cwd=folder, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    sys.path.insert(0, str(folder))
    try:
        yield importlib.import_module("native_report")
    finally:
        sys.path.remove(str(folder))


class Host:
    def __init__(self, n, failure=()):
        self.n = n
        self.failure = failure
        self.calls = []

    def horizon(self):
        self.calls.append(("horizon",))
        return self.n

    def seed(self, t):
        self.calls.append(("seed", t))
        return float(t + 1)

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

        def visit(t, z):
            if (t, z) in needed:
                return
            if t and z > 1:
                visit(t - 1, z - 1)
            needed.add((t, z))
            ordered.append((t, z))

        for t in reversed(range(n)):
            for z in range(1, t + 2):
                visit(t, z)
        assert [item[2] for item in points] == ordered
        assert [item[3] for item in points] == [reference(t, z) for _, _, (t, z), _ in points]
        if n > 1:
            assert any(event[0] == "walk_read" for event in trace)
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
