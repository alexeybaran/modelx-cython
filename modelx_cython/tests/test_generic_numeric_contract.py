# SPDX-License-Identifier: LGPL-3.0-only
"""The source determines arithmetic independently of report selection or schedule."""

from contextlib import closing

import modelx as mx
import numpy as np
import pytest

from modelx_cython.tests.test_generic_remediation import compile_report


def test_native_float_power_preserves_edges_and_complex_intermediates(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.base = 2.0
        book.new_cells("square", "def square(t): return base ** 2")
        book.new_cells("power", "def power(t): return base ** (t - 1)")
        book.new_cells("magnitude", "def magnitude(t): return abs(base ** 0.5)")
        book.new_cells("limit", "def limit(t): return min(base, max(0.0, float(base)))")
        options = dict(axes={"t": 4}, inputs={"base": dict(source="Book.base", trial=True)},
                       outputs={name: f"Book.{name}" for name in ("power", "magnitude", "limit", "square")})
        report = compile_report(model, options, "NativePowers")(model)
        assert [p["cell"] for p in report.plan()["native_power_sites"]] == ["Book.power", "Book.square"]
        assert [p["cell"] for p in report.plan()["boxed_power_sites"]] == ["Book.magnitude"]
        for base in (1.0, -2.0, -1.0, -float("inf"), float("nan"), 1.2380588414435003):
            result = report.run(trial={"base": base})
            np.testing.assert_array_equal(result["power"], [base ** (t - 1) for t in range(4)])
            np.testing.assert_array_equal(np.signbit(result["power"]),
                                          [np.signbit(base ** (t - 1)) for t in range(4)])
            np.testing.assert_array_equal(result["magnitude"], [abs(base ** 0.5)] * 4)
            np.testing.assert_array_equal(result["limit"], [min(base, max(0.0, float(base)))] * 4)
            np.testing.assert_array_equal(result["square"], [base ** 2] * 4)
        for base, error in ((-0.0, ZeroDivisionError), (1e300, OverflowError)):
            with pytest.raises(error):
                report.run(trial={"base": base})
        np.testing.assert_array_equal(report.run()["power"], [0.5, 1.0, 2.0, 4.0])


def test_projection_and_source_scalar_contract(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.ids = [2**53 + 1, 2**53 + 3, 2**53 + 1]
        book.units = [2**53, 1, -(2**53)]
        book.maximum = 2**62
        book.trial = 0
        for name, expression in {
            "key": "9007199254740992 + t",
            "fee": "100. if key(t) == 9007199254740992.0 else 0.",
            "quota": "100. if selected(t) % 2 else 0.",
            "bounded": "100. if max(key(t), 0.) % 2 else 0.",
            "gate": "100. if ids[t] / 3 > 3002399751580330.5 else 0.",
            "parity": "(ids[t] if t == 0 else 0.0) % 2",
            "opening": "units[t] if not t else opening(t-1) + units[t]",
            "payment": "100. if opening(2) else 0.",
            "checked": "maximum * 4 + 1.0 if trial else 0.",
            "diagnostic": "ids[t] == 9007199254740992.0",
            "large": "maximum > 0.0",
        }.items():
            book.new_cells(name, f"def {name}(t): return {expression}")
        book.new_cells("selected", """
def selected(t):
    if t > 0:
        return key(t)
    return 0.
""")
        book.new_cells("net", """
def net(t):
    value = 0
    for k in range(3):
        value += units[k]
    return value
""")
        keys = ["fee", "quota", "bounded", "gate", "parity", "opening", "net", "payment", "checked"]
        inputs = {key: dict(type="i64", source=f"Book.{key}", shape=[3]) for key in ("ids", "units")}
        inputs["maximum"] = dict(type="i64", source="Book.maximum")
        inputs["trial"] = dict(type="i64", source="Book.trial", trial=True)
        for index, outputs in enumerate([keys, ["large", "diagnostic", *reversed(keys)]]):
            report = compile_report(model, dict(
                axes={"t": 3}, inputs=inputs, outputs={key: f"Book.{key}" for key in outputs},
            ), f"NumericProjection{index}")(model)
            values = report.run()
            for key in outputs:
                expected = [book.cells[key](t) for t in range(3)]
                np.testing.assert_array_equal(values[key], expected, err_msg=key)
            for key in ("opening", "net"):
                assert values[key].dtype == np.dtype("int64")
                assert values[key][-1] == 1
            # Selecting an additional comparison must not turn off checked
            # native overflow in an otherwise unchanged scalar computation.
            with pytest.raises(OverflowError):
                report.run(trial={"trial": 1})


@pytest.mark.parametrize("cache", ["retain", "recompute"])
def test_array_kind_across_helpers_and_trials(compile_report, cache):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.gross = np.array([2**53, 2**53 + 1, 2**53 + 2], dtype=np.uint64)
        book.offset = np.array([2**53] * 3, dtype=np.int64)
        book.age = np.array([1, 255, 1], dtype=np.uint8)
        book.shares = np.array([1., 0., 1.])
        book.amount = 90
        for name, expression in {
            "forward": "age[t]",
            "month": "forward(t) + 1",
            "net": "gross[t] - offset[t]",
            "cash": "amount if month(t) < 12 or net(t) > 0 else 0",
            "cap": "min(100., amount / shares[t])",
        }.items():
            book.new_cells(name, f"def {name}(t): return {expression}")
        inputs = {key: dict(type="i64", source=f"Book.{key}", shape=[3]) for key in ("gross", "offset", "age")}
        inputs.update(shares=dict(source="Book.shares", shape=[3]),
                      amount=dict(source="Book.amount", type="i64", trial=True))
        outputs = {key: f"Book.{key}" for key in ("month", "net", "cash", "cap")}
        report = compile_report(model, dict(
            axes={"t": 3}, inputs=inputs, outputs=outputs, trial_cache=cache,
        ), f"PromotedCash{cache}")(model)
        with np.errstate(over="ignore", divide="ignore"):
            for amount in (90, 110, 90):
                book.amount = amount
                observed = report.run(trial={"amount": amount})
                for key in outputs:
                    expected = [book.cells[key](t) for t in range(3)]
                    np.testing.assert_array_equal(observed[key], expected, err_msg=key)
            book.age = book.age.tolist()
            report.rebind()
            np.testing.assert_array_equal(report.run()["month"], [2, 256, 2])


def test_integer_batch_retains_numpy_semantics_through_helpers(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.units = np.array([2**53 + 1, 0], dtype=np.int64)
        book.source = int
        for name, signature, expression in (
            ("marks", "t", "units"),
            ("lot", "t, p", "marks(t)[p]"),
            ("active", "t, p", "lot(t, p) > 0"),
            ("pay", "t, p", "100. * (active(t, p) + active(t, p))"),
            ("cap", "t, p", "min(100., 3. / lot(t, p))"),
        ):
            book.new_cells(name, f"def {name}({signature}): return {expression}")
        outputs = {name: f"Book.{name}" for name in ("lot", "pay", "cap")}
        cls = compile_report(model, dict(
            axes={"t": 2, "p": 2}, outputs=outputs,
            operations={"Book.marks": dict(source="Book.source", batch=2, type="i64")},
        ), "MarkedUnits")
        book.source = lambda t: book.units
        report = cls(model)
        with np.errstate(divide="ignore"):
            observed = report.run()
            assert observed["lot"].dtype == np.dtype("int64")
            for name in outputs:
                expected = [[book.cells[name](t, p) for p in range(2)] for t in range(2)]
                np.testing.assert_array_equal(observed[name], expected)
