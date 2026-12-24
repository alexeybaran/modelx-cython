# SPDX-License-Identifier: LGPL-3.0-only
"""The schedule, runtime scalar and logical storage key must agree."""

from contextlib import closing
from types import SimpleNamespace

import modelx as mx
import numpy as np
import pytest

from modelx_cython.loop_compiler.frontend import CompileError, Frontend
from modelx_cython.loop_compiler.runtime import bind_value, check_runtime, runtime_identity
from modelx_cython.tests.test_generic_remediation import compile_report


@pytest.mark.parametrize("storage", ["compact", "full"])
def test_key_width_record_inference_and_debug_slots(compile_report, storage):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.age = np.array([254, 255], dtype=np.uint8)
        book.period = np.array([1, 2], dtype=np.uint8)
        book.ids = [2**53, 2**53 + 1]
        book.shift = 0
        book.new_cells("benefit", "def benefit(p): return 100. if p == 0 else p * 0.25")
        for name, expr in {
            "opening": "(ids[t], 10.)",
            "code": "opening(t)[0]",
            "via": "100. if code(t) % 2 else 0.",
            "direct": "100. if opening(t)[0] % 2 else 0.",
            "computed": "(9007199254740992 + t, 5.)",
            "computed_key": "computed(t)[0]",
            "quote": "benefit(age[t]+1)",
            "local": "benefit(period[t]+1)",
            "balance": "local(t) + (balance(t-1) if t else 0.)",
            "value": "balance(t) + benefit(shift)",
        }.items():
            book.new_cells(name, f"def {name}(t): return {expr}")
        outputs = {k: f"Book.{k}" for k in ["via", "direct", "computed_key", "quote", "value"]}
        opts = dict(axes={"t": 2, "p": 257}, storage=storage, check_slots=True, outputs=outputs,
                    inputs={"age": dict(source="Book.age", type="i64", shape=[2], range=[254, 255]),
                            "period": dict(source="Book.period", type="i64", shape=[2], range=[1, 2]),
                            "ids": dict(source="Book.ids", type="i64", shape=[2]),
                            "shift": dict(source="Book.shift", type="i64", trial=True, range=[0, 2])})
        cls = compile_report(model, opts, "GuardedCoordinates" + storage)
        # A zero wrapped key would read a producer absent from the relation.
        with pytest.raises(TypeError, match="age.*coordinate arithmetic"):
            cls(model)
        book.age = book.age.astype(np.int64)
        report = cls(model)
        plan = report.plan()
        assert plan["coordinate_arithmetic"]["age"]["high"] == 256
        assert plan["result_types"]["Book.code"] == plan["result_types"]["Book.computed_key"] == "i64"
        assert plan["storage_mode"] == storage and plan["check_slots"]
        for shift in [0, 2, 1, 0]:
            book.shift = shift
            values = report.run(trial={"shift": shift})
            for key in outputs:
                np.testing.assert_array_equal(values[key], [book.cells[key](t) for t in range(2)])
        previous = report.run()["quote"]
        dtypes = [np.int16, np.uint16, int]
        if np.result_type(np.uint64(1), 1).kind in "iu":
            dtypes.append(np.uint64)
        for dtype in dtypes:
            book.age = np.array([254, 255], dtype=dtype)
            report.rebind()
            np.testing.assert_array_equal(report.run()["quote"], previous)
        book.age = np.array([254, 255], dtype=np.uint8)
        with pytest.raises(TypeError, match="age.*coordinate arithmetic"):
            report.rebind()
        np.testing.assert_array_equal(report.run()["quote"], previous)


def test_forwarded_numpy_scalar_and_tuple_contract(compile_report):
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.price = np.float64(0.)
        book.age = np.uint8(255)
        book.read_marks = book.read_age = book.read_price = int
        for name, expr in {
            "ledger": "read_marks(t)",
            "eligible": "ledger(t)[0]",
            "pay": "100. * (eligible(t) + eligible(t))",
            "next_age": "ledger(t)[1] + 1",
            "rate": "read_price(t)",
            "cap": "min(100., 5./rate(t))",
            "position": "read_age(t)",
            "step": "position(t) + 1",
            "scalar": "age + 1",
            "amount": "min(100., 5./price)",
        }.items():
            book.new_cells(name, f"def {name}(t): return {expr}")
        options = dict(axes={"t": 2}, inputs={"price": "Book.price", "age": dict(type="i64", source="Book.age")},
                       operations={"Book.ledger": dict(source="Book.read_marks", fields=["bool", "i64"]),
                                   "read_age": dict(source="Book.read_age", type="i64"),
                                   "read_price": dict(source="Book.read_price")},
                       outputs={k: f"Book.{k}" for k in ["pay", "next_age", "cap", "step", "scalar", "amount"]})
        cls = compile_report(model, options, "ScalarRecordTerms")
        book.read_marks = lambda t: (np.bool_(True), np.uint8(255))
        book.read_price = lambda t: np.float64(0.)
        book.read_age = lambda t: np.uint8(255)
        report = cls(model)
        with np.errstate(over="ignore", divide="ignore"):
            observed = report.run()
            for key in options["outputs"]:
                np.testing.assert_array_equal(observed[key], [book.cells[key](t) for t in range(2)], err_msg=key)
        # Rebinding Python scalars must also restore Python fault behavior.
        book.price = 0.
        report.rebind()
        with np.errstate(over="ignore", divide="ignore"), pytest.raises(ZeroDivisionError):
            report.run()


def test_contract_checks_intermediate_bounds_and_runtime():
    source = SimpleNamespace(fqname="P._mx_classes", source="""
class _c_Book:
    def _f_value(self, t): return self.price((self.entry[t]+1)-1)
    def _f_price(self, t): return t
""")
    options = dict(axes={"t": 256}, inputs={"entry": dict(type="i64", shape=[256],
                                                             source="Book.entry", range=[255, 255])},
                   outputs={"cash": "Book.value"})
    graph = Frontend([source], options)
    assert graph.key_requirements["entry"]["high"] == 256
    for error in [dict(storage="other"), dict(check_slots=1)]:
        with pytest.raises(CompileError, match="check_slots"):
            Frontend([source], dict(options, **error))
    check_runtime(runtime_identity())
    with pytest.raises(ImportError, match="runtime changed"):
        check_runtime("outdated")


def test_guarded_key_range_uses_actual_domain():
    source = SimpleNamespace(fqname="P._mx_classes", source="""
class _c_Book:
    def _f_value(self, t):
        if t < 16:
            return self.price(t + self.entry)
        return 0.
    def _f_price(self, t): return t
""")
    options = dict(axes={"t": 1000}, inputs={"entry": dict(type="i64", source="Book.entry", range=[0, 8])},
                   outputs={"cash": "Book.value"})
    assert Frontend([source], options).key_requirements["entry"] == dict(low=0, high=23, mixed=False)


def test_mixed_key_promotion_uses_source_dtype():
    source = SimpleNamespace(fqname="P._mx_classes", source="""
class _c_Book:
    def _f_amount(self, t): return self.rate(self.age[t] + self.shift)
    def _f_rate(self, t): return t
""")
    graph = Frontend([source], dict(
        axes={"t": 1000}, outputs={"amount": "Book.amount"},
        inputs={"age": dict(type="i64", source="Book.age", range=[1, 90], shape=[1000]),
                "shift": dict(type="i64", source="Book.shift", range=[0, 12])}))
    assert graph.key_requirements["age"] == graph.key_requirements["shift"]
    requirement = graph.key_requirements["age"]
    assert requirement == dict(low=0, high=102, mixed=True)
    for dtype in (np.uint8, np.int16, np.uint32, np.int64):
        assert bind_value(dtype(12), "shift", (), "int64", key_range=requirement)[0] == 12
    with pytest.raises(TypeError, match="uint64.*coordinate"):
        bind_value(np.uint64(12), "shift", (), "int64", key_range=requirement)
    # Reading the integer directly (no arithmetic) remains legal.
    assert bind_value(np.uint64(12), "shift", (), "int64")[0] == 12


def test_control_only_test_does_not_hide_promotions_or_escaping_values():
    source = SimpleNamespace(fqname="P._mx_classes", source="""
class _c_Book:
    def _f_gate(self, t):
        return 1. if not (self.yield_[t] > 0. and self.yield_[t] <= 0.5) else 0.
    def _f_mark(self, t):
        return self.yield_[t] > 0. and self.yield_[t] <= 0.5
    def _f_large(self, t):
        return 1. if self.yield_[t] > 0. and self.ids[t] == 9007199254740992. else 0.
""")
    options = dict(axes={"t": 2}, inputs={"yield_": dict(source="Book.yield_", shape=[2]),
                                           "ids": dict(type="i64", source="Book.ids", shape=[2])})
    def analyze(cell):
        return Frontend([source], dict(options, outputs={"x": f"Book.{cell}"}))
    assert not analyze("gate").object_cells
    assert "Book.mark" in analyze("mark").object_cells
    assert "Book.large" in analyze("large").object_cells


def test_slot_tags_detect_a_corrupted_layout(compile_report, monkeypatch):
    from modelx_cython.loop_compiler import compiler

    schedule = compiler.schedule

    def corrupt(graph):
        # Emulate a broken storage allocator. Every spread requires two
        # simultaneous prices, so any single-slot allocation is illegal.
        plan = schedule(graph)
        plan["storage"][graph.cells["Book.price"].identifier] = ("1",)
        return plan

    monkeypatch.setattr(compiler, "schedule", corrupt)
    with closing(mx.new_model()) as model:
        book = model.new_space("Book")
        book.new_cells("price", "def price(t): return 10. + t")
        book.new_cells("spread", "def spread(t): return price(t)-price(t-1) if t else 0.")
        options = dict(axes={"t": 3}, outputs={"spread": "Book.spread"}, check_slots=True)
        report = compile_report(model, options, "CorruptSpread")(model)
        with pytest.raises(RuntimeError, match="overwritten slot for Book.price"):
            report.run()
