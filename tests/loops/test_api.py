import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Barrier, Event
from types import SimpleNamespace

import modelx as mx
import pytest
from modelx.core.errors import DeletedObjectError

from modelx_cython.loops import _direct_enabled, prepare


class UnreadableHost:
    def __getattribute__(self, name):
        raise AssertionError(f"unexpected host access: {name}")


@pytest.mark.parametrize("mode, reason", [("auto", "no_qualified_kernel"), ("off", "disabled")])
def test_ordered_roots_resolve_on_the_current_host(mode, reason):
    events = []
    value = object()

    class Host:
        @property
        def Projection(self):
            events.append("Projection")
            return self.space

    def first():
        events.append("first")
        host.space = SimpleNamespace(second=second)
        return value

    def second():
        events.append("second")
        return 0.0

    host = Host()
    initial = SimpleNamespace(first=first)
    host.space = initial
    targets = ["Projection.first", "Projection.second"]
    query = prepare(host, targets=targets, mode=mode)
    expected = {
        "mode": mode, "targets": targets.copy(), "route": "host",
        "reason": reason, "selected": 0, "total": 2,
    }
    explanation = query.explain()
    assert explanation == expected
    targets.reverse()
    explanation["route"] = "reject"
    explanation["targets"].clear()
    assert query.explain() == expected
    assert events == []

    for _ in range(2):
        answers = query.run()
        assert list(answers) == expected["targets"]
        assert answers["Projection.first"] is value
        assert type(answers["Projection.second"]) is float
        assert answers["Projection.second"] == 0.0
        assert events == ["Projection", "first", "Projection", "second"]
        events.clear()
        host.space = initial


def test_require_explains_and_rejects_before_accessing_host():
    query = prepare(UnreadableHost(), targets=["Projection.pay"], mode="require")
    assert query.explain() == {
        "mode": "require", "targets": ["Projection.pay"], "route": "reject",
        "reason": "no_qualified_kernel", "selected": 0, "total": 1,
    }
    with pytest.raises(RuntimeError, match=r"no_qualified_kernel.*Projection\.pay"):
        query.run()


@pytest.mark.parametrize("targets", [
    None, "pay", ("pay",), [], ["pay", "pay"], [None], [""], [".pay"],
    ["Projection.pay."], ["Projection..pay"], ["Projection[0].pay"],
    ["Projection.pay(0)"], ["Projection._pay"], ["_Projection.pay"], ["if.pay"],
])
def test_invalid_targets_fail_during_prepare(targets):
    with pytest.raises(ValueError, match="target"):
        prepare(UnreadableHost(), targets=targets)


@pytest.mark.parametrize("mode", [None, [], "AUTO", "unknown"])
def test_invalid_mode_fails_during_prepare(mode):
    with pytest.raises(ValueError, match="mode"):
        prepare(UnreadableHost(), targets=["pay"], mode=mode)


@pytest.mark.parametrize("error_type", [ImportError, OSError, RuntimeError, IndexError])
def test_model_exception_is_preserved_and_stops_the_run(error_type):
    events = []
    error = error_type("model failed")

    def first():
        events.append("first")
        host.second = fail

    def fail():
        events.append("second")
        raise error

    host = SimpleNamespace(first=first, third=lambda: events.append("third"))
    query = prepare(host, targets=["first", "second", "third"])
    assert query.explain()["mode"] == "auto"
    with pytest.raises(error_type) as caught:
        query.run()
    assert caught.value is error
    assert events == ["first", "second"]

    host.first = lambda: "rebound"
    host.second = lambda: False
    assert query.run() == {"first": "rebound", "second": False, "third": None}
    assert events == ["first", "second", "third"]


def test_resolution_exception_is_preserved():
    error = AttributeError("model descriptor failed")
    contexts = []

    class Host:
        @property
        def Projection(self):
            assert not _direct_enabled.get()
            contexts.append(copy_context())
            raise error

    query = prepare(Host(), targets=["Projection.pay"])
    assert _direct_enabled.get() is True
    with pytest.raises(AttributeError) as caught:
        query.run()
    assert caught.value is error
    assert _direct_enabled.get() is True
    assert bool(contexts[0].run(_direct_enabled.get))


def test_nested_host_scope_expires_for_an_inherited_task():
    async def observe():
        return bool(_direct_enabled.get())

    def nested():
        assert not _direct_enabled.get()
        return asyncio.create_task(observe())

    def outer():
        host = SimpleNamespace(nested=nested)
        child = prepare(host, targets=["nested"], mode="auto").run()["nested"]
        assert not _direct_enabled.get()
        return child

    async def scenario():
        host = SimpleNamespace(outer=outer)
        query = prepare(host, targets=["outer"], mode="off")
        assert query.explain()["route"] == "host"
        assert _direct_enabled.get() is True
        child = query.run()["outer"]
        assert _direct_enabled.get() is True
        assert await child is True

    asyncio.run(scenario())


def test_host_scope_leaves_independent_thread_enabled():
    overlap = Barrier(2, timeout=10)

    def observe():
        overlap.wait()
        state = bool(_direct_enabled.get())
        overlap.wait()
        return state

    host = SimpleNamespace(check=observe)
    with ThreadPoolExecutor(max_workers=2) as threads:
        scoped = threads.submit(prepare(host, targets=["check"], mode="off").run)
        plain = threads.submit(observe)
        assert scoped.result() == {"check": False}
        assert plain.result() is True


@pytest.mark.parametrize("mode", ["off", "auto"])
@pytest.mark.parametrize("parent_raises", [False, True])
def test_overlapping_host_queries_own_their_context(mode, parent_raises):
    entered, resume = Event(), Event()
    error = RuntimeError("parent failed")
    pending = None

    def observe():
        entered.set()
        assert resume.wait(10)
        return bool(_direct_enabled.get())

    child = prepare(SimpleNamespace(observe=observe), targets=["observe"], mode=mode)

    def run_child(context):
        result = context.run(child.run)
        return result, bool(context.run(_direct_enabled.get))

    def launch():
        nonlocal pending
        pending = worker.submit(run_child, copy_context())
        assert entered.wait(10)
        if parent_raises:
            raise error

    parent = prepare(SimpleNamespace(launch=launch), targets=["launch"], mode="off")
    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            if parent_raises:
                with pytest.raises(RuntimeError) as caught:
                    parent.run()
                assert caught.value is error
            else:
                assert parent.run() == {"launch": None}
            assert _direct_enabled.get() is True
        finally:
            resume.set()
        assert pending.result(timeout=10) == ({"observe": False}, True)


def test_nested_host_exit_restores_parent_scope():
    error = RuntimeError("child failed")
    captured = []

    def fail():
        captured.append(copy_context())
        raise error

    def outer():
        inner = prepare(SimpleNamespace(fail=fail), targets=["fail"], mode="auto")
        with pytest.raises(RuntimeError) as caught:
            inner.run()
        assert caught.value is error
        assert not _direct_enabled.get()
        assert bool(captured[0].run(_direct_enabled.get))

    parent = prepare(SimpleNamespace(outer=outer), targets=["outer"], mode="off")
    assert parent.run() == {"outer": None}
    assert _direct_enabled.get() is True


def test_live_itemspace_uses_its_inputs_cache_and_references():
    def item(point):
        return None

    model = mx.new_model()
    try:
        space = model.new_space(name="Projection", formula=item)
        space.rate = 1.5

        @mx.defcells(space=space)
        def pay(t):
            return point * t * rate

        @mx.defcells(space=space)
        def cashflows():
            return pay(0), pay(1), pay(2)

        first, second = space[2], space[3]
        query = prepare(first, targets=["cashflows"])
        assert query.run() == {"cashflows": (0.0, 3.0, 6.0)}
        assert query.run()["cashflows"] is first.cashflows()
        assert prepare(second, targets=["cashflows"]).run() == {
            "cashflows": (0.0, 4.5, 9.0),
        }

        first.pay[1] = 11
        assert query.run() == {"cashflows": (0.0, 11, 6.0)}
        assert type(query.run()["cashflows"][0]) is float
        assert type(query.run()["cashflows"][1]) is int
        first.pay.clear_at(1)
        assert query.run() == {"cashflows": (0.0, 3.0, 6.0)}

        space.rate = 2.0
        with pytest.raises(DeletedObjectError):
            first.cashflows()
        with pytest.raises(DeletedObjectError):
            query.run()
        rebound = prepare(space[2], targets=["cashflows"])
        assert rebound.run() == {"cashflows": (0.0, 4.0, 8.0)}
    finally:
        model.close()
