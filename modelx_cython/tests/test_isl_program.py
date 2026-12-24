"""Contract shared by the scalar, keyed and prepared scheduling adapters."""
import pytest
import islpy as isl

from modelx_cython._isl import Program, ScheduleError, Series, minimum_shifts, point_order
from modelx_cython._isl import render


@pytest.mark.parametrize("partial", [{"ring_depth": 1}, {"ring_size": 2}])
def test_incomplete_history_metadata(partial):
    from modelx_cython.prepared_loops import _validate

    plan = dict(format="modelx-monthly", version=1,
                inputs=dict(T=3, fields=[]), quantities=[dict(cell="a", delay=0)],
                month=dict(max_delay=0, cells=[dict(name="a", delay=0, **partial)]))
    with pytest.raises(ValueError, match="Invalid history ring"):
        _validate(plan, {})
from modelx_cython.prepared_loops import _stream_ast


def test_parametric_dense_demand_and_order():
    domain = isl.UnionSet("[n] -> { A[t,j]: 0<=t<n and 0<=j<4; B[t]: 0<=t<n }")
    reads = isl.UnionMap("[n] -> { A[t,j] -> B[t]: 0<=t<n and 0<=j<4 }")
    program = Program(domain, reads)
    one = isl.UnionSet("[n] -> { B[2]: n>=3 }")
    assert program.demand(one).is_equal(isl.UnionSet(
        "[n] -> { B[2]: n>=3; A[2,j]: n>=3 and 0<=j<4 }"))
    # Every position must precede B even if B reads just one at run time.
    program.check(program.schedule())
    invalid = isl.UnionMap("{ A[t,j] -> [t,j]; B[t] -> [t,2] }").intersect_domain(domain)
    with pytest.raises(ScheduleError, match="strictly forward"):
        program.lower(order=invalid, requested=one)


def test_missing_or_ambiguous_instances():
    domain = isl.UnionSet("{ A[t]: 0<=t<4 }")
    outside = isl.UnionSet("{ A[4] }")
    with pytest.raises(ScheduleError, match="outside"):
        Program(domain, isl.UnionMap("{ A[4] -> A[1] }"))
    p = Program(domain, isl.UnionMap("{ A[0] -> A[1] }"))
    for bad in ("{ A[t] -> [t]: 0<=t<3 }",
                "{ A[t] -> [t]: 0<=t<4; A[0] -> [1] }"):
        with pytest.raises(ScheduleError, match="one timestamp"):
            p.check(isl.UnionMap(bad))
    with pytest.raises(ScheduleError):
        p.lower(completed=outside)
    with pytest.raises(ScheduleError):
        p.demand(outside)
    with pytest.raises(ScheduleError):
        p.lower(omit=outside)


def test_componentwise_minimum_and_cycle():
    keys = ["b", "c", "a"]
    edges = [("a", "b", 3), ("b", "c", -1), ("c", "a", -2)]
    assert minimum_shifts(keys, edges) == {"a": 0, "b": 3, "c": 2}
    with pytest.raises(ScheduleError):
        minimum_shifts(keys, edges, {"a": 0, "b": 2, "c": 2})
    with pytest.raises(ScheduleError):
        minimum_shifts(keys, edges + [("c", "a", -1)])
    with pytest.raises((ScheduleError, isl.Error)):
        point_order(keys, [("b", "b")])


def _events(phases, dmax, n, start=None):
    block = _stream_ast(phases, dmax, dict.fromkeys((c["name"] for c in phases), 0),
                            set(), start is not None)
    def record(call):
        name, args = call["name"], call["args"]
        yield f"result.append(({name!r}, {', '.join(args)}))"
    lines = render(block, record, "")
    result = []
    exec("\n".join(lines), {"result": result, "_mx_loop_L": start, "_mx_loop_N": n})
    return result


@pytest.mark.parametrize("n", [0, 1, 2, 9])
def test_future_read_dense_row_and_boundary_writes(n):
    phases = [
        dict(name="row", coordinates=[None, 5], dense={"width": 3}, delay=0, ring_depth=3, reads=[]),
        dict(name="sum", delay=2, reads=[("row", -1, 2)],
             accesses=[dict(source="row", offsets=[-1, 2],
                            months="[N] -> { [s] -> [t] : 0 <= s < N and -1 <= s-t <= 2 }")]),
    ]
    expected = []
    for tick in range(n + 2):
        if tick < n:
            expected.extend(("P0", tick, j, 5) for j in range(3))
        else:
            expected.append(("Z0", tick))
        if tick >= 2:
            expected.append(("P1", tick-2))
        expected.append(("Finish", tick))
    assert _events(phases, 2, n) == expected
    # Reversing the phases violates the same-tick dependency at s=t+2.
    with pytest.raises(ScheduleError, match="strictly forward"):
        _events(phases[::-1], 2, n)


def test_partial_active_domain_and_previous_month():
    phases = [dict(name="x", delay=0, ring_depth=1, reads=[("x", -1, -1)])]
    assert _events(phases, 0, 6, 4) == [("P0", 4), ("Finish", 4), ("P0", 5), ("Finish", 5)]
    assert not _events(phases, 0, 4, 4)
    assert Series(0, 9, (2,)).distances(Series(1), (-13, 1), 0, 1) == (0, 14)

def test_inadequate_storage_and_invalid_read():
    phases = [dict(name="rate", delay=0, reads=[], ring_depth=1),
              dict(name="benefit", delay=0, reads=[("rate", -2, 0)])]
    with pytest.raises(ValueError, match="Insufficient history"):
        _events(phases, 0, 5)
    phases[1]["reads"] = [("missing", 0, 0)]
    with pytest.raises(ValueError, match="Invalid read"):
        _events(phases, 0, 5)


def test_lazy_phase_still_constrains_the_schedule():
    phases = [dict(name="a", delay=0, reads=[("b", 0, 0)]),
              dict(name="b", delay=0, reads=[])]
    with pytest.raises(ScheduleError, match="strictly forward"):
        _stream_ast(phases, 0, {"a": 0, "b": 0}, {"b"}, False)


def test_all_frontends_share_one_lowering(monkeypatch):
    """Substitute names and keys so product-specific logic cannot satisfy this test."""
    from modelx_cython.loops import _schedule
    from modelx_cython._isl_prefix import lower_prefixes
    from modelx_cython.tests.test_isl_prefix import fixture

    original = Program.lower
    calls = []

    def trace(program, **options):
        block = original(program, **options)
        calls.append((program, block))
        return block

    monkeypatch.setattr(Program, 'lower', trace)
    bounds = isl.Set('{ [i]: 0<=i<9 }')
    reads = {'unnamed': {'unnamed': isl.Map('{ [i] -> [i-1] : 1<=i<9 }')}}
    scalar = _schedule(reads, bounds, 9)
    keyed = fixture(0, 2)
    assert lower_prefixes(keyed) == ('accumulate',)
    phases = [dict(name='foo', delay=0, ring_depth=1, reads=[('foo', -1, -1)])]
    monthly = _stream_ast(phases, 0, {'foo': 0}, set(), False)
    assert len(calls) == 3
    assert calls[0][1] is scalar and calls[2][1] is monthly
    assert all(not p.dependencies.is_empty() for p, _ in calls)
    for _, block in calls:
        assert any(n['s'] == 'range' for n in block)
        text = '\n'.join(render(block, lambda op: ['pass'], ''))
        compile(text, '<control>', 'exec')


def test_sparse_demand_omits_unrelated_iterations():
    """Only the requested parity is needed, and earlier completed points stay cached."""
    p = Program(isl.UnionSet('{ F[t] : 0<=t<11 }'), isl.UnionMap('{ F[t] -> F[t+2] : 0<=t<=8 }'))
    control = p.lower(requested=isl.UnionSet('{ F[10] }'), completed=isl.UnionSet('{ F[4] }'))
    code = '\n'.join(render(control, lambda op: [f"events.append({op['args'][0]})"], ''))
    events = []
    exec(code, {'events': events})
    assert events == [6, 8, 10]


def test_round_trip_control_equality_and_complement():
    """Validate a first-month guard and its negation on a symbolic clock."""
    from modelx_cython._isl_control import verify_control

    # Prefix removal applies to iterator expressions only. The statement
    # identifier can itself contain the prefix.
    branch = {"s": "if", "c": "(p_t == 0)",
              "then": [dict(s="call", name="p_Open", args=("p_t",))],
              "else": [dict(s="call", name="Carry", args=("p_t",))]}
    block = [dict(s="range", name="p_t", start="0", stop="p_p_n", step="1", body=[branch])]
    expected = isl.UnionMap("[p_n] -> { p_Open[0] -> [0]: p_n>0; Carry[t] -> [t]: 0<t<p_n }")
    verify_control(block, expected, None, "p_", {})
    branch["c"] = "(p_t == 1)"
    with pytest.raises(ValueError, match="missing"):
        verify_control(block, expected, None, "p_", {})
