# SPDX-License-Identifier: MIT
# Adapted from lifelib 1298d14f, copyright (c) 2022 lifelib Developers. See LICENSE.txt.
"""Turn the analysed references into a fixed schedule: per-policy constants, one month body in dependency order,
the history each time Cell must keep, and the list of what could not be scheduled, with reasons."""
import ast
from types import SimpleNamespace

import islpy as isl
from modelx_cython._isl import FiniteRelation, Series, ScheduleError, minimum_shifts, point_order
from . import validate_policy_bounds
from .model import TIME, CONST, KEYED, I, F
from .absint import Analyzer, offset_of


def _clock(keys, timed, pure, roots):
    obligations = [(r.callee, k, r.offset[1]) for k, r in timed]
    if any(offset > 0 for _, _, offset in obligations):
        # Retiming a consumer must not speculate a stateless operand
        # before the guard that requests it. When all uses are direct
        # at one clock, ISL can align both clocks with equality. This
        # also removes the unnecessary history ring between them.
        users = {}
        for reader, ref in timed:
            users.setdefault(ref.callee, []).append((reader, ref))
        for producer, uses in users.items():
            if not pure[producer] or producer in roots:
                continue
            user = uses[0][0]
            if all(k == user and ref.via is None and ref.offset == (0, 0)
                   for k, ref in uses):
                obligations.append((user, producer, 0))
    return minimum_shifts(keys, obligations)


def _distance(insts, cfg, delay, reader, ref):
    def series(key, number):
        inst = insts[key]
        width = cfg.get("dense_phases", {}).get(inst.cell.name, {}).get("width", 0)
        fixed = tuple(v for v, _ in inst.bind.values() if type(v) is int)
        return Series(number, width, fixed)

    return series(ref.callee, 0).distances(series(reader, 1), ref.offset,
                                           delay[ref.callee], delay[reader])


def _sequence(keys, deps, insts, problems):
    pairs = [(p, k) for k in keys for p in deps[k]]
    try:
        return point_order(keys, pairs)
    except (ScheduleError, isl.Error):
        if not pairs:
            raise
    cyclic = FiniteRelation(keys, pairs).cyclic()
    cycle = next((k for k in keys if k in cyclic), None)
    if cycle is None:
        raise ValueError("ISL produced no valid ordering for this phase domain")
    problems.append(f"{insts[cycle].name}: cycle within one month")
    return keys


def build(m, insts, roots):
    cfg = m.cfg
    problems = []
    needs_dense = set()
    validate_policy_bounds(cfg.get("policy_bounds", {}),
                           {name for (name, args), cell in insts.items()
                            if not args and cell.kind == CONST and cell.type == I})
    an = Analyzer(m, insts)
    tp = m.time_param

    refs = {k: an.analyse(inst) for k, inst in insts.items()}

    # A keyed prefix can lower its own predecessor recurrence. If the
    # recursive call can change a stateful month read, one expansion at
    # the original key cannot establish the other keys' history bounds.
    keyed_sources = {r.callee for k in an.recursive_keys for r in refs[k]
                     if insts[r.callee].kind == TIME}
    # "pure" here means no recursive state. Refusals and arithmetic
    # failures are checked separately before permitting eager evaluation.
    edges = {k: {r.callee for r in rs} for k, rs in refs.items()}
    calls = FiniteRelation(insts, ((k, c) for k, deps in edges.items() for c in deps))
    cyclic = calls.cyclic()
    stateful = calls.reachable(cyclic, reverse=True)
    pure = {k: k not in stateful for k in insts}

    if keyed_sources & stateful:
        names = sorted(insts[k].name for k in keyed_sources & stateful)
        raise ValueError(f"Recursive key has unresolved stateful month reads: {names}")

    # Stateless helpers with a possible refusal must run only on demand.
    own = {k for k, inst in insts.items() if any(isinstance(n, ast.Raise) for n in ast.walk(inst.fdef))}
    helper_calls = FiniteRelation(insts, ((k, c) for k in insts
                                         for c in edges[k] | {d for _, d in insts[k].calls} if pure[c]))
    raising = helper_calls.reachable(own, reverse=True)
    lazy = {k for k in raising if pure[k] and insts[k].kind == TIME}

    # Materialize direct bounded lags as a ring. A non-affine reset
    # called at varying dates still benefits from one shared keyed cache.
    # A pre-entry call to a stateless formula evaluates the actual formula
    # at that date, since there is no corresponding row in the ring.
    candidates = lazy.intersection(roots.values())
    retimed = False
    for k, rs in refs.items():
        for r in rs:
            if insts[k].kind != TIME or insts[r.callee].kind != TIME or r.via is not None:
                continue
            offset = offset_of(r.when, tp)
            if not offset or None in offset:
                continue
            lo, hi = offset
            retimed |= hi > 0 and not pure[r.callee]
            if r.callee in lazy and insts[r.callee].type == F and not insts[r.callee].generic:
                if lo == hi and -m.T <= lo <= 0:
                    candidates.add(r.callee)
    # A shift changes the active domain at both ends of a calendar.
    # Promoting a fallible, stateless lag to a mandatory ring here can
    # force replay for an entire policy for the sake of one unused date.
    # Keep one on-demand, date-keyed implementation for these calls.
    if retimed:
        candidates.intersection_update(roots.values())
    # A helper that remains callable at another month will evaluate its
    # whole subtree there. Keep one cache for any shared descendants.
    candidates.difference_update(helper_calls.reachable(lazy - candidates))
    lazy.difference_update(candidates)

    # ---- classify every reference. A read of a later month of a Cell that carries state is scheduled by DELAYING
    # the reader (retiming): each Cell of the month gets a delay d >= 0 and is computed, in the loop's iteration t0,
    # for its own month t0 - d; a read by X of Y at month t + o needs d(X) >= d(Y) + o (longest path; a cycle
    # with a positive total is a true circularity across months). Its look-back is then d(X) - d(Y) - o months.
    hist_depth = {}                  # time instance -> deepest look-back (months) read through history
    same_month = {k: set() for k in insts}
    func_needed = set()
    timed = []                       # (reader, ref) to place with delays
    for k, rs in refs.items():
        inst = insts[k]
        for r in rs:
            callee = insts[r.callee]
            if callee.kind == CONST:
                r.mode = "const"; continue
            if callee.kind != TIME:
                continue
            if callee.generic and callee.cell.name not in cfg.get("dense_phases", {}):
                if pure[r.callee]:
                    r.mode = "func"; func_needed.add(r.callee)
                else:
                    if len(callee.generic) == 1:
                        needs_dense.add(callee.cell.name)
                    params = ", ".join(callee.generic)
                    problems.append(f"{inst.cell.name}:{r.node.lineno}: {callee.cell.name} carries state "
                                    f"and {params} is known only at run time")
                    r.mode = "unschedulable"
                continue
            if inst.kind == CONST:
                if pure[r.callee]:
                    r.mode = "func"; func_needed.add(r.callee)
                else:
                    problems.append(f"{inst.name}: constant Cell reads stateful time Cell {callee.name}")
                continue
            if inst.kind == KEYED:
                # standalone analysis of a keyed Cell: its references are classified at each call site
                r.mode = "keyed-own"; continue
            off = offset_of(r.when, tp)
            r.offset = off
            bounded = off is not None and off[0] is not None and off[1] is not None
            if (r.callee in lazy or (r.via is not None and r.callee in keyed_sources)
                    or (r.callee in candidates and (r.via is not None or not bounded or off[0] < -m.T))):
                r.mode = "func"; func_needed.add(r.callee)
            elif bounded and (off[1] <= 0 or not pure[r.callee]):
                timed.append((k, r))
            elif pure[r.callee]:
                r.mode = "func"; func_needed.add(r.callee)
            else:
                problems.append(f"{inst.name}:{r.node.lineno}: reads a month that is not t plus a bounded "
                                f"offset of {callee.name}, which carries state (month read: {r.when})")
                r.mode = "unschedulable"
    time_keys = [k for k, i in insts.items() if i.kind == TIME]
    try:
        delay = _clock(time_keys, timed, pure, set(roots.values()))
        if max(delay.values(), default=0) > 10000:
            raise ValueError("retimed projection requires more than 10000 extra ticks")
    except ValueError as exc:
        names = {insts[k].name for k, r in timed if r.offset[1] > 0}
        problems.append(f"{', '.join(sorted(names))}: {exc}")
        delay = dict.fromkeys(time_keys, 0)
    for k, r in timed:
        kmin, kmax = _distance(insts, cfg, delay, k, r)
        if kmin < 0:
            problems.append(f"{insts[k].name}: unavailable future input")
            r.mode = "unschedulable"
            continue
        if kmax == 0 and r.via is None:
            r.mode = "cur"; same_month[k].add(r.callee)
        else:
            r.mode = "hist"
            hist_depth[r.callee] = max(hist_depth.get(r.callee, 0), kmax)
            if kmin == 0: same_month[k].add(r.callee)

    # History obtained from pure functions can extend before entry.
    # Keep those functions available on this branch only.
    opening = {k for k in hist_depth if pure[k] and not insts[k].generic and
               any(r.callee == k and r.offset[0] < 0 for _, r in timed)}
    func_needed.update(opening)

    # pure functions needed transitively
    time_reads = ((k, r.callee) for k, rs in refs.items() for r in rs if insts[r.callee].kind == TIME)
    func_needed = FiniteRelation(insts, time_reads).reachable(func_needed)

    # ---- order: constants first (dependency order), then the month body
    const_keys = [k for k, i in insts.items() if i.kind == CONST]
    cdeps = {k: {r.callee for r in refs[k] if insts[r.callee].kind == CONST} for k in const_keys}
    const_order = _sequence(const_keys, cdeps, insts, problems)
    month_order = _sequence(time_keys, same_month, insts, problems)

    # Promoted phases can also be called as functions at a different
    # month. Preserve their independent on-demand cache in that context.
    return SimpleNamespace(
        model=m, insts=insts, roots=roots, refs=refs, problems=problems, needs_dense=needs_dense,
        horizon=(m.horizon_cell, ()), keyed=[k for k, i in insts.items() if i.kind == KEYED],
        const_order=const_order, month_order=month_order, delay=delay, hist_depth=hist_depth,
        pure=pure, func_needed=func_needed, opening=opening, lazy=lazy | candidates,
    )


def ring_size(depth):
    return 1 << depth.bit_length()
