"""Bind dense-loop rewrites to their verified schedule before backend selection."""

from hashlib import sha256
import json


def fingerprint(value):
    # Prepared input metadata can contain missing table entries.
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def _recurrence(expression, start, leaves):
    factors = []

    def encode(node):
        leaf = leaves.get(id(node))
        if isinstance(leaf, tuple):
            return dict(op="prior", lag=leaf[0], offset=leaf[1])
        if leaf is not None:
            factors.append(leaf)
            return dict(op="factor", index=len(factors) - 1)
        if node["op"] not in ("add", "sub", "mul"):
            raise ValueError("Unsupported row expression")
        return dict(op=node["op"], a=encode(node["a"]), b=encode(node["b"]))

    lag = max(leaf[0] for leaf in leaves.values() if isinstance(leaf, tuple))
    return dict(kind="row", start=start, lag=lag, expr=encode(expression), factors=factors)


def _sites(program, phases):
    """Use the eligible loop's position, verified bounds and phase name."""
    from modelx_cython._isl import _walk
    from modelx_cython._monthly.reuse import dense_loops

    loops = {id(n["body"][0]): n for n in _walk(program)
             if n.get("s") == "range" and len(n["body"]) == 1}
    for site, (token, cell, stop) in enumerate(dense_loops(program, phases)):
        yield token, cell, dict(site=site, cell=cell["name"], stop=stop,
                                loop=fingerprint(loops[token]))


def select(program, phases, *, rings, conditional, speculative):
    """Use the planner's dependence and guard proofs on the fast schedule only."""
    from modelx_cython._monthly.reuse import row_update, zero_suffixes

    tails = zero_suffixes(program, phases, conditional | speculative)
    records = []
    for token, cell, site in _sites(program, phases):
        name = cell["name"]
        update = row_update(cell) if name in rings else None
        zero = token in tails and name not in speculative
        if update and zero:
            raise ValueError("Overlapping row rewrites")
        if update:
            records.append(dict(site, **_recurrence(cell["stmts"][-1]["x"], *update)))
        elif zero:
            records.append(dict(site, kind="zero", test=tails[token][0]))
    return records


def row_decisions(receipt, checked):
    """Reuse only proved zero tails on an otherwise identical checked schedule.

    Checked execution must clear both values and fault flags. Recurrences still
    need the original per-key reads to preserve fault propagation.
    """
    if not checked:
        return receipt["records"]
    if (receipt["program"] != receipt["replay"] or receipt["speculative"]
            or receipt["prefetched"] or receipt["folds"]):
        return []
    return [record for record in receipt["records"] if record["kind"] == "zero"]


def bind(program, phases, records):
    """Resolve persisted sites without rerunning eligibility tests."""
    sites = {site["site"]: (token, site) for token, _, site in _sites(program, phases)}
    bound = {}
    for record in records:
        token, site = sites.get(record["site"], (None, {}))
        if token is None or token in bound or any(record[k] != v for k, v in site.items()):
            raise ValueError("Unmatched or duplicated row decision")
        if record["kind"] not in ("row", "zero"):
            raise ValueError("Unknown row decision")
        bound[token] = record
    return bound


def attach(control, phases, records):
    from modelx_cython._isl import _walk

    bound = bind(control, phases, records)
    for node in list(_walk(control)):
        if id(node) in bound:
            node["bulk"] = bound.pop(id(node))
    if bound:
        raise ValueError("Unconsumed row decisions")


def resolve(plan, context, schedule):
    """Freeze the planner's fast operations and keep checked replay separate.

    The context holds the verified phases and policy, including reduction groups.
    Its construction may annotate the report, so identify the input first.
    """
    digest = fingerprint(plan)
    ctx = context(plan)
    month, policy = plan["month"], ctx.policy
    pending = set()
    args = (ctx.phases, month["max_delay"], policy.terminal_reads)
    fast, replay = schedule(*args, policy.conditional_phases, month.get("start"),
                            speculative=pending, with_replay=True)
    if ctx.prefetched:
        if month["max_delay"]:
            raise ValueError("Ordered reductions need a zero-delay schedule")
        fast = schedule(*args, policy.conditional_phases - ctx.prefetched, month.get("start"))
    pending.difference_update(policy.conditional_phases)
    rows = select(fast, ctx.phases,
                  rings=set() if month.get("start") else ctx.dense_current_ring,
                  conditional=policy.conditional_phases, speculative=pending)

    from modelx_cython._isl import _walk

    indices = {id(node): i for i, node in enumerate(_walk(ctx.phases))}
    return dict(
        plan=digest, program=fast, replay=replay, records=rows,
        speculative=sorted(pending), prefetched=sorted(ctx.prefetched), folds=ctx.fold_groups,
        shared=[dict(role=role, name=name, indices=[indices[id(n)] for n in calls])
                for (role, name), _, calls in policy.shared],
        bound=[dict(role=role, name=name, width=v)
               for (role, name), v in policy.bound_inputs.items()],
        conditional=sorted(policy.conditional_phases), rings=sorted(ctx.dense_current_ring),
        memo=[dict(role=role, name=name, sizes=v)
              for (role, name), v in policy.memoized_keys.items()])


def verify(plan, receipt, expected):
    if fingerprint(receipt) != expected or fingerprint(plan) != receipt["plan"]:
        raise ValueError("Changed plan or execution decisions")


def resolve_slots(phases, receipt):
    """Identify calls by their verified traversal site, never by helper name alone."""
    from modelx_cython._isl import _walk

    nodes = list(_walk(phases))
    slots = {}
    for index, group in enumerate(receipt["shared"]):
        for site in group["indices"]:
            if not 0 <= site < len(nodes):
                raise ValueError("Unknown shared call site")
            node = nodes[site]
            if (node.get("op") != group["role"] or node.get("name") != group["name"]
                    or id(node) in slots):
                raise ValueError("Mismatched shared call")
            slots[id(node)] = index
    return slots


def verify_uses(groups, emitted):
    """A group can survive even when one of its selected uses was lost."""
    expected = {(slot, site) for slot, group in enumerate(groups) for site in group["indices"]}
    if set(emitted) != expected:
        raise ValueError("Mismatched shared helper uses")
