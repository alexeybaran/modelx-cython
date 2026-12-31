"""Standalone scalar and scheduled execution of a resolved plan."""
import copy
import hashlib
import json
import math
import operator


def _digest(plan):
    payload = {k: v for k, v in plan.items() if k != "identity"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _finite(value):
    _require(type(value) in (int, float) and math.isfinite(value), "nonfinite or invalid number")
    return float(value)


_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def _evaluate(tree, env, t, read):
    """Keep expression depth off the recursive Cell stack."""
    todo, values = [tree], []
    while todo:
        node = todo.pop()
        if isinstance(node, str):
            b, a = values.pop(), values.pop()
            values.append(_finite(_BINARY[node](a, b)))
            continue
        op, arg, *rest = node
        if op == "num":
            values.append(arg)
        elif op == "input":
            values.append(t if arg == "t" else env[arg]() if arg == "opening" else env[arg])
        elif op in _BINARY:
            todo.extend((op, rest[0], arg))
        elif op == "if":
            todo.append(rest[0] if t == (env["H"] if arg == "H" else 0) else rest[1])
        elif op == "call":
            shift, = rest
            values.append(read(arg, None if shift is None else t + shift))
        else:
            raise ValueError("unsupported operation")
    return values.pop()


def _active(sites, t, horizon):
    """Yield guarded reads in formula order. A null target is the opening input."""
    for name, shift, guards in sites:
        if all((t == (horizon if guard[-1] == "H" else 0)) != guard.startswith("!")
               for guard in guards):
            yield name, None if shift is None else t + shift


def _opening_site(reads, formulas, root, month, horizon):
    todo, seen = [(root, month)], set()
    site = None
    while todo:
        name, t = todo.pop()
        if (name, t) in seen:
            continue
        seen.add((name, t))
        for dep, at in _active(reads[name], t, horizon):
            if dep is None:
                _require(site is None, "multiple callback sites require a Python evaluator")
                site = (name, t)
                continue
            _require(at is None or 0 <= at <= horizon, "invalid dependency")
            todo.append((dep, at))
    if site is None:
        return None
    # The native ABI takes an adjusted scalar at entry. Only the first
    # demanded operand can cross this boundary ahead of arithmetic.
    name, t = root, month
    visited = set()
    while (name, t) not in visited:
        visited.add((name, t))
        node = formulas[name]
        while node[0] == "if":
            node = node[2] if t == (horizon if node[1] == "H" else 0) else node[3]
        if node == ["input", "opening"] and site == (name, t):
            return site
        while node[0] in _BINARY:
            node = node[1]
        if node == ["input", "opening"] and site == (root, month):
            return site
        if node[0] != "call":
            break
        name, shift = node[1:]
        t = None if shift is None else t + shift
    raise ValueError("ordered opening callback requires a Python evaluator")


def bind(plan, rows, growth=0.0, callback=None, backend=None, evidence=None):
    """Bind a snapshot. Every report gets fresh private coordinate storage."""
    plan = copy.deepcopy(plan)
    _require(plan.get("identity") == _digest(plan), "prepared plan identity mismatch")
    _require(plan.get("version") == 1 and not plan.get("requires"), "unsupported plan version or feature")
    contract = plan["contract"]
    _require(getattr(backend, "_mx_contract", contract) == contract, "native evaluator contract mismatch")
    formulas = plan["receivers"]
    growth = _finite(growth)
    _require(growth > -1, "invalid growth")
    external = plan["callback"]
    _require(external is None or callable(callback), "unbound Python callback")
    schema = plan["report"]
    domains = plan["domains"]
    bound = {}
    sessions = {}

    def identify(receiver, key):
        _require(type(receiver) is str and receiver in formulas, "invalid receiver")
        _require(type(key) is int and 0 <= key < 2**63, "invalid key")
        return receiver, key

    def pair(item):
        _require(type(item) in (list, tuple) and len(item) == 2, "expected a pair")
        return item

    for entry, row in rows.items():
        identity = identify(*pair(entry))
        opening, horizon = pair(row)
        _require(type(horizon) is int and 0 <= horizon <= 120, "invalid horizon")
        bound[identity] = (_finite(opening), horizon)

    def resolve(receiver, key):
        return bound[identify(receiver, key)]

    def validate(receiver, name, month, horizon):
        _require(type(name) is str and name in formulas[receiver], "unknown Cell")
        first = domains[name]
        if first is None:
            _require(month is None, "nullary Cell")
        else:
            _require(type(month) is int and first <= month <= horizon, "invalid month")

    def project(receiver, key, row, name, month, reporting):
        opening, horizon = row
        cache = {} if reporting else sessions.setdefault((receiver, key), {})
        if (name, month) in cache:
            return cache[name, month]
        uncached = plan["uncached"].get(receiver, ())
        active = receiver in plan["callback_receivers"] and key == plan["callback_key"]
        adjust = active and external == "opening"
        if backend is not None:
            site = None
            if adjust:
                root, at = (schema["root"], schema["at"]) if reporting else (name, month)
                site = _opening_site(plan["reads"][receiver], formulas[receiver], root, at, horizon)
                if site is not None:
                    if reporting and plan["schedule"] != "ordinary":
                        order = plan["regions"][receiver].get("order", schema["forward"])
                        first = min(order, key=domains.__getitem__)
                        _require(site == (first, domains[first]),
                                 "scheduled callback must start the producer region")
                    opening = cache[None, site] if (None, site) in cache else _finite(callback(opening))
                    if not reporting and site != (root, at):
                        # A direct input producer has already succeeded, even
                        # if a consuming Cell later fails in native code.
                        cache[None, site] = opening
            result = _finite(backend(receiver, key, opening, horizon, growth, name, month))
            target = schema["root"] if reporting else name
            result = _finite(callback(result)) if active and external == target else result
            if not reporting and name not in uncached:
                cache[name, month] = result
                if site is not None:
                    cache[None, site] = opening
            return result

        env = {"opening": lambda: _finite(callback(opening)) if adjust else opening,
               "H": horizon, "g": growth}
        scheduled, pending = set(), set()
        mode = plan["schedule"] if reporting else "ordinary"
        region = plan["regions"].get(receiver, {})
        forward = region.get("order", schema["forward"]) if mode != "ordinary" else []
        reverse = schema["reverse"] if mode == "reverse" else []

        def event(kind, cell, t):
            if evidence is not None:
                evidence.append((kind, receiver, key, cell, t))

        def read(cell, t, writing=False):
            validate(receiver, cell, t, horizon)
            coord = (cell, t)
            if coord in cache:
                if coord in scheduled:
                    event("read", cell, t)
                return cache[coord]
            _require(writing or (cell not in forward and cell not in reverse),
                     "scheduled coordinate read before completion")
            _require(coord not in pending, "cyclic Cell request")
            pending.add(coord)
            try:
                value = _finite(_evaluate(formulas[receiver][cell], env, t, read))
                if active and external == cell:
                    value = _finite(callback(value))
            finally:
                pending.remove(coord)
            if cell not in uncached:
                cache[coord] = value
            if writing:
                scheduled.add(coord)
            event("write" if writing else "method", cell, t)
            return value

        if not reporting:
            return read(name, month)
        start = int(horizon == 0 and region.get("skip_empty_forward", False))
        for sequence, months in ((forward, range(start, horizon + 1)), (reverse, range(horizon, -1, -1))):
            for t in months:
                for cell in sequence:
                    if t >= domains[cell]:
                        read(cell, t, True)
        return read(schema["root"], schema["at"])

    if contract == "recursive":
        class Recursive:
            __slots__ = ()

            def cell(self, receiver, key, name, *args):
                row = resolve(receiver, key)
                _require(type(name) is str and name in domains, "unknown Cell")
                _require(len(args) == int(domains[name] is not None), "invalid arity")
                month = args[0] if args else None
                validate(receiver, name, month, row[1])
                return project(receiver, key, row, name, month, False)

        return Recursive()

    _require(contract == "report", "invalid contract")

    class Reports:
        __slots__ = ()

        def report(self, name, requests):
            _require(type(name) is str and name == schema["name"], "undeclared report")
            _require(type(requests) in (list, tuple), "invalid request list")
            ready = []
            for request in requests:
                receiver, key = pair(request)
                ready.append((receiver, key, resolve(receiver, key)))
            return tuple(project(receiver, key, row, name, None, True)
                         for receiver, key, row in ready)

    return Reports()
