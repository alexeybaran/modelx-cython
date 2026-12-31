"""Resolve a bounded scalar formula language from live receiver definitions."""
import ast
import hashlib
import json
import math
from pathlib import Path

from .runtime import _active, _digest


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def monthly_order(cells, outputs, *, history=None):
    """Order a forward region from (producer, signed month offset) reads.

    The caller supplies proven bounds for indirect reads. Ties follow source
    order so an already valid schedule keeps its exact evaluation order.
    """
    order, pending = [], {name: set() for name in cells}
    depth = dict.fromkeys(cells, 0)
    for name, lag in (history or {}).items():
        _check(name in cells and type(lag) is int and lag >= 0, f"invalid history for {name}")
        depth[name] = lag
    for owner, reads in cells.items():
        for name, offset in reads:
            _check(name in cells and type(offset) is int and offset <= 0,
                   f"invalid forward read {owner} -> {name}")
            if offset == 0:
                pending[owner].add(name)
            else:
                depth[name] = max(depth[name], -offset)
    while pending:
        ready = next((name for name, deps in pending.items() if deps.isdisjoint(pending)), None)
        _check(ready is not None, f"same-month cycle among {list(pending)}")
        order.append(ready)
        del pending[ready]
    outputs = list(outputs)
    _check(all(name in cells for name in outputs), "unknown monthly output")
    return dict(order=order, history=depth, outputs=outputs)


def _formula(cell, domains, external):
    """Reject unsupported syntax before any route can execute or emit it."""
    name = cell.name
    source = cell.formula.source
    node = ast.parse(source.strip(), mode="eval").body
    _check(isinstance(node, ast.Lambda), f"{name} requires a scalar lambda")
    args = node.args
    expected = [] if domains[name] is None else ["t"]
    _check([a.arg for a in args.args] == expected and not any((
        args.posonlyargs, args.kwonlyargs, args.defaults, args.vararg, args.kwarg
    )), f"{name} has an unsupported signature")
    boundary = []
    allowed = {"opening", "H", "g", *expected}

    def visit(expr):
        if isinstance(expr, ast.Constant):
            _check(type(expr.value) in (float, int) and math.isfinite(expr.value), name)
            return ["num", float(expr.value)]
        elif isinstance(expr, ast.Name):
            _check(expr.id in allowed, f"{name} unknown input {expr.id}")
            return ["input", expr.id]
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(expr.op)]
            return [op, visit(expr.left), visit(expr.right)]
        elif isinstance(expr, ast.IfExp):
            test = expr.test
            _check(isinstance(test, ast.Compare) and len(test.ops) == 1
                   and isinstance(test.ops[0], ast.Eq) and ast.unparse(test.left) == "t"
                   and ast.unparse(test.comparators[0]) in ("0", "H"), f"{name} unsupported guard")
            visit(test.left)
            limit = ast.unparse(test.comparators[0])
            return ["if", limit, visit(expr.body), visit(expr.orelse)]
        elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and not expr.keywords:
            target = expr.func.id
            if target == external["function"]:
                _check(len(expr.args) == 2 and ast.unparse(expr.args[1]) == "key", name)
                arg = expr.args[0]
                slot = external["target"]
                _check((slot == name and expr is node.body) or
                       (slot == "opening" and ast.unparse(arg) == slot), f"{name} undeclared callback")
                boundary.append(expr.lineno)
                return visit(arg)
            _check(target in domains, f"{name} unsupported call {target}")
            values = [ast.unparse(a) for a in expr.args]
            if domains[target] is None:
                _check(not values, name)
            else:
                _check(expected and values in (["t"], ["t - 1"], ["t + 1"]), name)
            offset = {"t": 0, "t - 1": -1, "t + 1": 1}[values[0]] if values else None
            return ["call", target, offset]
        else:
            raise ValueError(f"{name} unsupported expression at line {expr.lineno}")
    return visit(node.body), boundary


def _reads(node, guards=()):
    op, arg, *rest = node
    if op == "call":
        yield [arg, rest[0], list(guards)]
    elif op == "input" and arg == "opening":
        yield [None, None, list(guards)]
    elif op == "if":
        yield from _reads(rest[0], (*guards, arg))
        yield from _reads(rest[1], (*guards, "!" + arg))
    elif op in ("+", "-", "*", "/"):
        yield from _reads(arg, guards)
        yield from _reads(rest[0], guards)
    else:
        _check(op in ("num", "input"), "invalid scalar operation")


def prepare(model, contract, *, profile=False, schedule="forward", native=False):
    _check(contract in ("recursive", "report"), "invalid contract")
    _check(schedule in ("ordinary", "forward", "reverse"), "invalid schedule")
    _check(type(profile) is bool and type(native) is bool, "invalid preparation flag")
    spec = json.loads(json.dumps(model.spec))
    domains = spec["domains"]
    external = spec.get("external", dict(function=None, target=None, key=None))
    report = spec.get("report") if contract == "report" else None
    sequences = []
    if contract == "report":
        _check(report, "missing report declaration")
        sequences = report["forward"] + report["reverse"]
        _check(len(set(sequences)) == len(sequences) and set(sequences) <= domains.keys()
               and report["root"] in report["reverse"], "invalid scheduled region")
    _check(all(v is None or (type(v) is int and v in (0, 1)) for v in domains.values()), "domain")
    receivers, edges, callbacks, uncached = {}, {}, [], {}
    for receiver, space in sorted(model.spaces.items()):
        _check(set(space.cells) <= domains.keys(), f"{receiver} incomplete Cell coverage")
        resolved, edges[receiver], sites = {}, {}, {}

        def include(name, path):
            if name in resolved:
                return
            _check(name in space.cells, f"{receiver} missing Cell {name}")
            cell = space.cells[name]
            try:
                body, boundary = _formula(cell, domains, external)
            except ValueError as exc:
                raise ValueError(f"{receiver} {' -> '.join(path+[name])} {exc}") from exc
            resolved[name] = body
            if not cell.is_cached:
                _check(not native and (not report or schedule == "ordinary"),
                       f"{receiver}.{name} requires ordered uncached calls")
                uncached.setdefault(receiver, []).append(name)
            if boundary:
                location = f"{receiver}.{name} line {boundary[0]}"
                chain = " -> ".join([*path, name, external["function"]])
                _check(not native, f"{location} requires Python callback via {chain}")
                callbacks.append(receiver)
                sites[name] = len(boundary)
            edges[receiver][name] = list(_reads(body))
            for dep, _, _ in edges[receiver][name]:
                if dep is not None:
                    include(dep, [*path, name])

        for root in (space.cells if contract == "recursive" else [report["root"]]):
            include(root, [])
        # Hosted native calls have one opening argument and one result slot.
        # Prove the callback can use that boundary before erasing its wrapper.
        if sites and external["target"] == "opening":
            for name, reads in edges[receiver].items():
                count = sum(dep is None for dep, _, _ in reads)
                _check(count == sites.get(name, 0) <= 1,
                       f"{receiver}.{name} mixed or repeated opening callback")
        elif sites:
            _check(all(dep not in sites for reads in edges[receiver].values() for dep, _, _ in reads),
                   f"{receiver} nested result callback requires a host boundary")
        _check(set(sequences) <= resolved.keys(), "unreachable scheduled operation")
        receivers[receiver] = dict(sorted(resolved.items()))

    _check(bool(receivers), "no receivers")
    regions = {}
    if contract == "report" and schedule != "ordinary":
        for receiver, cells in receivers.items():
            regions[receiver] = _region(cells, domains, report, edges[receiver])
    samples = []
    if profile and spec.get("sample"):
        space_name, key, name, *args = spec["sample"]
        _check(name in receivers[space_name], "sample outside selected closure")
        _check(math.isfinite(model.spaces[space_name][key].cells[name](*args)), "invalid sample")
        samples.append(key)
    active = set().union(*receivers.values())
    plan = dict(version=1, contract=contract, profile=profile, schedule=schedule, receivers=receivers,
                domains={k: domains[k] for k in sorted(active)}, uncached=uncached,
                inputs=["opening", "H", "g"], report=report, reads=edges, regions=regions,
                callback=external["target"] if callbacks else None,
                callback_key=external["key"], callback_receivers=sorted(set(callbacks)), samples=samples)
    plan["fixed_receiver"] = next(iter(receivers))
    plan["identity"] = _digest(plan)
    return plan


def verify(plan):
    _check(plan.get("identity") == _digest(plan), "prepared plan identity mismatch")
    _check(plan.get("version") == 1 and not plan.get("requires"), "unsupported plan")
    for receiver, cells in plan["receivers"].items():
        reads = {name: list(_reads(body)) for name, body in cells.items()}
        _check(reads == plan["reads"][receiver], "inconsistent reads")
        if plan["contract"] == "report" and plan["schedule"] != "ordinary":
            expected = _region(cells, plan["domains"], plan["report"], reads,
                               plan["regions"][receiver])
            _check(plan["regions"].get(receiver) == expected, "inconsistent schedule")


def export(plan, folder):
    """Produce a relocatable Python module with no compiler or modelx dependency."""
    verify(plan)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    runtime = Path(__file__).with_name("runtime.py").read_text(encoding="utf8")
    text = runtime.replace("def bind(", "def _bind(")
    text += "\n\ndef bind(rows, growth=0.0, callback=None):\n"
    text += f"    return _bind({plan!r}, rows, growth, callback)\n"
    manifest = {k: plan[k] for k in ("identity", "contract", "schedule", "profile", "callback")}
    manifest["exports"] = ["cell"] if plan["contract"] == "recursive" else [plan["report"]["name"]]
    manifest["inputs"] = plan["inputs"]
    manifest["receivers"] = list(plan["receivers"])
    if plan["contract"] == "recursive":
        manifest["cells"] = {name: {"args": [] if low is None else ["t"], "minimum": low}
                             for name, low in plan["domains"].items()}
        manifest["receiver_cells"] = {r: sorted(cells) for r, cells in plan["receivers"].items()}
    else:
        manifest["report"] = {"name": plan["report"]["name"], "parameters": ["requests"],
                              "output": "ordered scalar per receiver and key"}
    manifest["module_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (folder / "forecast.py").write_bytes(text.encode())
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def _region(cells, domains, report, reads, recorded=None):
    """Prove a dense prefix with one consumer chain before reusing storage.

    Walk active reads from the report so unused cycles cannot justify work.
    Guards inspect only zero and H. Unit offsets mean a coordinate and
    its two neighbors have all possible boundary combinations by H = 4.
    """
    root, order = report["root"], report["forward"]
    engine = report.get("engine", "graph")
    _check(engine in ("isl", "graph"), "unsupported schedule engine")
    forward = set(order)
    handoff = {dep for owner, sites in reads.items() if owner not in forward
               for dep, _, _ in sites if dep in forward}
    _check(order and report["at"] == 0 and domains[root] == 0 and report["reverse"] == [root],
           "scheduled execution requires a single consumer starting at zero")
    _check(all((name in forward or name == root) == (domains[name] is not None) for name in cells),
           "scheduled execution requires a closed monthly region")
    skip = not any(dep in forward for dep, _ in _active(reads[root], 0, 0))
    result = dict(handoff=sorted(handoff), skip_empty_forward=skip, dense=False, carried=[])
    # A computed nullary stays a method. Its presence cannot waive the demand proof.
    dense = all(body[0] == "num" for name, body in cells.items() if domains[name] is None)
    edges = {name: set() for name in order}
    checked = missing = False
    blocked = None
    for horizon in range(5):
        ready, pending = {}, []
        start = int(horizon == 0 and skip)
        for t in range(start, horizon + 1):
            for name in order:
                if t < domains[name]:
                    continue
                inputs = [(dep, at) for dep, at in _active(reads[name], t, horizon) if at is not None]
                for dep, at in inputs:
                    missing |= dep not in forward or not domains[dep] <= at <= horizon
                    if (dep, at) not in ready:
                        checked = True
                        if at == t and dep in forward and domains[dep] <= at and blocked is None:
                            blocked = f"{name}({t}) -> {dep}({at}) at H={horizon}"
                    edges[name].add((dep, at - t))
                ready[name, t] = inputs
        for t in range(horizon + 1):
            calls = list(_active(reads[root], t, horizon))
            steps = [at for dep, at in calls if dep == root]
            _check(set(steps) == ({t + 1} if t < horizon else set()), "incomplete consumer chain")
            dense &= len(steps) <= 1
            for dep, at in calls:
                if at is not None and dep != root:
                    if (dep, at) not in ready:
                        checked = missing = True
                    pending.append((dep, at))
        while pending:
            pending.extend(ready.pop(pending.pop(), ()))
        _check(not ready, f"unused scheduled coordinate at H={horizon}: {sorted(ready)}")

    if engine == "isl":
        from . import affine
        if recorded is None:
            layout = affine.solve(edges, sorted(handoff))
        else:
            layout = {k: recorded.get(k) for k in ("order", "outputs", "history", "delays", "scheduler")}
        affine.verify(edges, sorted(handoff), layout)
        _check(not missing and not any(layout["delays"].values()),
               "scalar loop needs available reads at zero delay")
        order = layout["order"]
    else:
        _check(blocked is None, "unsupported fixed graph placement: "
               f"scheduled coordinate read before completion: {blocked}")
        if checked:
            return result
        layout = monthly_order(edges, sorted(handoff))
    carried = forward - handoff
    for owner, sites in edges.items():
        for dep, shift in sites:
            if shift != (0 if order.index(dep) < order.index(owner) else -1):
                carried.discard(dep)
    result.update(layout, dense=dense, carried=sorted(carried) if dense else [])
    return result
