"""Static audit of generated Cython SEC projections, independent of the planner.

Run python audit.py --output WORK [NAME ...] > audit.json after building.
A completed audit may find residual recursion in the original implementation.
--strict-original makes that finding an exit failure as well.
Only code in the generated native modules is audited. The Python export, data
binding and external runtime helpers are outside the cycle proof.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import networkx as nx
from Cython.Compiler import ExprNodes, Nodes
from Cython.Compiler.TreeFragment import parse_from_strings


LEAVES = frozenset("""
    range min max abs fabs expm1 log1p erf exp log sqrt memset memcpy
    ix_ f2i max_i min_i max_d min_d pow_d_ ipow_i_ abs_i divc_d_
    floordiv_d_ floordiv_i_ mod_d_ mod_i_ round_n_ round_i_
""".split())
SCANS = frozenset(("WP_UK_SEC", "ULB_UK_SEC"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def walk(root):
    """Traverse the Cython AST including call arguments and all branches."""
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
        elif node is not None:
            yield node
            stack.extend(getattr(node, k, None) for k in getattr(node, "child_attrs", ()))


def calls(body):
    for node in walk(body):
        if isinstance(node, ExprNodes.CallNode):
            fn = node.function
            yield fn.name if isinstance(fn, ExprNodes.NameNode) else "<indirect>", node.pos[1]


def loops(body):
    types = (Nodes.ForInStatNode, Nodes.ForFromStatNode, Nodes.WhileStatNode)
    return sorted((n for n in walk(body) if isinstance(n, types)), key=lambda n: n.pos[1])


def kernel(path, scan=False, include_edges=False, plan_phases=None):
    raw = path.read_bytes()
    tree = parse_from_strings(path.name, raw.decode())
    functions, aliases, methods = {}, {}, {}
    for node in tree.body.stats:
        if isinstance(node, Nodes.CFuncDefNode):
            key = node.declarator.base.name
            require(key not in functions, f"duplicate native function {key}")
            functions[key] = node.body
        elif isinstance(node, Nodes.CVarDefNode):
            for decl in node.declarators:
                if isinstance(getattr(decl, "default", None), ExprNodes.NameNode):
                    aliases[decl.name] = decl.default.name
        elif isinstance(node, Nodes.CClassDefNode) and node.class_name == "PreparedLoop":
            for method in node.body.stats:
                if isinstance(method, Nodes.DefNode):
                    methods[method.name] = method.body
    # Map top-level native calls, including function pointers such as run_projection.
    graph = nx.DiGraph()
    graph.add_nodes_from(functions)
    leaves, problems = set(), []
    for caller, body in functions.items():
        for name, line in calls(body):
            target = aliases.get(name, name)
            if target in functions:
                if not graph.has_edge(caller, target):
                    graph.add_edge(caller, target, lines=[])
                graph[caller][target]["lines"].append(line)
            elif target in LEAVES:
                leaves.add(target)
            else:
                problems.append(f"unresolved call from {caller} to {name} at {line}")
    # Follow the benchmark wrappers. The scan's first_at_or_below enters via
    # initialize and interior rather than via the report's project function.
    wrappers = ("first_at_or_below",) if scan else ("totals", "shipped")
    entries = {}
    roots = set()
    for label in wrappers:
        require(label in methods, f"missing PreparedLoop.{label}")
        entries[label] = [dict(name=name, target=aliases.get(name, name), line=line)
                          for name, line in calls(methods[label]) if aliases.get(name, name) in functions]
        targets = {call["target"] for call in entries[label]}
        roots.update(targets)
        expected = {"initialize", "interior"} if scan else {"project"}
        require(expected <= targets, f"{label} does not call {sorted(expected)}")
    top = methods["first_at_or_below"] if scan else functions["project"]
    phases = {name for name in functions if name.startswith("phase_")}
    require(phases, "missing native phase functions")
    if plan_phases is not None:
        require(phases == plan_phases, f"generated phases differ from plan: {sorted(phases ^ plan_phases)}")
    # Require a syntactic path from a time-loop body to each phase, even for
    # reports with several loops that cover different parts of the horizon.
    covered = set()
    projection_loops = []
    for node in loops(top):
        targets = {aliases.get(name, name) for name, line in calls(node.body)}
        in_loop = set().union(*({n} | nx.descendants(graph, n) for n in targets if n in functions))
        covered.update(in_loop & phases)
        projection_loops.append(dict(line=node.pos[1], kind=type(node).__name__,
                                     variable=getattr(getattr(node, "target", None), "name", None),
                                     reachable_phases=len(in_loop & phases)))
    require(projection_loops, "no loop in projection entry point")
    require(covered == phases, f"phases outside the projection loops: {sorted(phases - covered)}")
    reached = set().union(*({n} | nx.descendants(graph, n) for n in roots))
    cycles = []
    for group in sorted(map(sorted, nx.strongly_connected_components(graph))):
        if len(group) > 1 or graph.has_edge(group[0], group[0]):
            example = nx.find_cycle(graph.subgraph(group))
            start = example[0][0]
            paths = [nx.shortest_path(graph, n, start) for n in sorted(roots)
                     if nx.has_path(graph, n, start)]
            cycles.append(dict(functions=group, reachable=bool(paths),
                               path=min(paths, key=len) if paths else None,
                               example=[dict(caller=a, callee=b, lines=sorted(graph[a][b]["lines"]))
                                        for a,b in example]))
    status = ("UNRESOLVED" if problems else "CYCLIC" if any(c["reachable"] for c in cycles)
              else "UNREACHABLE_CYCLE" if cycles else "ACYCLIC")
    result = dict(file=path.name, sha256=sha256(raw).hexdigest(), status=status, entries=entries,
                  projection_loops=projection_loops, phases_in_loops=len(covered), native_functions=len(graph),
                  reachable_functions=len(reached), unreachable=sorted(set(graph)-reached),
                  reachable_edges=graph.subgraph(reached).number_of_edges(),
                  reachable_pure=sum(n.startswith("call_pure_") for n in reached),
                  reachable_keyed=sum(n.startswith("call_keyed_") for n in reached),
                  external_leaves=sorted(leaves), recursive_components=cycles, issues=problems)
    if include_edges:
        result["edges"] = [dict(caller=a, callee=b, lines=sorted(graph[a][b]["lines"]))
                           for a,b in sorted(graph.edges)]
    return result


def nodes(value):
    if isinstance(value, dict):
        yield value
        value = value.values()
    elif not isinstance(value, list):
        return
    for item in value:
        yield from nodes(item)


def offset(node):
    """Recognize a simple integer month plus a constant independently."""
    op = node.get("op")
    if op == "month":
        return (1, 0)
    if op == "const" and type(node["value"]) is int:
        return (0, node["value"])
    if op in ("add", "sub"):
        a, b = offset(node["a"]), offset(node["b"])
        if a is not None and b is not None:
            sign = 1 if op == "add" else -1
            return a[0] + sign*b[0], a[1] + sign*b[1]
    return None


def windows(plan):
    """Recompute schedule distances and verify direct reads on ISL plans.

    This verifies the declared intervals. Only simple direct expressions are
    re-derived. It does not infer arbitrary subscripts or prove guards at the
    report endpoints.
    """
    require(plan.get("scheduler") == "isl", "ISL schedule marker missing")
    month = plan["month"]
    cells = month["cells"]
    index = {cell["name"]: i for i, cell in enumerate(cells)}
    require(cells and len(index) == len(cells), "empty plan or duplicate phase")
    for cell in cells:
        name, delay = cell["name"], cell["delay"]
        require(type(delay) is int and 0 <= delay <= month["max_delay"], f"{name} delay")
        if "ring_size" in cell or "ring_depth" in cell:
            size, depth = cell["ring_size"], cell["ring_depth"]
            require(type(size) is int and type(depth) is int and 0 <= depth < size
                    and size & (size - 1) == 0, f"{name} history allocation")
    intervals = same_tick = oldest = direct = derived = 0
    for i, cell in enumerate(cells):
        name, reads = cell["name"], cell["reads"]
        for source, lo, hi in reads:
            tag = f"{source} -> {name}"
            require(source in index and type(lo) is int and type(hi) is int and lo <= hi,
                    f"{tag} invalid interval")
            j = index[source]
            producer = cells[j]
            delta = cell["delay"] - producer["delay"]
            age_min, age_max = delta-hi, delta-lo
            require(age_min >= 0, f"{tag} would read a future tick")
            require(age_min > 0 or j < i, f"{tag} invalid same-tick order")
            require(age_max <= producer.get("ring_depth", 0), f"{tag} insufficient history")
            intervals += 1
            same_tick += age_min == 0
            oldest = max(oldest, age_max)
        for stmt in nodes(cell["stmts"]):
            if stmt.get("op") not in ("cur", "hist"):
                continue
            direct += 1
            source = stmt["name"]
            tag = f"{source} -> {name}"
            choices = [(lo, hi) for s, lo, hi in reads if s == source]
            require(choices, f"{tag} undeclared formula read")
            producer = cells[index[source]]
            delta = cell["delay"] - producer["delay"]
            if stmt["op"] == "cur":
                require(any(lo <= delta <= hi for lo, hi in choices), f"{tag} current value missing")
                derived += 1
            else:
                require("ring_size" in producer and stmt["shift"] == delta, f"{tag} history reference")
                linear = offset(stmt["t"])
                if linear is not None and linear[0] == 1:
                    require(any(lo <= linear[1] <= hi for lo, hi in choices), f"{tag} history offset")
                    derived += 1
    return dict(intervals=intervals, same_tick_intervals=same_tick, direct_read_sites=direct,
                direct_offsets_checked=derived, max_read_age=oldest, status="PASS")


def benchmark_check(root, product, route, plan):
    """Verify report shape and detect exact replays against the pinned manifests."""
    case = json.loads((root/"products.json").read_bytes())[product]
    contract = case["planner"]
    require(plan["inputs"]["T"] == contract["months"], "different report horizon")
    require([q["name"] for q in plan["quantities"]] == list(contract["quantities"]),
            "different report columns")
    archive = root/"plans"/(product+".json.gz")
    evidence = dict(recorded_plan=archive.exists())
    if archive.exists():
        data = archive.read_bytes()
        original = json.loads(gzip.decompress(data))
        equal = original["plan"] == plan
        evidence.update(snapshot_sha256=sha256(data).hexdigest(), replay=equal)
        require(equal == (route == "loop"), "unexpected recorded plan match or mismatch")
        model = root.parents[1]/"lifelib/libraries"/case["product"]/product
        for rel, digest in original["source_sha256"].items():
            require(sha256((model/rel).read_bytes()).hexdigest() == digest,
                    f"recorded schedule source mismatch at {rel}")
    return evidence


def check(product, route, include_edges, benchmark=None):
    d = product/route/(product.name+"_nomx_cy")
    p = (d/"_mx_prepared_plan.json").read_bytes()
    plan = json.loads(p)
    mode = plan.get("mode","fixed")
    result = dict(mode=mode, scheduler=plan.get("scheduler"), plan_sha256=sha256(p).hexdigest(),
                  quantities=[q["name"] for q in plan["quantities"]])
    require(mode == "fixed", f"not a fixed schedule ({mode})")
    cells = plan["month"]["cells"]
    require(cells, "fixed report has no phases")
    result.update(phases=len(cells), dense_phases=sum("dense" in c for c in cells),
                  max_delay=plan["month"]["max_delay"], rings=sum("ring_depth" in c for c in cells),
                  lowered_prefixes=plan.get("isl_prefixes", []))
    root = d/"_mx_prepared_loop.pyx"
    result["report"] = kernel(root, include_edges=include_edges,
                              plan_phases={"phase_"+cell["name"] for cell in cells})
    scan = d/"_mx_prepared_scan.pyx"
    require(scan.exists() or product.name not in SCANS, f"expected auxiliary scan for {product.name}")
    if scan.exists():
        result["scan"] = kernel(scan, scan=True, include_edges=include_edges)
    if route == "isl":
        result["reads"] = windows(plan)
        result["isl_clock"] = any((x["variable"] or "").startswith("_mx_loop_")
                                  for x in result["report"]["projection_loops"])
        require(result["isl_clock"], "expected an ISL loop iterator in project()")
    if benchmark:
        result["contract"] = benchmark_check(benchmark, product.name, route, plan)
    statuses = {result[k]["status"] for k in ("report", "scan") if k in result}
    result["status"] = next(s for s in ("UNRESOLVED","CYCLIC","UNREACHABLE_CYCLE","ACYCLIC") if s in statuses)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="root containing the product build directories")
    parser.add_argument("--benchmark", type=Path, help="optional lifelib benchmarks/sec directory with products.json and plans")
    parser.add_argument("--strict-original", action="store_true", help="fail for cycles in original routes too")
    parser.add_argument("--edges", action="store_true", help="include all native edges and line numbers")
    parser.add_argument("products", nargs="*")
    args = parser.parse_args()
    if args.benchmark:
        args.benchmark = args.benchmark.resolve()
        expected = json.loads((args.benchmark/"products.json").read_bytes())
    else:
        expected = [p.name for p in args.output.glob("*_SEC") if p.is_dir()]
    names = sorted(args.products or expected)
    if not names:
        parser.error("no products to check")
    products = {}
    failed = False
    for name in names:
        routes = products[name] = {}
        for route in ("loop","isl"):
            try:
                row = check(args.output/name, route, args.edges, args.benchmark)
            except Exception as exc:
                row = {"status":"ERROR","error":f"{type(exc).__name__}: {exc}".replace(str(args.output), "WORK")}
            routes[route] = row
            if row["status"] != "ACYCLIC":
                if route == "isl" or args.strict_original or row["status"] not in ("CYCLIC","UNREACHABLE_CYCLE"):
                    failed = True
        if "quantities" in routes["loop"] and "quantities" in routes["isl"]:
            if routes["loop"]["quantities"] != routes["isl"]["quantities"]:
                failed = True
                routes["mismatch"] = "different report columns"
    summary = {}
    for route in ("loop","isl"):
        checks = {m:r[route] for m,r in products.items()}
        summary[route] = dict(
            products=len(checks), acyclic=sum(v["status"]=="ACYCLIC" for v in checks.values()),
            cyclic=[m for m,v in checks.items() if v["status"]=="CYCLIC"],
            unreachable_cycles=[m for m,v in checks.items() if v["status"]=="UNREACHABLE_CYCLE"],
            errors=[m for m,v in checks.items() if v["status"] in ("UNRESOLVED","ERROR")],
            scans=sum("scan" in v for v in checks.values()),
            scan_phases=sum(v.get("scan", {}).get("phases_in_loops", 0) for v in checks.values()),
            exact_replays=[m for m,v in checks.items() if v.get("contract",{}).get("replay")],
            phases=sum(v.get("phases",0) for v in checks.values()),
            read_intervals=sum(v.get("reads",{}).get("intervals",0) for v in checks.values())
                           if route=="isl" else None)
        if route == "isl":
            reads = [v["reads"] for v in checks.values() if "reads" in v]
            for key in ("same_tick_intervals", "direct_read_sites", "direct_offsets_checked"):
                summary[route][key] = sum(r[key] for r in reads)
            summary[route]["max_read_age"] = max((r["max_read_age"] for r in reads), default=None)
    print(json.dumps(dict(summary=summary, products=products), indent=2))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
