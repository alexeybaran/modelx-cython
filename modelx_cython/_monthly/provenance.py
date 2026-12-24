# SPDX-License-Identifier: LGPL-3.0-only
"""Track scalar dispatch from data through specialized expressions and calls."""

import ast

from .._formula_semantics import analyze_flow, assigned_names
from .._numeric import check_rounding_input, scalar_origin


def scalar_dispatch(model, instances):
    """Return the Data inputs whose Python scalar kind must survive binding.

    A value can flow through several specialized calls, including recursive
    ones. Use the finite ISL relation for that reachability. Within one Cell,
    assignments replace the preceding local value and branches join sources.
    Conditions and array coordinates never supply the selected scalar.
    """
    from modelx_cython._isl import FiniteRelation

    pairs = []
    sites = {}

    alternatives = {}
    choice = ("choice",)

    def connect(sources, dest):
        # A return or argument supplied from different paths can have
        # different owners, even when the inferred numerical type agrees.
        if alternatives.setdefault(dest, sources) != sources:
            pairs.append((choice, dest))
        pairs.extend((source, dest) for source in sources)

    def select(*sources):
        values = set().union(*sources)
        if any(s != values for s in sources):
            # Different NumPy arrays can supply the same scalar kind.
            # Keep a literal or an unresolved helper as an alternative.
            if all(any(k[0] == "data" and model.data[k[1]].get("scalar_origin") == "numpy"
                       for k in s) for s in sources):
                return values
            values.add(choice)
        return values

    def origins(node, env):
        if isinstance(node, ast.Name):
            return env.get(node.id, set())
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "data":
            return {("data", node.attr)}
        if isinstance(node, ast.Subscript):
            origins(node.slice, env)
            return origins(node.value, env)
        if isinstance(node, ast.IfExp):
            origins(node.test, env)
            return select(origins(node.body, env), origins(node.orelse, env))
        if isinstance(node, ast.BoolOp):
            return select(*(origins(value, env) for value in node.values))
        if isinstance(node, ast.Compare):
            # A chain returns the first false comparison or the last one.
            # Only its two operands supply that result's scalar owner.
            operands = [origins(arg, env) for arg in (node.left, *node.comparators)]
            return select(*(a | b for a, b in zip(operands, operands[1:])))
        if isinstance(node, ast.BinOp):
            values = origins(node.left, env) | origins(node.right, env)
            node._scalar_sources = values
            return values
        if isinstance(node, ast.Call):
            args = [origins(a, env) for a in node.args]
            if isinstance(node.func, ast.Attribute):
                return origins(node.func, env)
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name == "round":
                    node._scalar_sources = args[0]
                    if len(args) == 2:
                        site = ("round", inst.key, node.lineno, node.col_offset)
                        sites[site] = f"{inst.name}:{node.lineno}"
                        connect(args[0], site)
                    return set()
                if hasattr(node, "_inst"):
                    callee = instances[node._inst]
                    for param, actual in zip(callee.cell.params, args):
                        connect(actual, ("param", callee.key, param))
                    return {("return", callee.key)}
                if name in ("min", "max"):
                    return select(*args)
                if name == "abs":
                    node._scalar_sources = args[0]
                    return args[0]
                if name in ("float", "int", "bool", "range") or name.startswith("_mx_math_"):
                    return set()
            return set().union(*args)
        values = set().union(*(origins(child, env) for child in ast.iter_child_nodes(node)))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return set()
            node._scalar_sources = values
        return values

    def record_return(stmt, env):
        connect(origins(stmt.value, env), ("return", inst.key))

    def loop_head(stmt, env):
        slots = {name: ("loop", inst.key, stmt, name) for name in assigned_names(stmt) if name in env}
        for name, slot in slots.items():
            connect(env[name], slot)

        def feedback(back):
            for name, slot in slots.items():
                if back[name] != {slot}:
                    connect(back[name], slot)

        return {**env, **{name: {slot} for name, slot in slots.items()}}, feedback

    for inst in instances.values():
        env = {p: {("param", inst.key, p)} for p in inst.cell.params}
        analyze_flow(inst.fdef.body, env, origins, select, record_return, set(), loop_head=loop_head)
    relation = None

    def upstream_of(seeds):
        nonlocal relation
        if not seeds:
            return set()
        if relation is None:
            # A helper returning a Python literal still has a result symbol
            # even when there are no incoming data edges for that result.
            keys = [choice, *sites, *alternatives, *(("data", name) for name in model.data),
                    *(("param", i.key, p) for i in instances.values() for p in i.cell.params),
                    *(key for pair in pairs for key in pair)]
            relation = FiniteRelation(keys, pairs)
        return relation.reachable(seeds, reverse=True)

    upstream = upstream_of(sites)
    required = {key[1] for key in upstream if key[0] == "data"}
    for name in sorted(required):
        if model.data[name].get("scalar_origin") != "python":
            affected = relation.reachable([("data", name)])
            site = next(label for key, label in sites.items() if key in affected)
            raise ValueError(f"{site}: round(value, digits) may receive a NumPy scalar from data.{name}. "
                             "Use float(value) explicitly if Python rounding is intended")

    def numpy_boolean(expr, name):
        if hasattr(expr, "_numpy_boolean"):
            return expr._numpy_boolean
        if not hasattr(expr, "_scalar_sources"):
            raise ValueError(f"{name}:{expr.lineno}: unresolved Boolean arithmetic")
        sources = upstream_of(expr._scalar_sources)
        kinds = {key[1]: model.data[key[1]].get("scalar_origin") for key in sources if key[0] == "data"}
        numpy_result = "numpy" in kinds.values()
        if ((numpy_result and choice in sources)
                or set(kinds.values()) - {"numpy", "python"}):
            raise ValueError(f"{name}:{expr.lineno}: ambiguous scalar origin in Boolean arithmetic. "
                             "Use int(value) to count events explicitly")
        if numpy_result and isinstance(expr, ast.BinOp) and not isinstance(expr.op, (ast.Add, ast.Mult)):
            raise ValueError(f"{name}:{expr.lineno}: unsupported NumPy Boolean operation")
        model.boolean_inputs.update(kinds)
        expr._numpy_boolean = numpy_result
        return numpy_result

    model.boolean_inputs = {}
    model.rounding_inputs = required
    model.numpy_boolean = numpy_boolean
