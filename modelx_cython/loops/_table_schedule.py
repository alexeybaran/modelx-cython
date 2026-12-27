"""Check table load coordinates and bound the native demand call graph."""

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product

import islpy as isl

from ._ir import Expr, Guard, Stmt, Unsupported, _tree
from ._table_plan import _bindings


_COMPARE = {"==": "=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
_PURE_FOLD_OPS = {*_COMPARE, "+", "-", "*", "abs", "and", "or", "not"}


def _and(conditions):
    return " and ".join(f"({p})" for p in conditions) or "1=1"


def _or(conditions):
    return " or ".join(f"({p})" for p in conditions) or "1=0"


def _term(value):
    return (((), value),)


def _cases(*values):
    if all(value is not None for value in values):
        for parts in product(*values):
            yield tuple(p for piece, _ in parts for p in piece), tuple(text for _, text in parts)


def _symbolic_op(name, operands, dtype, comparisons=()):
    if any(v is None for v in operands):
        return None
    if name not in {*_COMPARE, "+", "-", "*", "//", "%", "min", "max", "abs", "not", "and", "or", "chain", "int"}:
        return None
    result = []
    for path, values in _cases(*operands):
        a, *rest = values
        if name == "chain" or name in _COMPARE:
            ops = comparisons if name == "chain" else (name,)
            text = _and([f"({lhs}) {_COMPARE[op]} ({rhs})" for op, lhs, rhs in zip(ops, values, rest)])
        elif name == "not":
            text = f"not ({a})"
        elif name in ("and", "or"):
            text = (_and if name == "and" else _or)(values)
        elif name == "int":
            text = a
        elif dtype not in ("i64", "pyint"):
            return None
        elif not rest and name == "-":
            text = f"-({a})"
        elif name == "*":
            if re.fullmatch(r"-?\d+", a):
                text = f"{a} * ({rest[0]})"
            elif re.fullmatch(r"-?\d+", rest[0]):
                text = f"({a}) * {rest[0]}"
            else:
                return None
        elif name in ("min", "max"):
            text = f"{name}({a}, {rest[0]})"
        elif name == "abs":
            text = f"max(({a}), -({a}))"
        elif name in ("//", "%"):
            if not rest[0].isdigit() or int(rest[0]) < 1:
                return None
            text = f"floor(({a})/{rest[0]})" if name == "//" else f"(({a}) mod {rest[0]})"
        else:
            text = f"(({a}) {name} ({rest[0]}))"
        result.append((path, text))
    return tuple(result)


@dataclass(frozen=True)
class _Path:
    conditions: tuple = ()
    loops: tuple = ()
    certain: bool = True

    def add(self, conditions):
        return _Path(self.conditions + conditions, self.loops, self.certain)

    def loop(self, variable, conditions):
        return _Path(self.conditions + conditions, self.loops + (variable,), self.certain)

    def branches(self, predicate):
        if predicate is None:
            path = _Path(self.conditions, self.loops, False)
            return (path,), (path,)
        yes = tuple(self.add(conds + (value,)) for conds, value in predicate)
        no = tuple(self.add(conds + (f"not ({value})",)) for conds, value in predicate)
        return yes, no


@dataclass(frozen=True)
class _Read:
    consumer: int
    producer: int
    coordinates: tuple
    path: _Path
    site: object
    thunk: bool = False
    recur: bool = False


class _Analysis:
    def __init__(self, report):
        self.report = report
        self.cells = report.cells
        self.thunks = {item.id: item for item in report.thunks.values()}
        self.reads = []
        self.widths = defaultdict(list)
        self.ranges = []
        self.parameters = {f"h{item.id}" for item in self.thunks.values()
                           if not item.axes and item.type in ("i64", "pyint")}
        self.parameters.update(f"p{item.id}" for item in report.inputs.values() if item.dtype == "i64")
        self.symbols = {name: cell.id for cell in self.cells.values() for name in (cell.site.cell,)
                        if not cell.site.key and not cell.axes and cell.type == "i64"}
        self.hosts = {item.path[0]: item.id for item in self.thunks.values()
                      if len(item.path) == 1 and not item.axes and item.type == "i64"}

    def fail(self, reason, site, key=()):
        raise Unsupported(reason, self.report.target, key, site)

    def expr(self, expr, params, locals_, active=(), record=None):
        value = self._expr(expr, params, locals_, active, record)
        if record is not None and expr.type == "i64":
            consumer, path = record
            self.widths[consumer, id(expr)].append((path, value))
        return value

    def _expr(self, expr, params, locals_, active, record):
        tag, args = expr.tag, expr.args
        if tag == "const":
            if expr.type == "bool":
                return _term("1=1" if args[0] else "1=0")
            return _term(str(args[0])) if expr.type == "i64" else None
        if tag == "param":
            return params[args[0]]
        if tag == "local":
            return locals_.get(args[0])
        if tag == "input":
            return _term(f"p{args[0]}") if expr.type == "i64" else None
        if tag == "lookup":
            ident, indices = args
            if record is not None:
                self.read(record, ident, (), expr.site, thunk=True)
            for index in indices:
                self.expr(index, params, locals_, active, record)
            return None
        if tag in ("hist", "host"):
            ident, indices = args
            keys = tuple(self.expr(index, params, locals_, active, record) for index in indices)
            if record is not None:
                self.read(record, ident, keys, expr.site, tag == "host")
            if tag == "host":
                return _term(f"h{ident}") if expr.type in ("i64", "pyint") and not keys else None
            return self.scalar(ident, keys, active)
        if tag == "select":
            test, yes, no = args
            test = self.expr(test, params, locals_, active, record)
            path = record[1] if record is not None else _Path()
            result = []
            for choice, choices in zip((yes, no), path.branches(test)):
                for sub in choices:
                    execute = None if record is None else (record[0], sub)
                    value = self.expr(choice, params, locals_, active, execute)
                    if value is None or test is None:
                        result = None
                    elif result is not None:
                        result.extend((sub.conditions + cond, text) for cond, text in value)
            return None if result is None else tuple(result)
        if tag == "format":
            for part in args[0]:
                if not isinstance(part, str):
                    self.expr(part, params, locals_, active, record)
            return None
        if tag == "op":
            name, *operands = args
            comparisons = operands.pop(0) if name == "chain" else ()
            values = []
            paths = (record[1],) if record is not None else (_Path(),)
            for operand in operands:
                if record is None:
                    value = self.expr(operand, params, locals_, active)
                else:
                    for path in paths:
                        self.expr(operand, params, locals_, active, (record[0], path))
                    value = self.expr(operand, params, locals_, active)
                values.append(value)
                if name in ("and", "or"):
                    paths = tuple(sub for path in paths for sub in path.branches(value)[name == "or"])
                elif name == "chain" and len(values) > 1:
                    predicate = _symbolic_op(comparisons[len(values) - 2], values[-2:], "bool")
                    paths = tuple(sub for path in paths for sub in path.branches(predicate)[0])
            if name == "int" and operands[0].type == "bool":
                return (None if values[0] is None else tuple(
                    (path + (condition,), value) for path, predicate in values[0]
                    for condition, value in ((predicate, "1"), (f"not ({predicate})", "0"))))
            return _symbolic_op(name, values, expr.type, comparisons)
        return None

    def scalar(self, ident, params, active=()):
        cell = self.cells[ident]
        if ident in active or cell.walk is not None or cell.type not in ("i64", "bool") or any(
                v is None for v in params):
            return None
        returned = []
        pending = self.block(cell.body, params, {}, _Path(), active + (ident,), returned=returned)
        if pending or any(result is None or not path.certain for path, result in returned):
            return None
        return tuple((path.conditions + conds, value) for path, result in returned for conds, value in result)

    def read(self, record, producer, values, site, thunk=False, recur=False):
        consumer, path = record
        if any(value is None for value in values):
            self.fail("unproven_report_load_key", site)
        for conditions, keys in _cases(*values):
            self.reads.append(_Read(consumer, producer, keys, path.add(conditions), site, thunk, recur))

    def block(self, body, params, locals_, path, active=(), *, consumer=None, returned=None, suspended=None):
        if not body:
            return ((locals_, path),)
        stmt, *tail = body
        tag, args = stmt.tag, stmt.args
        record = None if consumer is None else (consumer, path)

        def value(expr):
            return self.expr(expr, params, locals_, active, record)

        def block(part, env, branch):
            return self.block(part, params, env, branch, active, consumer=consumer,
                              returned=returned, suspended=suspended)

        if tag == "return":
            result = value(args[0])
            if returned is not None:
                returned.append((path, result))
            return ()
        if tag == "raise":
            value(args[1])
            return ()
        if tag == "recur":
            self.read(record, consumer, tuple(value(arg) for arg in args[0]), stmt.site, recur=True)
            suspended.append((locals_, path))
            return ()
        if tag == "if":
            yes, no = path.branches(value(args[0]))
            branches = tuple((env, after) for statements, paths in zip(args[1:], (yes, no))
                             for branch in paths for env, after in block(statements, locals_, branch))
            return tuple(next_ for env, after in branches for next_ in block(tail, env, after))
        if tag == "let":
            locals_ = {**locals_, args[0]: value(args[1])}
        elif tag == "checked_power":
            name, power, message = args
            result = value(power)
            error_path, = path.branches(None)[0]
            error_record = None if consumer is None else (consumer, error_path)
            self.expr(message, params, locals_, active, error_record)
            locals_ = {**locals_, name: result}
        elif tag == "eval":
            value(args[0])
        elif tag == "range":
            name, lo, hi, _, statements = args
            variable = f"j{len(path.loops)}"
            bounds = value(lo), value(hi)
            if None in bounds:
                self.fail("unproven_report_reduction_range", stmt.site)
            writes = {n.args[0] for n in _tree(statements) if isinstance(n, Stmt)
                      and n.tag in ("let", "checked_power", "range")}
            locals_ = {key: value for key, value in locals_.items() if key not in writes}
            for conditions, (start, stop) in _cases(*bounds):
                if consumer is not None:
                    self.ranges.append((consumer, path.add(conditions), start, stop, stmt.site))
                branch = path.loop(variable, conditions + (f"({start}) <= {variable} < ({stop})",))
                block(statements, {**locals_, name: _term(variable)}, branch)
        else:
            raise ValueError(f"unexpected table proof statement {tag!r}")
        return block(tail, locals_, path)

    def horizon(self, thunk):
        """Use explicit successful-return bounds from a public horizon validator."""
        fn = self.report.defs[thunk.path[0]]
        receiver = self.report.receiver
        local, conditions = {}, []
        binops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//"}
        cmp = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}

        def value(node):
            if isinstance(node, ast.Constant) and type(node.value) is int:
                return _term(str(node.value))
            if isinstance(node, ast.Name):
                return local.get(node.id)
            if isinstance(node, ast.Call) and not node.args and not node.keywords:
                attr = node.func
                if isinstance(attr, ast.Attribute) and isinstance(attr.value, ast.Name) and attr.value.id == receiver:
                    if attr.attr in self.symbols:
                        return self.scalar(self.symbols[attr.attr], ())
                    if attr.attr in self.hosts:
                        return _term(f"h{self.hosts[attr.attr]}")
            if isinstance(node, ast.BinOp) and type(node.op) in binops:
                return _symbolic_op(binops[type(node.op)], (value(node.left), value(node.right)), "i64")
            if isinstance(node, ast.Compare) and all(type(op) in cmp for op in node.ops):
                return _symbolic_op("chain", tuple(map(value, (node.left, *node.comparators))), "bool",
                                    tuple(cmp[type(op)] for op in node.ops))
            return None

        for i, stmt in enumerate(fn.body):
            if any(isinstance(n, ast.Return) for n in ast.walk(stmt)) and i != len(fn.body) - 1:
                return ()
            if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Raise):
                test = value(stmt.test)
                if test is not None:
                    conditions.append("not (" + _or([_and((*path, condition)) for path, condition in test]) + ")")
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                local[stmt.targets[0].id] = value(stmt.value)
            elif isinstance(stmt, ast.Return):
                result = value(stmt.value)
                if result is not None:
                    conditions.append(_or([_and((*path, f"h{thunk.id} = ({term})")) for path, term in result]))
            else:
                for name in _bindings(stmt):
                    local.pop(name, None)
        return tuple(conditions)

    def load_events(self):
        for cell, value in self.cells.items():
            params = tuple(_term(f"a{i}") for i in range(len(value.axes)))
            suspended = []
            self.block(value.body, params, {}, _Path(), consumer=cell, suspended=suspended)
            if value.walk is not None:
                for local, path in suspended:
                    self.block(value.walk.resume, params, {**local, value.walk.result: None}, path, consumer=cell)


def _temporal_axes(reads, outputs, fail):
    roles = {output.cell: 0 for output in outputs}
    before = None
    while before != roles:
        before = roles.copy()
        for read in reads:
            if read.thunk or read.consumer not in roles:
                continue
            source = rf"\ba{roles[read.consumer]}\b"
            for i, key in enumerate(read.coordinates):
                if re.search(source, key) and roles.setdefault(read.producer, i) != i:
                    fail("ambiguous_report_time_axis", read.site)
    return roles


class _Relations:
    def __init__(self, analysis, horizon, max_rows, roles):
        self.analysis, self.roles = analysis, roles
        conditions = analysis.horizon(horizon)
        self.context = (*conditions, f"h{horizon.id} <= {max_rows}")
        self.parameters = "[" + ", ".join(sorted(analysis.parameters)) + "] -> "
        self.length = f"h{horizon.id}"

    def set(self, ident, shape, thunk=False):
        axes = [f"a{i}" for i in range(len(shape))]
        bounds = [f"0 <= {var} < {n}" for var, n in zip(axes, shape)]
        if ident in self.roles and not thunk:
            bounds.append(f"{axes[self.roles[ident]]} < {self.length}")
        name = f"h{ident}" if thunk else f"c{ident}"
        return isl.Set(self.parameters + f"{{ {name}[{', '.join(axes)}] : {_and(self.context + tuple(bounds))} }}")

    def read(self, visit, condition=None, *, lag=False):
        count = len(self.analysis.cells[visit.consumer].axes)
        src = ", ".join(f"a{i}" for i in range(count))
        left = f"c{visit.consumer}[{src}]"
        name = f"h{visit.producer}" if visit.thunk else f"c{visit.producer}"
        dst = ", ".join(f"b{i}" for i in range(len(visit.coordinates)))
        right = f"{name}[{dst}]"
        terms = tuple(f"b{i} = ({key})" for i, key in enumerate(visit.coordinates))
        predicate = _and(self.context + visit.path.conditions + terms + (() if condition is None else (condition,)))
        quantified = list(visit.path.loops)
        if lag:
            t = self.roles[visit.consumer]
            u = self.roles[visit.producer]
            quantified.extend(f"b{i}" for i in range(len(visit.coordinates)))
            right = "[d]"
            predicate = f"({predicate}) and d = a{t} - b{u}"
        if quantified:
            predicate = f"exists ({', '.join(quantified)} : {predicate})"
        return isl.Map(self.parameters + f"{{ {left} -> {right} : {predicate} }}")


def _phase_order(ids, edges, fail, reason):
    needs = {i: set() for i in ids}
    for read in edges:
        needs[read.consumer].add(read.producer)
    phase = {}
    while needs:
        ready = tuple(i for i, parents in needs.items() if not parents)
        if not ready:
            first = next(read for read in edges if read.consumer in needs and read.producer in needs)
            fail(reason, first.site)
        for i in ready:
            phase[i] = len(phase)
        needs = {i: parents.difference(ready) for i, parents in needs.items() if i not in ready}
    return phase


def _first_column(reads, maps, domains, seed, roles):
    """Guaranteed publications in one successfully completed first-column row."""
    available = {i: domain.subtract(domain) for i, domain in domains.items()}
    available[seed] = domains[seed]
    for _ in domains:
        changed = False
        for edge, relation in zip(reads, maps):
            if edge.thunk or not edge.path.certain or edge.consumer not in roles or edge.producer not in roles:
                continue
            same_time = relation.equate(isl.dim_type.in_, roles[edge.consumer], isl.dim_type.out, roles[edge.producer])
            reached = same_time.intersect_domain(available[edge.consumer]).range()
            if not reached.is_subset(available[edge.producer]):
                available[edge.producer] = available[edge.producer].union(reached).coalesce()
                changed = True
        if not changed:
            break
    return available


def _minimum_offsets(active, lag, outputs, roles):
    offsets = {output.cell: 0 for output in outputs}
    for _ in roles:
        old = offsets.copy()
        for edge, _, _ in active:
            if edge in lag and edge.consumer in offsets:
                value = offsets[edge.consumer] + lag[edge]
                offsets[edge.producer] = min(offsets.get(edge.producer, value), value)
        if offsets == old:
            break
    return offsets


def _read_map(reads, consumer, producer, site, *, certain=False):
    result = None
    for read, relation in reads[consumer, producer, site]:
        if not certain or read.path.certain:
            result = relation if result is None else result.union(relation)
    return result


def _is_key(expression, tag, value):
    return expression.tag == tag and expression.args == (value,)


def _arithmetic_keys(keys):
    return all(node.tag in ("param", "const", "box", "narrow") or
               node.tag == "op" and node.args[0] in ("+", "-") for node in _tree(keys))


def _dense_walk(cell, cells, roles, domains, reads):
    walk = cell.walk
    if walk is None or cell.type != "f64" or len(cell.axes) != 2 or roles.get(cell.id) != 0:
        return None
    if walk.live or len(walk.resume) != 1 or walk.resume[0].tag != "return":
        return None
    product, = walk.resume[0].args
    if product.tag != "op" or product.type != "f64" or product.args[0] != "*" or len(product.args) != 3:
        return None
    _, previous, weight = product.args
    if not _is_key(previous, "local", walk.result) or weight.tag != "hist" or weight.type != "f64":
        return None
    weight_id, weight_keys = weight.args
    if len(cells[weight_id].axes) != 1 or not _arithmetic_keys(weight_keys):
        return None
    *prefix, recur = cell.body
    if recur.tag != "recur" or not _arithmetic_keys(recur.args[0]):
        return None
    # Reaching recur bypasses every early return. Its remaining work is a
    # fixed sequence of cached scalar reads and total comparisons.
    prefix_reads = []
    for branch in prefix:
        if branch.tag != "if" or branch.args[2] or not branch.args[1] or branch.args[1][-1].tag != "return":
            return None
        for node in _tree(branch.args[0]):
            if node.tag == "hist":
                _, keys = node.args
                if keys and (len(keys) != 1 or not _is_key(keys[0], "param", 0)):
                    return None
                prefix_reads.append(node)
            elif node.tag not in ("const", "param") and not (
                    node.tag == "op" and node.args[0] in (*_COMPARE, "and", "or", "not", "chain")):
                return None

    ident = cell.id
    recursive = _read_map(reads, ident, ident, recur.site)
    certain = _read_map(reads, ident, ident, recur.site, certain=True)
    if certain is None or not certain.is_equal(recursive):
        return None
    delta = recursive.deltas()
    shift = delta.plain_get_val_if_fixed(isl.dim_type.set, 1)
    if not shift.is_int() or not shift.is_neg():
        return None
    diagonal = isl.Set(f"{{ c{ident}[d, j] : d = -1 and j = {shift} }}")
    if not delta.is_subset(diagonal):
        return None
    recurrence = recursive.domain()
    later = isl.Map(f"{{ c{ident}[t, j] -> c{ident}[u, k] : u = t and k > j }}")
    if not later.intersect_domain(recurrence).range().intersect(domains[ident]).is_subset(recurrence):
        return None
    weights = _read_map(reads, ident, weight_id, weight.site)
    shifted = isl.Map(f"{{ c{ident}[t, j] -> c{weight_id}[k] : k = j + ({shift}) }}")
    if weights is None or not weights.is_equal(shifted.intersect_domain(recurrence)):
        return None
    for read in prefix_reads:
        relation = _read_map(reads, ident, read.args[0], read.site, certain=True)
        if relation is None or not recurrence.is_subset(relation.domain()):
            return None
    return Guard("dense_walk", (ident, weight_id, shift.to_python(), tuple(prefix_reads)), recur.site)


def _fold_weights(body, amount, iterator, cells):
    for expression in _tree(body):
        if not isinstance(expression, Expr) or expression.tag != "op" or expression.args[0] != "*":
            continue
        _, left, right = expression.args
        for value, weight in ((left, right), (right, left)):
            if not _is_key(value, "local", amount) or weight.tag != "hist" or weight.type != "f64":
                continue
            ident, keys = weight.args
            if len(cells[ident].axes) == len(keys) == 1 and _is_key(keys[0], "local", iterator):
                yield ident, weight.site


def _pure_fold_value(value, defined, weight):
    if value is weight:
        return True
    if value.type not in ("bool", "f64"):
        return False
    if value.tag == "const":
        return True
    if value.tag == "local":
        return value.args[0] in defined
    return (value.tag == "op" and value.args[0] in _PURE_FOLD_OPS
            and all(_pure_fold_value(arg, defined, weight) for arg in value.args[1:]))


def _pure_fold_updates(body, defined, weight):
    for stmt in body:
        if stmt.tag == "let":
            name, value = stmt.args
            if value.type != "f64" or not _pure_fold_value(value, defined, weight):
                return None
            defined = defined | {name}
        elif stmt.tag == "if":
            test, yes, no = stmt.args
            if not _pure_fold_value(test, defined, None):
                return None
            after_yes = _pure_fold_updates(yes, defined, weight)
            after_no = _pure_fold_updates(no, defined, weight)
            if after_yes is None or after_no is None:
                return None
            defined = after_yes & after_no
        else:
            return None
    return defined


def _shared_member(cell, index, weights):
    before = cell.body[:index]
    statement = cell.body[index]
    iterator, _, _, _, body = statement.args
    amount, _ = body[0].args
    updates = body[1:]
    if cell.walk is not None or len(weights) > 1:
        return None
    writes = {node.args[0] for node in _tree(updates) if isinstance(node, Stmt) and node.tag == "let"}
    if writes.intersection((iterator, amount)):
        return None
    state = []
    for stmt in reversed(before):
        if stmt.tag != "let" or stmt.args[1].type != "f64" or stmt.args[1].tag != "const":
            break
        if stmt.args[0] in writes and stmt.args[0] not in state:
            state.append(stmt.args[0])
    earlier = {node.args[0] for node in _tree(before) if isinstance(node, Stmt)
               and node.tag in ("let", "range", "checked_power")}
    if not state or writes.intersection(earlier).difference(state) or amount in earlier:
        return None
    uncopied = (writes | {iterator, amount}).difference(state)
    if any(node.args[0] in uncopied for node in _tree(cell.body[index + 1:])
           if isinstance(node, Expr) and node.tag == "local"):
        return None
    states = tuple(reversed(state))

    weight = test = None
    if weights:
        if len(updates) != 1 or updates[0].tag != "if":
            return None
        test, yes, no = updates[0].args
        if no or not yes or yes[0].tag != "let" or test.tag != "op" or test.args[0] != "!=":
            return None
        _, operand, zero = test.args
        if not _is_key(operand, "local", amount) or not _is_key(zero, "const", 0.0):
            return None
        weight_id, site = weights[0]
        reads = [node for node in _tree(yes[0].args[1]) if node.tag == "hist"]
        if len(reads) != 1 or reads[0].args[0] != weight_id or reads[0].site != site:
            return None
        weight = reads[0]
    if _pure_fold_updates(updates, {*states, amount}, weight) is None:
        return None
    return cell.id, statement.site, states, weight, test


def _shared_folds(builders, members):
    used = set()
    for consumer, site, walk_id, demand in builders:
        group, included = [], set()
        for target, access, member in members:
            if (target == walk_id and member[0] not in included and member[:2] not in used
                    and demand.is_equal(access)):
                group.append(member)
                included.add(member[0])
                used.add(member[:2])
        if group:
            yield Guard("shared_folds", (consumer, tuple(group)), site)


def _dense_folds(cells, roles, domains, active, lags, outputs, first):
    reads = defaultdict(list)
    for read, relation, _ in active:
        reads[read.consumer, read.producer, read.site].append((read, relation))
    cells = {cell.id: cell for cell in cells}
    walks = {cell.id: guard for cell in cells.values()
             if (guard := _dense_walk(cell, cells, roles, domains, reads)) is not None}
    # The first column completes all earlier rows before the current row
    # starts. Later columns run only after the entire first column completes.
    offsets = _minimum_offsets(active, lags, outputs[:1], roles)
    folds, used = [], {}
    builders, members = [], []
    for consumer, cell in cells.items():
        if roles.get(consumer) != 0 or len(cell.axes) != 1:
            continue
        for i, statement in enumerate(cell.body):
            if statement.tag != "range":
                continue
            iterator, _, _, step, body = statement.args
            if not _is_key(step, "const", 1) or not body or body[0].tag != "let":
                continue
            amount, read = body[0].args
            if read.tag != "hist" or read.args[0] not in walks:
                continue
            walk_id, (row, column) = read.args
            if not _is_key(row, "param", 0) or not _is_key(column, "local", iterator):
                continue
            relation = _read_map(reads, consumer, walk_id, read.site)
            if relation is None or not relation.range().is_subset(first[walk_id]):
                continue
            mode = "build" if offsets.get(consumer) == 0 else "ready"
            weights = tuple(_fold_weights(body[1:], amount, iterator, cells))
            folds.append(Guard("dense_fold", (consumer, walk_id, mode, read.site, weights), statement.site))
            used[walk_id] = walks[walk_id]
            exact = _read_map(reads, consumer, walk_id, read.site, certain=True)
            if exact is None or not exact.is_equal(relation):
                continue
            demand = exact.set_tuple_name(isl.dim_type.in_, "row")
            if mode == "build":
                if not any(node.args[0] in (amount, iterator) for node in _tree(body[1:])
                           if isinstance(node, Stmt) and node.tag in ("let", "range", "checked_power")):
                    builders.append((consumer, statement.site, walk_id, demand))
            elif (member := _shared_member(cell, i, weights)) is not None:
                members.append((walk_id, demand, member))
    return (*used.values(), *folds, *_shared_folds(builders, members))


def _outside(values):
    return _or([f"({value}) < {-2 ** 63} or ({value}) >= {2 ** 63}" for value in values])


class _Widths:
    """Choose storage only after evaluating source integers as mathematical integers."""

    def __init__(self, analysis, relations, domains, horizon):
        self.analysis, self.relations, self.domains = analysis, relations, domains
        self.horizon = horizon
        self.native = {}

    def possible(self, consumer, path, test):
        check = _Read(consumer, 0, (), path, None)
        return not self.relations.read(check, test).intersect_domain(self.domains[consumer]).is_empty()

    def fits(self, consumer, value):
        if value.tag == "param":
            return True
        if value.tag == "const":
            return -2 ** 63 <= value.args[0] < 2 ** 63
        key = consumer, id(value)
        if key not in self.native:
            facts = self.analysis.widths.get(key, ())
            self.native[key] = bool(facts) and all(terms is not None and all(
                not self.possible(consumer, path.add(conditions), _outside((term,)))
                for conditions, term in terms) for path, terms in facts)
        return self.native[key]

    def dtype(self, consumer, dtype, values):
        return "pyint" if dtype == "i64" and not all(self.fits(consumer, v) for v in values) else dtype

    @staticmethod
    def convert(value, dtype):
        if dtype == value.type:
            return value
        return Expr("box" if dtype == "pyint" else "narrow", dtype, (value,), value.site)

    def cell(self, cell, types, inputs, hosts):
        parts = (cell.body, cell.walk.resume if cell.walk else ())
        assigns = defaultdict(list)
        for node in _tree(parts):
            if isinstance(node, Stmt) and node.tag in ("let", "checked_power"):
                name, value = node.args[:2]
                assigns[name].append(value)
        for name, values in assigns.items():
            if len({v.type for v in values}) != 1:
                self.analysis.fail("inconsistent_report_local", cell.site)
        locals_ = {name: self.dtype(cell.id, values[0].type, values) for name, values in assigns.items()}
        dtype = types[cell.id]

        def rewrite(node):
            if isinstance(node, tuple):
                return tuple(map(rewrite, node))
            if not isinstance(node, (Expr, Stmt)):
                return node
            tag = node.tag
            args = rewrite(node.args)
            if isinstance(node, Stmt):
                if tag == "let":
                    args = args[0], self.convert(args[1], locals_[args[0]])
                elif tag == "return":
                    args = (self.convert(args[0], dtype),)
                elif tag == "recur":
                    args = (tuple(self.convert(key, "i64") for key in args[0]),)
                elif tag == "range" and locals_.get(args[0], "i64") != "i64":
                    self.analysis.fail("inconsistent_report_local", node.site)
                return replace(node, args=args)
            typ = node.type
            if tag in ("hist", "host"):
                ident, keys = args
                typ = (types if tag == "hist" else hosts)[ident]
                args = ident, tuple(self.convert(key, "i64") for key in keys)
            elif tag == "local":
                typ = locals_.get(args[0], typ)
            elif tag == "input":
                typ = inputs[args[0]]
            elif tag == "const" and typ == "i64":
                typ = self.dtype(cell.id, typ, (node,))
            elif tag == "select" and typ == "i64":
                typ = self.dtype(cell.id, typ, (node,))
                test, yes, no = args
                args = test, self.convert(yes, typ), self.convert(no, typ)
            elif tag == "op":
                name, *operands = args
                if name == "**" and operands[-1].type == "pyint":
                    self.analysis.fail("unproved_report_power_exponent", node.site)
                if typ == "i64" and (any(v.type == "pyint" for v in operands) or not self.fits(cell.id, node)
                                     or name == "%" or name == "//" and not (
                                         operands[1].tag == "const" and operands[1].args[0] > 0)):
                    typ = "pyint"
            value = replace(node, type=typ, args=args)
            return self.convert(value, "i64") if typ == "pyint" and self.fits(cell.id, node) else value

        body, resume = rewrite(parts)
        walk = cell.walk
        if walk is not None:
            if dtype == "pyint" or any(locals_.get(name, typ) == "pyint" for name, typ in walk.live):
                self.analysis.fail("unproved_report_walk_integer", cell.site)
            walk = replace(walk, resume=resume)
        return replace(cell, type=dtype, body=body, walk=walk)

    def materialize(self, outputs):
        analysis = self.analysis
        for consumer, path, start, stop, site in analysis.ranges:
            if self.possible(consumer, path, f"({start}) < ({stop}) and ({_outside((start, stop))})"):
                analysis.fail("unproved_report_range_width", site)
        types = {c.id: self.dtype(c.id, c.type, [n.args[0] for n in _tree(
            c.body, c.walk.resume if c.walk else ()) if isinstance(n, Stmt) and n.tag == "return"])
                 for c in analysis.cells.values()}
        for output in outputs:
            if types[output.cell] == "pyint":
                analysis.fail("unproved_report_integer_output", analysis.cells[output.cell].site)
        inputs = {i.id: "pyint" if i.dtype == "i64" else i.dtype for i in analysis.report.inputs.values()}
        hosts = {t.id: "pyint" if t.type == "i64" and t.id != self.horizon else t.type
                 for t in analysis.thunks.values()}
        return (
            tuple(self.cell(c, types, inputs, hosts) for c in analysis.cells.values()),
            tuple(replace(i, dtype=inputs[i.id]) for i in analysis.report.inputs.values()),
            tuple(replace(t, type=hosts[t.id]) for t in analysis.thunks.values()),
        )


def verify(report, control, outputs):
    analysis = _Analysis(report)
    length, horizon = control[0].args
    if control[0].tag != "let" or horizon.tag != "host" or len(control) != len(outputs) + 1:
        analysis.fail("unexpected_report_control", outputs[0].read.site)
    for column, (statement, output) in enumerate(zip(control[1:], outputs)):
        variable, start, stop, step, body = statement.args
        if (statement.tag != "range" or start.tag != "const" or start.args != (0,)
                or stop.tag != "local" or stop.args != (length,) or step.tag != "const" or step.args != (1,)
                or len(body) != 1 or body[0].tag != "emit"):
            analysis.fail("unexpected_report_control", statement.site)
        index, row, read = body[0].args
        if (index != column or row.tag != "local" or row.args != (variable,) or read != output.read
                or read.args[0] != output.cell or len(read.args[1]) != 1
                or read.args[1][0].tag != "local" or read.args[1][0].args != (variable,)):
            analysis.fail("unexpected_report_coordinates", statement.site)
    analysis.load_events()
    horizon_id = horizon.args[0]
    roles = _temporal_axes(analysis.reads, outputs, analysis.fail)
    relations = _Relations(analysis, analysis.thunks[horizon_id], outputs[0].shape[0], roles)
    declared = {i: relations.set(i, cell.storage.shape) for i, cell in analysis.cells.items()}
    mapped = [relations.read(read).intersect_domain(declared[read.consumer]) for read in analysis.reads]
    first = _first_column(analysis.reads, mapped, declared, outputs[0].cell, roles)
    # The first column can establish a tighter invariant for a full multi-axis
    # history. Prove that all other readers, including the recurrence itself,
    # preserve the invariant before using it as a consumer bound.
    domains = declared.copy()
    for i, cell in analysis.cells.items():
        if len(cell.axes) > 1 and not first[i].is_empty():
            domains[i] = first[i].intersect(declared[i])
    for read, relation in zip(analysis.reads, mapped):
        if not read.thunk and not domains[read.producer].is_equal(declared[read.producer]):
            if not relation.intersect_domain(domains[read.consumer]).range().is_subset(domains[read.producer]):
                analysis.fail("unproven_report_history_band", read.site)
    lags, active, same_tick = {}, [], []
    for read, relation in zip(analysis.reads, mapped):
        allowed = relation.intersect_domain(domains[read.consumer])
        if allowed.is_empty():
            continue
        producer = (relations.set(read.producer, analysis.thunks[read.producer].shape, thunk=True)
                    if read.thunk else domains[read.producer])
        outside = allowed.range().subtract(producer)
        if not outside.is_empty():
            raise Unsupported("report_load_outside_bounds", report.target, read.site.key, read.site)
        if read.thunk:
            continue
        timed = read.consumer in roles and read.producer in roles
        if timed:
            lag = relations.read(read, lag=True).intersect_domain(domains[read.consumer]).range()
            zero = not lag.intersect(isl.Set("{ [d] : d = 0 }")).is_empty()
            negative = not lag.intersect(isl.Set("{ [d] : d < 0 }")).is_empty()
            if negative or read.recur and zero:
                analysis.fail("nonmonotone_report_dependency", read.site)
            if zero:
                same_tick.append(read)
            lags[read] = 0 if zero else 1
        elif read.recur:
            analysis.fail("unproved_report_walk_axis", read.site)
        elif read.consumer not in roles and read.producer in roles:
            analysis.fail("untimed_report_depends_on_clock", read.site)
        elif read.consumer not in roles:
            same_tick.append(read)
        active.append((read, allowed, timed))
    phases = _phase_order(analysis.cells, same_tick, analysis.fail, "cyclic_report_phase")
    schedule = isl.UnionMap("{ }")
    for ident, cell in analysis.cells.items():
        keys = ", ".join(f"a{i}" for i in range(len(cell.axes)))
        time = f"a{roles[ident]}" if ident in roles else "-1"
        time_map = isl.Map(relations.parameters + f"{{ c{ident}[{keys}] -> [{time}, {phases[ident]}] }}")
        schedule = schedule.union(time_map.intersect_domain(domains[ident]).to_union_map())
    if not schedule.is_single_valued():
        analysis.fail("ambiguous_report_schedule", outputs[0].read.site)
    clock = schedule.range().universe()
    order = clock.lex_lt_union_set(clock).reverse()
    offsets = _minimum_offsets(active, lags, outputs, roles)
    certified = {}
    for read, relation, timed in active:
        ordered = relation.to_union_map().apply_domain(schedule).apply_range(schedule)
        if not ordered.is_subset(order):
            analysis.fail("unordered_report_dependency", read.site)
        if read.recur:
            continue
        key = read.consumer, read.producer, read.site
        warm = (timed and read.consumer in offsets and offsets[read.consumer] + lags[read] > 0
                and relation.range().is_subset(first[read.producer]))
        certified[key] = certified.get(key, True) and warm
    cold = [read for read, _, _ in active if not read.recur
            and not certified.get((read.consumer, read.producer, read.site), False)]
    _phase_order(analysis.cells, cold, analysis.fail, "unproved_report_call_depth")
    guards = tuple(Guard("warm_read", (consumer, producer), site)
                   for (consumer, producer, site), warm in certified.items() if warm)
    cells, inputs, thunks = _Widths(analysis, relations, domains, horizon_id).materialize(outputs)
    guards += _dense_folds(cells, roles, domains, active, lags, outputs, first)
    return guards, cells, inputs, thunks
