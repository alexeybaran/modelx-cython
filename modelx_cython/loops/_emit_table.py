"""Pure Cython emission for an ordered report and its memo demands."""

from dataclasses import dataclass
from math import prod

from ._emit import _Body, _CY, _Emitter, _TYPES, _call, _local, _pointer, _tuple
from ._ir import Expr, Stmt, Unsupported, _tree

_CTX, _WORK = "_mx_h_ctx", "_mx_h_Work"
_VALUE, _KEYS, _SLOT = "_mx_h_value", "_mx_h_keys", "_mx_h_slot"
_INT, _BOOL = _TYPES["i64"], _TYPES["bool"]
_FLAG = f"{_CY}.uchar"
_NUMPY = {"bool": "bool_", "i64": "int64", "f64": "float64"}
_PYTHON = {"bool": "bool", "i64": "int", "f64": "float"}
_ARRAY_RANK = {"array1": 1, "array2": 2}
_REPORT_TYPES = dict(_TYPES, pyint="object")
_INTEGER = {"i64", "pyint"}
_OBJECT_BINARY = {"+", "-", "*", "/", "//", "%", "==", "!=", "<", "<=", ">", ">="}
_POWER = f"""\
_mx_h_python_pow = float.__pow__

@{_CY}.cfunc
@{_CY}.inline
def _mx_h_power(base: {_CY}.double, exponent: {_CY}.double, checked: {_BOOL}) -> {_CY}.double:
    result: {_CY}.double
    if checked or (base > 0.0 and _mx_h_isfinite(base) and _mx_h_isfinite(exponent)):
        result = _mx_h_pow(base, exponent)
        if _mx_h_isfinite(result):
            if checked or result >= _mx_h_dbl_min:
                return result
        elif checked and _mx_h_isfinite(base):
            raise _mx_h_python_pow(base, exponent)
    return _mx_h_python_pow(base, exponent)
"""


@dataclass(frozen=True)
class _Memo:
    dtype: str
    shape: tuple
    bounds: tuple
    value_offset: int
    flag_offset: int
    predicate: object = None


@dataclass(frozen=True)
class _DirectRead:
    slot: str
    ready: str = "False"
    build: object = None
    build_ready: bool = False


@dataclass(frozen=True)
class _DenseBuild:
    prior_row: str
    prior_column: str
    prior_slot: str
    weight_slot: str
    start: str
    stop: str
    window_start: str


class _ReportEmitter(_Emitter):
    """The scalar expression renderer also serves report formulas."""

    def __init__(self, plan, traced):
        self.plan = plan
        self.root, = plan.roots
        self.cells = {cell.id: cell for cell in plan.cells if cell.id != self.root.cell}
        self.thunks = {item.id: item for item in plan.thunks}
        self.inputs = {item.id: item for item in plan.inputs}
        self.output_types = tuple(output.dtype for output in plan.outputs)
        domains = {}
        self.warm = set()
        self.dense_walks = {}
        self.dense_folds = {}
        self.direct_reads = {}
        self.direct_previous = None
        self.shared_build = {}
        self.shared_late = {}
        self.shared_weights = set()
        self.local_aliases = {}
        for guard in plan.guards:
            if guard.kind == "axis_domain":
                identifier, bounds, predicate = guard.args
                domains[identifier] = bounds, predicate
            elif guard.kind == "warm_read":
                consumer, producer = guard.args
                self.warm.add((consumer, producer, guard.site))
            elif guard.kind == "dense_walk":
                identifier, *proof = guard.args
                self.dense_walks[identifier] = proof
            elif guard.kind == "dense_fold":
                consumer, *proof = guard.args
                self.dense_folds[consumer, guard.site] = proof
        for guard in plan.guards:
            if guard.kind == "shared_folds":
                builder, members = guard.args
                walk, _, _, _ = self.dense_folds[builder, guard.site]
                group = len(self.shared_build)
                count = sum(len(member[2]) for member in members)
                self.shared_build[builder, guard.site] = (group, walk, count, members)
                self.shared_weights.add(self.dense_walks[walk][0])
                offset = 0
                for member in members:
                    consumer, site, names, weight, test = member
                    self.shared_late[consumer, site] = group, count, offset, names, weight, test
                    offset += len(names)
                    if weight is not None:
                        self.shared_weights.add(weight.args[0])
        self.prefix = "_mx_h_"
        self.traced = traced
        self.consumer = self.root.cell
        self.walk_prefix = None
        self.sizes = dict.fromkeys(_REPORT_TYPES, 0)
        self.flags = 0
        self.memo = {}
        for cell in self.cells.values():
            if cell.walk and (cell.type == "pyint" or any(dtype == "pyint" for _, dtype in cell.walk.live)):
                self.unsupported("report_object_walk_abi", cell.site)
            shape = cell.storage.shape
            bounds, predicate = domains.get(cell.id, (tuple((0, n) for n in shape), None))
            if len(cell.axes) != len(shape) or (shape and prod(shape) > cell.storage.slots):
                self.unsupported("report_storage_abi", cell.site)
            self.memo[cell.id] = self.allocate(cell.type, shape, bounds, predicate)
        self.host_memo = {}
        self.arrays = {}
        self.objects = set()
        for thunk in self.thunks.values():
            if thunk.type in _ARRAY_RANK or thunk.type == "pyint":
                if thunk.axes or thunk.shape:
                    self.unsupported("report_object_thunk_abi", thunk.site)
                self.objects.add(thunk.id)
                if thunk.type in _ARRAY_RANK:
                    self.arrays[thunk.id] = _ARRAY_RANK[thunk.type]
            else:
                bounds = tuple((0, n) for n in thunk.shape)
                self.host_memo[thunk.id] = self.allocate(thunk.type, thunk.shape, bounds)
        if self.flags >= 1 << 28 or not 0 <= self.plan.report.max_rows < 1 << 28:
            raise Unsupported("report_storage_size", self.root.target)
        if any(value.kind != "scalar" for value in self.inputs.values()):
            raise Unsupported("report_input_abi", self.root.target)
        if any(dtype not in _NUMPY for dtype in self.output_types):
            raise Unsupported("report_output_abi", self.root.target)
        self.check_cold_calls()

    def check_cold_calls(self):
        def reads(body):
            if isinstance(body, Expr) and body.tag in ("cur", "hist"):
                yield body.args[0], body.site
            if isinstance(body, (Expr, Stmt)):
                yield from reads(body.args)
            elif isinstance(body, tuple):
                for member in body:
                    yield from reads(member)

        active, done = set(), set()

        def visit(identifier):
            if identifier in active:
                self.unsupported("report_cold_call_cycle", self.cells[identifier].site)
            if identifier in done:
                return
            cell = self.cells[identifier]
            active.add(identifier)
            for producer, source in reads((cell.body, cell.walk.resume if cell.walk else ())):
                if (identifier, producer, source) not in self.warm:
                    visit(producer)
            active.remove(identifier)
            done.add(identifier)

        for identifier in self.cells:
            visit(identifier)

    def allocate(self, dtype, shape, bounds, predicate=None):
        if len(bounds) != len(shape) or any(
            not 0 <= low <= high or high - low > size
            for (low, high), size in zip(bounds, shape)
        ):
            raise ValueError("report memo bounds exceed its shape")
        slots = prod(shape)
        memo = _Memo(dtype, shape, bounds, self.sizes[dtype], self.flags, predicate)
        self.sizes[dtype] += slots
        self.flags += slots
        return memo

    def event(self, body, event, *args):
        if self.traced:
            self.scoped(body, f"if {_CTX}.trace is not None:",
                        lambda: body.line(f"{_CTX}.trace.append({_tuple((repr(event), *args))})"))

    def error(self, body, message, keys=()):
        body.line(f"raise RuntimeError({message!r} + str({_tuple(keys)}))")

    def local(self, name):
        return self.local_aliases.get(name, _local(name))

    def expr(self, body, expression, params, *, root=False):
        tag, args, dtype = expression.tag, expression.args, expression.type

        def get(value):
            return self.expr(body, value, params)

        if tag == "local":
            if self.direct_previous and args[0] == self.direct_previous[0]:
                return self.direct_previous[1]
            return self.local(args[0])
        if tag == "lookup":
            identifier, coordinates = args
            rank = self.arrays.get(identifier)
            if rank != len(coordinates) or dtype != "f64":
                self.unsupported("report_array_lookup_abi", expression.site)
            # Acquire the receiver before the index expressions, and check its
            # live layout only after those expressions have run.
            item_keyed = any(coord.tag == "item_key" for coord in coordinates)
            if item_keyed:
                path = ".".join(self.thunks[identifier].path)
                self.event(body, "host", str(identifier), "()")
                array = body.assign("object", f"{_CTX}.host.{path}()")
            else:
                array = body.assign("object", f"{self.name(f'array_{identifier}')}({_CTX})")
            keys = []
            for coord in coordinates:
                if coord.tag == "item_key":
                    key = f"{_CTX}.host.{'.'.join(coord.args[1])}"
                else:
                    key = get(coord)
                keys.append(body.assign(_REPORT_TYPES[coord.type], key))
            event = (str(self.consumer), str(identifier), str(expression.site.line), _tuple(keys))
            self.event(body, "demand", *event)
            read = self.name(f"lookup_{rank}")
            if any(coord.type == "pyint" for coord in coordinates):
                result = body.temporary(_TYPES[dtype])
                narrowed, overflows = [], []
                for key, coord in zip(keys, coordinates):
                    if coord.type == "pyint":
                        overflow = body.temporary(f"{_CY}.int")
                        overflows.append(overflow)
                        cast = f"_mx_h_as_i64({key}, {_CY}.address({overflow}))"
                        if coord.tag == "item_key":
                            native = body.temporary(_INT)
                            bound = f"{_CTX}.input_{coord.args[0]}"
                            body.line(f"if {key} is {bound} and type({key}) is int:")
                            body.line(f"    {native} = {cast}")
                            body.line("else:")
                            body.line(f"    {overflow} = 1")
                            key = native
                        else:
                            key = body.assign(_INT, cast)
                    narrowed.append(key)
                subscript = keys[0] if rank == 1 else _tuple(keys)
                if item_keyed:
                    # Preserve the original index objects for custom arrays.
                    overflows.append(f"not _mx_h_cnp.PyArray_CheckExact({array})")
                self.scoped(body, f"if {' or '.join(overflows)}:",
                            lambda: body.line(f"{result} = float({array}[{subscript}])"))
                self.scoped(body, "else:", lambda: body.line(f"{result} = {_call(read, (array, *narrowed))}"))
            else:
                result = body.assign(_TYPES[dtype], _call(read, (array, *keys)))
            self.event(body, "read", *event)
            return result
        if tag in ("hist", "cur", "host"):
            identifier, coordinates = args
            keys = self.native_keys(body, coordinates, params)
            if tag == "host":
                name = f"host_{identifier}"
            elif (self.consumer, identifier, expression.site) in self.warm:
                name = f"warm_{identifier}"
            else:
                name = f"cell_{identifier}"
            event = (str(self.consumer), str(identifier), str(expression.site.line), _tuple(keys))
            self.event(body, "demand", *event)
            call = _call(self.name(name), (_CTX, *keys))
            direct = self.direct_reads.get((identifier, expression.site)) if tag != "host" else None
            if direct:
                result = self.direct_read(body, expression, keys, direct, call)
            else:
                result = body.assign(_REPORT_TYPES[dtype], call)
            self.event(body, "read", *event)
            return result
        if tag == "input":
            return f"{_CTX}.input_{args[0]}"
        if tag == "const" and dtype in ("str", "pyint"):
            return repr(args[0])
        if tag in ("box", "narrow"):
            return body.assign(_REPORT_TYPES[dtype], get(args[0]))
        if tag == "select" and dtype == "pyint":
            test, yes, no = args
            result = body.temporary("object")
            self.scoped(body, f"if {get(test)}:", lambda: body.line(f"{result} = {get(yes)}"))
            self.scoped(body, "else:", lambda: body.line(f"{result} = {get(no)}"))
            return result
        if tag == "attribute" and dtype == "str":
            path, = args
            return body.assign("object", f"{_CTX}.host.{'.'.join(path)}")
        if tag == "format":
            parts, = args
            formatted = [repr(part) if isinstance(part, str)
                         else body.assign("object", f"str({get(part)})") for part in parts]
            return body.assign("object", " + ".join(formatted) or "''")
        if tag == "op":
            op, *operands = args
            boxed = dtype == "pyint" or any(isinstance(x, Expr) and x.type == "pyint" for x in operands)
            if op == "/" and all(x.type in _INTEGER for x in operands):
                self.unsupported("unproven_integer_division", expression.site)
            if op == "**":
                return self.power(body, expression, params, checked=False)
            if op == "chain":
                operators, first, *rest = operands
                result = body.assign(_BOOL, "True")
                prior = body.assign("object" if boxed else _REPORT_TYPES[first.type], get(first))
                for operator, operand in zip(operators, rest):
                    next_value = body.temporary("object" if boxed else _REPORT_TYPES[operand.type])
                    body.line(f"if {result}:")
                    body.depth += 1
                    body.line(f"{next_value} = {get(operand)}")
                    body.line(f"{result} = {prior} {operator} {next_value}")
                    body.depth -= 1
                    prior = next_value
                return result
            if boxed:
                values = [body.assign("object", get(value)) for value in operands]
                if op in _OBJECT_BINARY and len(values) == 2:
                    left, right = values
                    return body.assign(_REPORT_TYPES[dtype], f"{left} {op} {right}")
                if op in ("+", "-", "neg", "not") and len(values) == 1:
                    operator = "-" if op == "neg" else op
                    return body.assign(_REPORT_TYPES[dtype], f"{operator} {values[0]}")
                if op in ("abs", "int", "float", "bool", "min", "max"):
                    return body.assign(_REPORT_TYPES[dtype], _call(op, values))
                self.unsupported("report_object_arithmetic", expression.site)
            if op in ("min", "max", "abs", "//"):
                values = [body.assign(_REPORT_TYPES[x.type], get(x)) for x in operands]
                if op in ("min", "max"):
                    result = body.assign(_REPORT_TYPES[dtype], values[0])
                    compare = "<" if op == "min" else ">"
                    for value in values[1:]:
                        body.line(f"if {value} {compare} {result}:")
                        body.line(f"    {result} = {value}")
                    return result
                if op == "//":
                    return body.assign(_TYPES[dtype], f"{values[0]} // {values[1]}")
                if dtype == "f64":
                    return body.assign(_TYPES[dtype], f"_mx_h_fabs({values[0]})")
                return body.assign(_TYPES[dtype], f"abs({values[0]})")
        return super().expr(body, expression, params, root=False)

    def power(self, body, expression, params, *, checked):
        operator, base, exponent = expression.args
        if (operator != "**" or expression.type != "f64" or base.type != "f64"
                or exponent.type not in ("f64", "i64")):
            self.unsupported("report_power_abi", expression.site)
        operands = tuple(body.assign(_TYPES[x.type], self.expr(body, x, params)) for x in (base, exponent))
        return body.assign(_TYPES["f64"], _call(self.name("power"), (*operands, str(checked))))

    def statements(self, body, statements, params, **kwargs):
        for statement in statements:
            tag, args = statement.tag, statement.args
            if tag == "emit":
                column, row, expression = args
                key, = self.native_keys(body, (row,), params)
                value = self.expr(body, expression, params)
                body.line(f"{_CTX}.out_{column}[{key}] = {value}")
                self.event(body, "output", str(column), key, value)
            elif tag == "eval":
                self.expr(body, args[0], params)
            elif tag == "raise":
                name, message = args
                body.line(f"raise {name}({self.expr(body, message, params)})")
            elif tag == "checked_power":
                local, power, message = args
                name = body.declare(_local(local), _TYPES["f64"])

                def calculate():
                    value = self.power(body, power, params, checked=True)
                    body.line(f"{name} = {value}")

                self.scoped(body, "try:", calculate)
                self.scoped(body, "except OverflowError:",
                            lambda: body.line(f"raise ValueError({self.expr(body, message, params)}) from None"))
            elif tag == "let":
                local, value = args
                name = body.declare(self.local(local), _REPORT_TYPES[value.type])
                body.line(f"{name} = {self.expr(body, value, params)}")
            elif tag == "range" and (self.consumer, statement.site) in self.dense_folds:
                self.dense_fold(body, statement, params)
            elif tag == "range" and any(end.type == "pyint" for end in args[1:3]):
                self.boxed_range(body, statement, params)
            elif tag == "recur":
                self.recur(body, args[0], params)
            elif tag == "return" and self.walk_prefix is not None:
                value = self.expr(body, args[0], params)
                body.line(f"{_VALUE}[0] = {value}")
                body.line("return False")
            else:
                super().statements(body, (statement,), params, **kwargs)

    def direct_read(self, body, expression, keys, direct, call):
        identifier = expression.args[0]
        memo = self.memo[identifier]
        value = self.value_at(memo, direct.slot)
        if direct.ready == "True":
            return body.assign(_TYPES[expression.type], value)
        flag = self.flags_at(memo, direct.slot)
        result = body.temporary(_TYPES[expression.type])
        if direct.build_ready:
            self.scoped(body, f"with {_CY}.overflowcheck(False):",
                        lambda: self.dense_point(body, self.cells[identifier], keys, direct.slot, result, direct.build))
            return result
        body.line(f"if {direct.ready} or {flag} == 2:")
        body.line(f"    {result} = {value}")
        if direct.build:
            build = direct.build
            weight = self.memo[self.dense_walks[identifier][0]]
            checks = (
                f"{build.start} <= {keys[1]} < {build.stop}", f"{flag} == 0",
                f"{self.flags_at(weight, build.weight_slot)} == 2",
            )
            body.line(f"elif {' and '.join(checks)}:")
            body.depth += 1
            self.dense_point(body, self.cells[identifier], keys, direct.slot, result, direct.build)
            body.depth -= 1
        body.line("else:")
        body.line(f"    {result} = {call}")
        if direct.build:
            body.depth += 1
            self.witnessed_start(body, identifier, keys[0], direct.build)
            body.depth -= 1
        return result

    def witnessed_start(self, body, identifier, row, build):
        witness = f"{_CTX}.dense_witness_{identifier}"
        body.line(f"if {witness}[0] == {row}:")
        body.line(f"    {build.start} = max({build.window_start}, {witness}[1] + 1)")

    def dense_point(self, body, cell, keys, slot, result, build):
        weight_id, _, prefix_reads = self.dense_walks[cell.id]
        memo = self.memo[cell.id]
        body.line(f"{self.flags_at(memo, slot)} = 1")
        previous_consumer, previous_reads = self.consumer, self.direct_reads
        self.consumer = cell.id
        # The witnessed recurrence reached these same memo reads at invariant
        # keys. Emit their diagnostic events with the original source keys.
        if self.traced:
            for read in prefix_reads:
                identifier, coords = read.args
                event = (str(cell.id), str(identifier), str(read.site.line),
                         _tuple(self.native_keys(body, coords, keys)))
                self.event(body, "demand", *event)
                self.event(body, "read", *event)
        prior_keys = _tuple((build.prior_row, build.prior_column))
        self.event(body, "walk_demand", str(cell.id), _tuple(keys), prior_keys)
        self.event(body, "walk_read", str(cell.id), prior_keys)
        previous = body.assign(_TYPES[cell.type], self.value_at(memo, build.prior_slot))
        resume, = cell.walk.resume
        weight_read, = (node for node in _tree(resume) if isinstance(node, Expr)
                        and node.tag in ("hist", "cur") and node.args[0] == weight_id)
        self.direct_reads = {(weight_id, weight_read.site): _DirectRead(build.weight_slot, "True")}
        self.direct_previous = (cell.walk.result, previous)
        value = self.expr(body, resume.args[0], keys)
        body.line(f"{result} = {value}")
        self.finish_cell(body, cell, slot, result, keys)
        self.direct_previous = None
        self.consumer, self.direct_reads = previous_consumer, previous_reads

    def dense_fold(self, body, statement, params):
        iterator, start, stop, step, statements = statement.args
        walk_id, mode, read_site, weights = self.dense_folds[self.consumer, statement.site]
        memo = self.memo[walk_id]
        boxed = start.type == "pyint" or stop.type == "pyint"
        if (step.tag != "const" or step.args != (1,) or not params or memo.predicate is not None
                or any(self.memo[weight_id].predicate is not None for weight_id, _ in weights)
                or (mode == "build" and self.memo[self.dense_walks[walk_id][0]].predicate is not None)):
            if boxed:
                self.boxed_range(body, statement, params)
            else:
                super().statements(body, (statement,), params)
            return
        bound_type = "object" if boxed else _INT
        first, last = (body.assign(bound_type, self.expr(body, bound, params)) for bound in (start, stop))
        column = body.declare(_local(iterator), _INT)
        row = params[0]
        (row_lo, _), (col_lo, _) = memo.bounds
        width = memo.shape[1]
        interval = f"{_CTX}.dense_interval_{walk_id}"
        body.line(f"if {first} < {last}:")
        body.depth += 1
        if boxed:
            first, last = (body.assign(_INT, bound) for bound in (first, last))
        index = body.assign(_INT, f"({row} - {row_lo})")
        base = body.assign(_INT, f"({index} * {width} - {col_lo})")
        ready = body.assign(_BOOL,
                            f"{interval}[2 * {index}] <= {first} and {last} <= {interval}[2 * {index} + 1]")
        build = None
        if mode == "build":
            weight_id, lag, _ = self.dense_walks[walk_id]
            weight_lo, weight_hi = self.memo[weight_id].bounds[0]
            prior_row, prior_column = f"({row} - 1)", f"({column} + ({lag}))"
            available = body.assign(_BOOL, f"{index} > 0 and {_CTX}.top_{walk_id} == 0")
            low, high = (body.assign(_INT, f"{interval}[2 * ({index} - 1) + {i}] if {available} else 0")
                         for i in range(2))
            window_start = body.assign(_INT, f"max({low} - ({lag}), {weight_lo - lag})")
            window_stop = body.assign(_INT, f"min({high} - ({lag}), {weight_hi - lag})")
            start = body.assign(_INT, window_stop)
            build = _DenseBuild(prior_row, prior_column, f"{base} - {width} + {prior_column}",
                                f"{prior_column} - {weight_lo}", start, window_stop, window_start)
            self.witnessed_start(body, walk_id, row, build)
        old_reads = self.direct_reads
        self.direct_reads = {**old_reads, (walk_id, read_site): _DirectRead(f"{base} + {column}", ready, build)}
        for weight_id, site in weights:
            (lo, _), = self.memo[weight_id].bounds
            self.direct_reads[weight_id, site] = _DirectRead(f"{column} - {lo}")
        shared = self.shared_build.get((self.consumer, statement.site))
        late = self.shared_late.get((self.consumer, statement.site))
        if shared and build and all(weight is None or self.memo[weight.args[0]].predicate is None
                                    for _, _, _, weight, _ in shared[3]):
            self.shared_fold(body, params, statements, column, index, first, last, (walk_id, read_site), base, shared)
        else:
            begin = self.partial_fold(body, params, statements, column, index, first, last, late) if late else first
            self.scoped(body, f"for {column} in range({begin}, {last}):",
                        lambda: self.statements(body, statements, params))
        self.direct_reads = old_reads
        body.line(f"{interval}[2 * {index}] = {first}")
        body.line(f"{interval}[2 * {index} + 1] = {last}")
        body.depth -= 1

    def weight_prefix(self, body, identifier, first):
        memo = self.memo[identifier]
        (lo, hi), = memo.bounds
        prefix = f"{_CTX}.shared_weight_{identifier}"
        end = body.assign(_INT, first)
        body.line(f"if {lo} <= {first} < {hi}:")
        body.depth += 1
        body.line(f"if {prefix}[0] <= {first} <= {prefix}[1]:")
        body.line(f"    {end} = {prefix}[1]")
        flag = self.flags_at(memo, f"{end} - {lo}")
        self.scoped(body, f"with {_CY}.overflowcheck(False):",
                    lambda: self.scoped(body, f"while {end} < {hi} and {flag} == 2:",
                                        lambda: body.line(f"{end} += 1")))
        body.line(f"{prefix}[0] = {first}")
        body.line(f"{prefix}[1] = {end}")
        body.depth -= 1
        return end

    def member_locals(self, body, member):
        consumer, site, names, _, _ = member
        cell = self.cells[consumer]
        init = {}
        for fold in cell.body:
            if fold.site == site and fold.tag == "range":
                break
            if fold.tag == "let" and fold.args[0] in names:
                init[fold.args[0]] = fold.args[1]
        iterator, _, _, _, statements = fold.args
        aliases = {iterator: body.temporary(_INT)}
        aliases.update((name, body.temporary(_TYPES["f64"])) for name in names)
        for stmt in _tree(statements):
            if isinstance(stmt, Stmt) and stmt.tag == "let":
                name, value = stmt.args
                if name not in aliases:
                    aliases[name] = body.temporary(_TYPES[value.type])
        for name in names:
            body.line(f"{aliases[name]} = {self.expr(body, init[name], ())}")
        return fold, aliases

    def shared_fold(self, body, params, statements, column, row, first, last, access, base, shared):
        group, walk, count, members = shared
        recurrence_weight, lag, _ = self.dense_walks[walk]
        weights = tuple(dict.fromkeys(member[3].args[0] for member in members if member[3] is not None))
        ends = {weight: self.weight_prefix(body, weight, first)
                for weight in dict.fromkeys((recurrence_weight, *weights))}
        end = body.assign(_INT, "min(" + ", ".join((last, *[ends[weight] for weight in weights])) + ")"
                          if weights else last)
        state = f"{_CTX}.shared_state_{group}"
        saved = []
        folds = []
        for member in members:
            fold, aliases = self.member_locals(body, member)
            saved.extend(aliases[name] for name in member[2])
            folds.append((member, fold, aliases))

        direct = self.direct_reads[access]
        build = direct.build
        limit = body.assign(_INT, f"min({end}, {build.stop}, {ends[recurrence_weight]} - ({lag}))")
        cursor = body.assign(_INT, first)

        def iteration(hot):
            body.line(f"{column} = {cursor}")
            if hot:
                self.direct_reads[access] = _DirectRead(direct.slot, build=build, build_ready=True)
            self.statements(body, statements[:1], params)
            self.direct_reads[access] = direct
            amount = body.assign(_TYPES["f64"], self.local(statements[0].args[0]))
            self.statements(body, statements[1:], params)
            if hot:
                self.scoped(body, f"with {_CY}.overflowcheck(False):",
                            lambda: shared_steps(amount))
            else:
                self.scoped(body, f"if {cursor} < {end}:", lambda: shared_steps(amount))
            self.scoped(body, f"with {_CY}.overflowcheck(False):", lambda: body.line(f"{cursor} += 1"))

        def shared_steps(amount):
            traced, accesses = self.traced, self.direct_reads
            self.traced = False
            for member, fold, aliases in folds:
                _, _, _, weight, _ = member
                iterator, _, _, _, (initial, *updates) = fold.args
                self.local_aliases = aliases
                body.line(f"{aliases[iterator]} = {cursor}")
                body.line(f"{aliases[initial.args[0]]} = {amount}")
                self.direct_reads = {}
                if weight is not None:
                    identifier = weight.args[0]
                    (lo, _), = self.memo[identifier].bounds
                    self.direct_reads[identifier, weight.site] = _DirectRead(f"{cursor} - {lo}", "True")
                self.statements(body, updates, params)
            self.traced, self.direct_reads, self.local_aliases = traced, accesses, {}

        flag = self.flags_at(self.memo[walk], f"{base} + {cursor}")

        def hot_loop():
            body.line(f"while {cursor} < {limit}:")
            body.depth += 1
            self.scoped(body, f"with {_CY}.overflowcheck(False):",
                        lambda: self.scoped(body, f"if {flag} != 0:", lambda: body.line("break")))
            iteration(True)
            body.depth -= 1

        body.line(f"while {cursor} < {last}:")
        body.depth += 1
        self.scoped(body, f"if {build.start} <= {cursor} and {first} - ({lag}) <= {cursor}:",
                    hot_loop)
        self.scoped(body, f"if {cursor} < {last}:", lambda: iteration(False))
        body.depth -= 1
        for offset, value in enumerate(saved):
            body.line(f"{state}[{count} * {row} + {offset}] = {value}")
        span = f"{_CTX}.shared_span_{group}"
        body.line(f"{span}[2 * {row}] = {first}")
        body.line(f"{span}[2 * {row} + 1] = {end}")

    def partial_fold(self, body, params, statements, column, row, first, last, late):
        group, count, offset, names, weight, test = late
        span = f"{_CTX}.shared_span_{group}"
        state = f"{_CTX}.shared_state_{group}"
        end = body.assign(_INT, f"{span}[2 * {row} + 1]")
        begin = body.assign(_INT, first)
        body.line(f"if {span}[2 * {row}] == {first} and {first} < {end} <= {last}:")
        body.depth += 1
        for i, name in enumerate(names, offset):
            body.line(f"{self.local(name)} = {state}[{count} * {row} + {i}]")
        if self.traced:
            self.scoped(body, f"if {_CTX}.trace is not None:",
                        lambda: self.scoped(body, f"for {column} in range({first}, {end}):",
                                            lambda: self.replay_fold_reads(body, statements[0], params,
                                                                           weight, test)))
        body.line(f"{begin} = {end}")
        body.depth -= 1
        return begin

    def replay_fold_reads(self, body, initial, params, weight, test):
        # Replay reads from published storage at the actual consumer site.
        accesses = self.direct_reads
        self.direct_reads = {key: _DirectRead(read.slot, "True") for key, read in accesses.items()}
        self.statements(body, (initial,), params)
        if weight is not None:
            self.scoped(body, f"if {self.expr(body, test, params)}:", lambda: self.expr(body, weight, params))
        self.direct_reads = accesses

    def boxed_range(self, body, statement, params):
        iterator, start, stop, step, statements = statement.args
        if step.tag != "const" or step.args[0] not in (1, -1):
            self.unsupported("native_range_step", statement.site)
        direction, = step.args
        first, last = (body.assign("object", self.expr(body, end, params)) for end in (start, stop))
        counter = body.declare(_local(iterator), _INT)

        def nonempty():
            low, high = (body.assign(_INT, end) for end in (first, last))
            self.scoped(body, f"for {counter} in range({low}, {high}, {direction}):",
                        lambda: self.statements(body, statements, params))

        compare = "<" if direction == 1 else ">"
        self.scoped(body, f"if {first} {compare} {last}:", nonempty)

    def native_keys(self, body, coordinates, params):
        keys = []
        for coordinate in coordinates:
            if coordinate.type != "i64":
                self.unsupported("report_coordinate_abi", coordinate.site)
            keys.append(body.assign(_INT, self.expr(body, coordinate, params)))
        return tuple(keys)

    def keys(self, count):
        return tuple(f"_mx_h_k{i}" for i in range(count))

    def parameters(self, count):
        return ((_CTX, _WORK), *((name, _INT) for name in self.keys(count)))

    def position(self, body, memo, keys, label):
        tests = [f"{lo} <= {key} < {hi}" for (lo, hi), key in zip(memo.bounds, keys)]
        if tests:
            self.scoped(body, f"if not ({' and '.join(tests)}):",
                        lambda: self.error(body, f"{label} outside proved domain ", keys))
        if memo.predicate is not None:
            test = self.expr(body, memo.predicate, keys)
            self.scoped(body, f"if not {test}:",
                        lambda: self.error(body, f"{label} outside proved predicate ", keys))
        offsets = [f"({key} - {lo}) * {prod(memo.shape[i + 1:])}"
                   for i, ((lo, _), key) in enumerate(zip(memo.bounds, keys))]
        return body.assign(_INT, " + ".join(offsets) or "0")

    def flags_at(self, memo, slot):
        return f"{_CTX}.flags[{memo.flag_offset} + {slot}]"

    def value_at(self, memo, slot):
        return f"{_CTX}.values_{memo.dtype}[{memo.value_offset} + {slot}]"

    def publish(self, body, memo, slot, value):
        body.line(f"{self.value_at(memo, slot)} = {value}")
        body.line(f"{self.flags_at(memo, slot)} = 2")

    def finish_cell(self, body, cell, slot, value, keys):
        self.publish(body, self.memo[cell.id], slot, value)
        self.event(body, "point", str(cell.id), _tuple(keys), value)

    def probe(self, body, memo, slot, label, keys):
        flag = self.flags_at(memo, slot)
        body.line(f"if {flag} == 2:")
        body.line(f"    return {self.value_at(memo, slot)}")
        self.mark_active(body, flag, label, keys)

    def mark_active(self, body, flag, label, keys):
        self.scoped(body, f"if {flag} != 0:",
                    lambda: self.error(body, f"{label} has an active demand ", keys))
        body.line(f"{flag} = 1")

    def thunk_function(self, thunk):
        body = _Body()
        keys = self.keys(len(thunk.axes))
        memo = self.host_memo[thunk.id]
        label = ".".join(thunk.path)
        slot = self.position(body, memo, keys, label)
        self.probe(body, memo, slot, label, keys)
        method = f"{_CTX}.method_{thunk.id}"
        body.line(f"if {method} is None:")
        body.line(f"    {method} = {_CTX}.host.{label}")
        self.event(body, "host", str(thunk.id), _tuple(keys))
        raw = body.assign("object", _call(method, keys))
        self.scoped(body, f"if type({raw}) is not {_PYTHON[thunk.type]}:",
                    lambda: self.error(body, f"{label} changed its proved return type ", keys))
        value = body.assign(_TYPES[thunk.type], raw)
        self.publish(body, memo, slot, value)
        body.line(f"return {value}")
        return body.function(self.name(f"host_{thunk.id}"), self.parameters(len(keys)), _TYPES[thunk.type])

    def object_function(self, thunk):
        body = _Body()
        method = f"{_CTX}.method_{thunk.id}"
        value = f"{_CTX}.object_{thunk.id}"
        label = ".".join(thunk.path)

        def acquire():
            body.line(f"{method} = {_CTX}.host.{label}")
            self.event(body, "host", str(thunk.id), "()")
            body.line(f"{value} = {method}()")
            if thunk.type == "pyint":
                self.scoped(body, f"if type({value}) is not int:",
                            lambda: self.error(body, f"{label} changed its proved return type "))

        self.scoped(body, f"if {method} is None:", acquire)
        body.line(f"return {value}")
        kind = "array" if thunk.id in self.arrays else "host"
        return body.function(self.name(f"{kind}_{thunk.id}"), self.parameters(0), "object")

    def lookup_function(self, rank):
        body = _Body()
        keys = self.keys(rank)
        array_type = "_mx_h_cnp.ndarray"
        body.line("if _mx_h_cnp.PyArray_CheckExact(array):")
        body.depth += 1
        array = body.assign(array_type, f"{_CY}.cast({array_type}, array)")
        body.line(f"if (_mx_h_cnp.PyArray_NDIM({array}) == {rank}")
        body.line(f"        and _mx_h_cnp.PyArray_TYPE({array}) == _mx_h_cnp.NPY_DOUBLE")
        body.line(f"        and _mx_h_cnp.PyArray_ISALIGNED({array})")
        body.line(f"        and _mx_h_cnp.PyArray_ISNOTSWAPPED({array})")
        body.line(f"        and _mx_h_cnp.PyArray_ISONESEGMENT({array})):")
        body.depth += 1
        lengths = [body.assign("_mx_h_cnp.npy_intp", f"_mx_h_cnp.PyArray_DIM({array}, {i})")
                   for i in range(rank)]
        bounds = " and ".join(f"-{length} <= {key} < {length}" for key, length in zip(keys, lengths))
        body.line(f"if {bounds}:")
        body.depth += 1
        offsets = []
        for i, (key, length) in enumerate(zip(keys, lengths)):
            body.line(f"if {key} < 0:")
            body.line(f"    {key} += {length}")
            offsets.append(f"{key} * _mx_h_cnp.PyArray_STRIDE({array}, {i})")
        address = f"_mx_h_cnp.PyArray_BYTES({array}) + {' + '.join(offsets)}"
        body.line(f"return {_CY}.cast({_pointer('f64')}, {address})[0]")
        body.depth = 0
        # Preserve ndarray's error text and the full object protocol on the cold path.
        subscript = keys[0] if rank == 1 else _tuple(keys)
        body.line(f"return float(array[{subscript}])")
        params = (("array", "object"), *((key, _INT) for key in keys))
        return body.function(self.name(f"lookup_{rank}"), params, _TYPES["f64"])

    def formula(self, cell):
        body = _Body()
        keys = self.keys(len(cell.axes))
        self.consumer = cell.id
        self.statements(body, cell.body, keys)
        return body.function(self.name(f"formula_{cell.id}"), self.parameters(len(keys)), _REPORT_TYPES[cell.type])

    def normal_demand(self, cell):
        body = _Body()
        memo = self.memo[cell.id]
        keys = self.keys(len(cell.axes))
        slot = self.position(body, memo, keys, cell.site.cell)
        self.probe(body, memo, slot, cell.site.cell, keys)
        kind = _REPORT_TYPES[cell.type]
        value = body.assign(kind, _call(self.name(f"formula_{cell.id}"), (_CTX, *keys)))
        self.finish_cell(body, cell, slot, value, keys)
        body.line(f"return {value}")
        return body.function(self.name(f"cell_{cell.id}"), self.parameters(len(keys)), kind)

    def warm_demand(self, cell):
        body = _Body()
        memo = self.memo[cell.id]
        keys = self.keys(len(cell.axes))
        slot = self.position(body, memo, keys, cell.site.cell)
        self.scoped(body, f"if {self.flags_at(memo, slot)} != 2:",
                    lambda: self.error(body, f"{cell.site.cell} lacks a certified warm value ", keys))
        body.line(f"return {self.value_at(memo, slot)}")
        return body.function(self.name(f"warm_{cell.id}"), self.parameters(len(keys)), _REPORT_TYPES[cell.type])

    def frame(self, cell, name, index):
        return f"{_CTX}.stack_{cell.id}_{name}[{index}]"

    def recur(self, body, coordinates, params):
        cell = self.walk_prefix
        if cell is None or len(coordinates) != len(params):
            raise ValueError("unexpected recursive hand-off")
        keys = self.native_keys(body, coordinates, params)
        self.event(body, "walk_demand", str(cell.id), _tuple(params), _tuple(keys))
        memo = self.memo[cell.id]
        prior = self.position(body, memo, keys, cell.site.cell)
        body.line(f"if {self.flags_at(memo, prior)} == 2:")
        body.depth += 1
        self.event(body, "walk_read", str(cell.id), _tuple(keys))
        values = (_CTX, *params, self.value_at(memo, prior), *(_local(name) for name, _ in cell.walk.live))
        body.line(f"{_VALUE}[0] = {_call(self.name(f'resume_{cell.id}'), values)}")
        if cell.id in self.dense_walks:
            witness = f"{_CTX}.dense_witness_{cell.id}"
            body.line(f"{witness}[0] = {params[0]}")
            body.line(f"{witness}[1] = {params[1]}")
        body.line("return False")
        body.depth -= 1
        for i, key in enumerate(keys):
            body.line(f"{_KEYS}[{i}] = {key}")
            body.line(f"{self.frame(cell, f'key_{i}', '_mx_h_frame')} = {params[i]}")
        body.line(f"{self.frame(cell, 'slot', '_mx_h_frame')} = {_SLOT}[0]")
        body.line(f"{_SLOT}[0] = {prior}")
        for local, _ in cell.walk.live:
            body.line(f"{self.frame(cell, _local(local), '_mx_h_frame')} = {_local(local)}")
        body.line("return True")

    def prefix_function(self, cell):
        body = _Body()
        keys = self.keys(len(cell.axes))
        self.consumer = cell.id
        self.walk_prefix = cell
        self.statements(body, cell.body, keys)
        self.walk_prefix = None
        args = ((_KEYS, _pointer("i64")), (_SLOT, _pointer("i64")),
                (_VALUE, _pointer(cell.type)), ("_mx_h_frame", _INT))
        return body.function(self.name(f"prefix_{cell.id}"), self.parameters(len(keys)) + args, _BOOL)

    def resume_function(self, cell):
        body = _Body()
        keys = self.keys(len(cell.axes))
        self.consumer = cell.id
        self.statements(body, cell.walk.resume, keys)
        args = ((_local(cell.walk.result), _TYPES[cell.type]),) + tuple(
            (_local(name), _TYPES[dtype]) for name, dtype in cell.walk.live
        )
        return body.function(self.name(f"resume_{cell.id}"), self.parameters(len(keys)) + args, _TYPES[cell.type])

    def walk_demand(self, cell):
        body = _Body()
        memo = self.memo[cell.id]
        keys = self.keys(len(cell.axes))
        slot = self.position(body, memo, keys, cell.site.cell)
        body.line(f"if {self.flags_at(memo, slot)} == 2:")
        body.line(f"    return {self.value_at(memo, slot)}")
        top = f"{_CTX}.top_{cell.id}"
        base = body.assign(_INT, top)
        index = body.declare("_mx_h_frame", _INT)
        value = body.declare(_VALUE, _TYPES[cell.type])
        body.declare(_KEYS, f"{_INT}[{len(keys)}]")
        body.line("try:")
        body.depth += 1
        body.line("while True:")
        body.depth += 1
        flag = self.flags_at(memo, slot)
        self.mark_active(body, flag, cell.site.cell, keys)
        body.line(f"{index} = {top}")
        self.scoped(body, f"if {index} >= {cell.walk.max_depth}:",
                    lambda: self.error(body, f"{cell.site.cell} exceeded its proved stack ", keys))
        body.line(f"{top} += 1")
        call = _call(self.name(f"prefix_{cell.id}"), (
            _CTX, *keys, _KEYS, f"{_CY}.address({slot})", f"{_CY}.address({value})", index,
        ))
        body.line(f"if not {call}:")
        body.depth += 1
        self.finish_cell(body, cell, slot, value, keys)
        body.line(f"{top} -= 1")
        body.line("break")
        body.depth -= 1
        for i, key in enumerate(keys):
            body.line(f"{key} = {_KEYS}[{i}]")
        body.depth -= 1
        body.line(f"while {top} > {base}:")
        body.depth += 1
        self.event(body, "walk_read", str(cell.id), _tuple(keys))
        body.line(f"{index} = {top} - 1")
        for i, key in enumerate(keys):
            body.line(f"{key} = {self.frame(cell, f'key_{i}', index)}")
        locals_ = tuple(self.frame(cell, _local(name), index) for name, _ in cell.walk.live)
        resume = _call(self.name(f"resume_{cell.id}"), (_CTX, *keys, value, *locals_))
        body.line(f"{value} = {resume}")
        self.finish_cell(body, cell, self.frame(cell, "slot", index), value, keys)
        body.line(f"{top} -= 1")
        body.depth -= 1
        body.line(f"return {value}")
        body.depth -= 1
        body.line("finally:")
        body.line(f"    {top} = {base}")
        return body.function(self.name(f"cell_{cell.id}"), self.parameters(len(keys)), _TYPES[cell.type])

    def output_view(self, dtype):
        kind = _FLAG if dtype == "bool" else _TYPES[dtype]
        return f"{kind}[::1]"

    def workspace(self):
        fields = ["host: object", "trace: object", f"flags: {_CY}.pointer[{_FLAG}]"]
        fields.extend(f"values_{dtype}: {_pointer(dtype)}" for dtype in _TYPES if self.sizes[dtype])
        if self.sizes["pyint"]:
            fields.append("values_pyint: list")
        fields.extend(f"input_{item.id}: {_REPORT_TYPES[item.dtype]}" for item in self.inputs.values())
        fields.extend(f"method_{thunk.id}: object" for thunk in self.thunks.values())
        fields.extend(f"object_{identifier}: object" for identifier in sorted(self.objects))
        fields.extend(f"out_{i}: {self.output_view(dtype)}" for i, dtype in enumerate(self.output_types))
        for cell in self.cells.values():
            if cell.walk is None:
                continue
            depth = cell.walk.max_depth
            if not 0 < depth <= 16384 or not cell.axes:
                self.unsupported("report_walk_depth", cell.site)
            fields.append(f"top_{cell.id}: {_INT}")
            for i in range(len(cell.axes)):
                fields.append(f"stack_{cell.id}_key_{i}: {_INT}[{depth}]")
            fields.append(f"stack_{cell.id}_slot: {_INT}[{depth}]")
            fields.extend(f"stack_{cell.id}_{_local(name)}: {_TYPES[dtype]}[{depth}]"
                          for name, dtype in cell.walk.live)
            if cell.id in self.dense_walks:
                fields.append(f"dense_witness_{cell.id}: {_INT}[2]")
                fields.append(f"dense_interval_{cell.id}: {_INT}[{2 * cell.storage.shape[0]}]")
        for group, walk, count, _ in self.shared_build.values():
            rows = self.memo[walk].shape[0]
            fields.append(f"shared_span_{group}: {_INT}[{2 * rows}]")
            fields.append(f"shared_state_{group}: {_TYPES['f64']}[{count * rows}]")
        for identifier in sorted(self.shared_weights):
            fields.append(f"shared_weight_{identifier}: {_INT}[2]")
        return f"@{_CY}.cclass\nclass {_WORK}:\n" + "".join(f"    {line}\n" for line in fields)

    def allocate_workspace(self, body):
        for dtype in _TYPES:
            n = self.sizes[dtype]
            if n:
                name = f"{_CTX}.values_{dtype}"
                size = f"{n} * {_CY}.sizeof({_TYPES[dtype]})"
                body.line(f"{name} = {_CY}.cast({_pointer(dtype)}, _mx_h_malloc({size}))")
                body.line(f"if {name} == {_CY}.NULL:")
                body.line("    raise MemoryError()")
        body.line(f"{_CTX}.flags = {_CY}.cast({_CY}.pointer[{_FLAG}], _mx_h_calloc({self.flags}, 1))")
        body.line(f"if {_CTX}.flags == {_CY}.NULL:")
        body.line("    raise MemoryError()")

    def close(self):
        body = _Body()
        for field in ("flags", *(f"values_{dtype}" for dtype in _TYPES if self.sizes[dtype])):
            body.line(f"_mx_h_free({_CTX}.{field})")
        return body.function(self.name("close"), ((_CTX, _WORK),), f"{_CY}.void")

    def control(self):
        initial, *rest = self.plan.control
        if initial.tag != "let" or initial.args[1].tag != "host":
            raise ValueError("a report must begin with the public horizon call")
        length, read = initial.args
        identifier, indices = read.args
        thunk = self.thunks[identifier]
        if indices or thunk.type != "i64" or thunk.shape or thunk.axes:
            raise ValueError("the report horizon must be a scalar integer thunk")
        body = _Body()
        self.consumer = self.root.cell
        self.statements(body, rest, ())
        if not body.lines:
            body.line("pass")
        args = ((_CTX, _WORK), (_local(length), _INT))
        return body.function(self.name("control"), args, f"{_CY}.void"), thunk

    def row_count(self, horizon):
        body = _Body()
        if self.traced:
            body.line("if trace is not None:")
            body.line(f"    trace.append(('host', {horizon.id}, ()))")
        raw = body.assign("object", f"host.{'.'.join(horizon.path)}()")
        body.line(f"if type({raw}) is not int:")
        body.line('    raise RuntimeError("report horizon changed its proved return type")')
        body.line(f"if {raw} > {self.plan.report.max_rows}:")
        body.line('    raise RuntimeError("report horizon outside proved domain")')
        body.line(f"return max(0, {raw})")
        return body.function(self.name("row_count"), (("host", "object"), ("trace", "object")), _INT)

    def columns(self, n):
        arrays = (f"_mx_h_np.empty({n}, dtype=_mx_h_np.{_NUMPY[dtype]})" for dtype in self.output_types)
        return _tuple(arrays)

    def attach(self, body, columns):
        if self.traced:
            body.line(f"{_CTX}.trace = trace")
        for i in range(len(self.output_types)):
            body.line(f"{_CTX}.out_{i} = {columns}[{i}]")

    def run_item(self, horizon):
        body = _Body()
        body.line("try:")
        body.depth += 1
        for i, item in enumerate(self.inputs.values()):
            body.line(f"{_CTX}.input_{item.id} = inputs[{i}]")
        self.scoped(body, f"if {_CTX}.flags == {_CY}.NULL:", lambda: self.allocate_workspace(body))
        body.line("else:")
        body.line(f"    _mx_h_memset({_CTX}.flags, 0, {self.flags})")
        for identifier in self.dense_walks:
            interval = f"{_CTX}.dense_interval_{identifier}"
            body.line(f"_mx_h_memset({interval}, 0, {_CY}.sizeof({interval}))")
            body.line(f"{_CTX}.dense_witness_{identifier}[0] = -1")
        for group, _, _, _ in self.shared_build.values():
            span = f"{_CTX}.shared_span_{group}"
            body.line(f"_mx_h_memset({span}, 0, {_CY}.sizeof({span}))")
        for identifier in sorted(self.shared_weights):
            body.line(f"{_CTX}.shared_weight_{identifier}[1] = -1")
        if self.sizes["pyint"]:
            body.line(f"{_CTX}.values_pyint = [None] * {self.sizes['pyint']}")
        body.line(f"{_CTX}.host = host")
        self.publish(body, self.host_memo[horizon.id], "0", "n")
        body.line(f"{self.name('control')}({_CTX}, n)")
        body.depth -= 1
        body.line("finally:")
        fields = ["host", *(f"method_{item.id}" for item in self.thunks.values()),
                  *(f"object_{identifier}" for identifier in sorted(self.objects)),
                  *(f"input_{item.id}" for item in self.inputs.values() if item.dtype == "pyint")]
        if self.sizes["pyint"]:
            fields.append("values_pyint")
        for field in fields:
            body.line(f"    {_CTX}.{field} = None")
        args = ((_CTX, _WORK), ("host", "object"), ("inputs", "tuple"), ("n", _INT))
        return body.function(self.name("run_item"), args, f"{_CY}.void")

    def input_count(self, body, inputs):
        body.line(f"if len({inputs}) != {len(self.inputs)}:")
        body.line('    raise ValueError("incorrect number of report inputs")')

    def reduce(self):
        body = _Body()
        row = body.declare("row", _INT)
        dtype = _TYPES["f64"]
        previous = body.declare("previous", dtype)
        adjusted = body.declare("adjusted", dtype)
        updated = body.declare("updated", dtype)
        # A finite margin keeps the C operations within the range where NumPy
        # cannot issue floating point warnings or raise. Any other row uses the
        # original vector operations before altering any accumulator.
        body.line(f"for {row} in range(n):")
        body.depth += 1
        for i in range(len(self.output_types)):
            body.line(f"if not (_mx_h_fabs({_CTX}.out_{i}[{row}]) <= _mx_h_dbl_max / 8.0")
            body.line(f"        and _mx_h_fabs(rates[{row}, {i}]) <= _mx_h_dbl_max / 8.0")
            body.line(f"        and _mx_h_fabs(compensation[{row}, {i}]) <= _mx_h_dbl_max / 8.0):")
            body.line("    return False")
        body.depth -= 1
        body.line(f"for {row} in range(n):")
        body.depth += 1
        for i in range(len(self.output_types)):
            body.line(f"{previous} = rates[{row}, {i}]")
            body.line(f"{adjusted} = {_CTX}.out_{i}[{row}] - compensation[{row}, {i}]")
            body.line(f"{updated} = {previous} + {adjusted}")
            body.line(f"compensation[{row}, {i}] = ({updated} - {previous}) - {adjusted}")
            body.line(f"rates[{row}, {i}] = {updated}")
        body.depth -= 1
        body.line("return True")
        matrix = f"{dtype}[:, ::1]"
        args = ((_CTX, _WORK), ("n", _INT), ("rates", matrix), ("compensation", matrix))
        directives = f"@{_CY}.boundscheck(False)\n@{_CY}.wraparound(False)\n"
        return directives + body.function(self.name("reduce"), args, _BOOL)

    def entry(self):
        body = _Body()
        n = body.declare("n", _INT)
        body.declare(_CTX, _WORK)
        body.line(f"_mx_h_check_host({self.root.target!r}, None)")
        body.line("if count is not None:")
        body.line(f"    return {self.name('run_book')}(host, inputs, trace, count, validate)")
        self.input_count(body, "inputs")
        body.line(f"{n} = {self.name('row_count')}(host, trace)")
        body.line(f"columns = {self.columns(n)}")
        body.line(f"if {n} == 0:")
        body.line(f"    return {n}, columns")
        body.line(f"{_CTX} = {_WORK}()")
        self.attach(body, "columns")
        body.line("try:")
        body.line(f"    {self.name('run_item')}({_CTX}, host, inputs, {n})")
        body.line("finally:")
        body.line(f"    {self.name('close')}({_CTX})")
        body.line(f"return {n}, columns")
        return "\n".join(("def run_rows(host, inputs: tuple = (), trace=None, *, count=None, validate=None):",
                          *(f"    {var}: {dtype}" for var, dtype in body.declarations.items()),
                          *(f"    {line}" for line in body.lines)))

    def run_book(self):
        body = _Body()
        body.declare(_CTX, _WORK)
        n = body.declare("n", _INT)
        end = body.declare("end", _INT)
        body.declare("item_inputs", "tuple")
        matrix = f"{_TYPES['f64']}[:, ::1]"
        rates = body.declare("rates_view", matrix)
        compensation = body.declare("compensation_view", matrix)
        body.line("if type(count) is not int or count < 0:")
        body.line('    raise ValueError("invalid report book count")')
        body.line(f"rates = _mx_h_np.zeros(({self.plan.report.max_rows}, {len(self.output_types)}))")
        body.line("compensation = _mx_h_np.zeros_like(rates)")
        body.line(f"{rates} = rates")
        body.line(f"{compensation} = compensation")
        body.line(f"{end} = 0")
        body.line("columns = None")
        body.line(f"{_CTX} = {_WORK}()")
        body.line("try:")
        body.depth += 1
        body.line("for key in range(count):")
        body.depth += 1
        body.line("item = host(key)")
        body.line("try:")
        body.depth += 1
        body.line("item_inputs = inputs if validate is None else validate(item)")
        self.input_count(body, "item_inputs")
        body.line(f"{n} = {self.name('row_count')}(item, trace)")
        body.line(f"if {n} == 0:")
        body.line("    continue")
        body.line("if columns is None:")
        body.depth += 1
        body.line(f"columns = {self.columns(self.plan.report.max_rows)}")
        self.attach(body, "columns")
        body.depth -= 1
        body.line(f"{self.name('run_item')}({_CTX}, item, item_inputs, {n})")
        body.line(f"{end} = max({end}, {n})")
        body.line(f"if not {self.name('reduce')}({_CTX}, {n}, {rates}, {compensation}):")
        body.depth += 1
        body.line(f"values = _mx_h_np.column_stack([column[:{n}] for column in columns]) - compensation[:{n}]")
        body.line(f"updated = rates[:{n}] + values")
        body.line(f"compensation[:{n}] = (updated - rates[:{n}]) - values")
        body.line(f"rates[:{n}] = updated")
        body.depth -= 1
        body.depth -= 1
        body.line("finally:")
        body.line("    del host[key]")
        body.depth -= 2
        body.line("finally:")
        body.line(f"    {self.name('close')}({_CTX})")
        body.line(f"return {end}, rates[:{end}]")
        args = (("host", "object"), ("inputs", "tuple"), ("trace", "object"),
                ("count", "object"), ("validate", "object"))
        return body.function(self.name("run_book"), args, "tuple")

    def source(self):
        import_code = (
            f"import cython as {_CY}\n"
            "import numpy as _mx_h_np\n"
            "from cython.cimports import numpy as _mx_h_cnp\n"
            "from cython.cimports.cpython.long import PyLong_AsLongLongAndOverflow as _mx_h_as_i64\n"
            "from cython.cimports.libc.float import DBL_MAX as _mx_h_dbl_max, DBL_MIN as _mx_h_dbl_min\n"
            "from cython.cimports.libc.math import fabs as _mx_h_fabs, isfinite as _mx_h_isfinite, pow as _mx_h_pow\n"
            "from cython.cimports.libc.string import memset as _mx_h_memset\n"
            "from cython.cimports.libc.stdlib import (\n"
            "    malloc as _mx_h_malloc, calloc as _mx_h_calloc, free as _mx_h_free,\n"
            ")\n"
            "from modelx_cython.loops._binding import check_host as _mx_h_check_host\n"
            "_mx_h_cnp.import_array()\n"
        )
        source = [import_code, _POWER, self.workspace(), self.close()]
        source.extend(self.lookup_function(rank) for rank in sorted(set(self.arrays.values())))
        source.extend(self.object_function(thunk) if thunk.id in self.objects else self.thunk_function(thunk)
                      for thunk in self.thunks.values())
        warm = {producer for _, producer, _ in self.warm}
        for cell in self.cells.values():
            if cell.id in warm:
                source.append(self.warm_demand(cell))
            if cell.walk is None:
                source.extend((self.formula(cell), self.normal_demand(cell)))
            else:
                source.extend((self.prefix_function(cell), self.resume_function(cell), self.walk_demand(cell)))
        control, horizon = self.control()
        source.extend((control, self.row_count(horizon), self.run_item(horizon), self.reduce(),
                       self.run_book(), self.entry()))
        return "\n\n".join(source)


def emit_table(plan, *, trace=False):
    """Return a standalone tabular Cython extension in pure-Python syntax."""
    if plan.report is None:
        raise ValueError("a report plan is required")
    return _ReportEmitter(plan, trace).source()
