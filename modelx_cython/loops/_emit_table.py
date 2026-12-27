"""Pure Cython emission for an ordered report and its memo demands."""

from dataclasses import dataclass
from math import prod

from ._emit import _Body, _CY, _Emitter, _TYPES, _call, _local, _pointer, _tuple
from ._ir import Expr, Stmt, Unsupported

_CTX, _WORK = "_mx_h_ctx", "_mx_h_Work"
_VALUE, _KEYS = "_mx_h_value", "_mx_h_keys"
_INT, _BOOL = _TYPES["i64"], _TYPES["bool"]
_FLAG = f"{_CY}.uchar"
_NUMPY = {"bool": "bool_", "i64": "int64", "f64": "float64"}
_PYTHON = {"bool": "bool", "i64": "int", "f64": "float"}


@dataclass(frozen=True)
class _Memo:
    dtype: str
    shape: tuple
    bounds: tuple
    value_offset: int
    flag_offset: int
    predicate: object = None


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
        for guard in plan.guards:
            if guard.kind == "axis_domain":
                identifier, bounds, predicate = guard.args
                domains[identifier] = bounds, predicate
            elif guard.kind == "warm_read":
                consumer, producer = guard.args
                self.warm.add((consumer, producer, guard.site))
        self.prefix = "_mx_h_"
        self.traced = traced
        self.consumer = self.root.cell
        self.walk_prefix = None
        self.sizes = dict.fromkeys(_TYPES, 0)
        self.flags = 0
        self.memo = {}
        for cell in self.cells.values():
            shape = cell.storage.shape
            bounds, predicate = domains.get(cell.id, (tuple((0, n) for n in shape), None))
            if len(cell.axes) != len(shape) or (shape and prod(shape) > cell.storage.slots):
                self.unsupported("report_storage_abi", cell.site)
            self.memo[cell.id] = self.allocate(cell.type, shape, bounds, predicate)
        self.host_memo = {
            thunk.id: self.allocate(thunk.type, thunk.shape, tuple((0, n) for n in thunk.shape))
            for thunk in self.thunks.values()
        }
        if self.flags >= 1 << 28 or not 0 <= self.plan.report.max_rows < 1 << 28:
            raise Unsupported("report_storage_size", self.root.target)
        if any(value.kind != "scalar" for value in self.inputs.values()):
            raise Unsupported("report_input_abi", self.root.target)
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

    def expr(self, body, expression, params, *, root=False):
        tag, args, dtype = expression.tag, expression.args, expression.type

        def get(value):
            return self.expr(body, value, params)

        if tag in ("hist", "cur", "host"):
            identifier, coordinates = args
            keys = tuple(body.assign(_INT, get(coord)) for coord in coordinates)
            if tag == "host":
                name = f"host_{identifier}"
            elif (self.consumer, identifier, expression.site) in self.warm:
                name = f"warm_{identifier}"
            else:
                name = f"cell_{identifier}"
            line = str(expression.site.line)
            self.event(body, "demand", str(self.consumer), str(identifier), line, _tuple(keys))
            result = body.assign(_TYPES[dtype], _call(self.name(name), (_CTX, *keys)))
            self.event(body, "read", str(self.consumer), str(identifier), line, _tuple(keys))
            return result
        if tag == "input":
            return f"{_CTX}.input_{args[0]}"
        if tag == "const" and dtype == "str":
            return repr(args[0])
        if tag == "format":
            parts, = args
            formatted = [repr(part) if isinstance(part, str)
                         else body.assign("object", f"str({get(part)})") for part in parts]
            return body.assign("object", " + ".join(formatted) or "''")
        if tag == "op":
            op, *operands = args
            if op == "chain":
                operators, first, *rest = operands
                result = body.assign(_BOOL, "True")
                prior = body.assign(_TYPES[first.type], get(first))
                for operator, operand in zip(operators, rest):
                    next_value = body.temporary(_TYPES[operand.type])
                    body.line(f"if {result}:")
                    body.depth += 1
                    body.line(f"{next_value} = {get(operand)}")
                    body.line(f"{result} = {prior} {operator} {next_value}")
                    body.depth -= 1
                    prior = next_value
                return result
            if op in ("min", "max", "abs", "//"):
                values = [body.assign(_TYPES[x.type], get(x)) for x in operands]
                if op in ("min", "max"):
                    result = body.assign(_TYPES[dtype], values[0])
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

    def statements(self, body, statements, params, **kwargs):
        for statement in statements:
            tag, args = statement.tag, statement.args
            if tag == "emit":
                column, row, expression = args
                key = body.assign(_INT, self.expr(body, row, params))
                value = self.expr(body, expression, params)
                body.line(f"{_CTX}.out_{column}[{key}] = {value}")
                self.event(body, "output", str(column), key, value)
            elif tag == "eval":
                self.expr(body, args[0], params)
            elif tag == "raise":
                name, message = args
                body.line(f"raise {name}({self.expr(body, message, params)})")
            elif tag == "recur":
                self.recur(body, args[0], params)
            elif tag == "return" and self.walk_prefix is not None:
                value = self.expr(body, args[0], params)
                body.line(f"{_VALUE}[0] = {value}")
                body.line("return False")
            else:
                super().statements(body, (statement,), params, **kwargs)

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

    def formula(self, cell):
        body = _Body()
        keys = self.keys(len(cell.axes))
        self.consumer = cell.id
        self.statements(body, cell.body, keys)
        return body.function(self.name(f"formula_{cell.id}"), self.parameters(len(keys)), _TYPES[cell.type])

    def normal_demand(self, cell):
        body = _Body()
        memo = self.memo[cell.id]
        keys = self.keys(len(cell.axes))
        slot = self.position(body, memo, keys, cell.site.cell)
        self.probe(body, memo, slot, cell.site.cell, keys)
        value = body.assign(_TYPES[cell.type], _call(self.name(f"formula_{cell.id}"), (_CTX, *keys)))
        self.finish_cell(body, cell, slot, value, keys)
        body.line(f"return {value}")
        return body.function(self.name(f"cell_{cell.id}"), self.parameters(len(keys)), _TYPES[cell.type])

    def warm_demand(self, cell):
        body = _Body()
        memo = self.memo[cell.id]
        keys = self.keys(len(cell.axes))
        slot = self.position(body, memo, keys, cell.site.cell)
        self.scoped(body, f"if {self.flags_at(memo, slot)} != 2:",
                    lambda: self.error(body, f"{cell.site.cell} lacks a certified warm value ", keys))
        body.line(f"return {self.value_at(memo, slot)}")
        return body.function(self.name(f"warm_{cell.id}"), self.parameters(len(keys)), _TYPES[cell.type])

    def frame(self, cell, name, index):
        return f"{_CTX}.stack_{cell.id}_{name}[{index}]"

    def recur(self, body, coordinates, params):
        cell = self.walk_prefix
        if cell is None or len(coordinates) != len(params):
            raise ValueError("unexpected recursive hand-off")
        keys = tuple(body.assign(_INT, self.expr(body, coord, params)) for coord in coordinates)
        for i, key in enumerate(keys):
            body.line(f"{_KEYS}[{i}] = {key}")
        for local, _ in cell.walk.live:
            body.line(f"{self.frame(cell, _local(local), '_mx_h_frame')} = {_local(local)}")
        self.event(body, "walk_demand", str(cell.id), _tuple(params), _tuple(keys))
        body.line("return True")

    def prefix_function(self, cell):
        body = _Body()
        keys = self.keys(len(cell.axes))
        self.consumer = cell.id
        self.walk_prefix = cell
        self.statements(body, cell.body, keys)
        self.walk_prefix = None
        args = ((_KEYS, _pointer("i64")), (_VALUE, _pointer(cell.type)), ("_mx_h_frame", _INT))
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
        initial = self.position(body, memo, keys, cell.site.cell)
        body.line(f"if {self.flags_at(memo, initial)} == 2:")
        body.line(f"    return {self.value_at(memo, initial)}")
        top = f"{_CTX}.top_{cell.id}"
        base = body.assign(_INT, top)
        index = body.declare("_mx_h_frame", _INT)
        value = body.declare(_VALUE, _TYPES[cell.type])
        body.declare(_KEYS, f"{_INT}[{len(keys)}]")
        for i, key in enumerate(keys):
            body.line(f"{_KEYS}[{i}] = {key}")
        body.line("try:")
        body.depth += 1
        body.line("while True:")
        body.depth += 1
        slot = self.position(body, memo, keys, cell.site.cell)
        flag = self.flags_at(memo, slot)
        body.line(f"if {flag} == 2:")
        body.line(f"    {value} = {self.value_at(memo, slot)}")
        body.line("    break")
        self.mark_active(body, flag, cell.site.cell, keys)
        body.line(f"{index} = {top}")
        self.scoped(body, f"if {index} >= {cell.walk.max_depth}:",
                    lambda: self.error(body, f"{cell.site.cell} exceeded its proved stack ", keys))
        body.line(f"{top} += 1")
        for i, key in enumerate(keys):
            body.line(f"{self.frame(cell, f'key_{i}', index)} = {key}")
        body.line(f"{self.frame(cell, 'slot', index)} = {slot}")
        call = _call(self.name(f"prefix_{cell.id}"), (
            _CTX, *keys, _KEYS, f"{_CY}.address({value})", index,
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
        fields.extend(f"values_{dtype}: {_pointer(dtype)}" for dtype, n in self.sizes.items() if n)
        fields.extend(f"input_{item.id}: {_TYPES[item.dtype]}" for item in self.inputs.values())
        fields.extend(f"method_{thunk.id}: object" for thunk in self.thunks.values())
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
        return f"@{_CY}.cclass\nclass {_WORK}:\n" + "".join(f"    {line}\n" for line in fields)

    def allocate_workspace(self, body):
        for dtype, n in self.sizes.items():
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
        for field in ("flags", *(f"values_{dtype}" for dtype, n in self.sizes.items() if n)):
            body.line(f"_mx_h_free({_CTX}.{field})")
        for field in ("host", "trace", *(f"method_{item.id}" for item in self.thunks.values()),
                      *(f"out_{i}" for i in range(len(self.output_types)))):
            body.line(f"{_CTX}.{field} = None")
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

    def entry(self, horizon):
        body = _Body()
        n = body.declare("_mx_h_n", _INT)
        body.declare(_CTX, _WORK)
        body.line(f"_mx_h_check_host({self.root.target!r}, None)")
        body.line(f"if len(inputs) != {len(self.inputs)}:")
        body.line('    raise ValueError("incorrect number of report inputs")')
        if self.traced:
            body.line("if trace is not None:")
            body.line(f"    trace.append(('host', {horizon.id}, ()))")
        raw = body.assign("object", f"host.{'.'.join(horizon.path)}()")
        body.line(f"if type({raw}) is not int:")
        body.line('    raise RuntimeError("report horizon changed its proved return type")')
        body.line(f"if {raw} > {self.plan.report.max_rows}:")
        body.line('    raise RuntimeError("report horizon outside proved domain")')
        body.line(f"{n} = max(0, {raw})")
        cols = "_mx_h_columns"
        arrays = (f"_mx_h_np.empty({n}, dtype=_mx_h_np.{_NUMPY[dtype]})" for dtype in self.output_types)
        body.line(f"{cols} = {_tuple(arrays)}")
        body.line(f"if {n} == 0:")
        body.line(f"    return {n}, {cols}")
        body.line(f"{_CTX} = {_WORK}()")
        body.line(f"{_CTX}.host = host")
        if self.traced:
            body.line(f"{_CTX}.trace = trace")
        body.line("try:")
        body.depth += 1
        for i, item in enumerate(self.inputs.values()):
            body.line(f"{_CTX}.input_{item.id} = inputs[{i}]")
        for i in range(len(self.output_types)):
            body.line(f"{_CTX}.out_{i} = {cols}[{i}]")
        self.allocate_workspace(body)
        self.publish(body, self.host_memo[horizon.id], "0", n)
        body.line(f"{self.name('control')}({_CTX}, {n})")
        body.line(f"return {n}, {cols}")
        body.depth -= 1
        body.line("finally:")
        body.line(f"    {self.name('close')}({_CTX})")
        arguments = (("host", "object"), ("inputs", "tuple"), ("trace", "object"))
        return body.function("run_rows", arguments, None, native=False,
                             defaults=(("inputs", " = ()"), ("trace", " = None")))

    def source(self):
        import_code = (
            f"import cython as {_CY}\n"
            "import numpy as _mx_h_np\n"
            "from cython.cimports.libc.math import fabs as _mx_h_fabs\n"
            "from cython.cimports.libc.stdlib import (\n"
            "    malloc as _mx_h_malloc, calloc as _mx_h_calloc, free as _mx_h_free,\n"
            ")\n"
            "from modelx_cython.loops._binding import check_host as _mx_h_check_host\n"
        )
        source = [import_code, self.workspace(), self.close()]
        source.extend(self.thunk_function(thunk) for thunk in self.thunks.values())
        warm = {producer for _, producer, _ in self.warm}
        for cell in self.cells.values():
            if cell.id in warm:
                source.append(self.warm_demand(cell))
            if cell.walk is None:
                source.extend((self.formula(cell), self.normal_demand(cell)))
            else:
                source.extend((self.prefix_function(cell), self.resume_function(cell), self.walk_demand(cell)))
        control, horizon = self.control()
        source.extend((control, self.entry(horizon)))
        return "\n\n".join(source)


def emit_table(plan, *, trace=False):
    """Return a standalone tabular Cython extension in pure-Python syntax."""
    if plan.report is None:
        raise ValueError("a report plan is required")
    return _ReportEmitter(plan, trace).source()
