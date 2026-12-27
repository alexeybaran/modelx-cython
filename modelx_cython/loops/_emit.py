"""Render the verified loop plan in Cython's pure-Python syntax."""

from dataclasses import dataclass
from hashlib import sha256
from textwrap import indent

from ..consts import FORMULA_PREF, HAS_PREF, MX_SYS_MOD
from ._ir import Unsupported

_CY = "_mx_cy"
_TYPES = {
    "bool": f"{_CY}.bint",
    "i64": f"{_CY}.longlong",
    "f64": f"{_CY}.double",
}
_C_TYPES = {"bool": "bint", "i64": "long long", "f64": "double"}
_BINARY = {
    "+", "-", "*", "/", "//", "%", "==", "!=", "<", "<=", ">", ">=",
}
_KEY = "_mx_l_key"
_SELF = "_self"
_DIRECT = "_mx_l_direct"
_TRACE = "_mx_l_trace"
_CURSOR = "_mx_l_cursor"


@dataclass(frozen=True)
class _Cache:
    bounds: str
    has: str
    value: str
    publication: str


@dataclass(frozen=True)
class _ABI:
    module: str
    cls: str
    caches: tuple
    locked: bool = False
    refs: tuple = ()

    def root_flag(self, root_cell):
        flag = f"{_SELF}.{HAS_PREF}{root_cell}"
        if self.locked:
            return f"{MX_SYS_MOD}._mx_load_flag({_CY}.address({flag}))"
        return flag


@dataclass(frozen=True)
class _Root:
    target: str
    module: str
    cls: str
    formula: str
    entry: str
    build_id: str


@dataclass(frozen=True)
class Fragments:
    formulas: dict
    modules: dict
    roots: tuple


def _domains(plan):
    return {
        cell: (start, stop)
        for guard in plan.guards if guard.kind == "domain"
        for cell, start, stop in (guard.args,)
    }


def inspect_abi(plan, module_infos):
    """Check U0 declarations and derive source for its existing cache operations."""
    from ..transformer import array_cache_parts

    if len(plan.roots) != 1 or len(plan.outputs) != 1:
        raise ValueError("a loop emission needs one root and one output")
    root = plan.roots[0]
    cells = {cell.id: cell for cell in plan.cells}
    root_cell = cells[root.cell]
    site = root_cell.site
    cls = module_infos[site.module].classes[site.cls]
    domains = _domains(plan)
    caches = []
    for cell in plan.cells:
        location = cell.site
        if (location.module, location.cls) != (site.module, site.cls):
            raise Unsupported("cross_class_abi", root.target, site=location)
        info = cls.cells.get(location.cell)
        if info is None or not info.has_formula_def or info.formula_is_generator:
            raise Unsupported("cached_formula_abi", root.target, site=location)
        if tuple(info.params) != cell.axes:
            raise Unsupported("parameter_abi", root.target, site=location)
        start, stop = domains.get(cell.id, (0, 0))
        if cell.id != root.cell and start == stop:
            continue
        if info.get_rettype_expr(c_style=True) != _C_TYPES[cell.type]:
            raise Unsupported("return_type_abi", root.target, site=location)
        if cell.id == root.cell:
            if cell.axes or info.body_has_closure or info.called_with_kwargs:
                raise Unsupported("root_abi", root.target, site=location)
            continue
        if (
            len(cell.axes) != 1
            or not info.has_typeinfo() or not info.is_arrayable()
            or info.body_has_closure or info.called_with_kwargs
            or info.get_argtype_expr(cell.axes[0], c_style=True) != "long long"
            or info.get_argtype_expr(cell.axes[0], c_style=True, formula=True) != "long long"
            or info.is_locked != cls.cells[site.cell].is_locked
        ):
            raise Unsupported("array_cache_abi", root.target, site=location)
        sizes = cls.cells_arg_sizes.get(cell.axes, ())
        if len(sizes) != 1 or start < 0 or stop > sizes[0]:
            raise Unsupported("cache_bounds_abi", root.target, site=location)
        parts = array_cache_parts(info, (_KEY,), receiver=_SELF)
        caches.append((cell.id, _Cache(
            parts.bounds, parts.has, parts.value, parts.publish("_mx_l_value")
        )))
    refs = []
    for value in plan.inputs:
        ref = cls.refs.get(value.owner)
        if ref is None:
            raise Unsupported("input_ref_abi", root.target, site=site)
        actual = ref.get_type_expr(c_style=True)
        expected = "object" if value.kind == "array" else _C_TYPES[value.dtype]
        if actual not in ("object", expected):
            raise Unsupported("input_type_abi", root.target, site=site)
        refs.append((value.owner, actual))
    return _ABI(site.module, site.cls, tuple(caches), cls.is_locked, tuple(refs))


def _pointer(dtype):
    return f"{_CY}.pointer[{_TYPES[dtype]}]"


def _input_type(value):
    scalar = _TYPES[value.dtype]
    if value.kind == "scalar":
        return scalar
    # PEP 3118 represents NumPy booleans as one byte.
    if value.dtype == "bool":
        scalar = f"{_CY}.uchar"
    return f"{_CY}.const[{scalar}][::1]"


def _input(value):
    return f"_mx_l_in_{value.id}"


def _values(cell):
    return f"_mx_l_values_{cell.id}"


def _keys(cell):
    return f"_mx_l_keys_{cell.id}"


def _local(local_id):
    return f"_mx_l_local_{local_id}"


def _call(name, arguments):
    return f"{name}({', '.join(arguments)})"


def _tuple(values):
    return "(" + "".join(f"{value}, " for value in values) + ")"


def _site(site):
    return (
        f"_mx_l_Site({site.module!r}, {site.cls!r}, {site.cell!r}, "
        f"{site.key!r}, {site.line!r}, {site.column!r})"
    )


class _Body:
    """Ordered, typed statements. Expressions with effects get their own line."""

    def __init__(self):
        self.lines = []
        self.declarations = {}
        self.depth = 0
        self.temps = 0

    def line(self, source):
        self.lines.extend("    " * self.depth + line for line in source.splitlines())

    def declare(self, name, dtype):
        prior = self.declarations.setdefault(name, dtype)
        if prior != dtype:
            raise ValueError(f"inconsistent Cython types for {name}: {prior!r}, {dtype!r}")
        return name

    def temporary(self, dtype):
        name = f"_mx_l_tmp_{self.temps}"
        self.temps += 1
        return self.declare(name, dtype)

    def assign(self, dtype, expression):
        name = self.temporary(dtype)
        self.line(f"{name} = {expression}")
        return name

    def function(self, name, params, returns, *, native=True, defaults=()):
        defaults = dict(defaults)
        declaration = [f"{name}: {typ}" + defaults.get(name, "") for name, typ in params]
        header = f"def {name}({', '.join(declaration)})"
        if returns is not None:
            header += f" -> {returns}"
        prefix = f"@{_CY}.cfunc\n@{_CY}.overflowcheck(True)\n" if native else ""
        locals_ = [f"{variable}: {typ}" for variable, typ in self.declarations.items()]
        body = "\n".join(locals_ + self.lines)
        return prefix + header + ":\n" + indent(body, "    ") + "\n"


class _Emitter:
    def __init__(self, plan, abi, mode):
        self.plan = plan
        self.abi = abi
        self.mode = mode
        self.root = plan.roots[0]
        self.output = plan.outputs[0]
        self.cells = {cell.id: cell for cell in plan.cells}
        self.inputs = {value.id: value for value in plan.inputs}
        self.root_cell = self.cells[self.root.cell]
        self.history = tuple(cell for cell in plan.cells if cell.id != self.root.cell)
        self.domains = _domains(plan)
        self.frontier = next((guard.args[0] for guard in plan.guards if guard.kind == "frontier"), None)
        self.caches = dict(abi.caches)
        self.prefix = f"_mx_loop_{self.root.cell}_"
        self.build_id = sha256(repr((plan, abi, mode)).encode("utf-8")).hexdigest()
        self.input_params = tuple((_input(value), _input_type(value)) for value in plan.inputs)
        self.input_args = tuple(name for name, _ in self.input_params)
        self.history_params = tuple(
            declaration for cell in self.history for declaration in (
                (_values(cell), _pointer(cell.type)), (_keys(cell), _pointer("i64")),
            )
        )
        self.history_args = tuple(name for name, _ in self.history_params)
        self.trace_param = ((_TRACE, "object"),)
        self.work_params = self.input_params + self.history_params + self.trace_param
        self.work_args = self.input_args + self.history_args + (_TRACE,)
        self.validate()

    def unsupported(self, reason, site):
        raise Unsupported(reason, self.root.target, site.key, site)

    def validate(self):
        if self.output.cell != self.root.cell or self.output.shape or self.output.key:
            self.unsupported("output_abi", self.root_cell.site)
        if len(self.cells) != len(self.plan.cells) or len(self.inputs) != len(self.plan.inputs):
            raise ValueError("loop plan contains duplicate IDs")
        for cell in self.history:
            if cell.id not in self.domains or len(cell.axes) != 1:
                self.unsupported("history_abi", cell.site)
            start, stop = self.domains[cell.id]
            slots = cell.storage.slots
            if not (0 <= start <= stop < (1 << 60) and 0 <= slots < (1 << 28)):
                self.unsupported("history_size", cell.site)
            if start < stop and (not slots or cell.id not in self.caches):
                raise ValueError("nonempty history is missing its storage or ABI")
        for value in self.inputs.values():
            if (
                not value.owner.isidentifier() or value.owner.startswith("_")
                or value.dtype not in _TYPES
                or (value.kind, len(value.shape)) not in (("scalar", 0), ("array", 1))
            ):
                self.unsupported("input_abi", self.root_cell.site)

    def name(self, suffix):
        return self.prefix + str(suffix)

    def trace(self, body, *values):
        body.line(f"if {_TRACE} is not None:")
        body.depth += 1
        body.line(f"{_TRACE}.append({_tuple(values)})")
        body.depth -= 1

    def scoped(self, body, header, render):
        body.line(header)
        body.depth += 1
        start = len(body.lines)
        render()
        if len(body.lines) == start:
            body.line("pass")
        body.depth -= 1

    def expr(self, body, expression, params, *, root=False):
        tag, args, dtype = expression.tag, expression.args, expression.type
        ctype = _TYPES[dtype]

        def get(operand):
            return self.expr(body, operand, params, root=root)

        if tag == "const":
            return repr(args[0])
        if tag == "param":
            return params[args[0]]
        if tag == "local":
            return _local(args[0])
        if tag in ("input", "scalar"):
            return _input(self.inputs[args[0]])
        if tag == "index":
            input_id, coordinates = args
            point, = coordinates
            key = body.assign(_TYPES["i64"], get(point))
            value = self.inputs[input_id]
            array = _input(value)
            self.trace(body, "'index'", str(input_id), key, str(expression.site.line))
            body.line(f"if not 0 <= {key} < {array}.shape[0]:")
            body.depth += 1
            body.line('raise IndexError(f"index {' + key + '} is out of bounds for axis 0 '
                      'with size {' + array + '.shape[0]}")')
            body.depth -= 1
            return body.assign(ctype, f"{array}[{key}]")
        if tag in ("hist", "cur"):
            cell_id, coordinates = args
            point, = coordinates
            key = body.assign(_TYPES["i64"], get(point))
            if root:
                if expression != self.output.read:
                    raise ValueError("root history read is absent from the schedule")
                arguments = (_SELF, key, f"{_CY}.address({_CURSOR})", _DIRECT) + self.work_args
                body.line(_call(self.name("advance"), arguments))
            cell = self.cells[cell_id]
            self.trace(body, "'read'", str(cell_id), key, str(expression.site.line))
            return body.assign(ctype, _call(self.name(f"load_{cell_id}"), (
                key, _values(cell), _keys(cell),
            )))
        if tag == "select":
            test, yes, no = args
            result = body.temporary(ctype)
            test_expr = get(test)
            self.scoped(body, f"if {test_expr}:", lambda: body.line(f"{result} = {get(yes)}"))
            self.scoped(body, "else:", lambda: body.line(f"{result} = {get(no)}"))
            return result
        if tag == "op":
            operator, *operands = args
            if operator in ("and", "or"):
                if dtype != "bool":
                    self.unsupported("boolean_result_abi", expression.site)
                result = body.assign(ctype, get(operands[0]))
                predicate = result if operator == "and" else f"not {result}"
                for operand in operands[1:]:
                    self.scoped(body, f"if {predicate}:",
                                lambda: body.line(f"{result} = {get(operand)}"))
                return result
            if operator in ("float", "int", "bool") and len(operands) == 1:
                return body.assign(ctype, f"{_CY}.cast({ctype}, {get(operands[0])})")
            if operator == "neg":
                operator = "-"
            if operator in ("+", "-", "not") and len(operands) == 1:
                return body.assign(ctype, f"{operator} {get(operands[0])}")
            if operator in _BINARY and len(operands) == 2:
                left, right = map(get, operands)
                return body.assign(ctype, f"{left} {operator} {right}")
        self.unsupported("expression_emission", expression.site)

    def statements(self, body, statements, params, *, root=False, control=None, outer=False):
        for statement in statements:
            tag, args = statement.tag, statement.args

            def get(expression):
                return self.expr(body, expression, params, root=root)

            def render(block, outer=False):
                self.statements(body, block, params, root=root, control=control, outer=outer)

            if tag == "return":
                value, = args
                body.line(f"return {get(value)}")
            elif tag == "let":
                target, value = args
                name = body.declare(_local(target), _TYPES[value.type])
                body.line(f"{name} = {get(value)}")
            elif tag == "if":
                test, yes, no = args
                predicate = get(test)
                self.scoped(body, f"if {predicate}:", lambda: render(yes))
                if no:
                    self.scoped(body, "else:", lambda: render(no))
            elif tag == "range":
                iterator, start, stop, step, block = args
                name = body.declare(_local(iterator), _TYPES["i64"])
                first, last = get(start), get(stop)
                delta = get(step)
                if delta not in ("1", "-1"):
                    self.unsupported("native_range_step", statement.site)

                def loop_body():
                    render(block)
                    if outer:
                        body.line(f"{params[1]} += 1")

                self.scoped(body, f"for {name} in range({first}, {last}, {delta}):", loop_body)
            elif tag == "call" and control:
                cell_id, coordinates = args
                point, = coordinates
                key = body.assign(_TYPES["i64"], get(point))
                if control == "probe":
                    # Prefix checks read flags in the verified demand order.
                    cache = self.caches[cell_id]
                    body.line(f"{_KEY} = {key}")
                    body.line(f"if {cache.has}:")
                    body.line("    if _mx_l_cold_seen:")
                    body.line("        " + _call("raise _mx_l_Unsupported", (
                        repr("warm_cache_hole"), repr(self.root.target),
                        f"({_KEY},)", self.name("site"),
                    )))
                    body.line("else:")
                    body.line("    _mx_l_cold_seen = True")
                else:
                    body.line(_call(self.name(f"point_{cell_id}"), (
                        _SELF, key, _DIRECT, *self.work_args,
                    )))
            else:
                self.unsupported("statement_emission", statement.site)

    def load(self, cell):
        start, stop = self.domains[cell.id]
        slots = cell.storage.slots
        body = _Body()
        message = f"unavailable history point for cell {cell.id}"
        if start == stop:
            body.line(f"raise RuntimeError({message!r})")
        else:
            body.line(f"if not {start} <= {_KEY} < {stop}:")
            body.line(f"    raise RuntimeError({message!r})")
            slot = body.assign(_TYPES["i64"], f"{_KEY} % {slots}")
            body.line(f"if {_keys(cell)}[{slot}] != {_KEY}:")
            body.line(f"    raise RuntimeError({message!r})")
            body.line(f"return {_values(cell)}[{slot}]")
        params = (
            (_KEY, _TYPES["i64"]), (_values(cell), _pointer(cell.type)),
            (_keys(cell), _pointer("i64")),
        )
        return body.function(self.name(f"load_{cell.id}"), params, _TYPES[cell.type])

    def formula(self, cell):
        body = _Body()
        start, stop = self.domains[cell.id]
        if start == stop:
            body.line(f'raise RuntimeError("empty domain for cell {cell.id}")')
        else:
            self.statements(body, cell.body, (_KEY,))
        params = ((_KEY, _TYPES["i64"]),) + self.work_params
        return body.function(self.name(f"formula_{cell.id}"), params, _TYPES[cell.type])

    def point(self, cell):
        start, stop = self.domains[cell.id]
        body = _Body()
        message = f"scheduled index outside domain of cell {cell.id}"
        if start == stop:
            body.line(f"raise RuntimeError({message!r})")
        else:
            body.line(f"if not {start} <= {_KEY} < {stop}:")
            body.line(f"    raise RuntimeError({message!r})")
            cache = self.caches[cell.id]
            result = body.declare("_mx_l_value", _TYPES[cell.type])
            body.line(f"if {_DIRECT} and not ({cache.bounds}):")
            body.line('    raise RuntimeError("cache ABI disagrees with proved domain")')
            body.line(f"if {_DIRECT} and {cache.has}:")
            body.depth += 1
            body.line(f"{result} = {cache.value}")
            self.trace(body, "'reuse'", str(cell.id), _KEY, result)
            body.depth -= 1
            body.line("else:")
            body.depth += 1
            self.trace(body, "'enter'", str(cell.id), _KEY)
            source = _call(self.name(f"formula_{cell.id}"), (_KEY,) + self.work_args)
            body.line(f"{result} = {source}")
            self.trace(body, "'point'", str(cell.id), _KEY, result)
            self.scoped(body, f"if {_DIRECT}:", lambda: body.line(cache.publication))
            body.depth -= 1
            slot = body.assign(_TYPES["i64"], f"{_KEY} % {cell.storage.slots}")
            body.line(f"{_values(cell)}[{slot}] = {result}")
            body.line(f"{_keys(cell)}[{slot}] = {_KEY}")
        params = ((_SELF, self.abi.cls), (_KEY, _TYPES["i64"]), (_DIRECT, _TYPES["bool"]))
        return body.function(self.name(f"point_{cell.id}"), params + self.work_params, f"{_CY}.void")

    def advance(self):
        body = _Body()
        self.statements(body, self.plan.control, (_KEY, f"{_CURSOR}[0]"), control="advance", outer=True)
        if not body.lines:
            body.line("pass")
        params = (
            (_SELF, self.abi.cls), (_KEY, _TYPES["i64"]),
            (_CURSOR, _pointer("i64")), (_DIRECT, _TYPES["bool"]),
        )
        return body.function(self.name("advance"), params + self.work_params, f"{_CY}.void")

    def kernel(self):
        body = _Body()
        for offset, (name, typ) in enumerate(self.input_params):
            body.declare(name, typ)
            body.line(f"{name} = _mx_l_inputs[{offset}]")
        body.declare(_CURSOR, _TYPES["i64"])
        body.line(f"{_CURSOR} = 0")
        for name, typ in self.history_params:
            body.declare(name, typ)
            body.line(f"{name} = {_CY}.NULL")
        if self.history:
            body.line("try:")
            body.depth += 1
            for cell in self.history:
                slots = cell.storage.slots
                if not slots:
                    continue
                for name, dtype in ((_values(cell), cell.type), (_keys(cell), "i64")):
                    size = f"{slots} * {_CY}.sizeof({_TYPES[dtype]})"
                    body.line(f"{name} = {_CY}.cast({_pointer(dtype)}, _mx_l_malloc({size}))")
                    body.line(f"if {name} == {_CY}.NULL:")
                    body.line("    raise MemoryError()")
                index = body.temporary(_TYPES["i64"])
                body.line(f"for {index} in range({slots}):")
                body.line(f"    {_keys(cell)}[{index}] = -1")
        self.statements(body, self.root_cell.body, (), root=True)
        if self.history:
            body.depth -= 1
            body.line("finally:")
            body.depth += 1
            for name in self.history_args:
                body.line(f"_mx_l_free({name})")
        params = (
            (_SELF, self.abi.cls), ("_mx_l_inputs", "tuple"),
            (_DIRECT, _TYPES["bool"]), (_TRACE, "object"),
        )
        return body.function(self.name("kernel"), params, _TYPES[self.root_cell.type])

    def bind(self):
        body = _Body()
        body.line(f"if type({_SELF}) is not {self.abi.cls}:")
        body.line(f"    raise _mx_l_Unsupported('native_host_type', {self.root.target!r})")
        bound = []
        for value in self.inputs.values():
            name = _input(value)
            body.line(f"{name} = " + _call("_mx_l_bind_input", (
                f"{_SELF}.{value.owner}", repr(value.kind), repr(value.dtype),
                repr(value.shape), repr(self.root.target), self.name("site"),
            )))
            bound.append(name)
        body.line(f"return {_tuple(bound)}")
        return body.function(self.name("bind"), ((_SELF, self.abi.cls),), "tuple", native=False)

    def cold(self):
        body = _Body()
        flag = self.abi.root_flag(self.root_cell.site.cell)
        body.line(f"if _mx_l_root and {flag}:")
        body.line("    " + _call("raise _mx_l_Unsupported", (
            repr("warm_root_cache"), repr(self.root.target), "()", self.name("site"),
        )))
        if self.frontier is not None:
            body.line("if not _mx_l_root:")
            body.line(f"    {self.name('prefix')}({_SELF})")
            body.line("    return")
        if self.caches:
            body.declare(_KEY, _TYPES["i64"])
        for cell_id, cache in self.caches.items():
            start, stop = self.domains[cell_id]
            body.line(f"for {_KEY} in range({start}, {stop}):")
            body.line(f"    if {cache.has}:")
            body.line("        " + _call("raise _mx_l_Unsupported", (
                repr("warm_intermediate_cache"), repr(self.root.target),
                f"({_KEY},)", self.name("site"),
            )))
        return body.function(self.name("cold"), (
            (_SELF, self.abi.cls), ("_mx_l_root", _TYPES["bool"]),
        ), f"{_CY}.void")

    def check_prefix(self):
        body = _Body()
        body.declare(_CURSOR, _TYPES["i64"])
        body.declare(_KEY, _TYPES["i64"])
        body.declare("_mx_l_cold_seen", _TYPES["bool"])
        body.line(f"{_CURSOR} = 0")
        body.line("_mx_l_cold_seen = False")
        self.statements(body, self.plan.control, (str(self.frontier), _CURSOR),
                        control="probe", outer=True)
        return body.function(self.name("prefix"), ((_SELF, self.abi.cls),), f"{_CY}.void")

    def checked_bind(self, direct):
        base = "direct_bind" if direct else "batch_bind"
        body = _Body()
        body.line(_call("_mx_l_check_host", (repr(self.root.target), self.name("site"))))
        body.line(f"_mx_l_inputs = {self.name('bind')}({_SELF})")
        body.line(f"{self.name('cold')}({_SELF}, {not direct!r})")
        body.line("return _mx_l_inputs")
        return body.function(self.name(base), ((_SELF, self.abi.cls),), "tuple", native=direct)

    def batch(self):
        body = _Body()
        body.line("return " + _call(self.name("kernel"), (_SELF, "_mx_l_inputs", "False", _TRACE)))
        return body.function(self.name("batch"), (
            (_SELF, self.abi.cls), ("_mx_l_inputs", "tuple"), (_TRACE, "object"),
        ), None, native=False)

    def prefix_body(self):
        start = f"_mx_l_bound = {self.name('direct_bind')}({_SELF})"
        run = "return " + _call(self.name("kernel"), (_SELF, "_mx_l_bound", "True", "None"))
        enabled = f"if {_CY}.compiled and _mx_l_direct_enabled.get():\n"
        if self.mode == "require":
            return enabled + f"    {start}\n    if _mx_l_bound is not None:\n        {run}\n"
        return enabled + (
            f"    try:\n        {start}\n"
            "    except _mx_l_Unsupported:\n        pass\n"
            f"    else:\n        {run}\n"
        )

    def fragments(self):
        site = self.root_cell.site
        module, cls = self.abi.module, self.abi.cls
        formula = FORMULA_PREF + site.cell
        root = _Root(self.root.target, module, cls, formula, self.name("batch"), self.build_id)
        imports = (
            "from cython.cimports.libc.stdlib import malloc as _mx_l_malloc, free as _mx_l_free\n"
            "from modelx_cython.loops import _direct_enabled as _mx_l_direct_enabled\n"
            "from modelx_cython.loops._binding import (\n"
            "    bind_input as _mx_l_bind_input, check_host as _mx_l_check_host,\n"
            "    register as _mx_l_register,\n"
            ")\n"
            "from modelx_cython.loops._ir import Site as _mx_l_Site, Unsupported as _mx_l_Unsupported\n"
        )
        source = [imports, f"{self.name('site')} = {_site(site)}\n"]
        source.extend(self.load(cell) for cell in self.history)
        source.extend(self.formula(cell) for cell in self.history)
        source.extend(self.point(cell) for cell in self.history)
        if self.frontier is not None:
            source.append(self.check_prefix())
        source.extend((
            self.advance(), self.kernel(), self.bind(), self.cold(),
            self.checked_bind(True), self.checked_bind(False), self.batch(),
        ))
        source.append(f"if {_CY}.compiled:\n    " + _call("_mx_l_register", (
            cls, repr(self.root.target), self.name("batch_bind"), self.name("batch"), repr(self.build_id),
        )) + "\n")
        return Fragments({(module, cls, formula): self.prefix_body()}, {module: "\n\n".join(source)}, (root,))


def emit(plan, abi, *, mode="auto"):
    """Produce one Cython kernel and the two entry points for the verified plan."""
    if mode not in ("auto", "require"):
        raise ValueError(f"unexpected loop emission mode {mode!r}")
    return _Emitter(plan, abi, mode).fragments()
