"""Emit a bounded numeric program as a dense query or scheduled C++17 kernel."""

import ast
import math

from . import affine
from .program import identity, scalar


_TYPES = {"bool": "bool", "int": "int64_t", "float": "double"}
_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_COMPARE = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
            ast.Gt: ">", ast.GtE: ">="}
_BUILTINS = {"ceil", "int", "min"}
_EXACT_INTEGER = 2**53


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _literal(value):
    kind = type(value).__name__
    _check(kind in _TYPES and math.isfinite(value), "invalid numeric literal")
    if kind == "int":
        _check(abs(value) <= _EXACT_INTEGER, "integer literal exceeds exact range")
        return f"int64_t{{{value}}}"
    return str(value).lower()


def _convert(kind, value):
    if kind == "float":
        return f"number(double({value}))"
    return {"int": "integer", "bool": "truth"}[kind] + f"({value})"


def _join(a, b):
    return "float" if "float" in (a, b) else "int" if "int" in (a, b) else "bool"


def _ordered(left, right, operation):
    # List initialization sequences the operands before the arithmetic or comparison.
    return (f"ordered(std::pair{{{left}, {right}}}, "
            f"[](auto a, auto b) {{ return {operation}; }})")


class _Emitter:
    def __init__(self, program):
        self.binding_identity = identity(program)
        axes = program["axis"]
        roles = {kind: name for name, kind in axes.items()}
        _check(len(roles) == len(axes) and roles.keys() <= {"int", "float"},
               "unsupported numeric key axis")
        self.month = roles.get("int")
        self.cells = {cell["symbol"]: cell for cell in program["cells"]}
        self.trees = {symbol: ast.parse(cell["body"]) for symbol, cell in self.cells.items()}
        self.occurrences = {read["id"]: read for cell in self.cells.values()
                            for read in cell["occurrences"]}
        self.by_name = {cell["name"]: symbol for symbol, cell in self.cells.items()}
        self.roots = list(program["roots"])
        self.axis = {}
        for symbol, cell in self.cells.items():
            params = cell["params"]
            _check(len(params) <= 1, "numeric Cells accept at most one key")
            if not params:
                self.axis[symbol] = "scalar"
            elif params[0]["axis"] is None:
                self.axis[symbol] = "private"
            else:
                self.axis[symbol] = params[0]["type"]
        self.inputs = {item["symbol"]: item for item in (*program["refs"], *program["inputs"])}
        self.reads = {}
        for symbol, cell in self.cells.items():
            reads = cell["occurrences"]
            _check(self.axis[symbol] != "private" or not reads,
                   "private numeric helper must be pure")
            self.reads[symbol] = tuple(dict.fromkeys(
                read["producer"] for read in reads
                if read["kind"] == "cell" and self.axis[read["producer"]] != "private"
            ))

    def expression(self, node, env, slots, ordinals):
        def get(operand):
            return self.expression(operand, env, slots, ordinals)

        if isinstance(node, ast.Constant):
            return _literal(node.value), type(node.value).__name__
        if isinstance(node, ast.Name):
            return "v_" + node.id, env[node.id]
        if isinstance(node, ast.BinOp):
            left, a = get(node.left)
            right, b = get(node.right)
            op = type(node.op)
            if op is ast.FloorDiv:
                _check(a == b == "int", "floor division requires integer operands")
                return _ordered(left, right, "floor_div(a, b)"), "int"
            if op is ast.Pow:
                return _ordered(left, right, "number(std::pow(a, b))"), "float"
            _check(op in _OPS, "unsupported numeric operation")
            kind = "float" if op is ast.Div or "float" in (a, b) else "int"
            if kind == "int" and op is ast.Mult:
                return _ordered(left, right, "int_mul(a, b)"), kind
            if op is ast.Div:
                return _ordered(left, right, "divide(double(a), double(b))"), kind
            if kind == "float":
                return _ordered(left, right, f"double(a) {_OPS[op]} double(b)"), kind
            return _ordered(left, right, _convert(kind, f"a {_OPS[op]} b")), kind
        if isinstance(node, ast.UnaryOp):
            value, kind = get(node.operand)
            op = {ast.Not: "!", ast.UAdd: "+", ast.USub: "-"}.get(type(node.op))
            _check(op is not None, "unsupported numeric unary operation")
            return f"({op}{value})", "bool" if op == "!" else _join(kind, "int")
        if isinstance(node, ast.Compare):
            _check(len(node.ops) == 1 and type(node.ops[0]) in _COMPARE,
                   "unsupported chained comparison")
            left, a = get(node.left)
            right, b = get(node.comparators[0])
            op = _COMPARE[type(node.ops[0])]
            compare = f"a {op} b" if a == b else f"double(a) {op} double(b)"
            return _ordered(left, right, compare), "bool"
        if isinstance(node, ast.IfExp):
            test, _ = get(node.test)
            body, first = get(node.body)
            other, second = get(node.orelse)
            kind = _join(first, second)
            if first != kind:
                body = f"double({body})"
            if second != kind:
                other = f"double({other})"
            return f"({test} ? {body} : {other})", kind
        if isinstance(node, ast.Call):
            return self.call(node, get, slots, ordinals)
        raise ValueError(f"unsupported numeric expression {ast.dump(node)}")

    def call(self, node, get, slots, ordinals):
        target = node.func.id
        args = [get(arg) for arg in node.args]
        if target in self.occurrences:
            return self.lower_read(self.occurrences[target], args, slots, ordinals)
        _check(target in _BUILTINS and args, f"unsupported numeric builtin {target}")
        first, _ = args[0]
        if target == "min":
            kind = "float" if any(k == "float" for _, k in args) else "int"
            values = ", ".join(f"{_TYPES[kind]}({arg})" for arg, _ in args)
            return f"std::min<{_TYPES[kind]}>({{{values}}})", kind
        _check(len(args) == 1, f"wrong arity for {target}")
        rounding = "ceil" if target == "ceil" else "trunc"
        return f"integer(std::{rounding}({first}))", "int"

    def lower_read(self, read, args, slots, ordinals):
        """Lower one checked occurrence with its typed actual arguments in order."""
        target, kind = read["producer"], read["type"]
        if read["kind"] != "cell":
            slot = slots[target]
            if len(args) == 2:
                coordinate, selector = (value for value, _ in args)
                keys = f"std::array<int64_t, 2>{{{coordinate}, {selector}}}"
                return _convert(kind, f"selected_input_at(row, {slot}, {keys})"), kind
            _check(len(args) <= 1, "unsupported native input key shape")
            if args:
                return _convert(kind, f"input_at(row, {slot}, {args[0][0]})"), kind
            return _convert(kind, f"row.values[row.starts[{slot}]]"), kind
        if self.axis[target] == "private":
            params = self.cells[target]["params"]
            keys = ", ".join(
                f"double({arg})" if param["type"] == "float" else _convert(param["type"], arg)
                for param, (arg, _) in zip(params, args, strict=True)
            )
            return f"op_{target}({keys})", kind
        key = args[0][0] if args else "0"
        return _convert(kind, f"read({ordinals[target]}, {key})"), kind

    def operation(self, symbol, slots, ordinals):
        cell = self.cells[symbol]
        params = {p["name"]: p["type"] for p in cell["params"]}
        env = {**params, **cell["locals"]}

        def value(node):
            return self.expression(node, env, slots, ordinals)[0]

        def statements(body, level):
            pad = "    " * level
            for node in body:
                if isinstance(node, ast.Return):
                    result = value(node.value)
                    if not private or cell["type"] != "float":
                        result = _convert(cell["type"], result)
                    yield f"{pad}return {result};"
                elif isinstance(node, ast.Assign):
                    _check(len(node.targets) == 1 and isinstance(node.targets[0], ast.Name),
                           "numeric assignment requires one scalar local")
                    name = node.targets[0].id
                    kind = env[name]
                    result = value(node.value)
                    if kind != "float":
                        result = _convert(kind, result)
                    yield f"{pad}[[maybe_unused]] {_TYPES[kind]} v_{name} = {result};"
                elif isinstance(node, ast.If):
                    yield f"{pad}if ({value(node.test)}) {{"
                    yield from statements(node.body, level + 1)
                    yield f"{pad}}}"
                else:
                    raise ValueError(f"unsupported numeric statement {ast.dump(node)}")

        private = self.axis[symbol] == "private"
        arguments = [f"[[maybe_unused]] {_TYPES[kind]} v_{name}" for name, kind in params.items()]
        if not private:
            arguments = ["[[maybe_unused]] const Row& row", *arguments, "[[maybe_unused]] const Read& read"]
            yield "template<class Read>"
        yield f"static {_TYPES[cell['type']]} op_{symbol}({', '.join(arguments)}) {{"
        yield from statements(self.trees[symbol].body, 1)
        yield "}"

    def select(self, mode, outputs):
        _check(mode in ("dense", "scheduled"), "unsupported numeric artifact mode")
        names = list(outputs)
        schedule = None
        _check(self.roots and len(set(self.roots)) == len(self.roots) and all(
            name in self.by_name and self.axis[self.by_name[name]] != "private" for name in self.roots
        ), "invalid numeric public roots")
        cacheable = [symbol for symbol, axis in self.axis.items() if axis != "private"]
        if mode == "scheduled":
            _check(0 < len(names) <= 64 and len(set(names)) == len(names) and all(
                name in self.roots and self.axis[self.by_name[name]] == "int" for name in names
            ), "scheduled outputs must name distinct declared monthly roots")
        else:
            _check(not names, "dense queries require no report outputs")
        roots = [self.by_name[name] for name in (names or self.roots)]
        selected, pending = set(), roots[:]
        while pending:
            owner = pending.pop()
            if owner in selected:
                continue
            selected.add(owner)
            pending.extend(read["producer"] for read in self.cells[owner]["occurrences"]
                           if read["kind"] == "cell")
        if mode == "scheduled":
            graph = {symbol: [(dep, 0) for dep in self.reads[symbol]]
                     for symbol in cacheable if symbol in selected}
            _check(all(self.axis[symbol] in {"int", "scalar"} for symbol in graph),
                   "schedule requires a closed monthly region")
            schedule = affine.solve(graph, roots)
            affine.verify(graph, roots, schedule)
        operations = [symbol for symbol in self.cells if symbol in selected]
        occurrences = [read for symbol in operations for read in self.cells[symbol]["occurrences"]]
        used = {read["producer"] for read in occurrences if read["kind"] != "cell"}
        inputs = [item for symbol, item in self.inputs.items() if symbol in used]
        return dict(mode=mode, inputs=inputs, operations=operations, outputs=names,
                    binding_identity=self.binding_identity,
                    cells=self.roots if mode == "dense" else [],
                    cacheable=[symbol for symbol in cacheable if symbol in selected],
                    tau=mode == "dense" and any(self.axis[symbol] == "float" for symbol in selected),
                    monthly_axis=self.month, schedule=schedule, occurrences=occurrences)


def plan(program, mode, *, outputs=()):
    """Select the prepared native layout and verify the same-key ISL graph."""
    manifest = _Emitter(program).select(mode, outputs)
    manifest["inputs"] = _native_fields(manifest)
    return manifest


def _native_fields(manifest):
    shapes = {}
    for read in manifest["occurrences"]:
        if read["kind"] == "cell":
            continue
        key = tuple(read["arg_types"])
        _check(key in ((), ("int",), ("int", "int")), "unsupported native input key shape")
        symbol = read["producer"]
        _check(shapes.setdefault(symbol, key) == key, "inconsistent native input key shape")
    _check(manifest["monthly_axis"] is not None or not any(shapes.values()),
           "native input requires a declared integer coordinate")
    return [
        dict(item, monthly=bool(shapes[item["symbol"]]), selector=len(shapes[item["symbol"]]) == 2)
        for item in manifest["inputs"]
    ]


def pack(manifest, rows, *, tau=()):
    """Pack one policy's validated coordinates for mxn_v1_bind."""
    rows, tau = list(rows), tuple(scalar(key, "float", "tau") for key in tau)
    _check(0 < len(rows) <= 2**32 - 1, "a binding requires a nonempty monthly axis")
    _check(all(row.get("program_identity") == manifest["binding_identity"] for row in rows),
           "row program identity does not match binding")
    month = manifest["monthly_axis"]
    if month is not None:
        _check(all(type(row["keys"].get(month)) is int and row["keys"][month] == at
                   for at, row in enumerate(rows)), "binding months must be contiguous and ordered")
    _check(bool(tau) == manifest["tau"] and len(tau) <= 2**32 - 1
           and len(set(tau)) == len(tau), "invalid finite tau axis")
    values = []
    for item in manifest["inputs"]:
        _check(all(item["symbol"] in row["values"] for row in rows),
               f"native bind requires a materialized input column for {item['name']}")
        column = [scalar(row["values"][item["symbol"]], item["type"], item["name"])
                  for row in rows]
        if not item["monthly"]:
            _check(all(value == column[0] for value in column), f"inconsistent scalar {item['name']}")
            column = column[:1]
        values.extend(map(float, column))
        if item["selector"]:
            _check(all(item["symbol"] in row.get("input_keys", {}) for row in rows),
                   f"missing fixed input selector for {item['name']}")
            selectors = [scalar(row["input_keys"][item["symbol"]], "int", item["name"])
                         for row in rows]
            _check(all(key == selectors[0] for key in selectors),
                   f"inconsistent fixed input selector for {item['name']}")
            values.append(float(selectors[0]))
    return len(rows), tau, tuple(values)


_COMMON = """
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#if defined(_WIN32) && !defined(MXN_PRIVATE)
#define MXN_API extern "C" __declspec(dllexport)
#else
#define MXN_API extern "C"
#endif

namespace {
using std::size_t;
enum Status : int32_t { invalid = 1, failed = 2 };
constexpr double exact_integer = 9007199254740992.0;

bool exact(double value) {
    return std::isfinite(value) && std::trunc(value) == value
           && std::abs(value) <= exact_integer;
}
[[maybe_unused]] int64_t integer(double value) {
    if (!exact(value)) throw failed;
    return static_cast<int64_t>(value);
}
[[maybe_unused]] int64_t integer(int64_t value) {
    const auto limit = static_cast<int64_t>(exact_integer);
    if (value < -limit || value > limit) throw failed;
    return value;
}
[[maybe_unused]] double number(double value) {
    if (!std::isfinite(value)) throw failed;
    return value;
}
[[maybe_unused]] bool truth(double value) { return value != 0; }
template<class A, class B, class Op>
static auto ordered(std::pair<A, B> args, Op op) { return op(args.first, args.second); }
[[maybe_unused]] double divide(double a, double b) {
    if (b == 0) throw failed;
    return a / b;
}
[[maybe_unused]] int64_t floor_div(int64_t a, int64_t b) {
    if (b == 0) throw failed;
    const int64_t q = a / b, r = a % b;
    return q - (r != 0 && ((r < 0) != (b < 0)));
}
[[maybe_unused]] int64_t int_mul(int64_t a, int64_t b) {
    const auto limit = static_cast<int64_t>(exact_integer);
    if (b != 0 && std::abs(a) > limit / std::abs(b)) throw failed;
    return a * b;
}
size_t extend(size_t count, size_t width) {
    if (width > size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double) - count)
        throw invalid;
    return count + width;
}
struct Field { bool monthly; char type; bool selector; };
"""


_BIND = """
}

MXN_API int32_t mxn_v1_bind(uint32_t months, const double* tau, uint32_t tau_count,
                           const double* values, uint64_t value_count, void** out) noexcept {
    if (!out || needs_tau != (tau_count != 0) || (tau_count && !tau)
        || (value_count && !values)) return invalid;
    try {
        auto row = std::make_unique<Row>();
        row->months = months;
        size_t count = 0;
        for (size_t i = 0; i < fields.size(); ++i) {
            row->starts[i] = count;
            count = extend(count, fields[i].monthly ? months : 1);
            if (fields[i].selector) count = extend(count, 1);
        }
        if (count != value_count) return invalid;
        for (size_t i = 0; i < fields.size(); ++i) {
            const Field f = fields[i];
            const size_t width = f.monthly ? months : 1;
            if (width == 0 && !f.selector) continue;
            const double* begin = values + row->starts[i];
            for (size_t t = 0; t < width; ++t) {
                const double value = begin[t];
                if (!std::isfinite(value) || (f.type == 'i' && !exact(value))
                    || (f.type == 'b' && value != 0 && value != 1)) return invalid;
            }
            if (f.selector && !exact(begin[width])) return invalid;
        }
        if (count) row->values.assign(values, values + count);
@BIND_MODE@
        *out = row.release();
        return 0;
    } catch (Status status) { return status; }
      catch (...) { return failed; }
}

MXN_API void mxn_v1_close(void* row) noexcept { delete static_cast<Row*>(row); }
"""


_DENSE_BIND = """
        if (tau_count) {
            row->tau.assign(tau, tau + tau_count);
            if (!std::all_of(row->tau.begin(), row->tau.end(),
                            [](double key) { return std::isfinite(key); })) return invalid;
            std::sort(row->tau.begin(), row->tau.end());
            if (std::adjacent_find(row->tau.begin(), row->tau.end()) != row->tau.end()) return invalid;
        }
        size_t cache_size = 0;
        for (size_t i = 0; i < axes.size(); ++i) {
            row->cache_starts[i] = cache_size;
            cache_size = extend(cache_size, axes[i] == 't' ? months :
                                axes[i] == 'f' ? tau_count : 1);
        }
        row->cache.resize(cache_size);
        row->ready.resize(cache_size);"""


_DENSE_READ = """
static double ask(Row& row, uint32_t id, double key) {
    if (id >= axes.size() || !std::isfinite(key)) throw invalid;
    size_t index = 0;
    if (axes[id] == 't') {
        if (key < 0 || key >= row.months || std::trunc(key) != key) throw invalid;
        index = static_cast<size_t>(key);
    } else if (axes[id] == 'f') {
        const auto found = std::lower_bound(row.tau.begin(), row.tau.end(), key);
        if (found == row.tau.end() || *found != key) throw invalid;
        index = static_cast<size_t>(found - row.tau.begin());
    } else if (key != 0) {
        throw invalid;
    }
    const size_t slot = row.cache_starts[id] + index;
    if (row.ready[slot]) return row.cache[slot];
    const auto read = [&](uint32_t dep, auto at) { return ask(row, dep, double(at)); };
    double value = 0;
    switch (id) {
@DISPATCH@
    default: throw invalid;
    }
    row.cache[slot] = value;
    row.ready[slot] = true;
    return value;
}
"""


_DENSE_QUERY = """
MXN_API int32_t mxn_v1_cell(void* handle, uint32_t cell, double key, double* out) noexcept {
    if (!handle || !out || cell >= public_cells.size()) return invalid;
    auto& row = *static_cast<Row*>(handle);
    try {
        const std::lock_guard<std::mutex> lock(row.mutex);
        *out = ask(row, public_cells[cell], key);
        return 0;
    } catch (Status status) { return status; }
      catch (...) { return failed; }
}
"""


_PROJECT = """
MXN_API int32_t mxn_v1_project(const void* handle, double* out, uint64_t extent,
                              uint64_t mask) noexcept {
    if (!handle || (extent && mask && !out) || (mask & ~@FULL_MASK@ULL)) return invalid;
    const auto& row = *static_cast<const Row*>(handle);
    if (extent != uint64_t(row.months) * @OUTPUT_COUNT@) return invalid;
    if (!extent || !mask) return 0;
    try {
        std::vector<double> result(extend(0, static_cast<size_t>(extent)));
        for (int64_t month = 0; month < row.months; ++month) {
            std::array<double, @CELL_COUNT@> values{};
            std::array<bool, @CELL_COUNT@> ready{};
            const auto ask = [&](const auto& self, size_t slot, int64_t key) -> double {
                if (slot >= values.size() || key != (axis_keyed[slot] ? month : 0)) throw invalid;
                if (ready[slot]) return values[slot];
                [[maybe_unused]] const auto read = [&](size_t dep, int64_t at) {
                    return self(self, dep, at);
                };
                double value = 0;
                switch (slot) {
@SCHEDULE@
                default: throw invalid;
                }
                values[slot] = value;
                ready[slot] = true;
                return value;
            };
            auto* dest = result.data() + size_t(month) * @OUTPUT_COUNT@;
@PUBLISH@
        }
        for (size_t start = 0; start < result.size(); start += @OUTPUT_COUNT@)
            for (size_t column = 0; column < @OUTPUT_COUNT@; ++column)
                if (mask & (uint64_t{1} << column)) out[start + column] = result[start + column];
        return 0;
    } catch (Status status) { return status; }
      catch (...) { return failed; }
}
"""


def _dense(emitter, ordinals):
    axes = {"int": "'t'", "float": "'f'", "scalar": "'s'"}
    axis_names = ", ".join(axes[emitter.axis[symbol]] for symbol in ordinals)
    declarations = [f"constexpr std::array<char, {len(ordinals)}> axes{{{axis_names}}};"]
    public = ", ".join(str(ordinals[emitter.by_name[name]]) for name in emitter.roots)
    declarations.append(f"constexpr std::array<uint32_t, {len(emitter.roots)}> public_cells{{{public}}};")
    dispatch = []
    for symbol, index in ordinals.items():
        key = {"int": "static_cast<int64_t>(index), ", "float": "key, ",
               "scalar": ""}[emitter.axis[symbol]]
        dispatch.append(f"    case {index}: value = double(op_{symbol}(row, {key}read)); break;")
    return declarations, _DENSE_READ.replace("@DISPATCH@", "\n".join(dispatch))


def _scheduled(emitter, ordinals, schedule):
    order, roots = schedule["order"], schedule["outputs"]
    dispatch = []
    for symbol in order:
        key = "month, " if emitter.axis[symbol] == "int" else ""
        dispatch.append(f"                case {ordinals[symbol]}: "
                        f"value = double(op_{symbol}(row, {key}read)); break;")
    publish = [f"            if (mask & {1 << i}ULL) dest[{i}] = ask(ask, {ordinals[root]}, month);"
               for i, root in enumerate(roots)]
    return (_PROJECT.replace("@OUTPUT_COUNT@", str(len(roots)))
            .replace("@FULL_MASK@", str((1 << len(roots)) - 1))
            .replace("@CELL_COUNT@", str(len(ordinals)))
            .replace("@SCHEDULE@", "\n".join(dispatch))
            .replace("@PUBLISH@", "\n".join(publish)))


def generate(program, mode, *, outputs=()):
    """Return C++17 source and the matching per-row ABI manifest."""
    emitter = _Emitter(program)
    manifest = emitter.select(mode, outputs)
    fields = manifest["inputs"] = _native_fields(manifest)
    slots = {item["symbol"]: i for i, item in enumerate(fields)}
    operations = manifest["operations"]
    symbols = manifest["cacheable"] if mode == "dense" else manifest["schedule"]["order"]
    privates = [symbol for symbol in operations if emitter.axis[symbol] == "private"]
    ordinals = {symbol: i for i, symbol in enumerate(symbols)}
    dense = mode == "dense"
    field_list = ", ".join(
        f"{{{str(item['monthly']).lower()}, '{item['type'][0]}', {str(item['selector']).lower()}}}"
        for item in fields
    )
    lines = [_COMMON, f"constexpr bool needs_tau = {str(manifest['tau']).lower()};",
             f"constexpr std::array<Field, {len(fields)}> fields{{{{{field_list}}}}};"]
    if dense:
        declarations, lookup = _dense(emitter, ordinals)
        lines.extend(declarations)
    else:
        keyed = ", ".join(str(emitter.axis[symbol] == "int").lower() for symbol in symbols)
        lines.append(f"constexpr std::array<bool, {len(symbols)}> axis_keyed{{{keyed}}};")
    lines.extend(("struct Row {", "    uint32_t months{};",
                  f"    std::array<size_t, {len(fields)}> starts{{}};",
                  "    std::vector<double> values;"))
    if dense:
        lines.extend(("    std::vector<double> tau, cache;", "    std::vector<bool> ready;",
                      f"    std::array<size_t, {len(symbols)}> cache_starts{{}};",
                      "    std::mutex mutex;"))
    lines.append("};")
    lines.append("""
[[maybe_unused]] static double input_at(const Row& row, size_t slot, int64_t key) {
    if (key < 0 || uint64_t(key) >= row.months) throw invalid;
    return row.values[row.starts[slot] + size_t(key)];
}
[[maybe_unused]] static double selected_input_at(const Row& row, size_t slot,
                                                 std::array<int64_t, 2> keys) {
    if (keys[1] != integer(row.values[row.starts[slot] + row.months])) throw invalid;
    return input_at(row, slot, keys[0]);
}""")
    for symbol in (*privates, *symbols):
        lines.extend(emitter.operation(symbol, slots, ordinals))
    if dense:
        lines.append(lookup)
    lines.append(_BIND.replace("@BIND_MODE@", _DENSE_BIND if dense else ""))
    lines.append(_DENSE_QUERY if dense else _scheduled(emitter, ordinals, manifest["schedule"]))
    return "\n".join(lines), manifest
