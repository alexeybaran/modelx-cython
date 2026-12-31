"""Emit the M1 CPU C++17 calculation and its selected C ABI."""

import ast
import hashlib
import json
import math
import operator
from pathlib import Path
from sys import float_info
from typing import NamedTuple

from .planner import verify


def lower_expression(expression, name, call, *, sequenced=False):
    """Translate an expression for the legacy private bridge."""
    operators = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}

    def binary(left, right, operator):
        left_code, right_code = lower(left), lower(right)
        both_call = sequenced and all(any(isinstance(node, ast.Call) for node in ast.walk(side))
                                      for side in (left, right))
        if both_call:
            result = operator("left", "right")
            return (f"([&] {{ const auto left = {left_code}; const auto right = {right_code}; "
                    f"return {result}; }}())")
        return operator(left_code, right_code)

    def index(node):
        # The planner admits only integral coordinates and single-month shifts.
        offsets = {"t": name("t"), "t - 1": f"({name('t')} - 1)", "t + 1": f"({name('t')} + 1)"}
        return offsets[ast.unparse(node)]

    def lower(node):
        match node:
            case ast.Constant(value=value) if type(value) in (int, float):
                return repr(float(value))
            case ast.Name(id=identifier):
                return f"static_cast<double>({name(identifier)})" if identifier in ("t", "H") else name(identifier)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return f"(-({lower(operand)}))"
            case ast.UnaryOp(op=ast.UAdd(), operand=operand):
                return f"(+({lower(operand)}))"
            case ast.BinOp(left=left, op=ast.Div(), right=right):
                return binary(left, right, lambda a, b: f"(static_cast<double>({a}) / {b})")
            case ast.BinOp(left=left, op=operator, right=right) if type(operator) in operators:
                return binary(left, right, lambda a, b: f"({a} {operators[type(operator)]} {b})")
            case ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]):
                return f"({name(left.id)} == {name(right.id) if isinstance(right, ast.Name) else right.value})"
            case ast.IfExp(test=test, body=body, orelse=otherwise):
                return f"({lower(test)} ? {lower(body)} : {lower(otherwise)})"
            case ast.Call(func=ast.Name(id=identifier), args=args, keywords=[]):
                return call(identifier, tuple(map(index, args)))
        raise ValueError(f"unsupported C++ expression: {ast.unparse(node)}")

    return lower(ast.parse(expression, mode="eval").body)


_FINITE = (-float_info.max, float_info.max)
_INDEX = (-2**31, 2**31 - 1)
_INPUT_BOUNDS = {"g": (-1, _FINITE[1]), "t": _INDEX, "H": _INDEX}
_ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


class _Properties(NamedTuple):
    bounds: tuple
    read: bool = False
    fault: bool = False
    may_overflow: bool = False
    ordered_discovery: bool = False


def _formula_properties(formula, properties, call_has_effect):
    op, *parts = formula
    if op == "num":
        value = float(parts[0])
        result = _Properties((value, value))
    elif op == "input":
        result = _Properties(_INPUT_BOUNDS.get(parts[0], _FINITE))
    elif op == "call":
        result = _Properties(_FINITE, read=call_has_effect(parts[0]))
    else:
        left, right = (_formula_properties(child, properties, call_has_effect) for child in parts[-2:])
        if op == "if":
            bounds = (min(left.bounds[0], right.bounds[0]), max(left.bounds[1], right.bounds[1]))
            may_overflow = False
        else:
            corners = [] if op == "/" and right.bounds[0] <= 0 <= right.bounds[1] else [
                _ARITHMETIC[op](a, b) for a in left.bounds for b in right.bounds
            ]
            may_overflow = not corners or not all(map(math.isfinite, corners))
            bounds = _FINITE if may_overflow else (min(corners), max(corners))
        result = _Properties(bounds, left.read or right.read, left.fault or right.fault or may_overflow,
                             may_overflow, left.ordered_discovery or right.ordered_discovery
                             or (op != "if" and left.fault and right.read))
    properties[id(formula)] = result
    return result


def needs_ordered_discovery(formula):
    """Whether arithmetic can fail before a subsequent Cell demand."""
    return _formula_properties(formula, {}, lambda _: True).ordered_discovery


def lower_formula(formula, name, call, *, check=None, stopped=None, call_has_effect=None):
    """Lower a typed FP64 formula whose completed value is checked by its caller."""
    properties = {}
    _formula_properties(formula, properties, call_has_effect or (lambda _: True))

    def effectful(node):
        info = properties[id(node)]
        return info.read or (check is not None and info.fault)

    def render(node, defer):
        op, *parts = node
        if op == "num":
            return repr(float(parts[0]))
        if op == "input":
            identifier, = parts
            value = name(identifier)
            return f"static_cast<double>({value})" if identifier in ("t", "H") else value
        if op == "call":
            target, shift = parts
            if shift is None:
                return call(target, ())
            t = name("t")
            return call(target, (t if shift == 0 else f"({t} {'+' if shift > 0 else '-'} {abs(shift)})",))
        if op == "if":
            limit, yes, no = parts
            right = name("H") if limit == "H" else "0"
            return f"({name('t')} == {right} ? {render(yes, defer)} : {render(no, defer)})"

        left, right = parts
        own_check = check is not None and not defer and properties[id(node)].may_overflow
        # Nonfinite values propagate except through a denominator. Delay a check only
        # when no later operand can fail or demand a Cell before the receiving check.
        catches = own_check or defer
        a, b = render(left, catches and not effectful(right)), render(right, catches and op != "/")

        def operation(a, b):
            if op == "/":
                a = f"static_cast<double>({a})"
            result = f"({a} {op} {b})"
            return check(result) if own_check else result

        if effectful(left) and effectful(right):
            abort = f" if ({stopped}) return 0.0;" if stopped else ""
            return (f"([&] {{ const auto left = {a};{abort} const auto right = {b}; "
                    f"return {operation('left', 'right')}; }}())")
        return operation(a, b)

    return render(formula, True)


def _literal(value):
    escaped = (chr(byte) if 32 <= byte <= 126 and byte not in (34, 92) else f'\\{byte:03o}'
               for byte in value.encode('utf-8'))
    return '"' + ''.join(escaped) + '"'


_METHODS = """
struct Slot {
    enum { empty, active, ready } state = empty;
    double value;
};

struct Inputs {
    double opening;
    int32_t H;
    double g;
    uint32_t counts[4]{};

    static double checked(double value) {
        if (!std::isfinite(value)) throw int(MX_NUMERIC);
        return value;
    }

    static double complete(Slot& slot, double value) {
        slot.value = checked(value);
        slot.state = Slot::ready;
        return value;
    }

    template <class Formula>
    double demand(Slot& slot, Formula formula) {
        if (slot.state == Slot::ready) return slot.value;
        if (slot.state == Slot::active) throw int(MX_INPUT);
        slot.state = Slot::active;
        ++counts[0];
        return complete(slot, formula());
    }

    double scheduled(const Slot& slot, bool count) {
        if (slot.state != Slot::ready) throw int(MX_INPUT);
        if (count) ++counts[2];
        return slot.value;
    }

    static void produce(Slot& slot, double value) {
        if (slot.state != Slot::empty) throw int(MX_INPUT);
        complete(slot, value);
    }
};

struct Evaluation {
    int status;
    double value;
};

template <class Program, class Query>
Evaluation evaluate(Program&& program, Query query, uint32_t* stats = nullptr) {
    try {
        const double value = query(program);
        if (stats) std::memcpy(stats, program.counts, sizeof program.counts);
        return {MX_OK, value};
    } catch (int status) {
        return {status, 0};
    }
}

bool valid_inputs(double opening, uint32_t horizon, double growth) {
    return horizon <= MX_MONTHS && std::isfinite(opening) &&
           std::isfinite(growth) && growth > -1;
}
"""


def _forward_loop(region):
    first = "(H == 0)" if region.get("skip_empty_forward") else "0"
    return f"int32_t t = {first}; t <= H; ++t"


def _propagates_nonfinite(formula):
    op, *parts = formula
    if op in ("num", "input", "call"):
        return True
    if op == "/":
        right = parts[-1]
        if right[0] != "num" or not math.isfinite(right[1]) or right[1] == 0:
            return False
    return op in ("+", "-", "*", "/", "if") and all(map(_propagates_nonfinite, parts[-2:]))


def _prefix_program(number, cells, domains, report, reverse, counted, region):
    """One owner per active value, one recursive consumer, no per-slot tags."""
    indices = {name: i for i, name in enumerate(cells)}
    order, root = region["order"], report["root"]
    carried = region["carried"]
    # Dense planning proves every active coordinate feeds the report. On pure
    # uncounted paths, propagating arithmetic can defer faults to that result.
    defer = not counted and all(map(_propagates_nonfinite, cells.values()))

    def checked(value):
        return f"checked({value})"

    def location(name, t):
        subscript = "" if name in carried else f"[{t}]"
        return f"series_{indices[name]}{subscript}"

    def call(name, args):
        if name == root:
            return "tail" if reverse else f"consume({args[0]})"
        if not args:
            return repr(float(cells[name][1]))
        read = location(name, args[0])
        return f"(++counts[2], {read})" if counted and name == order[-1] else read

    def expression(name):
        value = lower_formula(cells[name], str, call, check=None if defer else checked,
                              call_has_effect=lambda target: (target == root and not reverse)
                              or (counted and target == order[-1]))
        return value if defer else checked(value)

    # A worker can reuse dense storage because every active read follows a write.
    lines = [f"struct Program_{number} : Inputs {{",
             "    void reset(Inputs row) { static_cast<Inputs&>(*this) = row; }"]
    for name in order:
        lines.append(f"    double {location(name, 'MX_MONTHS + 1')}{{}};")
    if not reverse:
        lines += ["    double consume(int32_t t) {", "        ++counts[0];" if counted else "",
                  f"        return {expression(root)};", "    }"]
    lines.append("    double project() {")
    if reverse:
        lines.append("        double tail = 0;")
    # Month zero is the only boundary at which the producer domains differ.
    lines.append("        int32_t t = 0;")
    initial = "if (H)" if region["skip_empty_forward"] else ""
    for start, header in enumerate((initial, "for (t = 1; t <= H; ++t)")):
        lines.append(f"        {header} {{")
        for name in order:
            if domains[name] <= start:
                lines.append(f"            {location(name, 't')} = {expression(name)};")
                if counted and name == order[-1]:
                    lines.append("            ++counts[1];")
        lines.append("        }")
    if reverse:
        # The planner proves exactly one root(t+1) read before H and none at H.
        lines += ["        for (t = H; t >= 0; --t) {",
                  f"            tail = {expression(root)};",
                  "            ++counts[3];" if counted else "", "        }", f"        return {checked('tail') if defer else 'tail'};"]
    else:
        lines.append(f"        return {checked('consume(0)') if defer else 'consume(0)'};")
    lines += ["    }", "};"]
    return "\n".join(lines)


def _program(number, cells, domains, report, schedule, counted, region):
    if region.get("dense"):
        return _prefix_program(number, cells, domains, report, schedule == "reverse", counted, region)
    indices = {cell: i for i, cell in enumerate(cells)}
    forward = region.get('order', report['forward']) if report and schedule != 'ordinary' else []
    reverse = report['reverse'] if report and schedule == 'reverse' else []
    lines = [f"struct Program_{number} : Inputs {{",
             f"    void reset(Inputs row) {{ *this = Program_{number}{{row}}; }}"]
    for cell, formula in cells.items():
        index = indices[cell]
        lower = domains[cell]
        subscript = "[t]" if lower is not None else ""
        slot = f"slot_{index}{subscript}"
        parameters = "int32_t t" if lower is not None else ""
        expression = lower_formula(formula, str, lambda callee, args: f"cell_{indices[callee]}({', '.join(args)})",
                                   check=lambda value: f"checked({value})")
        lines += [f"    Slot slot_{index}{'[MX_MONTHS + 1]' if subscript else ''}{{}};",
                  f"    double formula_{index}({parameters}) {{"]
        if parameters:
            lines.append("        (void)t;")
        lines += [f"        return {expression};", "    }", f"    double cell_{index}({parameters}) {{"]
        if lower is not None:
            lines.append(f"        if (t < {lower} || t > H) throw int(MX_INPUT);")
        if cell in forward or cell in reverse:
            counted = str(bool(forward and cell == forward[-1])).lower()
            lines.append(f"        return scheduled({slot}, {counted});")
        else:
            args = "t" if subscript else ""
            lines.append(f"        return demand({slot}, [&] {{ return formula_{index}({args}); }});")
        lines.append("    }")

    if report:
        lines.append("    double project() {")
        for stage, header, counter in ((forward, _forward_loop(region), 1),
                                       (reverse, 'int32_t t = H; t >= 0; --t', 3)):
            if stage:
                lines.append(f"        for ({header}) {{")
                for cell in stage:
                    index = indices[cell]
                    lower = domains[cell]
                    lines += [f"            if (t >= {lower}) {{",
                              f"                produce(slot_{index}[t], formula_{index}(t));"]
                    if cell == stage[-1]:
                        lines.append(f"                ++counts[{counter}];")
                    lines.append("            }")
                lines.append("        }")
        lines.append(f"        return cell_{indices[report['root']]}({report['at']});")
    else:
        lines.append("    double cell(const char* name, int32_t month) {")
        for cell, index in indices.items():
            if domains[cell] is None:
                lines += [f"        if (std::strcmp(name, {_literal(cell)}) == 0) {{",
                          "            if (month != -1) throw int(MX_INPUT);",
                          f"            return cell_{index}();", "        }"]
            else:
                lines += [f"        if (std::strcmp(name, {_literal(cell)}) == 0)",
                          f"            return cell_{index}(month);"]
        lines.append("        throw int(MX_INPUT);")
    return '\n'.join(lines + ['    }', '};'])


_FIXED_ABI = """
extern "C" int mx_project_v1(const mx_request_v1* q, mx_result_v1* out) {
    if (!q || !out || q->bytes != sizeof(*q) || out->bytes != sizeof(*out)) return MX_ABI;
    const uint32_t n = q->count;
    if (n > MX_ROWS || (n && !q->rows) || q->workers < 1 || q->workers > 8 ||
        !valid_inputs(0, 0, q->growth)) return MX_INPUT;
    if (n > out->capacity || (n && !out->values)) return MX_CAPACITY;
    for (uint32_t i = 0; i < n; ++i)
        if (!valid_inputs(q->rows[i].opening, q->rows[i].months, q->growth)) return MX_INPUT;

    auto project = [q, program = Program_0{}](uint32_t i) mutable {
        const auto row = q->rows[i];
        program.reset({row.opening, static_cast<int32_t>(row.months), q->growth});
        return evaluate(program, [](auto& p) { return p.project(); });
    };
    Evaluation pending[MX_ROWS];
    uint32_t team = 1;
    if (q->workers == 1 || !n) {
        for (uint32_t i = 0; i < n; ++i) pending[i] = project(i);
    } else {
        #pragma omp parallel num_threads(q->workers) firstprivate(project)
        {
            #pragma omp single
            team = omp_get_num_threads();
            #pragma omp for schedule(static)
            for (int32_t i = 0; i < static_cast<int32_t>(n); ++i) pending[i] = project(i);
        }
    }
    for (uint32_t i = 0; i < n; ++i)
        if (pending[i].status != MX_OK) return pending[i].status;
    for (uint32_t i = 0; i < n; ++i) out->values[i] = pending[i].value;
    out->revision = q->revision;
    out->workers_used = team;
    return MX_OK;
}
"""


_BATCH_HEADER = """#ifndef MX_REPORT_BATCH_V1_H
#define MX_REPORT_BATCH_V1_H
#include <stdint.h>

enum { MX_BATCH_OK, MX_BATCH_ABI, MX_BATCH_INPUT, MX_BATCH_CAPACITY, MX_BATCH_NUMERIC };
enum { MX_BATCH_ROWS = 1024, MX_BATCH_MONTHS = 120 };
typedef struct {
    const char* receiver;
    int64_t key;
    double opening;
    uint32_t months;
} mx_batch_row_v1;
typedef struct {
    uint32_t bytes, count;
    uint64_t revision;
    const char* report;
    double growth;
    const mx_batch_row_v1* rows;
} mx_batch_request_v1;
typedef struct {
    uint32_t bytes, capacity;
    double* values;
    uint64_t revision;
} mx_batch_result_v1;

/* Outputs follow request order, including duplicate receiver/key rows, whose inputs
   must match. Caller owns disjoint buffers until return. A failure publishes nothing. */
#ifdef __cplusplus
extern "C"
#endif
#if defined(_WIN32)
#ifdef MX_BUILD_DLL
__declspec(dllexport)
#endif
#else
__attribute__((visibility("default")))
#endif
int mx_report_batch_v1(const mx_batch_request_v1* q, mx_batch_result_v1* out);
#endif
"""


_BATCH_LIMITS = """
enum { MX_OK = MX_BATCH_OK, MX_ABI = MX_BATCH_ABI, MX_INPUT = MX_BATCH_INPUT,
       MX_CAPACITY = MX_BATCH_CAPACITY, MX_NUMERIC = MX_BATCH_NUMERIC, MX_MONTHS = MX_BATCH_MONTHS };
"""


_BATCH_ABI = """
extern "C" int mx_report_batch_v1(const mx_batch_request_v1* q, mx_batch_result_v1* out) {
    if (!q || !out || q->bytes != sizeof(*q) || out->bytes != sizeof(*out)) return MX_ABI;
    const uint32_t n = q->count;
    if (n > MX_BATCH_ROWS || (n && !q->rows) || !q->report ||
        std::strcmp(q->report, REPORT_NAME) != 0 || !valid_inputs(0, 0, q->growth))
        return MX_INPUT;
    if (n > out->capacity || (n && !out->values)) return MX_CAPACITY;

    const Receiver* selected[MX_BATCH_ROWS];
    for (uint32_t i = 0; i < n; ++i) {
        const auto& row = q->rows[i];
        selected[i] = resolve(row.receiver);
        if (!selected[i] || row.key < 0 || !valid_inputs(row.opening, row.months, q->growth))
            return MX_INPUT;
        for (uint32_t j = 0; j < i; ++j) {
            const auto& prior = q->rows[j];
            if (selected[j] == selected[i] && prior.key == row.key) {
                if (prior.months != row.months ||
                    std::memcmp(&prior.opening, &row.opening, sizeof(row.opening)) != 0)
                    return MX_INPUT;
                break;
            }
        }
    }

    double pending[MX_BATCH_ROWS];
    for (uint32_t i = 0; i < n; ++i) {
        const auto& row = q->rows[i];
        const Evaluation value = selected[i]->project(row.opening, row.months, q->growth);
        if (value.status != MX_OK) return value.status;
        pending[i] = value.value;
    }
    for (uint32_t i = 0; i < n; ++i) out->values[i] = pending[i];
    out->revision = q->revision;
    return MX_OK;
}
"""


def _batch_receivers(receivers):
    entries = ',\n'.join(f'    {{{_literal(name)}, &project<Program_{i}>}}'
                         for i, name in enumerate(receivers))
    return f"""
template <class Program>
Evaluation project(double opening, uint32_t horizon, double growth) {{
    return evaluate(Program{{{{opening, static_cast<int32_t>(horizon), growth}}}},
                    [](auto& program) {{ return program.project(); }});
}}

struct Receiver {{
    const char* name;
    Evaluation (*project)(double, uint32_t, double);
}};

const Receiver receivers[] = {{
{entries}
}};

const Receiver* resolve(const char* name) {{
    if (name)
        for (const auto& receiver : receivers)
            if (std::strcmp(name, receiver.name) == 0) return &receiver;
    return nullptr;
}}
"""


def _keyed_abi(receivers, report):
    operation = "report" if report else "cell"
    month = "" if report else "int32_t month, "
    signature = (f'int mx_{operation}_v1(const char* receiver, int64_t key, double opening,\n'
                 f'                 uint32_t horizon, double growth, const char* {operation},\n'
                 f'                 {month}double* value, uint32_t* stats)')
    header = f"""#ifndef MX_{operation.upper()}_V1_H
#define MX_{operation.upper()}_V1_H
#include <stdint.h>
#ifndef MX_M1_STATUS
#define MX_M1_STATUS
enum {{ MX_OK, MX_ABI, MX_INPUT, MX_CAPACITY, MX_NUMERIC }};
enum {{ MX_MONTHS = 120 }};
#endif

/* Nullary Cell requests use month -1. A nonnull stats buffer holds four counts:
   method evaluations, final forward Cell writes and reads, and final reverse Cell writes.
   Caller owns disjoint buffers. A failing request leaves both outputs unchanged. */
#ifdef __cplusplus
extern "C"
#endif
#if defined(_WIN32)
#ifdef MX_BUILD_DLL
__declspec(dllexport)
#endif
#else
__attribute__((visibility("default")))
#endif
{signature};
#endif
"""
    invocation = "program.project()" if report else "program.cell(cell, month)"
    capture = "" if report else "&"
    lines = [f'extern "C" {signature} {{',
             '    if (!value) return MX_ABI;',
             f'    if (!receiver || !{operation} || key < 0 || !valid_inputs(opening, horizon, growth))',
             '        return MX_INPUT;']
    if report:
        lines.append(f'    if (std::strcmp(report, {_literal(report["name"])}) != 0) return MX_INPUT;')
    lines += [f'    const auto query = [{capture}](auto& program) {{ return {invocation}; }};',
              '    const Inputs row{opening, static_cast<int32_t>(horizon), growth};',
              '    Evaluation pending;']
    for index, receiver in enumerate(receivers):
        branch = 'else if' if index else 'if'
        lines += [f'    {branch} (std::strcmp(receiver, {_literal(receiver)}) == 0)',
                  f'        pending = evaluate(Program_{index}{{row}}, query, stats);']
    lines += ['    else return MX_INPUT;', '    if (pending.status != MX_OK) return pending.status;',
              '    *value = pending.value;',
              '    return MX_OK;', '}']
    return f'mx_{operation}.h', header, '\n'.join(lines) + '\n'


_CELL_CLI = """#include "mx_cell.h"
#include <iomanip>
#include <iostream>
#include <sstream>

template <class Number>
bool parse(const char* text, Number& value) {
    std::istringstream stream(text);
    return (stream >> value) && (stream >> std::ws).eof();
}

int main(int argc, char** argv) {
    if (argc != 7 && argc != 8) return 1;
    int64_t key;
    int32_t horizon;
    int32_t month = -1;
    double opening, growth, value;
    if (!parse(argv[2], key) || !parse(argv[3], opening) || !parse(argv[4], horizon) || horizon < 0 ||
        !parse(argv[5], growth) || (argc == 8 && (!parse(argv[7], month) || month < 0))) return 1;
    const int status = mx_cell_v1(argv[1], key, opening, horizon, growth, argv[6], month, &value, nullptr);
    if (status != MX_OK) return 10 + status;
    std::cout << std::setprecision(17) << value << '\\n';
}
"""


def emit(plan, folder, *, binding=False, receiver=None, batch=False):
    """Return the emitted C++ source path. The fixed report ABI selects one receiver."""
    verify(plan)
    contract = plan['contract']
    if contract not in ('recursive', 'report'):
        raise ValueError(f"unsupported C++ contract: {contract}")
    report = plan['report'] if contract == 'report' else None
    if batch and (not report or binding):
        raise ValueError('the native batch ABI requires a native report plan')
    fixed = bool(report and not binding and not batch)
    receivers = plan['receivers']
    callback = plan.get('callback')
    if plan.get('uncached'):
        raise ValueError('native C++ cannot package an uncached Cell')
    if not binding and (callback == 'opening' or any(callback in cells for cells in receivers.values())):
        raise ValueError(f"native C++ cannot package a reachable Python callback: {callback}")
    if fixed:
        receiver = plan['fixed_receiver'] if receiver is None else receiver
        receivers = {receiver: receivers[receiver]}
        header_name, abi = 'mx.h', _FIXED_ABI
    else:
        if receiver is not None:
            raise ValueError('receiver selection is only supported by the fixed report ABI')
        if batch:
            header_name, header = 'mx_batch.h', _BATCH_HEADER
            abi = _BATCH_ABI.replace('REPORT_NAME', _literal(report['name']))
        else:
            header_name, header, abi = _keyed_abi(receivers, report)

    sections = [f'#include "{header_name}"\n#include <cmath>\n#include <cstring>\n']
    if fixed:
        sections.append('#include <omp.h>\n')
    sections.append('namespace {\n')
    if batch:
        sections.append(_BATCH_LIMITS)
    sections.append(_METHODS)
    for number, (name, cells) in enumerate(receivers.items()):
        sections.append(_program(number, cells, plan['domains'], report, plan['schedule'],
                                 binding or not report, plan['regions'].get(name, {})) + '\n')
    if batch:
        sections.append(_batch_receivers(receivers))
    sections.extend(['}\n', abi])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / 'generated.cpp'
    source.write_text('\n'.join(sections), encoding='utf-8')
    if not fixed:
        (folder / header_name).write_text(header, encoding='utf-8')
    if contract == 'recursive':
        (folder / 'cpp_cell_cli.cpp').write_text(_CELL_CLI, encoding='utf-8')
    exported = 'report_batch' if batch else 'project' if fixed else 'report' if report else 'cell'
    manifest = {key: plan[key] for key in ('identity', 'contract', 'schedule', 'profile')}
    manifest.update(exports=[f'mx_{exported}_v1'], receiver=receiver, receivers=list(receivers),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return source
