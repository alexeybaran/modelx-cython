"""Lower a prepared monthly schedule into the exported model package.

The schedule producer owns dependency analysis, typing and specialization.
The compiler lowers its ordered phases and binds input fields to the existing
compiled modelx space. The regular Cells entry points remain available.
"""

import json
from math import prod
from pathlib import Path
import re
import shutil

from modelx_cython.consts import MX_SPACE_MOD, SPACE_PREF
import islpy as isl
from modelx_cython._isl import (
    LOOP_PREFIX, Program, Series,
    iterators, render, _walk as _schedule_nodes,
)
from modelx_cython._isl_prefix import lower_prefixes
from modelx_cython._monthly import faults, validate_policy_bounds
from modelx_cython._monthly.reuse import dense_loops, row_update, zero_suffixes
from modelx_cython._monthly.verify import boundary_demand
from modelx_cython._monthly.execution import (
    EvaluationPolicy, _check_helper_calls, _order_initializers, _phase_reads,
)
from modelx_cython.typedefs import CY_BOOL_T, CY_FLOAT_T
from .report_contract import THRESHOLD_OPERATORS


TYPES = {'i64': 'i64', 'f64': CY_FLOAT_T, 'bool': CY_BOOL_T}
BINARY = dict(add='+', sub='-', mul='*', div='/', eq='==', ne='!=', lt='<', le='<=', gt='>', ge='>=')


def _memo_slot(keys, sizes):
    valid = ' and '.join(f'0 <= {key} < {width}' for key, width in zip(keys, sizes, strict=True))
    offset = ' + '.join(f'{key} * {prod(sizes[i+1:])}' for i, key in enumerate(keys)) or '0'
    return valid, offset


def _terminates(block):
    return any(s['s'] in ('return', 'raise') or
               (s['s'] == 'if' and _terminates(s['then']) and _terminates(s['else']))
               for s in block)


def _stream_ast(phases, dmax, tails, conditional, first, *, speculative=None, with_replay=False):
    """Schedule every row on the shared clock, keeping lazy calls in their readers."""
    opening = first.get('opening_months', 0) if isinstance(first, dict) else 0
    lower = 'L' if first else '0'
    end = f'N + {dmax}'
    series = {c['name']: Series(i, c.get('dense', {}).get('width', 0),
                                tuple(v for v in c.get('coordinates', ()) if type(v) is int),
                                c.get('dense', {}).get('triangular', False))
              for i, c in enumerate(phases)}
    if len(series) != len(phases):
        raise ValueError('Duplicate phase name')
    rows = [f'Finish[t] -> [t, {len(phases)}, 0] : {lower} <= t < {end}']
    ctx = isl.Context()
    lazy, deps = [], isl.UnionMap('{}', ctx)
    if conditional:
        rows.append(f'Begin[t] -> [t, -1, 0] : {lower} <= t < {end}')
    for i, phase in enumerate(phases):
        name, delay = phase['name'], phase['delay']
        row, tail = series[name], tails[name]
        reads = phase.get('reads', ())
        records = phase.get('accesses')
        if records is None:
            records = [dict(source=source, offsets=(lo, hi)) for source, lo, hi in reads]
        elif {tuple(r) for r in reads} != {(r['source'], *r['offsets']) for r in records}:
            raise ValueError(f'Inconsistent scheduled accesses in {name}')
        for access in records:
            source = access['source']
            lo, hi = access['offsets']
            if source not in series or type(lo) is not int or type(hi) is not int or lo > hi:
                raise ValueError(f'Invalid read of {source} in {name}')
            producer = phases[series[source].number]
            _, age = series[source].distances(row, (lo, hi), producer['delay'], delay)
            if age > producer.get('ring_depth', 0):
                raise ValueError(f'Insufficient history for {source} read by {name}')
            deps = deps.add_map(series[source].dependence(
                row, (lo, hi), months=access.get('months'), same_key=access.get('same_key', False), ctx=ctx))
        when, key = f't + {delay}', 'j' if row.width else '0'
        point = row.instance('t', 'j')
        origin = str(-delay) if dmax else lower
        rows.append(f'{point} -> [{when}, {i}, {key}] : {origin} <= t < N + {tail}{row.bounds("j")}')
        if name in conditional:
            lazy.append(point)
        elif delay or tail < dmax:
            # Padding is outside the phase's potential production window.
            rows.append(f'Z{i}[t] -> [{when}, {i}, 0] : 0 <= {when} < {end} '
                        f'and (t < {origin} or t >= N + {tail})')
    params = '[L,N]' if first else '[N]'
    order = isl.UnionMap(params + ' -> { ' + '; '.join(rows) + ' }', ctx)
    if not order.is_injective():
        raise ValueError('Two monthly operations share a timestamp')
    context = isl.Set(f'[L,N] -> {{ : -{opening} <= L <= N and N >= 0 }}'
                      if first else '[N] -> { : N >= 0 }', ctx)
    # Intersect open-ended read windows with the symbolic policy domain.
    # Check all dependencies before excluding phases evaluated on first use.
    domain = order.domain()
    plan = Program(domain, deps.intersect_domain(domain).intersect_range(domain))
    omit = domain.intersect(isl.UnionSet('{ ' + '; '.join(lazy) + ' }', ctx)) if lazy else None
    if dmax:
        delays = {phase['name']: phase['delay'] for phase in phases}
        unused = boundary_demand(domain, deps, series, delays, tails, context, speculative=speculative)
        omit = unused if omit is None else omit.union(unused)
    # Separate the interior band where every phase is past its opening
    # and before its terminal boundary. Let ISL retain all guards at both
    # ends (including policies shorter than the largest phase delay).
    # This changes only AST shape. The same order and control proof apply.
    options = (isl.UnionMap(f'[N] -> {{ [t,p,k] -> separate[0] : {dmax} <= t < N }}', ctx)
               if dmax else None)
    hot = plan.lower(order=order, context=context, omit=omit, ast_options=options)
    if not with_replay:
        return hot
    # A compact, unsplit clone for checked replay limits native code
    # growth. Both lowerings are verified against the identical map.
    cold = plan.lower(order=order, context=context, omit=omit) if dmax else hot
    return hot, cold


# Decimal rounding must use the exact input float. A rounded product can
# land exactly on a half even when the true product was just to one side.
_DECIMAL_ROUND = """
from libc.math cimport nearbyint, ceil, floor, fma

cdef inline double round_decimal(i64 *err, double value, i64 digits) noexcept nogil:
    cdef double factor = 1.0
    cdef double scaled, whole, residual
    cdef i64 i
    if 0 <= digits <= 22:
        # Every power of ten through 10**22 is exactly representable.
        for i in range(digits):
            factor *= 10.0
        scaled = value * factor
        if fabs(scaled) < 4503599627370496.0:
            whole = nearbyint(scaled)
            if fabs(scaled - whole) == 0.5:
                residual = fma(value, factor, -scaled)
                if residual > 0.0:
                    whole = ceil(scaled)
                elif residual < 0.0:
                    whole = floor(scaled)
            return whole / factor
    # Extreme scales and negative precision use the source float operation.
    with gil:
        try:
            return (<object>value).__round__(digits)
        except ArithmeticError:
            err[0] |= 64
            return 0.0

"""


# The source math library signals invalid domains and finite overflow.
# A C libm result alone would silently turn them into NaN or infinity.
_CHECKED_MATH = dict(sqrt="x < 0.0", log="x <= 0.0", log1p="x <= -1.0",
                     exp="result == INFINITY and x != INFINITY",
                     expm1="result == INFINITY and x != INFINITY")


_POWER_CACHE = """
cdef struct PowerMemo:
    double base, exponent, result

cdef inline double cached_power(i64 *err, PowerMemo *slot, bint recover, double x, double y) noexcept nogil:
    cdef double value
    # Zero is the empty marker. Both signed zeroes and NaNs always
    # take the arithmetic path. No failed result can become a hit.
    if x == slot.base and y == slot.exponent and x != 0.0:
        return slot.result
    value = pow_recover_d_(err, x, y) if recover else pow_d_(err, x, y)
    if not err[0]:
        slot.base = x
        slot.exponent = y
        slot.result = value
    return value
"""


class _Emitter:
    def __init__(self, plan, spec, space_module, space_class):
        self.plan = plan
        self.spec = spec
        self.space_module = space_module
        self.space_class = space_class
        self.fields = {field['name']: field for field in plan['inputs']['fields']}
        self.phases = plan['month']['cells']
        self.dense = {cell['name']: cell['dense'] for cell in self.phases if 'dense' in cell}
        self.local_inputs = plan.get('binding_scope') == 'policy'
        self.history = {cell['name']: (cell['ring_depth'], cell['ring_size'])
                        for cell in self.phases if cell.get('ring_size')}
        helper_reads = {node['name'] for cell in plan['pure_functions'] + plan['keyed_functions']
                        for node in _schedule_nodes(cell['stmts']) if node.get('op') == 'cur'}
        self.dense_current_ring = set()
        if not plan['month']['max_delay']:
            self.dense_current_ring = (self.dense.keys() & self.history.keys()) - helper_reads
        # Exact one-entry memoization of libm calls. A policy can have
        # many monthly reads of an annual rate. Key by the *operands*
        # after all checked expressions have run, never by a guessed date.
        self.powers = {}
        for cell in self.phases + plan['pure_functions'] + plan['keyed_functions']:
            for expr in _schedule_nodes(cell['stmts']):
                if expr.get('op') == 'pow' and expr['type'] == 'f64':
                    self.powers.setdefault(id(expr), len(self.powers))
        self.policy = EvaluationPolicy(plan)
        self.fold_groups = []
        if plan.get('fuse_reductions'):
            from modelx_cython._monthly.reductions import fuse

            if self.dense and not plan['month']['max_delay'] and plan.get('scheduler') == 'isl':
                self.fold_groups = list(fuse(self.phases, self.policy))
            if not self.fold_groups:
                raise ValueError("fuse_reductions requires at least two compatible ordered "
                                 "reductions over a common dense row with a zero-delay ISL schedule")
            plan.setdefault('report', {})['ordered_groups'] = [g['members'] for g in self.fold_groups]
        self.folds = {n: g['name'] for g in self.fold_groups for n in g['members']}
        self.prefetched = self.folds.keys() & self.policy.once
        self.decisions = [cell for cell in self.phases if cell['type'] != 'f64' and 'dense' not in cell]
        self.emitting_phase = self.replaying = False
        self.current_delay = 0

    def expr(self, node):
        op, kind = node['op'], node['type']
        def field(name):
            return self.expr(node[name])

        if op == 'const':
            value = node['value']
            if kind == 'i64':
                return f'<i64>{int(value)}'
            if kind == 'bool':
                return 'True' if value else 'False'
            if isinstance(value, str):
                return {'nan': 'NAN', 'inf': 'INFINITY', '-inf': '(-INFINITY)'}[value]
            return repr(float(value))
        if op in ('param', 'local'):
            return ('p_' if op == 'param' else 'l_') + node['name']
        if op == 'month':
            return 't'
        if op == 'comparison_float':
            return f'comparison_float(&s.err, {field("x")})'
        if op == 'cast':
            if kind == 'i64' and node['x']['type'] == 'f64':
                return f'checked_integer(&s.err, {field("x")})'
            return f'(<{TYPES[kind]}>({field("x")}))'
        if op in BINARY:
            a, b = field('a'), field('b')
            if kind == 'i64' and op in ('add', 'sub', 'mul'):
                return f'(<i64>(<u64>({a}) {BINARY[op]} <u64>({b})))'
            return f'(({a}) {BINARY[op]} ({b}))'
        if op in ('not', 'neg'):
            op_text = 'not ' if op == 'not' else '-'
            x = field('x')
            if op == 'neg' and kind == 'i64':
                return f'(<i64>(0 - <u64>({x})))'
            return f'({op_text}({x}))'
        if op in ('and', 'or'):
            return '(' + f' {op} '.join(self.expr(arg) for arg in node['args']) + ')'
        if op == 'select':
            return f'({field("a")} if {field("c")} else {field("b")})'
        if op in ('max', 'min'):
            suffix = 'd' if kind == 'f64' else 'i'
            return f'{op}_{suffix}({field("a")}, {field("b")})'
        if op == 'pow' and kind == 'f64':
            recover = bool(node.get('capture_overflow'))
            if id(node) in self.powers:
                slot = self.powers[id(node)]
                return f'cached_power(&s.err, &s.powers[{slot}], {recover}, {field("a")}, {field("b")})'
            power = 'pow_recover_d_' if recover else 'pow_d_'
            return f'{power}(&s.err, {field("a")}, {field("b")})'
        if op in ('pow', 'div_checked', 'floordiv', 'mod'):
            suffix = 'd' if kind == 'f64' else 'i'
            name = {'pow': 'ipow_i_', 'div_checked': 'divc_d_',
                    'floordiv': f'floordiv_{suffix}_', 'mod': f'mod_{suffix}_'}[op]
            return f'{name}(&s.err, {field("a")}, {field("b")})'
        if op == 'abs':
            return f'{"fabs" if kind == "f64" else "abs_i"}({field("x")})'
        if op == 'erf':
            return f'erf({field("x")})'
        if op in _CHECKED_MATH:
            return f'checked_{op}(&s.err, {field("x")})'
        if op == 'round_n':
            return f'round_decimal(&s.err, {field("x")}, {field("n")})'
        if op == 'round_i':
            return f'round_i_(&s.err, {field("x")})'
        name = node['name']
        if op == 'data_scalar':
            return f'b.v_{name}'
        if op == 'data_policy':
            return f'b.v_{name}[nd]'
        if op == 'data_table':
            shape = self.fields[name]['shape']
            per_policy = node['per_policy']
            offset = ['nd'] if per_policy else []
            dims = shape[1:] if per_policy else shape
            stride = 'b.nrows' if per_policy else '1'
            index = 'label_ix_' if self.fields[name].get('label_lookup') else 'ix_'
            for i, size in zip(node['idx'], dims):
                offset.append(f'{stride} * {index}(&s.err, {self.expr(i)}, {size})')
                stride += f' * {size}'
            return f'b.v_{name}[{" + ".join(offset)}]'
        if op == 'const_ref':
            return self.constant_reference(name)
        if op == 'cur':
            if 'check_month' in node:
                shift = self.current_delay - self.policy.delays[name]
                read = self.expr({k: v for k, v in node.items() if k != 'check_month'})
                # The failure sentinel must match the value, including bint.
                # Mixing bint and i64 makes Cython infer a Python conditional.
                failure = f'<{TYPES[kind]}>bad_coordinate(&s.err)'
                return f'({read} if {field("check_month")} == t + ({shift}) else {failure})'
            if name in self.dense:
                width = self.dense[name]["width"]
                if self.dense[name].get("triangular"):
                    width = f"min({width}, t + 1)"
                return f'current_{name}(s, t, dense_key(s, {field("index")}, {width}))'
            if name in self.policy.once:
                target = 'bound_input' if ('phase', name) in self.policy.bound_inputs else 'phase'
                return f'{target}_{name}(b, nd, s, t)'
            if name in self.policy.conditional_phases:
                shift = self.current_delay - self.policy.delays[name]
                return f'conditional_{name}(b, nd, s, t + ({shift}))'
            return f'current_{name}(s)'
        if op == 'hist':
            index = f', {field("index")}' if name in self.dense else ''
            return f'h_{name}(s, {field("t")}, t + ({int(node["shift"])}){index})'
        if op in ('prefix_hit', 'prefix_value'):
            sizes = self.policy.memoized_keys.get(('call_keyed', name))
            if not sizes:
                return '0'
            valid, i = _memo_slot([field('index'), *map(self.expr, node.get('fixed', ()))], sizes)
            if op == 'prefix_hit':
                return f'({valid} and s.memo_valid_{name}[{i}])'
            return f's.memo_value_{name}[{i}]'
        if op in ('call_pure', 'call_keyed'):
            args = ''.join(', ' + self.expr(a) for a in node['args'])
            axis = field('t') if op == 'call_pure' else 't'
            if id(node) in self.policy.slot:
                return f'reuse_{self.policy.slot[id(node)]}(b, nd, s, {axis}{args})'
            prefix = 'cached' if node.get('cached') else op
            if (op, name) in self.policy.memoized_keys:
                prefix = f'memo_{op}'
            if (op, name) in self.policy.bound_inputs:
                prefix = 'bound_input'
            return f'{prefix}_{name}(b, nd, s, {axis}{args})'
        raise ValueError(f'Unsupported operation {op}')

    def constant_reference(self, name):
        # A phase only runs after the horizon has been evaluated successfully.
        if name in self.policy.lazy_constants and not (self.emitting_phase and name == self.plan['horizon']['constant']):
            return f'lazy_constant_{name}(b, nd, s, 0)'
        return f's.k_{name}'

    def statements(self, block, indent):
        # A checked predicate can return a sentinel that keeps a loop
        # running forever. Stop the Cell before executing that iteration.
        return render(block, self._statement, indent, self.expr, 'l_', ('if s.err:', '    return 0'))

    def _statement(self, stmt):
        tag = stmt['s']
        if tag in ('let', 'set_param'):
            prefix = 'l' if tag == 'let' else 'p'
            yield f'{prefix}_{stmt["name"]} = {self.expr(stmt["x"])}'
        elif tag == 'raise':
            yield 's.err |= 8'
            yield 'if not s.cell_error:'
            yield f'    s.cell_error = {int(stmt["cell_id"])}'
            yield 'return 0'
        elif tag in ('return', 'eval'):
            yield ('return ' if tag == 'return' else '') + self.expr(stmt['x'])
        elif tag == 'save_current':
            yield f's.v_{stmt["name"]} = {self.expr(stmt["x"])}'
        elif tag == 'prefix_store':
            name = stmt['name']
            sizes = self.policy.memoized_keys.get(('call_keyed', name))
            if sizes:
                valid, i = _memo_slot([self.expr(stmt['index']), *map(self.expr, stmt.get('fixed', ()))], sizes)
                yield f'if {valid}:'
                yield f'    s.memo_value_{name}[{i}] = {self.expr(stmt["x"])}'
                yield f'    s.memo_valid_{name}[{i}] = not s.err'
        elif tag in ('break', 'continue'):
            yield tag
        else:
            raise ValueError(f'Unsupported statement {tag}')

    def function(self, role, cell):
        name = cell['name']
        type_name = TYPES[cell['type']]
        arguments = 'Book *b, i64 nd, Eval *s, i64 t'
        if role == 'call_pure':
            args = [(param, 'i64') for param in cell['params'][1:]]
        elif role == 'call_keyed':
            args = [(p, TYPES[ty]) for p, ty in zip(cell['params'], cell['abi'])]
        elif role == 'phase' and name in self.dense:
            args = [(self.dense[name]['name'], 'i64')]
        else:
            args = []
        signature = arguments + ''.join(f', {ty} p_{param}' for param, ty in args)
        lines = [f'cdef inline {type_name} {role}_{name}({signature}) noexcept nogil:']
        lines.extend(f'    cdef {TYPES[l["type"]]} l_{l["name"]} = 0' for l in cell['locals'])
        self.emitting_phase = role in ('phase', 'fold')
        self.current_delay = cell.get('delay', 0)
        indent = '    '
        if role == 'phase' and name in self.prefetched:
            lines.extend(['    if Eval is State:', f'        return s.v_{name}', '    else:'])
            indent += '    '
        lines.extend(self.statements(cell['stmts'], indent))
        self.emitting_phase = False
        if not _terminates(cell['stmts']):
            lines.append('    return 0')
        lines.append('')
        for i, (key, _, _) in enumerate(self.policy.shared):
            if key != (role, name):
                continue
            params = ''.join(', p_' + p for p, _ in args)
            test = f'not s.valid_{i}' + (f' or t != s.date_{i}' if role == 'call_pure' else '')
            lines.extend([f'cdef inline {type_name} reuse_{i}({signature}) noexcept nogil:',
                          f'    if {test}:',
                          f'        s.shared_{i} = {role}_{name}(b, nd, s, t{params})',
                          f'        s.valid_{i} = not s.err'])
            if role == 'call_pure':
                lines.append(f'        s.date_{i} = t')
            lines.extend([f'    return s.shared_{i}', ''])
        if cell in self.policy.cached:
            call = ', '.join(['b', 'nd', 's', 't', *('p_' + p for p, _ in args)])
            lines.append(f'cdef inline {type_name} cached_{name}({signature}) noexcept nogil:')
            if width := self.policy.month_histories.get((role, name)):
                lines.extend([f'    cdef i64 slot = (<u64>t) & {width - 1}',
                              f'    if not s.valid_month_{name}[slot] or s.time_{name}[slot] != t:',
                              f'        s.value_{name}[slot] = call_pure_{name}({call})',
                              f'        s.time_{name}[slot] = t',
                              f'        s.valid_month_{name}[slot] = not s.err',
                              f'    return s.value_{name}[slot]\n'])
            else:
                lines.extend([f'    if t == -1 or s.time_{name} != t:',
                              f'        s.value_{name} = call_pure_{name}({call})',
                              f'        s.time_{name} = -1 if s.err else t', f'    return s.value_{name}\n'])
        if role == 'constant' and name in self.policy.lazy_constants:
            lines.extend([f'cdef inline {type_name} lazy_constant_{name}({signature}) noexcept nogil:',
                          f'    if not s.ready_{name}:',
                          f'        s.k_{name} = constant_{name}(b, nd, s, 0)',
                          f'        s.ready_{name} = not s.err', f'    return s.k_{name}', ''])
        if role == 'phase' and name in self.policy.cached_phases:
            end = self.phase_end(name)
            lower = self.phase_start(name)
            phase = f'bound_input_{name}' if (role, name) in self.policy.bound_inputs else f'phase_{name}'
            lines.extend([f'cdef inline {type_name} conditional_{name}({signature}) noexcept nogil:',
                          f'    if not s.done_{name}:',
                          f'        s.v_{name} = {phase}(b, nd, s, t) if {lower} <= t < {end} else 0',
                          f'        s.done_{name} = not s.err', f'    return s.v_{name}', ''])
        if (role, name) in self.policy.memoized_keys:
            sizes = self.policy.memoized_keys[role, name]
            keys = ['p_' + param for param, _ in args]
            call = f'{role}_{name}({", ".join(["b", "nd", "s", "t", *keys])})'
            valid, offset = _memo_slot(keys, sizes)
            lines.extend([f'cdef inline {type_name} memo_{role}_{name}({signature}) noexcept nogil:',
                          '    cdef i64 offset'])
            if role == 'call_pure':
                lines.extend([f'    if s.memo_month_{name} != t:',
                              f'        memset(&s.memo_valid_{name}[0], 0, sizeof(s.memo_valid_{name}))',
                              f'        s.memo_month_{name} = t'])
            if valid:
                lines.extend([f'    if not ({valid}):', f'        return {call}'])
            lines.extend([f'    offset = {offset}',
                          f'    if not s.memo_valid_{name}[offset]:',
                          f'        s.memo_value_{name}[offset] = {call}',
                          f'        s.memo_valid_{name}[offset] = not s.err',
                          f'    return s.memo_value_{name}[offset]', ''])
        if (role, name) in self.policy.bound_inputs:
            width = self.policy.bound_inputs[role, name]
            offset = '' if self.local_inputs else f'nd * {width} + '
            index = 'p_' + cell['params'][0] if role == 'call_keyed' else 't'
            call_args = 'b, nd, s, t, ' + index if role == 'call_keyed' else 'b, nd, s, t'
            lines.extend([f'cdef inline double bound_input_{name}({signature}) noexcept nogil:',
                          '    cdef double value',
                          f'    if b.assumption_{name} != NULL and 0 <= {index} < {width}:',
                          f'        value = b.assumption_{name}[{offset}{index}]',
                          '        if value == value:', '            return value',
                          f'    return {role}_{name}({call_args})', ''])
        return lines

    def phase_start(self, name):
        if self.plan['month'].get('start'):
            return 's.first'
        return str(-self.policy.delays[name])

    def phase_end(self, name):
        tail = self.policy.terminal_reads[name]
        return f's.length + {tail}' if tail else 's.length'

    def dense_row(self, name):
        if name in self.dense_current_ring:
            return f's.r_{name}[t & {self.history[name][1] - 1}]'
        return f's.v_{name}'

    def _emit_row(self, cell, key, stop, start, leaves):
        """The native compiler can vectorize this run without moving checked calls."""
        name = cell['name']
        mask = self.history[name][1] - 1
        lag = max(v[0] for v in leaves.values() if isinstance(v, tuple))
        yield f'if t >= {lag} and {key} >= {start}:'
        terms = {}
        for i, (token, node) in enumerate(leaves.items()):
            if isinstance(node, tuple):
                d, j = node
                terms[token] = f's.r_{name}[(t - {d}) & {mask}][row_key - {j}]'
            else:
                terms[token] = f'factor_{i}'
                yield f'    factor_{i} = {self.expr(node)}'

        def scalar(x):
            if id(x) in terms:
                return terms[id(x)]
            return f'({scalar(x["a"])} {BINARY[x["op"]]} {scalar(x["b"])})'

        yield f'    for row_key in range({key}, {stop}):'
        yield f'        {self.dense_row(name)}[row_key] = {scalar(cell["stmts"][-1]["x"])}'
        yield '    break'

    def project(self, program, replay):
        first = self.plan['month'].get('start')
        # A batched zero write bypasses the normal current-value accessor.
        # Neither its upper bound nor its destination may be pending.
        deferred = self.policy.conditional_phases | self.speculative
        self.suffixes = zero_suffixes(program, self.phases, deferred) if self.dense else {}
        self.updates = {}
        if self.dense_current_ring and not first:
            for op, cell, stop in dense_loops(program, self.phases):
                if cell['name'] in self.dense_current_ring and (update := row_update(cell)):
                    self.updates[op] = (stop, *update)
        variables = iterators([program, replay])
        if first:
            variables.append(LOOP_PREFIX + 'L')
        decl = ', '.join(['t', LOOP_PREFIX + 'N', *sorted(variables)])
        signature = 'i64 nd, i64 horizon, double *out, i64 *decisions, bint accumulate'
        common = [f'    cdef i64 {decl}', '    initialize(b, nd, s, horizon)',
                 '    if s.err:', '        return', f'    {LOOP_PREFIX}N = s.length']
        if first:
            common.append(f'    {LOOP_PREFIX}L = s.first')
        # Retry only in this same compiled, effect-free schedule. Discard
        # replay outputs for the prefix already accumulated by the fast loop.
        self.replaying = True
        lines = ['', f'cdef void replay(Book *b, Replay *s, {signature}, i64 resume) noexcept nogil:',
                 *common, *render(replay, self._operation)]
        self.replaying = False
        local = []
        if self.local_inputs:
            # Only the invocation-local copy ever points into the workspace.
            local = ['    cdef Book local = b[0]', '    b = &local',
                     '    bind_policy(b, work, nd)']
        if self.updates:
            local.append('    cdef i64 row_key')
            factors = {i for _, _, leaves in self.updates.values()
                       for i, v in enumerate(leaves.values()) if not isinstance(v, tuple)}
            local.extend(f'    cdef double factor_{i}' for i in sorted(factors))
        lines.extend(['', f'cdef void project(Book *b, Workspace *work, {signature}) noexcept nogil:',
                      '    cdef State *s = &work.running', *local, *common, *render(program, self._operation)])
        if self.threshold_method:
            # Render the same verified ISL control with a different observation
            # at Finish. No separate model, source rewriting or second clock.
            quantity, = self.plan['quantities']
            target = quantity['cell']
            phase = next((c for c in self.phases if c['name'] == target), None)
            if (first or self.plan['month']['max_delay'] or quantity['delay'] or not phase
                    or target in self.dense or phase['type'] not in ('f64', 'bool')):
                raise ValueError("A threshold scan requires a zero-delay scalar float64 or Boolean report")

            def search(call):
                if call['name'] != 'Finish':
                    yield from self._operation(call)
                    return
                date = call['args'][0]
                # Only an observed, successful value may end the search.
                yield f'if {date} >= start:'
                if target in self.policy.conditional_phases:
                    yield f'    conditional_{target}(b, nd, s, {date})'
                yield f'    propagate(s, s.current_{target})'
                yield '    if s.err:'
                yield '        return'
                yield f'    if s.v_{target} {THRESHOLD_OPERATORS[self.threshold_method]} threshold:'
                yield f'        hit[0] = {date}'
                yield '        return'

            self.replaying = True
            lines.extend(['', 'cdef void search_bound(Book *b, Replay *s, i64 nd, i64 horizon, '
                          'i64 start, double threshold, i64 *hit) noexcept nogil:', *common,
                          '    if start >= s.length:', '        return', *render(replay, search)])
            self.replaying = False
        return lines

    def _search_method(self):
        horizon = self.plan['inputs']['T']
        return [
            f'    def {self.threshold_method}(self, starts, double threshold, *, row_keys=None):',
            '        cdef i64 row',
            '        self.check_ready()',
            '        starts = auxiliary_input(starts, "search starts", self.row_keys, row_keys)',
            '        starts = monthly_array(starts, "search starts", "i64")',
            '        if starts.shape != (self.book.nrows,) or not np.isfinite(threshold):',
            '            raise ValueError("Invalid search starts or threshold")',
            '        cdef const i64[::1] begin = np.ascontiguousarray(starts, dtype=np.int64)',
            '        cdef unsigned char[::1] scratch = np.empty(sizeof(Workspace), dtype=np.uint8)',
            '        cdef Replay *s = &(<Workspace *>&scratch[0]).checked',
            '        out = np.full(self.book.nrows, -1, dtype=np.int64)',
            '        cdef i64[::1] hits = out',
            '        for row in range(self.book.nrows):',
            '            if begin[row] < 0:',
            '                raise ValueError("Negative search start")',
            f'            search_bound(&self.book, s, row, {horizon}, begin[row], threshold, &hits[row])',
            '            if s.err:',
            '                raise ValueError((row, s.err, s.cell_error))',
            '        return out', '']

    def _operation(self, call):
        op = call['name']
        month, *args = call['args']
        if op == 'Begin':
            for name in sorted(self.policy.cached_phases):
                yield f's.done_{name} = False'
            return
        if op == 'Finish':
            if self.replaying:
                for q in self.plan['quantities']:
                    yield f'if 0 <= ({month}) - {q["delay"]} < s.length:'
                    yield f'    propagate(s, s.current_{q["cell"]})'
            yield 'if decisions != NULL:'
            yield '    pass'
            for cell in self.decisions:
                name = cell['name']
                if name in self.policy.conditional_phases:
                    when = f'({month}) - {cell["delay"]}'
                    yield f'    if 0 <= {when} < s.length:'
                    yield f'        conditional_{name}(b, nd, s, {when})'
                elif self.replaying:
                    yield f'    if 0 <= ({month}) - {cell["delay"]} < s.length:'
                    yield f'        propagate(s, s.current_{name})'
            yield 'if s.err:'
            if not self.replaying:
                yield f'    replay(b, &work.checked, nd, horizon, out, decisions, accumulate, {month})'
                yield '    s.err = work.checked.err'
                yield '    s.cell_error = work.checked.cell_error'
            yield '    return'
            indent = ''
            if self.replaying:
                yield f'if {month} >= resume:'
                indent = '    '
            yield f'{indent}report_boundary(s, {month}, horizon, out, accumulate)'
            yield f'{indent}if decisions != NULL:'
            yield f'{indent}    decisions_boundary(s, {month}, horizon, decisions)'
            return
        phase = self.phases[int(op[1:])]
        name = phase['name']
        dense = name in self.dense
        dest = self.dense_row(name) if dense else f's.v_{name}'
        status = f's.current_{name}'
        if op.startswith('Z'):
            if self.replaying:
                yield f'memset(&{status}, 0, sizeof({status}))'
            yield f'memset(&{dest}[0], 0, sizeof({dest}))' if dense else f'{dest} = 0'
            return
        slot = f'[{args[0]}]' if dense else ''
        arg = f', {args[0]}' if dense else ''
        fn = f'bound_input_{name}' if ('phase', name) in self.policy.bound_inputs else f'phase_{name}'
        yield f't = {month}'
        if not self.replaying and id(call) in self.updates:
            yield from self._emit_row(phase, args[0], *self.updates[id(call)])
        # Replace a proven run of positive zero writes. Checked replay
        # keeps the original guard and propagates faults for each key.
        if not self.replaying and name not in self.speculative and id(call) in self.suffixes:
            test, stop = self.suffixes[id(call)]
            upper = self.expr(test['b']) if test['b']['op'] == 'call_pure' else 's.v_' + test['b']['name']
            comparison = '>' if test['op'] == 'gt' else '>='
            yield f'if {args[0]} {comparison} {upper}:'
            count = f'(({stop}) - {args[0]})'
            for row in [dest] + ([f's.r_{name}[t & {self.history[name][1] - 1}]']
                                 if name in self.history and name not in self.dense_current_ring else []):
                yield f'    memset(&{row}{slot}, 0, {count} * sizeof({row}[0]))'
            yield '    break'
        value = f'{fn}(b, nd, s, t{arg})'
        if not self.replaying and name in self.speculative:
            # A potential pre-clock history read is not a request for a
            # negative row. Mark it pending. The first actual read requests
            # the full checked schedule before any amount is published.
            yield f's.pending_{name} = t < 0'
            value = f'<{TYPES[phase["type"]]}>0 if t < 0 else {value}'
        if not self.replaying and name in self.folds:
            if self.folds[name] == name:
                yield f'fold_{name}(b, nd, s, t)'
        else:
            yield f'{dest}{slot} = {value}'
        if self.replaying:
            if name in self.dense_current_ring:
                status = f's.history_{name}[t & {self.history[name][1] - 1}]'
            yield f'{status}{slot} = capture(s)'
        if name in self.history and name not in self.dense_current_ring:
            mask = self.history[name][1] - 1
            yield f's.r_{name}[t & {mask}]{slot} = {dest}{slot}'
            if self.replaying:
                yield f's.history_{name}[t & {mask}]{slot} = {status}{slot}'

    def output_lines(self, kind, fields):
        ty = 'double' if kind == 'report' else 'i64'
        name = f'{kind}_boundary'
        flag = ', bint accumulate' if kind == 'report' else ''
        lines = ['', f'cdef inline void {name}(Eval *s, i64 tick, i64 horizon, {ty} *out{flag}) noexcept nogil:']
        if not fields:
            return lines + ['    pass']
        # A standalone policy result is a copy. Adding it to a zero
        # accumulator would change a source -0.0 into +0.0.
        for op in (('+=', '=') if kind == 'report' else ('=',)):
            indent = '    '
            if kind == 'report':
                lines.append('    if accumulate:' if op == '+=' else '    else:')
                indent += '    '
            for idx, (cell, delay) in enumerate(fields):
                lines.append(f'{indent}if 0 <= tick - {delay} < s.length:')
                lines.append(f'{indent}    out[{idx} * horizon + tick - {delay}] {op} s.v_{cell}')
        return lines

    def preamble(self):
        lines = ['# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False',
                 '# distutils: language = c++', 'import numpy as np',
                 # Read public Space attributes at the Python boundary. A reused
                 # class extension may have different offsets in its C struct.
                 f'from {self.space_module} import {self.space_class}',
                 'from libc.math cimport fabs, expm1, log1p, NAN, INFINITY', '', 'ctypedef long long i64',
                 'ctypedef unsigned long long u64', '', 'cdef extern from "_mx_loop_arithmetic.h" nogil:',
                 '    i64 ix_(i64 *, i64, i64)', '    i64 label_ix_(i64 *, i64, i64)', '    i64 max_i(i64, i64)',
                 '    i64 min_i(i64, i64)', '    double max_d(double, double)', '    double min_d(double, double)',
                 '    double pow_d_(i64 *, double, double)', '    i64 ipow_i_(i64 *, i64, i64)',
                 '    i64 abs_i(i64)', '    double divc_d_(i64 *, double, double)',
                 '    double floordiv_d_(i64 *, double, double)', '    i64 floordiv_i_(i64 *, i64, i64)',
                 '    double mod_d_(i64 *, double, double)', '    i64 mod_i_(i64 *, i64, i64)',
                 '    i64 round_i_(i64 *, double)', '',
                 'cdef inline i64 checked_integer(i64 *err, double value) noexcept nogil:',
                 '    if not -9223372036854775808.0 <= value < 9223372036854775808.0:',
                 '        err[0] |= 1024', '        return 0', '    return <i64>value', '']
        # Older external headers provide only the ordinary checked power.
        capture = any(node.get('capture_overflow') for node in _schedule_nodes(self.plan))
        target = 'pow_recover_d_' if capture else 'pow_d_'
        lines.extend(['cdef extern from "_mx_loop_arithmetic.h" nogil:',
                      f'    double pow_recover_d_ "{target}"(i64 *, double, double)', ''])
        if any(node.get('op') == 'round_n' for node in _schedule_nodes(self.plan)):
            lines.extend(_DECIMAL_ROUND.splitlines())
        operations = {n.get('op') for n in _schedule_nodes(self.plan)}
        if 'comparison_float' in operations:
            lines.extend(['cdef inline double comparison_float(i64 *err, i64 value) noexcept nogil:',
                          '    if value < -(<i64>1 << 53) or value > (<i64>1 << 53):',
                          '        err[0] |= 1024', '        return 0.0', '    return <double>value', ''])
        for op in sorted(operations.intersection(_CHECKED_MATH)):
            lines.extend([f'from libc.math cimport {op}',
                          f'cdef inline double checked_{op}(i64 *err, double x) noexcept nogil:',
                          f'    cdef double result = {op}(x)',
                          f'    if {_CHECKED_MATH[op]}:', '        err[0] |= 256',
                          '        return 0.0', '    return result', ''])
        if any('check_month' in n for n in _schedule_nodes(self.plan)):
            lines.extend(['cdef inline i64 bad_coordinate(i64 *err) noexcept nogil:',
                          '    err[0] |= 512', '    return 0', ''])
        lines.extend(['cdef struct Book:', '    i64 nrows'])
        for name, field in self.fields.items():
            decl = TYPES[field['dtype']]
            if field['role'] != 'scalar':
                decl = f'const {decl} *'
            lines.append(f'    {decl} v_{name}')
        lines.extend(f'    double *assumption_{name}' for _, name in self.policy.bound_inputs)
        return lines

    def render(self):
        plan = self.plan
        self.speculative = set()
        program, replay = _stream_ast(
            self.phases, plan['month']['max_delay'], self.policy.terminal_reads, self.policy.conditional_phases,
            plan['month'].get('start'), speculative=self.speculative, with_replay=True)
        if self.prefetched:
            # Verify the extra calls on the fast clock. Checked replay retains
            # the original lazy schedule and evaluates each body separately.
            program = _stream_ast(self.phases, 0, self.policy.terminal_reads,
                                  self.policy.conditional_phases - self.prefetched, plan['month'].get('start'))
        self.speculative.difference_update(self.policy.conditional_phases)
        lines = self.preamble()
        if plan.get('structured_control'):
            lines.extend(['', 'from libc.math cimport erf, exp, log, sqrt'])
        if self.spec.get('math_refs'):
            lines.append('import math')
        lines.append('from libc.string cimport memset')
        if len(self.policy.bound_inputs) > 1:
            lines.append('from libc.string cimport memcpy')
        preamble, lines = lines, ['    i64 length, err, cell_error']
        if self.powers:
            preamble.extend(_POWER_CACHE.splitlines())
            lines.append(f'    PowerMemo powers[{len(self.powers)}]')
        first = plan['month'].get('start')
        if first:
            lines.append('    i64 first')
        for cell in plan['constants']:
            name = cell['name']
            lines.append(f'    {TYPES[cell["type"]]} k_{name}')
            if name in self.policy.lazy_constants:
                lines.append(f'    bint ready_{name}')
        for cell in self.phases:
            name, ty = cell['name'], TYPES[cell['type']]
            dimension = f'[{self.dense[name]["width"]}]' if name in self.dense else ''
            if name not in self.dense_current_ring:
                lines.append(f'    {ty} v_{name}{dimension}')
            if name in self.policy.cached_phases:
                lines.append(f'    bint done_{name}')
            if name in self.speculative:
                lines.append(f'    bint pending_{name}')
            if name in self.history:
                lines.append(f'    {ty} r_{name}[{self.history[name][1]}]{dimension}')
        for i, ((role, _), cell, _) in enumerate(self.policy.shared):
            lines.extend([f'    bint valid_{i}', f'    {TYPES[cell["type"]]} shared_{i}'])
            if role == 'call_pure':
                lines.append(f'    i64 date_{i}')
        for cell in self.policy.cached:
            name = cell['name']
            width = self.policy.month_histories.get(('call_pure', name))
            dim = f'[{width}]' if width else ''
            if width:
                lines.append(f'    bint valid_month_{name}{dim}')
            lines.extend([f'    i64 time_{name}{dim}', f'    {TYPES[cell["type"]]} value_{name}{dim}'])
        for role, cells in [('call_pure', plan['pure_functions']), ('call_keyed', plan['keyed_functions'])]:
            for cell in cells:
                name = cell['name']
                if (role, name) in self.policy.memoized_keys:
                    width = prod(self.policy.memoized_keys[role, name])
                    lines.extend([f'    bint memo_valid_{name}[{width}]',
                                  f'    {TYPES[cell["type"]]} memo_value_{name}[{width}]'])
                    if role == 'call_pure':
                        lines.append(f'    i64 memo_month_{name}')
        lines = preamble + ['', *faults.declarations(lines, self.phases, self.policy.conditional_phases,
                                                     self.dense_current_ring,
                                                     self.policy.bound_inputs.items() if self.local_inputs else ())]
        if self.dense:
            lines.extend(['', 'cdef inline i64 dense_key(Eval *s, i64 key, i64 width) noexcept nogil:',
                          '    if not 0 <= key < width:', '        s.err |= 1', '        return 0',
                          '    return key', ''])
        for cell in self.phases:
            name, ty = cell['name'], TYPES[cell['type']]
            if name not in self.policy.conditional_phases:
                args = ', i64 t, i64 key' if name in self.dense else ''
                slot = '[key]' if name in self.dense else ''
                status = (f's.history_{name}[t & {self.history[name][1]-1}]'
                          if name in self.dense_current_ring else f's.current_{name}')
                lines.extend(['', f'cdef inline {ty} current_{name}(Eval *s{args}) noexcept nogil:',
                              '    if Eval is Replay:', f'        propagate(s, {status}{slot})',
                              *([f'    elif s.pending_{name}:', '        s.err |= 16']
                                if name in self.speculative else []),
                              f'    return {self.dense_row(name)}{slot}'])
            if name in self.history:
                depth, cap = self.history[name]
                width = self.dense.get(name, {}).get('width')
                argument = ', i64 key' if width else ''
                if width and self.dense[name].get("triangular"):
                    width = f"min({width}, month + 1)"
                subscript = '[key]' if width else ''
                origin = self.phase_start(name)
                lines.extend(['', f'cdef inline {ty} h_{name}(Eval *s, i64 month, i64 latest{argument}) noexcept nogil:'])
                if name in self.speculative:
                    lines.extend(['    if Eval is State:', '        if month < 0:',
                                  '            s.err |= 16', '            return 0'])
                lines.extend([f'    if month < {origin} or month > latest or latest - month > {depth}:',
                              '        s.err |= 16', '        return 0',
                              *([f'    key = dense_key(s, key, {width})'] if width else []),
                              '    if Eval is Replay:',
                              f'        propagate(s, s.history_{name}[month & {cap - 1}]{subscript})',
                              f'    return s.r_{name}[month & {cap - 1}]{subscript}'])
        for role, cells in [('constant', plan['constants']), ('phase', self.phases),
                            ('call_pure', plan['pure_functions']), ('call_keyed', plan['keyed_functions']),
                            ('fold', self.fold_groups)]:
            for cell in cells:
                lines.extend(self.function(role, cell))
        length = plan['horizon']['constant']
        lines.extend(['cdef inline void initialize(Book *b, i64 nd, Eval *s, i64 horizon) noexcept nogil:',
                      '    s.err = 0', '    s.cell_error = 0'])
        if self.powers:
            lines.append('    memset(&s.powers[0], 0, sizeof(s.powers))')
        lines.extend(f'    s.valid_{i} = False' for i in range(len(self.policy.shared)))
        lines.extend(f'    s.pending_{name} = False' for name in sorted(self.speculative))
        for cell in self.policy.cached:
            name = cell['name']
            if ('call_pure', name) in self.policy.month_histories:
                lines.append(f'    memset(&s.valid_month_{name}[0], 0, sizeof(s.valid_month_{name}))')
            else:
                lines.append(f'    s.time_{name} = -1')
        for role, name in self.policy.memoized_keys:
            lines.append(f'    memset(&s.memo_valid_{name}[0], 0, sizeof(s.memo_valid_{name}))')
            if role == 'call_pure':
                lines.append(f'    s.memo_month_{name} = 0')
        lines.extend(f'    s.ready_{cell["name"]} = False' for cell in plan['constants']
                     if cell['name'] in self.policy.lazy_constants)
        for cell in plan['constants']:
            name = cell['name']
            if name not in self.policy.lazy_constants:
                lines.append(f'    s.k_{name} = constant_{name}(b, nd, s, 0)')
        for name, (lo, hi) in plan.get('policy_bounds', {}).items():
            lines.extend([f'    if not {lo} <= {self.constant_reference(name)} <= {hi}:',
                          '        s.err |= 128'])
        horizon_value = self.constant_reference(length)
        lines.extend([f'    s.length = {horizon_value}', '    if not 0 <= s.length <= horizon:',
                      '        s.err |= 32', ''])
        if first:
            lower = self.constant_reference(first['constant'])
            origin = -first.get('opening_months', 0)
            lines.extend([f'    s.first = {lower}', f'    if not {origin} <= s.first <= s.length:',
                          '        s.err |= 32', ''])
        for (role, name), width in self.policy.bound_inputs.items():
            months = plan['inputs']['T']
            keyed = role == 'call_keyed'
            stop, args = (width, '0, t') if keyed else ('s.length', 't')
            lines.extend([f'cdef void bind_input_{name}(Book *b, i64 row, State *s, double *out) noexcept nogil:',
                          '    cdef i64 t, when, written = 0', '    cdef double value',
                          '    if s.err:', f'        for t in range({width}):', '            out[t] = NAN',
                          '        return', f'    for t in range({stop}):'])
            if role == 'phase':
                for dependency in self.policy.delays:
                    if dependency not in self.policy.stateless_phases[name]:
                        continue
                    delta = self.policy.delays[name] - self.policy.delays[dependency]
                    lines.extend([f'        when = t + ({delta})',
                                  f'        s.v_{dependency} = (phase_{dependency}(b, row, s, when)'
                                  f' if {self.phase_start(dependency)} <= when < {self.phase_end(dependency)} else 0)'])
                    if dependency in self.policy.cached_phases:
                        lines.append(f'        s.done_{dependency} = True')
            lines.extend([f'        value = {role}_{name}(b, row, s, {args})', '        if s.err:'])
            if keyed:
                lines.extend([f'            initialize(b, row, s, {months})',
                              '            if not s.err:', '                out[t] = NAN',
                              '                written = t + 1', '                continue'])
            lines.extend(['            break', '        out[t] = value', '        written = t + 1',
                          f'    for t in range(written, {width}):', '        out[t] = NAN', ''])
        if self.local_inputs:
            shared = len(self.policy.bound_inputs) > 1
            initial = '&work.initial' if shared else '&work.running'
            lines.extend(['cdef void bind_policy(Book *b, Workspace *work, i64 row) noexcept nogil:',
                          f'    initialize(b, row, {initial}, {plan["inputs"]["T"]})'])
            for _, name in self.policy.bound_inputs:
                if shared:
                    lines.append('    memcpy(&work.running, &work.initial, sizeof(State))')
                lines.extend([f'    bind_input_{name}(b, row, &work.running, &work.assumption_{name}[0])',
                              f'    b.assumption_{name} = &work.assumption_{name}[0]'])
            lines.append('')
        elif self.policy.bound_inputs:
            shared = len(self.policy.bound_inputs) > 1
            initial = 'initial' if shared else 'state'
            lines.extend(['cdef void bind_inputs(Book *b, State *state) noexcept nogil:', '    cdef Book available = b[0]',
                          '    cdef State *initial = state + 1', '    cdef i64 row', '    for row in range(b.nrows):'])
            lines.extend(f'        available.assumption_{name} = NULL' for _, name in self.policy.bound_inputs)
            lines.append(f'        initialize(&available, row, {initial}, {plan["inputs"]["T"]})')
            for (_, name), width in self.policy.bound_inputs.items():
                # Each table starts from the same state so a failed prefetch does
                # not publish cached values or suppress work in another table.
                if shared:
                    lines.append('        memcpy(state, initial, sizeof(State))')
                lines.extend([f'        bind_input_{name}(&available, row, state, b.assumption_{name} + row * {width})',
                              f'        available.assumption_{name} = b.assumption_{name}'])
            lines.append('')
        report = [(field['cell'], field['delay']) for field in plan['quantities']]
        decisions = [(cell['name'], cell['delay']) for cell in self.decisions]
        lines.extend(self.output_lines('report', report))
        lines.extend(self.output_lines('decisions', decisions))
        self.threshold_method = next((name for name in THRESHOLD_OPERATORS if name in plan), None)
        lines.extend(self.project(program, replay))
        # Keep the native kernel separate from the Python wrappers. Inlining
        # it into both entry points hurt register allocation on large books.
        lines.extend(['', 'ctypedef void (*ProjectionFn)(Book *, Workspace *, i64, i64, double *, i64 *, bint) noexcept nogil',
                      'cdef volatile ProjectionFn run_projection = project'])
        lines.extend(self.binding())
        if self.threshold_method:
            lines.extend(self._search_method())
        return '\n'.join(lines)

    def binding(self):
        refs = self.spec.get('refs', {})
        data_ref = self.spec.get('data_ref', 'data')
        quantities = tuple(field['name'] for field in self.plan['quantities'])
        decisions = tuple(cell['name'] for cell in self.decisions)
        helpers = self.space_module.rpartition('.')[0] + '._mx_prepared_inputs'
        lines = ['', f'from {helpers} import auxiliary_input, monthly_array, policy_count, reference_key, snapshot_identity',
                 f'QUANTITIES = {quantities!r}', f'DECISIONS = {decisions!r}', '',
                 'cdef class PreparedLoop:', '    cdef Book book',
                 '    cdef list owners', '    cdef object space',
                 '    cdef readonly object input_version, row_keys',
                 '    cdef object data', '    cdef bint ready', '    cdef readonly object workspace_bytes', '',
                 '    cdef void check_binding(self) except *:',
                 f'        if self.space is None or self.data is None or self.data is not self.space.{data_ref}:',
                 '            raise ValueError("The scheduled input space changed. Bind the report again.")']
        for name, value in refs.items():
            lines.extend([f'        if reference_key(self.space.{name}) != {value!r}:',
                          f'            raise ValueError("Scheduled reference {name} has changed")'])
        for name in self.spec.get('math_refs', ()):
            lines.extend([f'        if self.space.{name} is not math:',
                          f'            raise ValueError("Scheduled reference {name} has changed")'])
        lines.extend(['', '    cdef void check_ready(self) except *:',
                      '        if not self.ready:', '            raise ValueError("Incomplete report binding")',
                      '        self.check_binding()'])

        self._bind_inputs(lines, data_ref, helpers)
        self._report_methods(lines)
        return lines

    def _bind_inputs(self, lines, data_ref, helpers):
        plan = self.plan
        row_count_cell = self.spec.get('row_count_cell', 'model_point_table')
        identity = plan.get('input_identity')
        override = plan.get('bound_override')
        extra = ', bound_values_override=None, *, override_row_keys=None' if override else ''
        lines.extend(['', f'    def __init__(self, object space not None{extra}):',
                      '        cdef const unsigned char[::1] storage'])
        local_inputs = plan.get("binding_scope") == "policy"
        if self.policy.bound_inputs and not local_inputs:
            lines.extend(['        cdef double[:, ::1] assumption', '        cdef unsigned char[::1] scratch'])
        if plan.get('mode') == 'demand':
            # Dynamic keys have no proven static allocation bound.
            lines.append('        self.workspace_bytes = None')
        else:
            lines.append('        self.workspace_bytes = sizeof(Workspace)')
            budget = plan.get('workspace_budget_bytes')
            if budget is not None:
                lines.extend([f'        if self.workspace_bytes > {budget}:',
                              '            raise MemoryError("Monthly projection exceeds workspace_budget_bytes")'])
        lines.extend([
                      f'        if self.space is not None or type(space) is not {self.space_class}:',
                      '            raise TypeError("Expected an exact compiled space and a new report binding")',
                      '        self.space = space', f'        self.data = space.{data_ref}',
                      '        self.check_binding()', '        self.owners = []',
                      f'        self.book.nrows = len(self.data.{row_count_cell}())'])
        if identity:
            snapshot = f'snapshot_identity(self.data, self.book.nrows, **{identity!r})'
            lines.append(f'        self.input_version, self.row_keys = {snapshot}')
        self._load_fields(lines, helpers, override)
        self._bind_tables(lines, local_inputs)
        if identity:
            lines.extend([f'        if (self.input_version, self.row_keys) != {snapshot}:',
                          '            raise ValueError("Input identity changed during report binding")'])
        lines.extend(['        self.check_binding()', '        self.ready = True'])

    def _load_fields(self, lines, helpers, override):
        attributes = self.spec.get('attribute_inputs', ())
        for name, count in self.spec.get('input_counts', {}).items():
            value = f'self.data.{name}' if name in attributes else f'self.data.{name}()'
            lines.extend([f'        count = {value}',
                          f'        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count != {count}:',
                          f'            raise ValueError("Compiled input count {name} has changed")'])
        bound_cells = self.spec.get('bound_cells', {})
        if any(field.get('boolean_origin') for field in self.fields.values()):
            lines.append(f'        from {helpers} import check_scalar_origin')
        if any(field.get('scalar_origin') == 'python' for field in self.fields.values()):
            lines.append(f'        from {helpers} import check_rounding_input')
        for name, field in self.fields.items():
            if name in bound_cells:
                load = ['        bound_values = np.empty(self.book.nrows, dtype=np.int64)',
                              '        for row in range(self.book.nrows):',
                              f'            count = self.space[row].{bound_cells[name]}()',
                              '            if not isinstance(count, (int, np.integer)):',
                              f'                raise TypeError("Bound policy Cell {bound_cells[name]} must return an integer")',
                              '            bound_values[row] = count']
                if override == bound_cells[name]:
                    lines.extend(['        if bound_values_override is None:',
                                  '            if override_row_keys is not None:',
                                  '                raise ValueError("Override keys require override values")',
                                  *('    ' + line for line in load),
                                  '        else:',
                                  '            bound_values = auxiliary_input(bound_values_override, "override",',
                                  '                                           self.row_keys, override_row_keys)'])
                else:
                    lines.extend(load)
                value = 'bound_values'
            else:
                value = f'self.data.{name}'
                if name not in attributes:
                    value += '()'
            if field.get('boolean_origin'):
                value = f'check_scalar_origin({value}, {name!r}, {field["boolean_origin"]!r})'
            if field.get('scalar_origin') == 'python':
                value = f'check_rounding_input({name!r}, {value})'
            # Inspect before conversion. A dtype-changing rebind must
            # never silently truncate a financial amount to the sample's
            # integer representation or wrap an unsigned policy key.
            ty = TYPES[field['dtype']]
            scalar_type = 'bool' if field.get('boolean') else field['dtype']
            lookup = f', label_lookup={field.get("label_lookup", False)!r}' if field['role'] == 'table' else ''
            lines.append(f'        raw = monthly_array({value}, {name!r}, {scalar_type!r}{lookup})')
            if field['role'] == 'scalar':
                lines.extend(['        if raw.ndim != 0:',
                              f'            raise ValueError("Expected scalar input for {name}")',
                              f'        self.book.v_{name} = raw.item()'])
            else:
                dtype = 'int64' if field['dtype'] == 'i64' else 'float64'
                shape = field['shape']
                dims = repr(tuple(shape))
                if field['role'] == 'policy' or field.get('per_policy'):
                    dims = '(self.book.nrows, ' + ''.join(f'{dim}, ' for dim in shape[1:]) + ')'
                lines.extend([f'        if raw.shape != {dims}:',
                              f'            raise ValueError("Invalid table shape for {name}")',
                              f'        array = np.array(raw, dtype={dtype!r}, order="F", copy=True)',
                              '        array.setflags(write=False)',
                              '        storage = array.ravel(order="F").view(np.uint8)',
                              '        self.owners.append(storage)',
                              f'        self.book.v_{name} = <const {ty} *>&storage[0] if storage.shape[0] else NULL'])

    def _bind_tables(self, lines, local_inputs):
        plan = self.plan
        if 'binding_budget_bytes' in plan:
            width = 8 * sum(self.policy.bound_inputs.values())
            budget = plan['binding_budget_bytes']
            rows = '1' if local_inputs else 'int(self.book.nrows)'
            lines.extend([f'        if {width} * {rows} > {budget}:',
                          '            raise MemoryError("Bound input arrays exceed binding_budget_bytes")'])
        for (_, name), width in self.policy.bound_inputs.items():
            if local_inputs:
                lines.append(f'        self.book.assumption_{name} = NULL')
                continue
            lines.extend([f'        array = np.empty((self.book.nrows, {width}), dtype=np.float64)',
                          '        assumption = array', '        self.owners.append(array)',
                          f'        self.book.assumption_{name} = &assumption[0, 0] if self.book.nrows else NULL'])
        if self.policy.bound_inputs and not local_inputs:
            copies = 2 if len(self.policy.bound_inputs) > 1 else 1
            lines.extend([f'        scratch = np.empty({copies} * sizeof(State), dtype=np.uint8)',
                          '        bind_inputs(&self.book, <State *>&scratch[0])'])

    def _report_methods(self, lines):
        plan = self.plan
        T, Q = plan['inputs']['T'], len(plan['quantities'])
        K = len(self.decisions)
        if plan.get('mode') == 'demand':
            allocate = ['        cdef State state']
            workspace = '&state'
            # Keep counters in native state per invocation, including failed
            # policies. No dangling references to per-policy scratch storage.
            where = lines.index('cdef class PreparedLoop:') + 1
            lines[where:where] = [
                '    cdef u64 n_keys, n_probes, n_retries, peak_bytes, peak_depth',
                '    def demand_stats(self):',
                '        return dict(keys=self.n_keys, probes=self.n_probes, retries=self.n_retries,',
                '                    peak_bytes=self.peak_bytes, peak_depth=self.peak_depth)',
            ]
            reset_stats = ['        self.n_keys = self.n_probes = self.n_retries = self.peak_bytes = self.peak_depth = 0']
            save_stats = [
                '            self.n_keys += state.keys',
                '            self.n_probes += state.probes',
                '            self.n_retries += state.retries',
                '            self.peak_bytes = max(self.peak_bytes, state.peak_bytes)',
                '            self.peak_depth = max(self.peak_depth, state.depth)',
                '            if state.err & 0xf0000:',
                '                reason = {65536:"keys", 131072:"depth", 262144:"retries", 524288:"bytes"}[state.err & 0xf0000]',
                '                raise MemoryError(f"Demand policy {item} exhausted {reason}")',
            ]
        else:
            # One aligned allocation per invocation, independent of the
            # number of policies. Never place large history rings on the stack.
            allocate = ['        cdef unsigned char[::1] scratch = np.empty(sizeof(Workspace), dtype=np.uint8)',
                        '        cdef Workspace *work = <Workspace *>&scratch[0]',
                        '        cdef State *state = &work.running']
            workspace = 'work'
            reset_stats = save_stats = ()
        checked = [*save_stats, '            if state.err:', '                raise ValueError((item, state.err, state.cell_error))']
        lines.extend(['', '    def totals(self, count, *, replicate=False):', *allocate, '        cdef i64 item, rows',
                      '        self.check_ready()', '        rows = policy_count(count, self.book.nrows, replicate=replicate)',
                      f'        out = np.zeros(({Q}, {T}), dtype=np.float64)', '        cdef double[:, ::1] view = out',
                      *reset_stats, '        for item in range(rows):',
                      f'            run_projection(&self.book, {workspace}, item % self.book.nrows, {T}, &view[0, 0], NULL, True)',
                      *checked,
                      '        return out', '',
                      '    def compensated_totals(self, count, *, replicate=False):',
                      '        # Kahan accumulation in policy order over actual report rows only.',
                      *allocate, '        cdef i64 item, q, t, rows',
                      '        cdef double y, updated', '        self.check_ready()',
                      '        rows = policy_count(count, self.book.nrows, replicate=replicate)',
                      f'        out = np.zeros(({Q}, {T}), dtype=np.float64)',
                      '        cdef double[:, ::1] total = out',
                      '        cdef double[:, ::1] compensation = np.zeros_like(out)',
                      '        cdef double[:, ::1] policy = np.empty_like(out)',
                      *reset_stats, '        for item in range(rows):',
                      '            policy[:, :] = 0.0',
                      f'            run_projection(&self.book, {workspace}, item % self.book.nrows, {T}, &policy[0, 0], NULL, False)',
                      *checked,
                      f'            for q in range({Q}):',
                      ('                for t in range(max(0, state.first), state.length):' if self.plan['month'].get('start')
                       else '                for t in range(state.length):'),
                      '                    y = policy[q, t] - compensation[q, t]',
                      '                    updated = total[q, t] + y',
                      '                    compensation[q, t] = (updated - total[q, t]) - y',
                      '                    total[q, t] = updated',
                      '        return out', '',
                      '    def shipped(self, bint include_decisions=False):',
                      *allocate, '        cdef i64 item', '        cdef i64 *trace = NULL',
                      '        cdef i64[:, :, ::1] discrete', '        self.check_ready()',
                      f'        out = np.zeros((self.book.nrows, {Q}, {T}), dtype=np.float64)',
                      '        cdef double[:, :, ::1] view = out',
                      '        if include_decisions:',
                      f'            decisions = np.zeros((self.book.nrows, {K}, {T}), dtype=np.int64)',
                      '            discrete = decisions',
                      *reset_stats, '        for item in range(self.book.nrows):',
                      f'            if include_decisions and {K}:', '                trace = &discrete[item, 0, 0]',
                      f'            run_projection(&self.book, {workspace}, item, {T}, &view[item, 0, 0], trace, False)',
                      *checked,
                      '        if include_decisions:', '            return out, decisions', '        return out', ''])


def _emitter(plan, spec, space_module, space_class):
    if plan.get('mode') == 'demand':
        from modelx_cython.demand_loops import DemandEmitter

        return DemandEmitter(plan, spec, space_module, space_class)
    return _Emitter(plan, spec, space_module, space_class)


def stage_prepared_loop(model_path, units, model_spec, sampled_model, *, scan=False):
    """Stage a verified compiler-generated schedule alongside the normal extensions."""
    planner = model_spec.get("planner", {})
    if planner.get("kind") == "generic":
        from modelx_cython.loop_compiler import stage_generic_report

        return stage_generic_report(model_path, units, planner)
    space = model_spec['space']
    if not _is_identifier(space):
        raise ValueError('prepared_loop.space must name a top-level space')
    space_class = SPACE_PREF + space
    space_module = model_path.name + '.' + MX_SPACE_MOD
    unit = next((unit for unit in units if unit.fqname == space_module
                 and space_class in unit.module_info.classes), None)
    if unit is None:
        raise ValueError(f'No exported space named {space}')
    if space_class in unit.visitor.locked_classes:
        raise ValueError(f'Prepared loops do not support locked space {space}')
    from modelx_cython.monthly_planner import create_plan
    plan, model_spec, arithmetic = create_plan(model_spec, unit, space_class, sampled_model)
    if plan.get("mode") != "demand":
        if plan.get("scheduler") != "isl":
            raise ValueError("Missing ISL monthly schedule")
        if any("reads" not in c for c in plan["month"]["cells"]):
            raise ValueError("Missing ISL phase dependencies")
        plan["isl_prefixes"] = list(lower_prefixes(plan))
    _validate(plan, model_spec)
    emitter = _emitter(plan, model_spec, space_module, space_class)
    from modelx_cython._monthly.materialize import describe_execution
    describe_execution(plan, emitter.policy)
    shutil.copyfile(Path(__file__).with_name('_numeric.py'), model_path / '_mx_prepared_inputs.py')
    filename = '_mx_prepared_scan.pyx' if scan else '_mx_prepared_loop.pyx'
    (model_path / filename).write_text(emitter.render(), encoding='utf-8')
    plan_file = '_mx_scan_plan.json' if scan else '_mx_prepared_plan.json'
    (model_path / plan_file).write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    header = model_path / '_mx_loop_arithmetic.h'
    notice = arithmetic.with_name('LICENSE.txt').read_text(encoding="utf-8").strip()
    header.write_text(f"/*\n{notice}\n*/\n" + arithmetic.read_text(encoding="utf-8"), encoding="utf-8")
    return Path(model_path.name) / filename


def _is_identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value) is not None


def _validate(plan, spec):
    if (plan.get('format') != 'modelx-monthly' or plan.get('version') != 1
            or plan.get('levels')):
        raise ValueError('Expected a modelx version 1 monthly schedule')
    first = plan['month'].get('start')
    if first and (plan.get('scheduler') != 'isl' or plan['month']['max_delay']
                  or not any(c['name'] == first['constant'] and c['type'] == 'i64'
                             for c in plan['constants'])):
        raise ValueError('A nonzero start needs an integer Cell and a zero-delay ISL schedule')
    def integer(value):
        return type(value) is int and 0 <= value < 2**31

    if first and not integer(first.get('opening_months', 0)):
        raise ValueError("Invalid opening month capacity")
    budget = plan.get('workspace_budget_bytes')
    if budget is not None and (type(budget) is not int or budget < 0 or plan.get("mode") == "demand"):
        raise ValueError("workspace_budget_bytes requires a nonnegative integer and fixed storage")
    if plan.get("scheduler") == "isl":
        _check_helper_calls(plan)
        phases = plan["month"]["cells"]
        if any("reads" in c for c in phases):
            # This check runs after prefix lowering, independently of the
            # scheduler. Verifying a legal order alone cannot detect a dropped read.
            _phase_reads(plan, verify=True)
    if 'policy_bounds' in plan:
        validate_policy_bounds(plan['policy_bounds'], {c['name'] for c in plan['constants']
                                                       if c['type'] == 'i64'})
    if plan.get('constants'):
        _order_initializers(plan)
    fields = plan['inputs']['fields']
    if not integer(plan['inputs']['T']) or not plan['inputs']['T'] or not plan['quantities']:
        raise ValueError('Prepared schedule requires a positive horizon and at least one quantity')
    for field in fields:
        if (field['role'] not in ('scalar', 'policy', 'table')
                or field['dtype'] not in ('i64', 'f64')
                or field.get('boolean') and field['dtype'] != 'i64'
                or field.get('label_lookup') and len(field.get('shape', ())) != 1
                or any(not integer(n) or not n for n in field.get('shape', ()))):
            raise ValueError(f'Unsupported input field {field["name"]}')
    by_name = {field['name']: field for field in fields}
    if len(by_name) != len(fields):
        raise ValueError('Duplicate prepared input field')
    for access in _schedule_nodes(plan):
        if access.get('op') != 'data_table':
            continue
        name = access['name']
        field = by_name.get(name)
        policy = access.get('per_policy')
        if (field is None or field['role'] != 'table' or type(policy) is not bool
                or field.get('per_policy', policy) is not policy
                or len(access['idx']) + int(policy) != len(field.get('shape', ()))
                or access['type'] != ('bool' if field.get('boolean') else field['dtype'])):
            raise ValueError(f'Inconsistent table axes or type for {name}')
        # Older demand plans omitted this flag. Require every use to agree.
        field['per_policy'] = policy
    options = spec.get("planner", {})
    version, row_key = options.get("input_version"), options.get("row_key")
    keys = options.get("input_row_keys", {})
    if not isinstance(keys, dict) or keys and row_key is None:
        raise ValueError('planner.input_row_keys requires a mapping and planner.row_key')
    if any(not _is_identifier(name) for name in keys.values()) or any(
            name is not None and not _is_identifier(name) for name in (version, row_key)):
        raise ValueError('Input version and row keys must name Data members')
    for name in keys:
        field = by_name.get(name)
        if field is None or not (field['role'] == 'policy' or field.get('per_policy')):
            raise ValueError(f'No policy axis for input {name!r}')
    if version or row_key:
        plan['input_identity'] = dict(version=version, row_key=row_key, input_row_keys=keys)
    dmax = plan['month']['max_delay']
    if not integer(dmax):
        raise ValueError('Invalid maximum phase delay')
    phases = {cell['name']: cell for cell in plan['month']['cells']}
    demand = plan.get('demand_cells', [])
    if plan.get('mode') == 'demand':
        phases = {cell['name']: dict(cell, delay=0) for cell in demand}
        if (not demand or plan['horizon']['constant'] not in phases
                or any(cell['id'] != idx or len(cell['params']) != len(cell['abi'])
                       or any(t not in TYPES for t in (cell['type'], *cell['abi']))
                       for idx, cell in enumerate(demand, 1))):
            raise ValueError('Invalid native demand schedule')
    if dmax and any(c.get('dense', {}).get('triangular') for c in phases.values()):
        raise ValueError('Triangular phases require a zero-delay schedule')
    for cell in phases.values():
        delay = cell['delay']
        if not integer(delay) or delay > dmax:
            raise ValueError(f'Invalid delay for {cell["name"]}')
        if 'ring_size' in cell or 'ring_depth' in cell:
            size, depth = cell.get('ring_size'), cell.get('ring_depth')
            if (not integer(size) or not integer(depth) or size <= depth or size & (size - 1)):
                raise ValueError(f'Invalid history ring for {cell["name"]}')
        if 'dense' in cell and (not integer(cell['dense']['width']) or not cell['dense']['width']):
            raise ValueError(f'Invalid dense phase width for {cell["name"]}')
    for quantity in plan['quantities']:
        if 'dense' in phases[quantity['cell']]:
            raise ValueError(f'Dense phase output {quantity["name"]} must select a scalar through a Cell')
        if quantity['delay'] != phases[quantity['cell']]['delay']:
            raise ValueError(f'Unexpected output delay for {quantity["name"]}')

    for block in (fields, plan['constants'], list(phases.values()), plan['pure_functions'],
                  plan['keyed_functions'], plan['horizon']):
        for node in _schedule_nodes(block):
            for key in ('name', 'cell', 'constant'):
                if key in node and not _is_identifier(node[key]):
                    raise ValueError(f'Invalid prepared schedule identifier {node[key]!r}')
            if not all(map(_is_identifier, node.get('params', ()))):
                raise ValueError('Invalid prepared schedule parameter names')
    for name in (*spec.get('refs', {}), *spec.get('math_refs', ()), *spec.get('input_counts', {}),
                 spec.get('data_ref', 'data'),
                 spec.get('row_count_cell', 'model_point_table')):
        if not _is_identifier(name):
            raise ValueError(f'Invalid binding name {name!r}')
