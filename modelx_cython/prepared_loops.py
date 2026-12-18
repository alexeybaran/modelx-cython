"""Lower a prepared lifelib monthly schedule into the exported model package.

The schedule producer owns dependency analysis, typing and specialization.
The compiler lowers its ordered phases and binds input fields to the existing
compiled modelx space. The regular Cells entry points remain available.
"""

from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import shutil

from modelx_cython.consts import MX_SPACE_MOD, SPACE_PREF
from modelx_cython.loops import MAX_SPLIT_PHASES
from modelx_cython.typedefs import CY_BOOL_T, CY_FLOAT_T


TYPES = {'i64': 'i64', 'f64': CY_FLOAT_T, 'bool': CY_BOOL_T}
BINARY = dict(add='+', sub='-', mul='*', div='/', eq='==', ne='!=', lt='<', le='<=', gt='>', ge='>=')


def _terminates(block):
    return any(s['s'] in ('return', 'raise') or
               (s['s'] == 'if' and _terminates(s['then']) and _terminates(s['else']))
               for s in block)


def _schedule_nodes(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _schedule_nodes(item)
    elif isinstance(value, list):
        for item in value:
            yield from _schedule_nodes(item)


def _lazy_constants(constants):
    # Constants are ordered by dependency. A conditional caller may never
    # read a constant that raises, even though its value is policy invariant.
    lazy = set()
    for cell in constants:
        if any(node.get('s') == 'raise'
               or (node.get('op') == 'const_ref' and node['name'] in lazy)
               for node in _schedule_nodes(cell['stmts'])):
            lazy.add(cell['name'])
    return lazy


def _conditional_phases(plan):
    if not plan.get('structured_control'):
        return set()
    phases = plan['month']['cells']
    helpers = plan['keyed_functions'] + plan['pure_functions'] + plan['constants']
    raises, readers = set(), {}
    for cell in phases + helpers:
        dependencies = set()
        for node in _schedule_nodes(cell['stmts']):
            if node.get('s') == 'raise':
                raises.add(cell['name'])
            if node.get('op') in ('call_pure', 'call_keyed', 'const_ref'):
                dependencies.add(node['name'])
        readers[cell['name']] = dependencies
    while True:
        newly_raising = {name for name, calls in readers.items() if calls & raises}
        if newly_raising <= raises:
            break
        raises.update(newly_raising)
    outputs = {q['cell'] for q in plan['quantities']}
    helper_reads = {node['name'] for cell in helpers for node in _schedule_nodes(cell['stmts'])
                    if node.get('op') == 'cur'}
    # A same-tick value without a history or output slot can be calculated
    # when a guarded reader first needs it. Its state dependencies will have
    # been scheduled before the reader.
    return {c['name'] for c in phases if c['name'] in raises - outputs - helper_reads
            and c['type'] == 'f64' and 'ring_size' not in c and 'dense' not in c}


def _terminal_reads(plan):
    phases = plan['month']['cells']
    halo = dict.fromkeys((c['name'] for c in phases), 0)
    if not plan.get('structured_control') or not plan['month']['max_delay']:
        return halo
    delays = {cell['name']: cell['delay'] for cell in phases}
    keyed = {cell['name']: cell['stmts'] for cell in plan['keyed_functions']}
    relations = []
    for cell in phases:
        reader = cell['name']
        pending = list(_schedule_nodes(cell['stmts']))
        visited = set()
        while pending:
            node = pending.pop()
            op = node.get('op')
            if op == 'call_keyed' and node['name'] not in visited:
                visited.add(node['name'])
                pending.extend(_schedule_nodes(keyed[node['name']]))
            if op in ('hist', 'cur'):
                source = node['name']
                offset = node['shift'] if op == 'hist' else delays[reader] - delays[source]
                relations.append((reader, source, offset))
    while True:
        dirty = False
        for reader, source, offset in relations:
            latest = min(plan['month']['max_delay']-delays[source], halo[reader]+offset)
            if latest > halo[source]:
                halo[source] = latest
                dirty = True
        if not dirty:
            return halo


def _helper_cells(pure, keyed):
    return {(role, cell['name']): cell for role, cells in [('call_pure', pure), ('call_keyed', keyed)]
            for cell in cells}


def _independent(helpers, key, visiting, allow_month):
    if key in visiting:
        return True
    for node in _schedule_nodes(helpers[key]['stmts']):
        op = node.get('op')
        if op in ('cur', 'hist') or (not allow_month and op in ('month', 'call_pure')):
            return False
        if op in ('call_pure', 'call_keyed') and not _independent(helpers, (op, node['name']), visiting | {key}, allow_month):
            return False
    return True


def _memoized_keys(helpers):
    return {key: cell.get('memo_shape', (cell.get('memo_width'),)) for key, cell in helpers.items()
            if ('memo_shape' in cell or 'memo_width' in cell) and _independent(helpers, key, set(), key[0] == 'call_pure')}


def _stateless_phase_inputs(phases, helpers):
    independent = {}
    for cell in phases:
        if 'dense' in cell:
            continue
        dependencies = set()
        for node in _schedule_nodes(cell['stmts']):
            op = node.get('op')
            if op == 'hist':
                break
            if op == 'cur':
                name = node['name']
                if name not in independent:
                    break
                dependencies.add(name)
                dependencies.update(independent[name])
            if op in ('call_pure', 'call_keyed') and not _independent(helpers, (op, node['name']), set(), True):
                break
        else:
            independent[cell['name']] = dependencies
    return independent


def _dense_zero_suffix(cell):
    """Find a scheduled scalar that bounds a zero-valued suffix of the row."""
    if not cell['stmts']:
        return None
    first = cell['stmts'][0]
    if first['s'] != 'if' or len(first['then']) != 1:
        return None
    result = first['then'][0]
    if (result['s'] != 'return' or result['x'].get('op') != 'const'
            or repr(result['x']['value']) not in ('0', '0.0', 'False')):
        return None
    condition = first['c']
    terms = condition['args'] if condition['op'] == 'or' else (condition,)
    for term in terms:
        if (term['op'] == 'gt' and term['a']['op'] == 'param'
                and term['a']['name'] == cell['dense']['name']
                and term['b']['op'] == 'cur' and term['b']['type'] == 'i64'
                and 'index' not in term['b']):
            return term['b']['name']
        # A preceding test may have observable errors or return a
        # different value. Only a simple parameter/constant test is safe.
        if term['op'] not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') or {
                term['a']['op'], term['b']['op']} != {'param', 'const'}:
            break
    return None


class _Emitter:
    def __init__(self, plan, spec, space_module, space_class):
        self.plan = plan
        self.spec = spec
        self.space_module = space_module
        self.space_class = space_class
        self.fields = {field['name']: field for field in plan['inputs']['fields']}
        self.phases = plan['month']['cells']
        self.dense = {cell['name']: cell['dense'] for cell in self.phases if 'dense' in cell}
        self.dense_zero_suffix = {cell['name']: upper for cell in self.phases
                                  if 'dense' in cell and (upper := _dense_zero_suffix(cell)) is not None}
        self.history = {cell['name']: (cell['ring_depth'], cell['ring_size'])
                        for cell in self.phases if cell.get('ring_size')}
        helper_reads = {node['name'] for cell in plan['pure_functions'] + plan['keyed_functions']
                        for node in _schedule_nodes(cell['stmts']) if node.get('op') == 'cur'}
        self.dense_current_ring = set()
        if not plan['month']['max_delay']:
            self.dense_current_ring = (self.dense.keys() & self.history.keys()) - helper_reads
        self.cached = [cell for cell in plan['pure_functions'] if cell.get('month_cached')]
        self.lazy_constants = _lazy_constants(plan['constants'])
        self.conditional_phases = _conditional_phases(plan)
        self.delays = {cell['name']: cell['delay'] for cell in self.phases}
        self.terminal_reads = _terminal_reads(plan)
        helpers = _helper_cells(plan['pure_functions'], plan['keyed_functions'])
        self.memoized_keys = _memoized_keys(helpers)
        self.bound_inputs = {}
        functions = {**helpers, **{('phase', cell['name']): cell for cell in self.phases}}
        self.stateless_phases = (_stateless_phase_inputs(self.phases, helpers)
                                 if any(cell.get('bind_monthly') for cell in self.phases) else {})
        assumptions = set()
        for key, cell in functions.items():
            role, name = key
            if not (cell.get('bind_monthly') or 'bind_keys' in cell):
                continue
            width = cell.get('bind_keys') if role == 'call_keyed' else plan['inputs']['T']
            independent = (name in self.stateless_phases if role == 'phase'
                           else _independent(helpers, key, set(), role != 'call_keyed'))
            if (cell['type'] != 'f64' or 'dense' in cell or len(cell.get('params', ['t'])) != 1
                    or type(width) is not int or not 0 < width < 2**31 or name in assumptions
                    or not independent):
                raise ValueError(f'Bound input Cell {name} must compute a scalar independently of projection state')
            assumptions.add(name)
            self.bound_inputs[key] = width
            self.memoized_keys.pop(key, None)
        self.decisions = [cell for cell in self.phases if cell['type'] != 'f64' and 'dense' not in cell]
        self.emitting_phase = False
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
        if op == 'cast':
            if kind == 'i64' and node['x']['type'] == 'f64':
                return f'f2i({field("x")})'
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
        if op in ('pow', 'div_checked', 'floordiv', 'mod'):
            suffix = 'd' if kind == 'f64' else 'i'
            name = {'pow': 'pow_d_' if kind == 'f64' else 'ipow_i_', 'div_checked': 'divc_d_',
                    'floordiv': f'floordiv_{suffix}_', 'mod': f'mod_{suffix}_'}[op]
            return f'{name}(&s.err, {field("a")}, {field("b")})'
        if op == 'abs':
            return f'{"fabs" if kind == "f64" else "abs_i"}({field("x")})'
        if op in ('expm1', 'log1p', 'erf', 'exp', 'log', 'sqrt'):
            return f'{op}({field("x")})'
        if op == 'round_n':
            return f'round_n_(&s.err, {field("x")}, {field("n")})'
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
            for i, size in zip(node['idx'], dims):
                offset.append(f'{stride} * ix_(&s.err, {self.expr(i)}, {size})')
                stride += f' * {size}'
            return f'b.v_{name}[{" + ".join(offset)}]'
        if op == 'const_ref':
            return self.constant_reference(name)
        if op == 'cur':
            if name in self.dense:
                return f'{self.dense_row(name)}[dense_key(s, {field("index")}, {self.dense[name]["width"]})]'
            if name in self.conditional_phases:
                shift = self.current_delay - self.delays[name]
                return f'conditional_{name}(b, nd, s, t + ({shift}))'
            return f's.v_{name}'
        if op == 'hist':
            index = f', {field("index")}' if name in self.dense else ''
            return f'h_{name}(s, {field("t")}, t + ({int(node["shift"])}){index})'
        if op in ('call_pure', 'call_keyed'):
            args = ''.join(', ' + self.expr(a) for a in node['args'])
            axis = field('t') if op == 'call_pure' else 't'
            prefix = 'cached' if node.get('cached') else op
            if (op, name) in self.memoized_keys:
                prefix = f'memo_{op}'
            if (op, name) in self.bound_inputs:
                prefix = 'bound_input'
            return f'{prefix}_{name}(b, nd, s, {axis}{args})'
        raise ValueError(f'Unsupported operation {op}')

    def constant_reference(self, name):
        # A phase only runs after the horizon has been evaluated successfully.
        if name in self.lazy_constants and not (self.emitting_phase and name == self.plan['horizon']['constant']):
            return f'lazy_constant_{name}(b, nd, s, 0)'
        return f's.k_{name}'

    def statements(self, block, indent):
        if not block:
            return [indent + 'pass']
        lines = []
        for statement in block:
            tag = statement['s']
            if tag == 'if':
                lines.append(indent + f'if {self.expr(statement["c"])}:')
                lines.extend(self.statements(statement['then'], indent + '    '))
                if statement['else']:
                    lines.append(indent + 'else:')
                    lines.extend(self.statements(statement['else'], indent + '    '))
            elif tag in ('let', 'set_param'):
                prefix = 'l' if tag == 'let' else 'p'
                lines.append(indent + f'{prefix}_{statement["name"]} = {self.expr(statement["x"])}')
            elif tag == 'raise':
                lines.extend([indent + 's.err |= 8', indent + 'if not s.cell_error:',
                              indent + f'    s.cell_error = {int(statement["cell_id"])}',
                              indent + 'return 0'])
            elif tag == 'return':
                lines.append(indent + 'return ' + self.expr(statement['x']))
            elif tag == 'range':
                start = self.expr(statement['start'])
                stop = self.expr(statement['stop'])
                lines.append(indent + f'for l_{statement["name"]} in range({start}, {stop}, {statement["step"]}):')
                lines.extend(self.statements(statement['body'], indent + '    '))
            elif tag == 'while':
                lines.append(indent + f'while {self.expr(statement["c"])}:')
                lines.extend(self.statements(statement['body'], indent + '    '))
            elif tag == 'eval':
                lines.append(indent + self.expr(statement['x']))
            elif tag in ('break', 'continue'):
                lines.append(indent + tag)
            else:
                raise ValueError(f'Unsupported statement {tag}')
        return lines

    def function(self, role, cell):
        name = cell['name']
        type_name = TYPES[cell['type']]
        arguments = 'Book *b, i64 nd, State *s, i64 t'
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
        self.emitting_phase = role == 'phase'
        self.current_delay = cell.get('delay', 0)
        lines.extend(self.statements(cell['stmts'], '    '))
        self.emitting_phase = False
        if not _terminates(cell['stmts']):
            lines.append('    return 0')
        lines.append('')
        if cell in self.cached:
            call = ', '.join(['b', 'nd', 's', 't', *('p_' + p for p, _ in args)])
            lines.extend([f'cdef inline {type_name} cached_{name}({signature}) noexcept nogil:',
                          f'    if s.time_{name} != t:', f'        s.value_{name} = call_pure_{name}({call})',
                          f'        s.time_{name} = t', f'    return s.value_{name}\n'])
        if role == 'constant' and name in self.lazy_constants:
            lines.extend([f'cdef inline {type_name} lazy_constant_{name}({signature}) noexcept nogil:',
                          f'    if not s.ready_{name}:',
                          f'        s.k_{name} = constant_{name}(b, nd, s, 0)',
                          f'        s.ready_{name} = True', f'    return s.k_{name}', ''])
        if role == 'phase' and name in self.conditional_phases:
            end = self.phase_end(name)
            phase = f'bound_input_{name}' if (role, name) in self.bound_inputs else f'phase_{name}'
            lines.extend([f'cdef inline {type_name} conditional_{name}({signature}) noexcept nogil:',
                          f'    if not s.done_{name}:',
                          f'        s.v_{name} = {phase}(b, nd, s, t) if 0 <= t < {end} else 0',
                          f'        s.done_{name} = True', f'    return s.v_{name}', ''])
        if (role, name) in self.memoized_keys:
            sizes = self.memoized_keys[role, name]
            keys = ['p_' + param for param, _ in args]
            call = f'{role}_{name}({", ".join(["b", "nd", "s", "t", *keys])})'
            valid = ' and '.join(f'0 <= {key} < {width}' for key, width in zip(keys, sizes))
            offset = ' + '.join(f'{key} * {prod(sizes[i+1:])}' for i, key in enumerate(keys)) or '0'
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
                          f'        s.memo_valid_{name}[offset] = True',
                          f'    return s.memo_value_{name}[offset]', ''])
        if (role, name) in self.bound_inputs:
            width = self.bound_inputs[role, name]
            index = 'p_' + cell['params'][0] if role == 'call_keyed' else 't'
            call_args = 'b, nd, s, t, ' + index if role == 'call_keyed' else 'b, nd, s, t'
            lines.extend([f'cdef inline double bound_input_{name}({signature}) noexcept nogil:',
                          '    cdef double value',
                          f'    if b.assumption_{name} != NULL and 0 <= {index} < {width}:',
                          f'        value = b.assumption_{name}[nd * {width} + {index}]',
                          '        if value == value:', '            return value',
                          f'    return {role}_{name}({call_args})', ''])
        return lines

    def phase_end(self, name):
        tail = self.terminal_reads[name]
        return f's.length + {tail}' if tail else 's.length'

    def dense_row(self, name):
        if name in self.dense_current_ring:
            return f's.r_{name}[t & {self.history[name][1] - 1}]'
        return f's.v_{name}'

    def monthly(self, guarded):
        name = 'boundary' if guarded else 'interior'
        lines = [f'cdef inline void {name}(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:', '    cdef i64 t']
        if self.dense:
            lines.append('    cdef i64 key')
        if self.dense_zero_suffix:
            lines.append('    cdef i64 key_stop')
        lines.extend(f'    s.done_{c["name"]} = False' for c in self.phases if c['name'] in self.conditional_phases)
        for phase in self.phases:
            name, delay = phase['name'], phase['delay']
            if name in self.conditional_phases:
                continue
            lines.append(f'    t = tick - {delay}')
            indent = '    '
            if guarded:
                lines.append(f'    if 0 <= t < {self.phase_end(name)}:')
                indent += '    '
            width = self.dense.get(name, {}).get('width')
            if width:
                dest = self.dense_row(name)
                upper = self.dense_zero_suffix.get(name)
                if upper is None:
                    stop = width
                else:
                    lines.append(f'{indent}key_stop = 1 + max_i(-1, min_i({width - 1}, s.v_{upper}))')
                    stop = 'key_stop'
                lines.append(f'{indent}for key in range({stop}):')
                step, slot, arg = indent + '    ', '[key]', ', key'
            else:
                dest = f's.v_{name}'
                step, slot, arg = indent, '', ''
            fn = f'bound_input_{name}' if ('phase', name) in self.bound_inputs else f'phase_{name}'
            lines.append(f'{step}{dest}{slot} = {fn}(b, nd, s, t{arg})')
            store_history = name in self.history and name not in self.dense_current_ring
            if store_history:
                lines.append(f'{step}s.r_{name}[t & {self.history[name][1] - 1}]{slot} = {dest}{slot}')
            if name in self.dense_zero_suffix:
                lines.append(f'{indent}if key_stop < {width}:')
                lines.append(f'{indent}    memset(&{dest}[key_stop], 0, ({width} - key_stop) * sizeof({dest}[0]))')
                if store_history:
                    row = f's.r_{name}[t & {self.history[name][1] - 1}]'
                    lines.append(f'{indent}    memset(&{row}[key_stop], 0, ({width} - key_stop) * sizeof({row}[0]))')
            if guarded:
                lines.append('    else:')
                if width:
                    lines.append(f'        memset(&{dest}[0], 0, sizeof({dest}))')
                else:
                    lines.append(f'        s.v_{name} = 0')
        return lines

    def output_lines(self, kind, fields, guarded):
        ty = 'double' if kind == 'report' else 'i64'
        name = f'{kind}_{"boundary" if guarded else "interior"}'
        lines = ['', f'cdef inline void {name}(State *s, i64 tick, i64 horizon, {ty} *out) noexcept nogil:']
        if not fields:
            return lines + ['    pass']
        for idx, (cell, delay) in enumerate(fields):
            indent = '    '
            if guarded:
                lines.append(f'    if 0 <= tick - {delay} < s.length:')
                indent += '    '
            op = '+=' if kind == 'report' else '='
            lines.append(f'{indent}out[{idx} * horizon + tick - {delay}] {op} s.v_{cell}')
        return lines

    @staticmethod
    def run_tick(guarded):
        body = 'boundary' if guarded else 'interior'
        return [f'        {body}(b, nd, s, tick)',
                f'        report_{body}(s, tick, horizon, out)',
                '        if decisions != NULL:',
                f'            decisions_{body}(s, tick, horizon, decisions)']

    def preamble(self):
        lines = ['# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False',
                 '# distutils: language = c++', 'import numpy as np',
                 f'from {self.space_module} cimport {self.space_class}',
                 'from libc.math cimport fabs, expm1, log1p, NAN, INFINITY', '', 'ctypedef long long i64',
                 'ctypedef unsigned long long u64', '', 'cdef extern from "_mx_loop_arithmetic.h" nogil:',
                 '    i64 ix_(i64 *, i64, i64)', '    i64 f2i(double)', '    i64 max_i(i64, i64)',
                 '    i64 min_i(i64, i64)', '    double max_d(double, double)', '    double min_d(double, double)',
                 '    double pow_d_(i64 *, double, double)', '    i64 ipow_i_(i64 *, i64, i64)',
                 '    i64 abs_i(i64)', '    double divc_d_(i64 *, double, double)',
                 '    double floordiv_d_(i64 *, double, double)', '    i64 floordiv_i_(i64 *, i64, i64)',
                 '    double mod_d_(i64 *, double, double)', '    i64 mod_i_(i64 *, i64, i64)',
                 '    double round_n_(i64 *, double, i64)', '    i64 round_i_(i64 *, double)', '',
                 'cdef struct Book:', '    i64 nrows']
        for name, field in self.fields.items():
            decl = TYPES[field['dtype']]
            if field['role'] != 'scalar':
                decl = f'const {decl} *'
            lines.append(f'    {decl} v_{name}')
        lines.extend(f'    double *assumption_{name}' for _, name in self.bound_inputs)
        return lines

    def render(self):
        plan = self.plan
        lines = self.preamble()
        if plan.get('structured_control'):
            lines.extend(['', 'from libc.math cimport erf, exp, log, sqrt'])
        if self.spec.get('math_refs'):
            lines.append('import math')
        if self.dense or self.memoized_keys:
            lines.append('from libc.string cimport memset')
        if len(self.bound_inputs) > 1:
            lines.append('from libc.string cimport memcpy')
        lines.extend(['', 'cdef struct State:', '    i64 length, err, cell_error'])
        for cell in plan['constants']:
            name = cell['name']
            lines.append(f'    {TYPES[cell["type"]]} k_{name}')
            if name in self.lazy_constants:
                lines.append(f'    bint ready_{name}')
        for cell in self.phases:
            name, ty = cell['name'], TYPES[cell['type']]
            dimension = f'[{self.dense[name]["width"]}]' if name in self.dense else ''
            if name not in self.dense_current_ring:
                lines.append(f'    {ty} v_{name}{dimension}')
            if name in self.conditional_phases:
                lines.append(f'    bint done_{name}')
            if name in self.history:
                lines.append(f'    {ty} r_{name}[{self.history[name][1]}]{dimension}')
        for cell in self.cached:
            name = cell['name']
            lines.extend([f'    i64 time_{name}', f'    {TYPES[cell["type"]]} value_{name}'])
        for role, cells in [('call_pure', plan['pure_functions']), ('call_keyed', plan['keyed_functions'])]:
            for cell in cells:
                name = cell['name']
                if (role, name) in self.memoized_keys:
                    width = prod(self.memoized_keys[role, name])
                    lines.extend([f'    bint memo_valid_{name}[{width}]',
                                  f'    {TYPES[cell["type"]]} memo_value_{name}[{width}]'])
                    if role == 'call_pure':
                        lines.append(f'    i64 memo_month_{name}')
        if self.dense:
            lines.extend(['', 'cdef inline i64 dense_key(State *s, i64 key, i64 width) noexcept nogil:',
                          '    if not 0 <= key < width:', '        s.err |= 1', '        return 0',
                          '    return key', ''])
        for cell in self.phases:
            name, ty = cell['name'], TYPES[cell['type']]
            if name in self.history:
                depth, cap = self.history[name]
                width = self.dense.get(name, {}).get('width')
                argument = ', i64 key' if width else ''
                subscript = f'[dense_key(s, key, {width})]' if width else ''
                lines.extend(['', f'cdef inline {ty} h_{name}(State *s, i64 month, i64 latest{argument}) noexcept nogil:',
                              f'    if month < 0 or month > latest or latest - month > {depth}:',
                              '        s.err |= 16', '        return 0',
                              f'    return s.r_{name}[month & {cap - 1}]{subscript}'])
        for role, cells in [('constant', plan['constants']), ('phase', self.phases),
                            ('call_pure', plan['pure_functions']), ('call_keyed', plan['keyed_functions'])]:
            for cell in cells:
                lines.extend(self.function(role, cell))
        length = plan['horizon']['constant']
        lines.extend(['cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:',
                      '    s.err = 0', '    s.cell_error = 0'])
        lines.extend(f'    s.time_{cell["name"]} = -1' for cell in self.cached)
        for role, name in self.memoized_keys:
            lines.append(f'    memset(&s.memo_valid_{name}[0], 0, sizeof(s.memo_valid_{name}))')
            if role == 'call_pure':
                lines.append(f'    s.memo_month_{name} = 0')
        lines.extend(f'    s.ready_{cell["name"]} = False' for cell in plan['constants']
                     if cell['name'] in self.lazy_constants)
        for cell in plan['constants']:
            name = cell['name']
            if name not in self.lazy_constants:
                lines.append(f'    s.k_{name} = constant_{name}(b, nd, s, 0)')
        horizon_value = self.constant_reference(length)
        if plan['horizon']['type'] == 'f64':
            horizon_value = f'f2i({horizon_value})'
        lines.extend([f'    s.length = {horizon_value}', '    if not 0 <= s.length <= horizon:',
                      '        s.err |= 32', ''])
        for (role, name), width in self.bound_inputs.items():
            months = plan['inputs']['T']
            keyed = role == 'call_keyed'
            stop, args = (width, '0, t') if keyed else ('s.length', 't')
            lines.extend([f'cdef void bind_input_{name}(Book *b, i64 row, State *s, double *out) noexcept nogil:',
                          '    cdef i64 t, when, written = 0', '    cdef double value',
                          '    if s.err:', f'        for t in range({width}):', '            out[t] = NAN',
                          '        return', f'    for t in range({stop}):'])
            if role == 'phase':
                for dependency in self.delays:
                    if dependency not in self.stateless_phases[name]:
                        continue
                    delta = self.delays[name] - self.delays[dependency]
                    lines.extend([f'        when = t + ({delta})',
                                  f'        s.v_{dependency} = (phase_{dependency}(b, row, s, when)'
                                  f' if 0 <= when < {self.phase_end(dependency)} else 0)'])
                    if dependency in self.conditional_phases:
                        lines.append(f'        s.done_{dependency} = True')
            lines.extend([f'        value = {role}_{name}(b, row, s, {args})', '        if s.err:'])
            if keyed:
                lines.extend([f'            initialize(b, row, s, {months})',
                              '            if not s.err:', '                out[t] = NAN',
                              '                written = t + 1', '                continue'])
            lines.extend(['            break', '        out[t] = value', '        written = t + 1',
                          f'    for t in range(written, {width}):', '        out[t] = NAN', ''])
        if self.bound_inputs:
            shared = len(self.bound_inputs) > 1
            initial = 'initial' if shared else 'state'
            declaration = 'initial, state' if shared else 'state'
            lines.extend(['cdef void bind_inputs(Book *b) noexcept nogil:', '    cdef Book available = b[0]',
                          f'    cdef State {declaration}', '    cdef i64 row', '    for row in range(b.nrows):'])
            lines.extend(f'        available.assumption_{name} = NULL' for _, name in self.bound_inputs)
            lines.append(f'        initialize(&available, row, &{initial}, {plan["inputs"]["T"]})')
            for (_, name), width in self.bound_inputs.items():
                # Each table starts from the same state so a failed prefetch does
                # not publish cached values or suppress work in another table.
                if shared:
                    lines.append('        memcpy(&state, &initial, sizeof(State))')
                lines.extend([f'        bind_input_{name}(&available, row, &state, b.assumption_{name} + row * {width})',
                              f'        available.assumption_{name} = b.assumption_{name}'])
            lines.append('')
        dmax = plan['month']['max_delay']
        # Match the reference CPU emitter's cutoff for duplicating the
        # phase body. Guarding every tick is faster for the larger VA plan.
        has_interior = len(self.phases) <= MAX_SPLIT_PHASES
        has_boundary = dmax or not has_interior
        if has_boundary:
            lines.extend(self.monthly(True))
            lines.append('')
        if has_interior:
            lines.extend(self.monthly(False))
        report = [(field['cell'], field['delay']) for field in plan['quantities']]
        decisions = [(cell['name'], cell['delay']) for cell in self.decisions]
        if has_interior:
            lines.extend(self.output_lines('report', report, False))
            lines.extend(self.output_lines('decisions', decisions, False))
        if has_boundary:
            lines.extend(self.output_lines('report', report, True))
            lines.extend(self.output_lines('decisions', decisions, True))
        indices = 'tick, first, last' if has_interior and dmax else 'tick'
        lines.extend(['', 'cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,',
                      '                  i64 *decisions) noexcept nogil:',
                      f'    cdef i64 {indices}',
                      '    initialize(b, nd, s, horizon)', '    if s.err:', '        return'])
        if not has_interior:
            lines.append(f'    for tick in range(s.length + {dmax}):')
            lines.extend(self.run_tick(True))
        elif dmax:
            lines.extend([f'    first = {dmax}',
                          '    last = max(first, s.length)',
                          '    for tick in range(first):'])
            lines.extend(self.run_tick(True))
            lines.append('    for tick in range(first, last):')
            lines.extend(self.run_tick(False))
            lines.append(f'    for tick in range(last, s.length + {dmax}):')
            lines.extend(self.run_tick(True))
        else:
            lines.append('    for tick in range(s.length):')
            lines.extend(self.run_tick(False))
        # Keep the native kernel separate from the Python wrappers. Inlining
        # it into both entry points hurt register allocation on large books.
        lines.extend(['', 'ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil',
                      'cdef volatile ProjectionFn run_projection = project'])
        lines.extend(self.binding())
        return '\n'.join(lines)

    def binding(self):
        plan = self.plan
        refs = self.spec.get('refs', {})
        data_ref = self.spec.get('data_ref', 'data')
        row_count_cell = self.spec.get('row_count_cell', 'model_point_table')
        attributes = self.spec.get('attribute_inputs', ())
        quantities = tuple(field['name'] for field in plan['quantities'])
        decisions = tuple(cell['name'] for cell in self.decisions)
        lines = ['', f'QUANTITIES = {quantities!r}', f'DECISIONS = {decisions!r}', '',
                 'cdef class PreparedLoop:', '    cdef Book book',
                 '    cdef list owners', f'    cdef {self.space_class} space',
                 '    cdef object data', '    cdef bint ready', '',
                 '    cdef void check_binding(self) except *:',
                 f'        if self.space is None or self.data is not self.space.{data_ref}:',
                 '            raise ValueError("The scheduled input space changed. Bind the report again.")']
        for name, value in refs.items():
            if type(value) is float:
                condition = f'float(self.space.{name}).hex() != {value.hex()!r}'
            else:
                condition = f'self.space.{name} != {value!r}'
            lines.extend([f'        if {condition}:',
                          f'            raise ValueError("Scheduled reference {name} has changed")'])
        for name in self.spec.get('math_refs', ()):
            lines.extend([f'        if self.space.{name} is not math:',
                          f'            raise ValueError("Scheduled reference {name} has changed")'])
        lines.extend(['', '    cdef void check_ready(self) except *:',
                      '        if not self.ready:', '            raise ValueError("Incomplete report binding")',
                      '        self.check_binding()'])
        lines.extend(['', f'    def __init__(self, {self.space_class} space not None):',
                      '        cdef const unsigned char[::1] storage'])
        if self.bound_inputs:
            lines.append('        cdef double[:, ::1] assumption')
        lines.extend([
                      f'        if self.space is not None or type(space) is not {self.space_class}:',
                      '            raise TypeError("Expected an exact compiled space and a new report binding")',
                      '        self.space = space', f'        self.data = space.{data_ref}',
                      '        self.check_binding()', '        self.owners = []',
                      f'        self.book.nrows = len(self.data.{row_count_cell}())',
                      '        if not self.book.nrows:', '            raise ValueError("The book is empty")'])
        for name, count in self.spec.get('input_counts', {}).items():
            value = f'self.data.{name}' if name in attributes else f'self.data.{name}()'
            lines.extend([f'        if {value} != {count}:',
                          f'            raise ValueError("Compiled input count {name} has changed")'])
        bound_cells = self.spec.get('bound_cells', {})
        for name, field in self.fields.items():
            if name in bound_cells:
                lines.extend(['        bound_values = np.empty(self.book.nrows, dtype=np.int64)',
                              '        for row in range(self.book.nrows):',
                              f'            count = self.space[row].{bound_cells[name]}()',
                              '            if not isinstance(count, (int, np.integer)):',
                              f'                raise TypeError("Bound policy Cell {bound_cells[name]} must return an integer")',
                              '            bound_values[row] = count'])
                value = 'bound_values'
            else:
                value = f'self.data.{name}'
                if name not in attributes:
                    value += '()'
            ty = TYPES[field['dtype']]
            if field['role'] == 'scalar':
                lines.append(f'        self.book.v_{name} = {value}')
            else:
                dtype = 'int64' if field['dtype'] == 'i64' else 'float64'
                shape = field['shape']
                dims = repr(tuple(shape))
                if field['role'] == 'policy' or field.get('per_policy'):
                    dims = '(self.book.nrows, ' + ''.join(f'{dim}, ' for dim in shape[1:]) + ')'
                lines.extend([f'        array = np.require({value}, dtype={dtype!r}, requirements=("F", "A"))',
                              f'        if tuple(np.shape(array)) != {dims}:',
                              f'            raise ValueError("Invalid table shape for {name}")',
                              '        storage = array.ravel(order="F").view(np.uint8)',
                              '        self.owners.append(storage)',
                              f'        self.book.v_{name} = <const {ty} *>&storage[0]'])
        for (_, name), width in self.bound_inputs.items():
            lines.extend([f'        array = np.empty((self.book.nrows, {width}), dtype=np.float64)',
                          '        assumption = array', '        self.owners.append(array)',
                          f'        self.book.assumption_{name} = &assumption[0, 0]'])
        if self.bound_inputs:
            lines.append('        bind_inputs(&self.book)')
        lines.append('        self.ready = True')
        T, Q = plan['inputs']['T'], len(plan['quantities'])
        K = len(decisions)
        lines.extend(['', '    def totals(self, i64 count):', '        cdef State state', '        cdef i64 item',
                      '        self.check_ready()', '        if count < 0:', '            raise ValueError("Negative policy count")',
                      f'        out = np.zeros(({Q}, {T}), dtype=np.float64)', '        cdef double[:, ::1] view = out',
                      '        for item in range(count):',
                      f'            run_projection(&self.book, &state, item % self.book.nrows, {T}, &view[0, 0], NULL)',
                      '            if state.err:', '                raise ValueError((item, state.err, state.cell_error))',
                      '        return out', '',
                      '    def shipped(self, bint include_decisions=False):',
                      '        cdef State state', '        cdef i64 item', '        cdef i64 *trace = NULL',
                      '        cdef i64[:, :, ::1] discrete', '        self.check_ready()',
                      f'        out = np.zeros((self.book.nrows, {Q}, {T}), dtype=np.float64)',
                      '        cdef double[:, :, ::1] view = out',
                      '        if include_decisions:',
                      f'            decisions = np.zeros((self.book.nrows, {K}, {T}), dtype=np.int64)',
                      '            discrete = decisions',
                      '        for item in range(self.book.nrows):',
                      f'            if include_decisions and {K}:', '                trace = &discrete[item, 0, 0]',
                      f'            run_projection(&self.book, &state, item, {T}, &view[item, 0, 0], trace)',
                      '            if state.err:', '                raise ValueError((item, state.err, state.cell_error))',
                      '        if include_decisions:', '            return out, decisions', '        return out', ''])
        return lines


def _emitter(plan, spec, space_module, space_class):
    if plan.get('mode') == 'demand':
        from modelx_cython.demand_loops import DemandEmitter

        return DemandEmitter(plan, spec, space_module, space_class)
    return _Emitter(plan, spec, space_module, space_class)


def stage_prepared_loop(spec_file, model_path, units, model_spec, sampled_model):
    """Stage a supplied or generated schedule alongside the normal extensions."""
    spec_dir = Path(spec_file).resolve().parent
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
    planned = 'planner' in model_spec
    reference_arithmetic = planned and 'arithmetic_header' not in model_spec
    if planned:
        from modelx_cython.monthly_planner import create_plan

        supplied = {'plan', 'source_sha256', 'refs', 'attribute_inputs'} & model_spec.keys()
        if supplied:
            raise ValueError(f'These entries are supplied by the monthly planner: {", ".join(sorted(supplied))}')
        plan, model_spec, arithmetic = create_plan(spec_dir, model_spec, unit, space_class, sampled_model)
        if 'arithmetic_header' in model_spec:
            arithmetic = spec_dir / model_spec['arithmetic_header']
    else:
        if sha256(unit.source.encode('utf-8')).hexdigest() != model_spec['source_sha256']:
            raise ValueError('Prepared schedule and exported model source differ')
        plan_path = spec_dir / model_spec['plan']
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        arithmetic = spec_dir / model_spec['arithmetic_header']
    _validate(plan, model_spec)
    emitter = _emitter(plan, model_spec, space_module, space_class)
    filename = '_mx_prepared_loop.pyx'
    (model_path / filename).write_text(emitter.render(), encoding='utf-8')
    if planned:
        (model_path / '_mx_prepared_plan.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    header = model_path / '_mx_loop_arithmetic.h'
    if not reference_arithmetic:
        shutil.copyfile(arithmetic, header)
    else:
        checkout = spec_dir / model_spec['planner']['reference_checkout']
        notice = (checkout / 'LICENSE.txt').read_text(encoding="utf-8").strip()
        # Skip the optional glibc pow resolver for modules whose linker can
        # omit libm because the schedule has no floating point powers.
        use_libm = "" if _uses_floating_power(plan) else "#define PILOT_CPU_LIBM_POW 1\n"
        header.write_text(f"/*\n{notice}\n*/\n" + use_libm + arithmetic.read_text(encoding="utf-8"), encoding="utf-8")
    return Path(model_path.name) / filename


def _uses_floating_power(node):
    if isinstance(node, dict):
        return (node.get("op") == "pow" and node.get("type") == "f64"
                or any(map(_uses_floating_power, node.values())))
    if isinstance(node, list):
        return any(map(_uses_floating_power, node))
    return False


def _is_identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value) is not None


def _validate(plan, spec):
    if (plan.get('format') != 'lifelib-loop-schedule' or plan.get('version') != 1
            or plan.get('levels') or plan['month'].get('start')):
        raise ValueError('Expected a lifelib version 1 monthly schedule starting at month zero')
    def integer(value):
        return type(value) is int and 0 <= value < 2**31

    fields = plan['inputs']['fields']
    if not integer(plan['inputs']['T']) or not plan['inputs']['T'] or not plan['quantities']:
        raise ValueError('Prepared schedule requires a positive horizon and at least one quantity')
    for field in fields:
        if (field['role'] not in ('scalar', 'policy', 'table')
                or field['dtype'] not in ('i64', 'f64')
                or any(not integer(n) or not n for n in field.get('shape', ()))):
            raise ValueError(f'Unsupported input field {field["name"]}')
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
    for cell in phases.values():
        delay = cell['delay']
        if not integer(delay) or delay > dmax:
            raise ValueError(f'Invalid delay for {cell["name"]}')
        if 'ring_size' in cell:
            size, depth = cell['ring_size'], cell['ring_depth']
            if (not integer(size) or not integer(depth) or size <= depth or size & (size - 1)):
                raise ValueError(f'Invalid history ring for {cell["name"]}')
        if 'dense' in cell and (not integer(cell['dense']['width']) or not cell['dense']['width']):
            raise ValueError(f'Invalid dense phase width for {cell["name"]}')
    for quantity in plan['quantities']:
        if 'dense' in phases[quantity['cell']]:
            raise ValueError(f'Dense phase output {quantity["name"]} must select a scalar through a Cell')
        if quantity['delay'] != phases[quantity['cell']]['delay']:
            raise ValueError(f'Unexpected output delay for {quantity["name"]}')

    def check_names(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ('name', 'cell', 'constant') and not _is_identifier(value):
                    raise ValueError(f'Invalid prepared schedule identifier {value!r}')
                if key == 'params' and not all(map(_is_identifier, value)):
                    raise ValueError('Invalid prepared schedule parameter names')
                check_names(value)
        elif isinstance(node, list):
            for value in node:
                check_names(value)

    for block in (fields, plan['constants'], list(phases.values()), plan['pure_functions'],
                  plan['keyed_functions'], plan['horizon']):
        check_names(block)
    for name in (*spec.get('refs', {}), *spec.get('math_refs', ()), *spec.get('input_counts', {}),
                 spec.get('data_ref', 'data'),
                 spec.get('row_count_cell', 'model_point_table')):
        if not _is_identifier(name):
            raise ValueError(f'Invalid binding name {name!r}')
