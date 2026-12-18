"""Lower dynamically keyed reports using the native schedule arithmetic and binding."""

from modelx_cython.prepared_loops import TYPES, _Emitter


_RUNTIME = '''
cdef extern from * nogil:
    """
    #include <array>
    #include <unordered_map>
    #include <vector>
    struct DemandKey {
        std::array<unsigned long long, @WIDTH@> fields;
        bool operator==(const DemandKey& rhs) const { return fields == rhs.fields; }
    };
    struct DemandHash {
        size_t operator()(const DemandKey& key) const noexcept {
            size_t h = 0;
            for (auto v : key.fields)
                h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct DemandCache {
        struct Value { unsigned long long bits; bool done; };
        std::unordered_map<DemandKey, Value, DemandHash> memo;
        std::vector<DemandKey> stack;
        int lookup(const DemandKey& key, unsigned long long *bits) const noexcept {
            auto hit = memo.find(key);
            if (hit == memo.end()) return 0;
            if (!hit->second.done) return -1;
            *bits = hit->second.bits;
            return 1;
        }
        bool push(const DemandKey& key) noexcept {
            try {
                memo.emplace(key, Value{0, false});
                stack.push_back(key);
                return true;
            } catch (...) {
                return false;
            }
        }
        void publish(unsigned long long bits) noexcept {
            memo.find(stack.back())->second = Value{bits, true};
            stack.pop_back();
        }
        bool empty() const noexcept { return stack.empty(); }
        const DemandKey& top() const noexcept { return stack.back(); }
    };
    """
    cdef cppclass DemandKey:
        u64 fields[@WIDTH@]
    cdef cppclass DemandCache:
        int lookup(const DemandKey&, u64 *) noexcept
        bint push(const DemandKey&) noexcept
        void publish(u64) noexcept
        bint empty() noexcept
        const DemandKey& top() noexcept

cdef union FloatBits:
    u64 bits
    double value

cdef inline u64 pack(double value) noexcept nogil:
    cdef FloatBits code
    code.value = value
    return code.bits

cdef inline double unpack(u64 bits) noexcept nogil:
    cdef FloatBits code
    code.bits = bits
    return code.value

cdef struct State:
    DemandCache *cache
    DemandKey next_key
    bint pending
    i64 err, cell_error

cdef inline u64 request(State *s, DemandKey key) noexcept nogil:
    cdef u64 bits
    cdef int hit = s.cache.lookup(key, &bits)
    if hit > 0:
        return bits
    if hit < 0:
        s.err |= 128
    else:
        s.pending = True
        s.next_key = key
    return 0
'''


def _pack(value, kind):
    if kind == 'f64':
        return f'pack({value})'
    return f'<u64>({value})'


def _unpack(bits, kind):
    if kind == 'f64':
        return f'unpack({bits})'
    return f'<{TYPES[kind]}>({bits})'


class DemandEmitter(_Emitter):
    def __init__(self, plan, spec, space_module, space_class):
        super().__init__(plan, spec, space_module, space_class)
        self.cells = {cell['name']: cell for cell in plan['demand_cells']}
        self.width = 1 + max(len(cell['params']) for cell in self.cells.values())

    def key(self, cell, args):
        parts = [str(cell['id']), *(_pack(arg, kind) for arg, kind in zip(args, cell['abi']))]
        return [*(f'key.fields[{i}] = {value}' for i, value in enumerate(parts)),
                *(f'key.fields[{i}] = 0' for i in range(len(parts), self.width))]

    def temporary(self, kind):
        while True:
            name = f'_mx_expr_{self.next_temp}'
            self.next_temp += 1
            if name not in self.local_names:
                break
        self.temporaries.append(f'    cdef {TYPES[kind]} l_{name}')
        return {'op': 'local', 'type': kind, 'name': name}

    def expression(self, node, lines, indent):
        """Sequence Cell reads before the operation that consumes them."""
        op = node['op']
        if op == 'item':
            return 'nd'
        if op in ('erf', 'exp', 'log', 'sqrt'):
            argument = self.expression(node['x'], lines, indent)
            return f'{op}({argument})'
        if op == 'demand':
            args = [self.expression(arg, lines, indent) for arg in node['args']]
            temp = self.temporary(node['type'])
            lines.extend(indent + stmt for stmt in self.key(self.cells[node['name']], args))
            lines.extend([indent + f'{self.expr(temp)} = {_unpack("request(s, key)", node["type"])}',
                          indent + 'if s.pending or s.err:', indent + '    return 0'])
            return self.expr(temp)
        if op in ('and', 'or', 'select'):
            temp = self.temporary(node['type'])
            target = self.expr(temp)
            if op == 'select':
                condition = self.expression(node['c'], lines, indent)
                lines.append(indent + f'if {condition}:')
                self.expression_assignment(target, node['a'], lines, indent + '    ')
                lines.append(indent + 'else:')
                self.expression_assignment(target, node['b'], lines, indent + '    ')
            else:
                self.expression_assignment(target, node['args'][0], lines, indent)
                condition = target if op == 'and' else f'not {target}'
                for arg in node['args'][1:]:
                    lines.append(indent + f'if {condition}:')
                    self.expression_assignment(target, arg, lines, indent + '    ')
            return target
        result = dict(node)
        for name, value in node.items():
            if isinstance(value, dict):
                result[name] = self.operand(value, lines, indent)
            elif isinstance(value, list):
                result[name] = [self.operand(item, lines, indent) for item in value]
        return self.expr(result)

    def operand(self, node, lines, indent):
        if node['op'] in ('const', 'local', 'param', 'month'):
            return node
        temp = self.temporary(node['type'])
        self.expression_assignment(self.expr(temp), node, lines, indent)
        return temp

    def expression_assignment(self, target, node, lines, indent):
        value = self.expression(node, lines, indent)
        lines.append(indent + f'{target} = {value}')

    def block(self, body, lines, indent):
        if not body:
            lines.append(indent + 'pass')
        for stmt in body:
            tag = stmt['s']
            if tag == 'if':
                condition = self.expression(stmt['c'], lines, indent)
                lines.append(indent + f'if {condition}:')
                self.block(stmt['then'], lines, indent + '    ')
                if stmt['else']:
                    lines.append(indent + 'else:')
                    self.block(stmt['else'], lines, indent + '    ')
            elif tag == 'range':
                start = self.operand(stmt['start'], lines, indent)
                stop = self.operand(stmt['stop'], lines, indent)
                start, stop = self.expr(start), self.expr(stop)
                lines.append(indent + f'for l_{stmt["name"]} in range({start}, {stop}, {stmt["step"]}):')
                self.block(stmt['body'], lines, indent + '    ')
            elif tag == 'while':
                lines.append(indent + 'while True:')
                inner = indent + '    '
                condition = self.expression(stmt['c'], lines, inner)
                lines.extend([inner + f'if not ({condition}):', inner + '    break'])
                self.block(stmt['body'], lines, inner)
            elif tag in ('let', 'set_param'):
                prefix = 'l' if tag == 'let' else 'p'
                self.expression_assignment(f'{prefix}_{stmt["name"]}', stmt['x'], lines, indent)
            elif tag == 'return':
                value = self.expression(stmt['x'], lines, indent)
                lines.append(indent + f'return {value}')
            elif tag == 'eval':
                value = self.expression(stmt['x'], lines, indent)
                lines.append(indent + value)
            elif tag in ('break', 'continue'):
                lines.append(indent + tag)
            else:
                lines.extend(self.statements([stmt], indent))

    def body(self, cell):
        self.temporaries = []
        self.next_temp = 0
        self.local_names = {item['name'] for item in cell['locals']}
        lines = []
        self.block(cell['stmts'], lines, '    ')
        arguments = []
        for i, (name, kind) in enumerate(zip(cell['params'], cell['abi']), start=1):
            name = 't' if cell['time'] and i == 1 else 'p_' + name
            arguments.append(f'    cdef {TYPES[kind]} {name} = {_unpack(f"work.fields[{i}]", kind)}')
        locals_ = [f'    cdef {TYPES[item["type"]]} l_{item["name"]} = 0' for item in cell['locals']]
        return [f'cdef {TYPES[cell["type"]]} compute_{cell["id"]}(Book *b, i64 nd, State *s, '
                'DemandKey work) noexcept nogil:', '    cdef DemandKey key', *arguments, *locals_,
                *self.temporaries, *lines, '    return 0', '']

    def render(self):
        lines = self.preamble()
        lines.extend(['', 'from libc.math cimport erf, exp, log, sqrt'])
        if self.spec.get('math_refs'):
            lines.append('import math')
        lines.extend(_RUNTIME.replace('@WIDTH@', str(self.width)).splitlines())
        for cell in self.cells.values():
            lines.extend(self.body(cell))
        lines.extend(['cdef u64 compute(Book *b, i64 nd, State *s, DemandKey key) noexcept nogil:'])
        for cell in self.cells.values():
            call = f'compute_{cell["id"]}(b, nd, s, key)'
            lines.extend([f'    if key.fields[0] == {cell["id"]}:',
                          f'        return {_pack(call, cell["type"])}'])
        lines.extend(['    s.err |= 128', '    return 0', '',
                      'cdef u64 evaluate(Book *b, i64 nd, State *s, DemandKey key) noexcept nogil:',
                      '    cdef u64 value', '    cdef int hit = s.cache.lookup(key, &value)',
                      '    if hit > 0:', '        return value',
                      '    if hit < 0 or not s.cache.push(key):', '        s.err |= 128', '        return 0',
                      '    # Each Cell stops at its first missing dependency. Retry it once that',
                      '    # dependency has been published, using the same numeric inputs.',
                      '    while not s.cache.empty():', '        s.pending = False',
                      '        value = compute(b, nd, s, s.cache.top())',
                      '        if s.err:', '            return 0',
                      '        if s.pending:', '            if not s.cache.push(s.next_key):',
                      '                s.err |= 128', '                return 0',
                      '        else:', '            s.cache.publish(value)', '    return value', '',
                      'cdef void run_projection(Book *b, State *s, i64 nd, i64 horizon, double *out,',
                      '                         i64 *decisions) noexcept nogil:',
                      '    cdef DemandCache cache', '    cdef DemandKey key', '    cdef i64 t, length',
                      '    s.cache = &cache', '    s.err = 0', '    s.cell_error = 0'])
        horizon = self.cells[self.plan['horizon']['constant']]
        lines.extend('    ' + stmt for stmt in self.key(horizon, []))
        lines.extend([f'    length = <i64>({_unpack("evaluate(b, nd, s, key)", horizon["type"])})',
                      '    if s.err:', '        return', '    if not 0 <= length <= horizon:',
                      '        s.err |= 32', '        return', '    for t in range(length):'])
        for i, quantity in enumerate(self.plan['quantities']):
            cell = self.cells[quantity['cell']]
            lines.extend('        ' + stmt for stmt in self.key(cell, ['t']))
            val = _unpack('evaluate(b, nd, s, key)', cell['type'])
            lines.extend([f'        out[{i} * horizon + t] += {val}', '        if s.err:', '            return'])
        lines.extend(self.binding())
        return '\n'.join(lines)
