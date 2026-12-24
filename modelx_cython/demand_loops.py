"""Lower dynamically keyed reports using the native schedule arithmetic and binding."""

from modelx_cython.prepared_loops import TYPES, _Emitter


DEFAULT_LIMITS = dict(keys=1_000_000, retries=1_000_000, depth=100_000, bytes=256 * 1024**2)

_RUNTIME = '''
cdef extern from * nogil:
    """
    #include <array>
    #include <algorithm>
    #include <memory_resource>
    #include <optional>
    #include <unordered_map>
    #include <vector>
    // Report layouts and rank tables differ between extension modules.
    // Internal linkage prevents C++ from merging their definitions.
    namespace {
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
    // One allocation domain per policy. Count actual container allocations,
    // including transient peaks during rehash, and stop before crossing the cap.
    struct PolicyMemory final : std::pmr::memory_resource {
        size_t live = 0, peak = 0;
        void* do_allocate(size_t n, size_t align) override {
            if (n > @BYTES@ULL - live) throw std::bad_alloc();
            void *p = std::pmr::new_delete_resource()->allocate(n, align);
            live += n;
            peak = std::max(peak, live);
            return p;
        }
        void do_deallocate(void *p, size_t n, size_t align) override {
            live -= n;
            std::pmr::new_delete_resource()->deallocate(p, n, align);
        }
        bool do_is_equal(const std::pmr::memory_resource &r) const noexcept override {
            return this == &r;
        }
    };
    // Only the currently suspended call at each depth needs a checkpoint.
    struct DemandFrame {
        DemandKey key;
        unsigned int pc;
        long long current, stop;
        unsigned long long locals[@SLOTS@];
        DemandFrame(DemandKey k) : key(k), pc(0), locals{} {}
    };
    struct DemandCache {
        using U = unsigned long long;
        struct Value { U bits = 0; unsigned char state = 0; };
        PolicyMemory memory;
        std::pmr::unordered_map<DemandKey, Value, DemandHash> memo{&memory};
        std::pmr::vector<std::pmr::vector<Value>> dense{&memory};
        std::pmr::vector<DemandFrame> stack{&memory};
        U keys = 0, probes = 0, retries = 0, depth = 0;
        // An injective rectangular subdomain for cheap integer coordinates.
        // Other coordinates always use the complete tuple as their key.
        static size_t slot(const DemandKey& key) noexcept {
            static constexpr unsigned char ranks[] = {@RANKS@};
            auto rank = ranks[key.fields[0]];
            if (rank == 0) return 0;
            if (rank <= 2 && key.fields[1] < @WINDOW@) {
                if (rank == 1) return key.fields[1];
                if (key.fields[@LAST@] < 64) return 64 * key.fields[1] + key.fields[@LAST@];
            }
            return SIZE_MAX;
        }
        Value* find(const DemandKey& key) noexcept {
            auto index = slot(key);
            if (index != SIZE_MAX) {
                if (dense.empty()) return nullptr;
                auto& values = dense[key.fields[0]];
                return index < values.size() ? &values[index] : nullptr;
            }
            auto it = memo.find(key);
            return it == memo.end() ? nullptr : &it->second;
        }
        int lookup(const DemandKey& key, U *bits) noexcept {
            ++probes;
            auto v = find(key);
            if (!v || !v->state) return 0;
            if (v->state == 1) return -1;
            *bits = v->bits;
            return 1;
        }
        int push(const DemandKey& key) noexcept {
            if (keys >= @KEYS@ULL) return 65536;
            if (stack.size() >= @DEPTH@ULL) return 131072;
            if (!stack.empty() && ++retries > @RETRIES@ULL) return 262144;
            try {
                auto index = slot(key);
                if (index == SIZE_MAX) {
                    memo.emplace(key, Value{0, 1});
                } else {
                    if (dense.empty()) dense.resize(@COUNT@);
                    auto& values = dense[key.fields[0]];
                    if (index >= values.size()) values.resize(index+1);
                    values[index].state = 1;
                }
                stack.emplace_back(key);
                ++keys;
                depth = std::max(depth, U(stack.size()));
                return 0;
            } catch (...) {
                return 524288;
            }
        }
        U peak() const noexcept { return memory.peak; }
        void publish(U bits) noexcept {
            *find(stack.back().key) = Value{bits, 2};
            stack.pop_back();
        }
        bool empty() const noexcept { return stack.empty(); }
        DemandFrame* top() noexcept { return &stack.back(); }
    };
    // Some libraries allocate initial bucket storage on construction.
    // No C++ exception may cross the noexcept projection boundary.
    struct DemandOwner {
        std::optional<DemandCache> cache;
        DemandCache *start() noexcept {
            try { return &cache.emplace(); }
            catch (...) { return nullptr; }
        }
    };
    }
    """
    cdef cppclass DemandKey:
        u64 fields[@WIDTH@]
    cdef cppclass DemandFrame:
        DemandKey key
        unsigned int pc
        i64 current, stop
        u64 locals[@SLOTS@]
    cdef cppclass DemandCache:
        int lookup(const DemandKey&, u64 *) noexcept
        int push(const DemandKey&) noexcept
        u64 peak() noexcept
        u64 probes, retries, keys, depth
        void publish(u64) noexcept
        bint empty() noexcept
        DemandFrame *top() noexcept
    cdef cppclass DemandOwner:
        DemandCache *start() noexcept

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
    i64 length, err, cell_error
    u64 peak_bytes, probes, retries, keys, depth

cdef inline u64 request(State *s, DemandKey key) noexcept nogil:
    cdef u64 bits = 0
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
        self.slots = max((len(c['locals']) for c in self.cells.values() if self.checkpoints(c)), default=1)

    @staticmethod
    def checkpoints(cell):
        # Only constant-step top-level ranges have a single resumable entry.
        # Resume only outer loops with immutable parameters. Nested loops
        # and reassigned arguments retain the normal checked retry path.
        from ._isl import _walk
        if any(x.get('s') == 'set_param' for x in _walk(cell['stmts'])):
            return []
        return [i for i, s in enumerate(cell['stmts'], 1)
                if s['s'] == 'range' and any(x.get('op') == 'demand' for x in _walk(s['body']))]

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
        if op == 'demand':
            # Evaluate arguments in Python order. A failing arithmetic key
            # must stop before a later dependency can consume the budget.
            args = [self.expr(self.operand(arg, lines, indent)) for arg in node['args']]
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
        if node['op'] not in ('const', 'local', 'param', 'month', 'demand'):
            lines.extend([indent + 'if s.err:', indent + '    return 0'])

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
                lines.extend([indent + '    if s.err:', indent + '        return 0'])
                self.block(stmt['body'], lines, indent + '    ')
            elif tag == 'while':
                lines.append(indent + 'while True:')
                inner = indent + '    '
                condition = self.expression(stmt['c'], lines, inner)
                lines.extend([inner + f'if not ({condition}):', inner + '    break'])
                lines.extend([inner + 'if s.err:', inner + '    return 0'])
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
        resume = self.checkpoints(cell)
        saved = {v['name']: v['type'] for v in cell['locals']}
        if resume:
            lines.extend(['    cdef DemandFrame *frame = s.cache.top()', '    cdef i64 bound_start, bound_stop'])
            # A zero-trip range must not overwrite the last checkpoint.
            # Commit its bounds only after entering an iteration.
            pos = 0
            for pc in resume:
                stmt = cell['stmts'][pc - 1]
                lines.append(f'    if frame.pc < {pc}:')
                self.block(cell['stmts'][pos:pc - 1], lines, '        ')
                for arg in ('start', 'stop'):
                    self.expression_assignment('bound_' + arg, stmt[arg], lines, '        ')
                lines.extend([f'    elif frame.pc == {pc}:', '        bound_start = frame.current',
                              '        bound_stop = frame.stop'])
                for i, (name, kind) in enumerate(saved.items()):
                    value = _unpack(f'frame.locals[{i}]', kind)
                    lines.append(f'        l_{name} = {value}')
                lines.extend([f'    if frame.pc <= {pc}:',
                              f'        for l_{stmt["name"]} in range(bound_start, bound_stop, {stmt["step"]}):',
                              f'            frame.pc = {pc}', '            frame.stop = bound_stop',
                              f'            frame.current = l_{stmt["name"]}'])
                for i, (name, kind) in enumerate(saved.items()):
                    lines.append(f'            frame.locals[{i}] = {_pack("l_" + name, kind)}')
                self.block(stmt['body'], lines, '            ')
                pos = pc
            self.block(cell['stmts'][pos:], lines, '    ')
        else:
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
        import sys
        flag = "/std:c++17" if sys.platform == "win32" else "-std=c++17"
        lines = [f"# distutils: extra_compile_args = {flag}", *self.preamble()]
        lines.extend(['', 'from libc.math cimport erf, exp, log, sqrt'])
        if self.spec.get('math_refs'):
            lines.append('import math')
        ranks = [255] * (len(self.cells) + 1)
        for cell in self.cells.values():
            abi = cell['abi']
            if len(abi) <= 2 and all(t == 'i64' for t in abi):
                ranks[cell['id']] = len(abi)
        # A wider axis still has exact hash-based storage. The window is
        # only a layout choice, never a restriction on the modeled keys.
        settings = dict(slots=max(1, self.slots), width=self.width, last=min(2, self.width - 1), ranks=', '.join(map(str, ranks)),
                        count=len(ranks), window=min(self.plan['inputs']['T'] + 1, 4096),
                        **self.plan.get('demand_limits', DEFAULT_LIMITS))
        runtime = _RUNTIME
        for key, value in settings.items():
            runtime = runtime.replace('@' + key.upper() + '@', str(value))
        lines.extend(runtime.splitlines())
        for cell in self.cells.values():
            lines.extend(self.body(cell))
        lines.extend(['cdef u64 compute(Book *b, i64 nd, State *s, DemandKey key) noexcept nogil:'])
        for cell in self.cells.values():
            call = f'compute_{cell["id"]}(b, nd, s, key)'
            lines.extend([f'    if key.fields[0] == {cell["id"]}:',
                          f'        return {_pack(call, cell["type"])}'])
        lines.extend(['    s.err |= 128', '    return 0', '',
                      'cdef u64 evaluate(Book *b, i64 nd, State *s, DemandKey key) noexcept nogil:',
                      '    cdef u64 value = 0', '    cdef int hit = s.cache.lookup(key, &value)',
                      '    if hit > 0:', '        return value',
                      '    if hit < 0:', '        s.err |= 128', '        return 0',
                      '    s.err |= s.cache.push(key)', '    if s.err:', '        return 0',
                      '    # Each Cell stops at its first missing dependency. Retry it once that',
                      '    # dependency has been published, using the same numeric inputs.',
                      '    while not s.cache.empty():', '        s.pending = False',
                      '        value = compute(b, nd, s, s.cache.top().key)',
                      '        if s.err:', '            return 0',
                      '        if s.pending:', '            s.err |= s.cache.push(s.next_key)',
                      '            if s.err:', '                return 0',
                      '        else:', '            s.cache.publish(value)', '    return value', '',
                      'cdef void run_projection(Book *b, State *s, i64 nd, i64 horizon, double *out,',
                      '                         i64 *decisions, bint accumulate) noexcept nogil:',
                      '    cdef DemandOwner owner', '    cdef DemandCache *cache = owner.start()',
                      '    s.cache = cache', '    s.err = 0', '    s.cell_error = 0',
                      '    if cache == NULL:', '        s.err = 524288',
                      '        s.peak_bytes = s.keys = s.depth = s.probes = s.retries = 0',
                      '        return',
                      '    run_demand(b, s, nd, horizon, out, accumulate)',
                      '    s.peak_bytes = cache.peak()', '    s.keys = cache.keys',
                      '    s.depth = cache.depth', '    s.probes = cache.probes',
                      '    s.retries = cache.retries', '    s.cache = NULL', '',
                      'cdef void run_demand(Book *b, State *s, i64 nd, i64 horizon, double *out, bint accumulate) noexcept nogil:',
                      '    cdef DemandKey key', '    cdef i64 t, length'])
        horizon = self.cells[self.plan['horizon']['constant']]
        lines.extend('    ' + stmt for stmt in self.key(horizon, []))
        length = _unpack("evaluate(b, nd, s, key)", horizon["type"])
        lines.extend([f'    length = {length}',
                      '    if s.err:', '        return', '    if not 0 <= length <= horizon:',
                      '        s.err |= 32', '        return', '    s.length = length', '    for t in range(length):'])
        for i, quantity in enumerate(self.plan['quantities']):
            cell = self.cells[quantity['cell']]
            lines.extend('        ' + stmt for stmt in self.key(cell, ['t']))
            val = _unpack('evaluate(b, nd, s, key)', cell['type'])
            lines.extend(['        if accumulate:', f'            out[{i} * horizon + t] += {val}',
                          '        else:', f'            out[{i} * horizon + t] = {val}',
                          '        if s.err:', '            return'])
        lines.extend(self.binding())
        return '\n'.join(lines)
