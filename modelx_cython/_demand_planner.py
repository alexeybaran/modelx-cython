"""Use the reference front end for reports requiring runtime dependency order."""

import ast
import json


_MATH = frozenset(('erf', 'exp', 'log', 'sqrt'))


class _Normalize(ast.NodeTransformer):
    def __init__(self, math_refs):
        self.math_refs = set(math_refs)

    def visit_Call(self, call):
        self.generic_visit(call)
        f = call.func
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and f.value.id in self.math_refs and f.attr in _MATH
                and len(call.args) == 1 and not call.keywords):
            call.func = ast.copy_location(ast.Name('_mx_math_' + f.attr, ast.Load()), f)
        return call

    def visit_Raise(self, stmt):
        # Schedules report the failing Cell, rather than evaluating its message.
        return ast.copy_location(ast.Raise(ast.Call(ast.Name('ValueError', ast.Load()), [], []), None), stmt)

    def visit_AugAssign(self, stmt):
        if isinstance(stmt.target, ast.Name):
            value = ast.BinOp(ast.Name(stmt.target.id, ast.Load()), stmt.op, stmt.value)
            return ast.copy_location(ast.Assign([stmt.target], value), stmt)
        return stmt

    def visit_Try(self, stmt):
        # Recognize the SEC overflow idiom. The native pow returns infinity
        # where Python raises OverflowError, so take the existing handler on
        # the explicit non-finite result check.
        if len(stmt.handlers) != 1 or len(stmt.body) != 2 or stmt.finalbody or stmt.orelse:
            return stmt
        handler = stmt.handlers[0]
        assign, guard = stmt.body
        if (ast.unparse(handler.type) != 'OverflowError' or handler.name is not None
                or len(handler.body) != 1
                or not isinstance(assign, ast.Assign) or len(assign.targets) != 1
                or not isinstance(assign.targets[0], ast.Name) or not isinstance(assign.value, ast.BinOp)
                or not isinstance(assign.value.op, ast.Pow) or not isinstance(guard, ast.If)
                or guard.orelse or len(guard.body) != 1 or not isinstance(guard.body[0], ast.Raise)
                or guard.body[0].cause is not None):
            return stmt
        base, power = map(ast.unparse, (assign.value.left, assign.value.right))
        result = assign.targets[0].id
        recovery = handler.body[0]
        if not (isinstance(recovery, ast.Raise) or
                (isinstance(recovery, ast.Assign) and len(recovery.targets) == 1
                 and ast.unparse(recovery.targets[0]) == result)):
            return stmt
        if (ast.unparse(guard.body[0].exc) != f'float.__pow__({base}, {power})'
                or ast.unparse(guard.test) != f'{result} - {result} != 0.0 and {base} - {base} == 0.0'):
            return stmt
        guard.body = [self.visit(recovery)]
        return [assign, guard]


def export_report(work, math_refs, *, fixed=False):
    from looptool.absint import Aff, Ref, add, const, sub
    from looptool.emit_cs import CsData, Unsupported
    from looptool.export_schedule import Exporter, JTrans, TY, cast, lit, node, truth
    from looptool.model import B, F, I, KEYED, TIME, Model, TypeInfer, specialise
    from looptool import schedule
    from types import SimpleNamespace

    def read(name):
        return json.loads((work / name).read_text(encoding='utf-8'))

    cfg = read('model_config.json')
    cfg['stable_forms'] = False
    if not fixed:
        cfg['dense_phases'] = {}
    model = Model(cfg, str(work))
    for cell in model.cells.values():
        cell.fdef = _Normalize(math_refs).visit(cell.fdef)
    problems = []
    class Infer(TypeInfer):
        def expr(self, expr, env, inst):
            if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                    and expr.func.id in math_calls):
                self.expr(expr.args[0], env, inst)
                return F
            return super().expr(expr, env, inst)

        def block(self, statements, env, inst, returns):
            for stmt in statements:
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                    for arg in stmt.iter.args if isinstance(stmt.iter, ast.Call) else ():
                        self.expr(arg, env, inst)
                    env[stmt.target.id] = I
                    self.block(stmt.body, env, inst, returns)
                elif isinstance(stmt, ast.While):
                    self.expr(stmt.test, env, inst)
                    self.block(stmt.body, env, inst, returns)
                else:
                    super().block([stmt], env, inst, returns)

    math_calls = {'_mx_math_' + name: name for name in _MATH}
    schedule.BUILTINS |= math_calls.keys()
    # The reference expression translator handles arithmetic, indexing and
    # conversion. Only Cell calls and control flow need different lowering.
    class Translate(JTrans):
        def ex(self, expr):
            if not fixed and isinstance(expr, ast.Name) and expr.id == self.m.item_param:
                return node('item', I), I
            return super().ex(expr)

        def call(self, expr):
            f = expr.func
            if isinstance(f, ast.Name) and f.id in math_calls:
                return node(math_calls[f.id], F, x=cast(*self.ex(expr.args[0]), F)), F
            if (isinstance(f, ast.Name) and f.id == 'float' and len(expr.args) == 1
                    and isinstance(expr.args[0], ast.Constant) and isinstance(expr.args[0].value, str)):
                return lit(float(expr.args[0].value))
            return super().call(expr)

        def cell_ref(self, expr, name, args):
            if fixed:
                result, ty = super().cell_ref(expr, name, args)
                if name in cfg['dense_phases']:
                    if result['op'] not in ('cur', 'hist'):
                        raise Unsupported(f'{name} has no scheduled dense phase at this read')
                    result['index'] = cast(*args[1], I)
                return result, ty
            callee = instances[expr._inst]
            if callee.kind == KEYED:
                types = callee.param_types
            elif callee.kind == TIME:
                args = [args[0], *(entry for param, entry in zip(callee.cell.params[1:], args[1:])
                                   if param in callee.generic)]
                types = [I] * len(args)
            else:
                types = []
            return node('demand', callee.type, name=callee.name,
                        args=[cast(x, src, dest) for (x, src), dest in zip(args, types)]), callee.type

        def block(self, statements):
            out = []
            for stmt in statements:
                if isinstance(stmt, ast.If):
                    out.append(dict(s='if', c=truth(*self.ex(stmt.test)),
                                    then=self.block(stmt.body), **{'else': self.block(stmt.orelse)}))
                elif isinstance(stmt, ast.For):
                    r = stmt.iter
                    if (not isinstance(stmt.target, ast.Name) or stmt.target.id not in self.inst.locals
                            or stmt.orelse or not isinstance(r, ast.Call) or not isinstance(r.func, ast.Name)
                            or r.func.id != 'range' or r.keywords or not 1 <= len(r.args) <= 3):
                        raise Unsupported('expected a range loop over a local integer')
                    start, stop = [ast.Constant(0), *r.args] if len(r.args) == 1 else r.args[:2]
                    stride = ast.literal_eval(r.args[2]) if len(r.args) == 3 else 1
                    if type(stride) is not int or not stride:
                        raise Unsupported('range step must be a nonzero integer constant')
                    bounds = [self.ex(x) for x in (start, stop)]
                    if any(ty not in (I, B) for _, ty in bounds):
                        raise Unsupported('range bounds must be integers')
                    out.append(dict(s='range', name=stmt.target.id, start=bounds[0][0],
                                    stop=bounds[1][0], step=stride, body=self.block(stmt.body)))
                elif isinstance(stmt, ast.While) and not stmt.orelse:
                    out.append(dict(s='while', c=truth(*self.ex(stmt.test)), body=self.block(stmt.body)))
                elif isinstance(stmt, (ast.Break, ast.Continue)):
                    out.append(dict(s=type(stmt).__name__.lower()))
                elif isinstance(stmt, ast.Expr):
                    out.append(dict(s='eval', x=self.ex(stmt.value)[0]))
                else:
                    out.extend(super().block([stmt]) if not isinstance(stmt, (ast.Assign, ast.Pass))
                               else [self.assign(stmt)] if isinstance(stmt, ast.Assign) else [])
                    if isinstance(stmt, (ast.Return, ast.Raise)):
                        break
            return out

    results = read('results.json')
    if fixed:
        class Analyzer(schedule.Analyzer):
            def __init__(self, m, instances):
                super().__init__(m, instances)
                self.keyed_calls = {}
                self.inline_values = {}

            def inline_value(self, callee, env, facts, depth):
                key = (callee.key, tuple(sorted(env.items())), facts, depth)
                if key not in self.inline_values:
                    self.inline_values[key] = super().inline_value(callee, env, facts, depth)
                return self.inline_values[key]

            def ev(self, expr, env, facts, refs, depth, via):
                if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                        and expr.func.id in ('min', 'max') and len(expr.args) == 2):
                    a, b = [super(Analyzer, self).ev(arg, env, facts, refs, depth, via) for arg in expr.args]
                    if a is not None and b is not None and a.c != b.c:
                        for value in (a, b):
                            if value.c == {self.tp: 1}:
                                if expr.func.id == 'max':
                                    return Aff(value.c, value.lo, None)
                                return Aff(value.c, None, value.hi)
                return super().ev(expr, env, facts, refs, depth, via)

            def call(self, n, callee, args, env, facts, refs, depth, via):
                if callee.kind != KEYED:
                    return super().call(n, callee, args, env, facts, refs, depth, via)
                key = (callee.key, tuple(args), facts, depth, via or callee.key, refs is not None)
                if key not in self.keyed_calls:
                    found = [] if refs is not None else None
                    value = super().call(n, callee, args, env, facts, found, depth, via)
                    records = dict.fromkeys((r.callee, r.when, r.node, r.via) for r in found or ())
                    self.keyed_calls[key] = value, records
                value, records = self.keyed_calls[key]
                if refs is not None:
                    refs.extend(Ref(*record) for record in records)
                return value

            def block(self, statements, env, facts, refs, rets, depth, via):
                for stmt in statements:
                    if not isinstance(stmt, (ast.For, ast.While)):
                        super().block([stmt], env, facts, refs, rets, depth, via)
                        continue
                    # Iterate abstractly over the full range. A local written
                    # by a previous iteration may have any value on entry.
                    changes = {child.id for child in ast.walk(stmt)
                               if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)}
                    loop = dict(env, **dict.fromkeys(changes))
                    if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                        self.ev(stmt.iter, env, facts, refs, depth, via)
                        r = stmt.iter
                        if isinstance(r, ast.Call) and 1 <= len(r.args) <= 3:
                            args = [self.ev(arg, env, facts, None, depth, via) for arg in r.args]
                            start, stop = [const(0), args[0]] if len(args) == 1 else args[:2]
                            step = args[2] if len(args) == 3 else const(1)
                            if step is not None and step.is_const():
                                lower, upper = ((start, sub(stop, const(1))) if step.lo > 0
                                                else (add(stop, const(1)), start))
                                if lower is not None and upper is not None and lower.c == upper.c:
                                    loop[stmt.target.id] = Aff(lower.c, lower.lo, upper.hi)
                    elif isinstance(stmt, ast.While):
                        self.ev(stmt.test, loop, facts, refs, depth, via)
                    self.block(stmt.body, loop, facts, refs, rets, depth, via)
                    env.update(dict.fromkeys(changes))

        schedule.Analyzer = Analyzer
        schedule.SUPPORTED_STMTS += (ast.For, ast.While, ast.Break, ast.Continue)
        scheduled = schedule.build(cfg, str(work), model=model,
                                   prepare_types=lambda m, instances: Infer(m, instances).run())
        if scheduled.problems:
            raise Unsupported('; '.join(f'{problem["cell"]}: {problem["what"]}'
                                       for problem in scheduled.problems))
        plan = Exporter(scheduled).export(results, translator=Translate)
        for cell in plan['month']['cells']:
            inst = next(i for i in scheduled.insts.values() if i.name == cell['name'])
            if inst.cell.name in cfg['dense_phases']:
                cell['dense'] = cfg['dense_phases'][inst.cell.name]
        plan['structured_control'] = True
        return plan

    instances, roots = specialise(model, problems)
    if problems:
        raise ValueError(problems)
    Infer(model, instances).run()
    ids = {inst.name: i for i, inst in enumerate(instances.values(), start=1)}
    data = CsData(model, [i.fdef for i in instances.values()])
    fields = []
    for name, kind in sorted(data.kind.items()):
        meta = model.data[name]
        field = dict(name=name, role=kind, dtype='i64' if data.dtype(name) in (I, B) else 'f64')
        if kind != 'scalar':
            field['shape'] = meta['shape']
        fields.append(field)

    translator = SimpleNamespace(g=SimpleNamespace(m=model, data=data), cell_id=lambda inst: ids[inst.name])
    cells = []
    for inst in instances.values():
        for problem in schedule.unsupported(inst, model):
            if not (problem.startswith('loop or search inside a Cell')
                    or problem.startswith(('statement Break ', 'statement Continue '))):
                raise Unsupported(f'{inst.name}: {problem}')
        if inst.kind == TIME:
            arguments = [('t', 'i64'), *((p, 'i64') for p in inst.generic)]
        elif inst.kind == KEYED:
            arguments = list(zip(inst.cell.params, (TY[t] for t in inst.param_types)))
        else:
            arguments = []
        try:
            body = Translate(translator, inst, 'demand').body(inst.type)
        except Unsupported as exc:
            raise Unsupported(f'{inst.name}: {exc}') from exc
        cells.append(dict(name=inst.name, type=TY[inst.type], id=ids[inst.name],
                          time=inst.kind == TIME, params=[p for p, _ in arguments],
                          abi=[t for _, t in arguments], **body))
    horizon = instances[(model.horizon_cell, ())]
    return dict(format='lifelib-loop-schedule', version=1, mode='demand',
                inputs=dict(T=results['T'], fields=fields), constants=[], pure_functions=[], keyed_functions=[],
                month=dict(max_delay=0, cells=[]), demand_cells=cells,
                horizon=dict(constant=horizon.name, type=TY[horizon.type]),
                quantities=[dict(name=q, cell=instances[key].name, delay=0) for q, key in roots.items()],
                errors=dict(cell_ids=ids))
