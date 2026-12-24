"""Share dense cache entries between public methods and same-space native calls."""

import libcst as cst

from modelx_cython.consts import CY_MOD, FORMULA_PREF, GLOBAL_PREF, HAS_PREF, MX_RECEIVER as MX_SELF, VAR_PREF
from modelx_cython.typedefs import CY_BOOL_T, CY_FLOAT_T, CY_INT_T, get_type_expr


_SCALAR_TYPES = {CY_BOOL_T, CY_FLOAT_T, CY_INT_T}


def _eligible(cell):
    return (not cell.is_special() and cell.has_formula_def and cell.has_typeinfo()
            and not (cell.is_locked or cell.body_has_closure or cell.called_with_kwargs
                     or cell.formula_is_generator)
            and cell.get_rettype_expr(c_style=True) in _SCALAR_TYPES
            and (not cell.has_args() or cell.is_arrayable())
            and all(cell.get_argtype_expr(arg, c_style=True) in _SCALAR_TYPES for arg in cell.params))


class _FormulaCalls(cst.CSTTransformer):
    """Keep nested scopes and calls with Python argument binding on their original path."""

    def __init__(self, entries, views):
        self.entries = entries
        self.views = views
        self.locals = set()
        self.used = set()

    def visit_FunctionDef(self, node):
        return False

    def visit_Lambda(self, node):
        return False

    visit_ClassDef = visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_Lambda

    def leave_Subscript(self, original_node, updated_node):
        """Read a cached typed view in place, avoiding a slice copy per element."""
        call = updated_node.value
        if not (isinstance(call, cst.Call) and not call.args and isinstance(call.func, cst.Attribute)):
            return updated_node
        owner = call.func.value
        if not (isinstance(owner, cst.Attribute) and isinstance(owner.value, cst.Name)
                and owner.value.value == MX_SELF):
            return updated_node
        name = call.func.attr.value
        view = self.views.get((owner.attr.value, name))
        if not view:
            return updated_node
        cls, cell = view
        if (cls in self.locals or "type" in self.locals or len(updated_node.slice) != cell.ret_ndim
                or any(not isinstance(item.slice, cst.Index)
                       or not isinstance(item.slice.value, (cst.Name, cst.Integer))
                       for item in updated_node.slice)):
            return updated_node
        ref = f"{MX_SELF}.{owner.attr.value}"
        guard = cst.parse_expression(f"type({ref}) is {cls} and {ref}.{HAS_PREF}{name}")
        cached = updated_node.with_changes(value=call.func.with_changes(attr=cst.Name(VAR_PREF + name)))
        # Pin the scalar type outside the conditional. Otherwise Cython
        # may box both branches before calling e.g. float(...).
        scalar = cst.parse_expression(get_type_expr(cell.norm_type))
        return cst.Call(cst.parse_expression(f"{CY_MOD}.cast"),
                        (cst.Arg(scalar), cst.Arg(cst.IfExp(guard, cached, updated_node))))

    def leave_Call(self, original_node, updated_node):
        func = original_node.func
        if not (isinstance(func, cst.Attribute) and isinstance(func.value, cst.Name)
                and func.value.value == MX_SELF and func.attr.value in self.entries):
            return updated_node
        entry, count = self.entries[func.attr.value]
        if len(original_node.args) != count or any(arg.keyword or arg.star for arg in original_node.args):
            return updated_node
        self.used.add(func.attr.value)
        return updated_node.with_changes(
            func=cst.Name(entry), args=(cst.Arg(cst.Name(MX_SELF)), *updated_node.args))


class _Names(cst.CSTVisitor):
    def __init__(self):
        self.names = set()

    def visit_Name(self, node):
        self.names.add(node.value)


def _native_entries(method, owner, cache, dispatch):
    parameters = method.params.params
    args = ', '.join(p.name.value for p in parameters)
    receiver = parameters[0].with_changes(annotation=cst.Annotation(cst.Name(owner)))
    required = tuple(p.with_changes(default=None, equal=cst.MaybeSentinel.DEFAULT)
                     for p in parameters[1:])
    params = method.params.with_changes(params=(receiver, *required))
    decorators = tuple(cst.Decorator(cst.parse_expression(f"{CY_MOD}.{kind}"))
                       for kind in ("cfunc", "inline"))
    entry = method.with_changes(name=cst.Name(cache), decorators=decorators, params=params,
                                leading_lines=(cst.EmptyLine(),))
    # Only the private dispatcher evaluates type(). Its positional arguments
    # never use model-defined names, which may shadow that built-in.
    aliases = tuple(p.with_changes(name=cst.Name(f"{GLOBAL_PREF}arg_{i}"))
                    for i, p in enumerate(required))
    cell_args = ', '.join(p.name.value for p in aliases)
    forwarded = ', '.join(p.name.value for p in (receiver, *aliases))
    exact, fallback = cst.parse_module(
        f'if type({MX_SELF}) is {owner}:\n'
        f'    return {cache}({forwarded})\n'
        f'return {MX_SELF}.{method.name.value}({cell_args})\n').body
    fast = entry.with_changes(name=cst.Name(dispatch), body=cst.IndentedBlock((exact, fallback)),
                              params=params.with_changes(params=(receiver, *aliases)))
    public = method.with_changes(body=cst.IndentedBlock((cst.parse_statement(f'return {cache}({args})\n'),)))
    return public, entry, fast


def inline_cache_entries(module, info):
    """Inline the existing cache body at native call sites on exact receivers.

    The Python/Cython entry still uses the same cache body. A Python
    subclass keeps normal Cython method dispatch, including on misses.
    """
    names = _Names()
    module.visit(names)
    body, helpers = [], []
    serial = 0
    for node in module.body:
        if not isinstance(node, cst.ClassDef) or node.name.value not in info.classes:
            body.append(node)
            continue
        cls = info.classes[node.name.value]
        scheduled = {name for loop in info.loops.get(cls.name, ()) for name in loop.locals}
        eligible = {name for name, cell in cls.cells.items() if name not in scheduled and _eligible(cell)}
        methods = {}
        entries = {}
        for statement in node.body.body:
            if not isinstance(statement, cst.FunctionDef) or statement.name.value not in eligible:
                continue
            params = statement.params
            if (params.posonly_params or params.kwonly_params or isinstance(params.star_arg, cst.Param)
                    or params.star_kwarg or params.params[0].name.value != MX_SELF):
                continue
            name = statement.name.value
            prefix = f"{GLOBAL_PREF}cache_{serial}"
            serial += 1
            while prefix in names.names or prefix + '_call' in names.names:
                prefix += '_'
            dispatch = prefix + '_call'
            names.names.update((prefix, dispatch))
            methods[name] = _native_entries(statement, cls.name, prefix, dispatch)
            entries[name] = (dispatch, len(params.params) - 1)

        # The fast path is private to the module and uses no unlocked
        # loads from a locked Space. Misses and subclasses keep dispatch.
        views = {}
        for attr, ref in cls.refs.items():
            target = info.classes.get(ref.decl_type_expr)
            if target is None or target.is_locked:
                continue
            for name, cell in target.cells.items():
                if (cell.has_formula_def and not cell.has_args() and not cell.called_with_kwargs
                        and not cell.has_spec_rettype
                        and cell.get_rettype_expr(c_style=True).startswith("const ")):
                    views[attr, name] = target.name, cell
        rewrite = _FormulaCalls(entries, views)
        statements = []
        for statement in node.body.body:
            if isinstance(statement, cst.FunctionDef):
                name = statement.name.value
                if name.startswith(FORMULA_PREF):
                    cell = cls.cells[name[len(FORMULA_PREF):]]
                    if not cell.formula_is_generator and statement.params.params[0].name.value == MX_SELF:
                        rewrite.locals = set(cell.params).union(cell.local_bindings)
                        statement = statement.with_changes(body=statement.body.visit(rewrite))
            statements.append(statement)
        for i, statement in enumerate(statements):
            if isinstance(statement, cst.FunctionDef) and statement.name.value in rewrite.used:
                public, entry, fast = methods[statement.name.value]
                statements[i] = public
                helpers.extend((entry, fast))
        body.append(node.with_changes(body=node.body.with_changes(body=statements)))
    return module.with_changes(body=(*body, *helpers))
