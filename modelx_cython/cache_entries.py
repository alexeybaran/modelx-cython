"""Share dense cache entries between public methods and same-space native calls."""

import libcst as cst

from modelx_cython.consts import CY_MOD, FORMULA_PREF, GLOBAL_PREF, MX_SELF
from modelx_cython.typedefs import CY_BOOL_T, CY_FLOAT_T, CY_INT_T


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

    def __init__(self, entries):
        self.entries = entries
        self.used = set()

    def visit_FunctionDef(self, node):
        return False

    def visit_Lambda(self, node):
        return False

    visit_ClassDef = visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_Lambda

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
    cell_args = ', '.join(p.name.value for p in parameters[1:])
    exact, fallback = cst.parse_module(
        f'if type({MX_SELF}) is {owner}:\n'
        f'    return {cache}({args})\n'
        f'return {MX_SELF}.{method.name.value}({cell_args})\n').body
    fast = entry.with_changes(name=cst.Name(dispatch), body=cst.IndentedBlock((exact, fallback)))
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
        scheduled = {name for loop in info.loops.get(cls.name, ()) for name in loop.delays}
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

        rewrite = _FormulaCalls(entries)
        statements = []
        for statement in node.body.body:
            if isinstance(statement, cst.FunctionDef):
                name = statement.name.value
                if name.startswith(FORMULA_PREF):
                    cell = cls.cells[name[len(FORMULA_PREF):]]
                    if not cell.formula_is_generator:
                        statement = statement.with_changes(body=statement.body.visit(rewrite))
            statements.append(statement)
        for i, statement in enumerate(statements):
            if isinstance(statement, cst.FunctionDef) and statement.name.value in rewrite.used:
                public, entry, fast = methods[statement.name.value]
                statements[i] = public
                helpers.extend((entry, fast))
        body.append(node.with_changes(body=node.body.with_changes(body=statements)))
    return module.with_changes(body=(*body, *helpers))
