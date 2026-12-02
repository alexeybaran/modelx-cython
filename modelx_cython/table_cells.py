"""Python access to compiled table cells (api-tables, D101).

Generated members, per Space class, by name only (no ``__getattribute__``/``__setattr__``
override is added):

- a zero-argument cell whose value is a table (a pandas frame, or a native table) keeps its cached
  value; its C entry is renamed ``_mx_cell_<name>`` (D101a) and every call of it in the module is
  renamed with it, so native code calls the C entry directly. Cython requires each C member of a
  cclass to be declared in the ``.pxd`` and rejects a Python property of the same name, and an
  extension type is immutable, so the public name is freed by the rename. The property of the
  public name returns a ``runtime.table_cells.TableCell``, whose call gives the value;
- a name is renamed only when no other class of the module has a member of that name.

As upstream modelx-cython, a compiled model has no clear and no table-cell assignment; its References are
plain ``cdef public`` attributes (integer References keep their generated ``__setattr__``).

The runtime side is ``modelx_cython.runtime.table_cells``.
"""

import re
import types

import libcst as cst
from libcst.metadata import ParentNodeProvider

from modelx_cython.consts import CY_MOD, MX_SYS_MOD, SPACE_PREF, MODULE_PREF

RUNTIME = '_mx_table_cells'
IMPORT = f'from modelx_cython.runtime import table_cells as {RUNTIME}\n'


def enum_cells(cls_info):
    """``{name: (module, qualname)}`` of the cells whose C result is the value of an admitted IntEnum (D103)."""
    from modelx_cython.enums import _traced_enum
    result = {}
    for name, cells in cls_info.cells.items():
        if cells.is_special() or cells.formula_is_generator or not cells.has_typeinfo():
            continue        # a keyword call or a closure keeps its entry: its public method forwards (D154)
        if cells.get_rettype_expr(c_style=True) != 'long long':
            continue
        enum = _traced_enum(cells, None)
        if enum is not None:
            result[name] = enum
    return result


CELL_PREF, REF_PREF = '_mx_cell_', '_mx_ref_'




def _members(cls_info):
    return set(cls_info.cells) | set(cls_info.refs) | set(cls_info.spaces)




def renames(module):
    """``{class name: {member: renamed C member}}`` for the module, conflicts left out."""
    owners = {}
    for cls_name, cls_info in module.classes.items():
        for name in _members(cls_info):
            owners.setdefault(name, set()).add(cls_name)
    result = {}
    for cls_name, cls_info in module.classes.items():
        mapping = {}
        for name in (*enum_cells(cls_info),):
            if owners[name] == {cls_name}:
                mapping[name] = CELL_PREF + name
        result[cls_name] = mapping
    return result


def module_renames(module):
    cached = getattr(module, '_mx_table_renames', None)
    if cached is None:
        cached = module._mx_table_renames = renames(module)
    return cached




def _statements(text, config):
    return cst.parse_module(text, config=config).body


def rewrite_class(cls_info, node, config):
    """Add the members described in the module docstring to a generated Space class."""
    mapping = module_renames(cls_info.module)[cls_info.name]
    enums = {n: e for n, e in enum_cells(cls_info).items() if n in mapping}
    body = []
    init_names = set()
    for statement in node.body.body:
        if isinstance(statement, cst.FunctionDef):
            name = statement.name.value
            if name in enums:
                statement = statement.with_changes(name=cst.Name(mapping[name]))
            elif name == '__init__':
                for line in statement.body.body:
                    if not isinstance(line, cst.SimpleStatementLine):
                        continue
                    for small in line.body:
                        if isinstance(small, cst.Assign) and isinstance(small.targets[0].target, cst.Attribute):
                            init_names.add(small.targets[0].target.attr.value)
        body.append(statement)

    lines = []
    for name, (module, qualname) in enums.items():
        params = ', '.join(cls_info.cells[name].params)
        lines.append(
            f'def {name}(self{", " if params else ""}{params}):\n'
            f'    """The live IntEnum member (D103); compiled code calls ``{mapping[name]}``."""\n'
            f'    return {RUNTIME}.enum_member({module!r}, {qualname!r}, self.{mapping[name]}({params}))\n')
    added = []
    for text in lines:
        for statement in _statements(text, config):
            added.append(statement.with_changes(leading_lines=(cst.EmptyLine(),)))
    return node.with_changes(body=node.body.with_changes(body=(*body, *added)))



class RenameMembers(cst.CSTTransformer):
    METADATA_DEPENDENCIES = (ParentNodeProvider,)
    """Rename the C members of table cells and table References in a whole generated module.

    The last pass over a generated module: it also adds the members of ``rewrite_class`` to each
    Space class, after every other pass has run on the cells under their public names.

    ``x.<cell>(...)`` becomes ``x._mx_cell_<cell>(...)`` and ``x.<ref>`` becomes
    ``x._mx_ref_<ref>`` only where the receiver ``x`` is known to be an instance of the class
    that owns the member: ``self`` in its class, a parameter or local annotated or cast to the
    class (``base_: _c_X``, ``self: _mx_private_receiver[_c_X]``, ``_mx_cy.cast(_c_X, ...)``), or
    a Reference to a Space declared with that class (``self.data`` with ``data: _c_Data``),
    recursively. Any other receiver keeps the public name (a Python attribute: the property).
    Class-body annotations of the References are renamed with them.
    """

    def __init__(self, module, config=None):
        self.module = module
        self.config = config
        self.mapping = module_renames(module)
        self.enums = {}
        for cls_name, cls_info in module.classes.items():
            for name, enum in enum_cells(cls_info).items():
                if name in self.mapping.get(cls_name, {}):
                    self.enums[name] = enum
        self.wrapped = 0
        self._params = []           # per function: {parameter: enum} of C-integer parameters traced as one IntEnum
        self._owners = []           # per function: (class, Cell) whose formula it is, or None
        self.shown = set()          # (class, Cell, parameter) whose value is used as an object
        self.foreign = []           # (class, Cell, parameter, caller): a member of another class passed to it
        self.constants = {}         # enum constant -> (module, qualname) of its class
        for (owner, ref, _), (symbol, _) in getattr(module, 'code_enum_symbols', {}).items():
            enum = getattr(module.classes[owner].refs.get(ref), 'enum', None)
            if enum:
                self.constants[symbol] = tuple(enum[:2])
        self._classes = []          # enclosing generated class names
        self._locals = []           # per function: {local name: class name}
        self._functions = []        # enclosing FunctionDef nodes

    # ---------------------------------------------------------------- receivers
    @staticmethod
    def _class_name(expr):
        if isinstance(expr, cst.Name):
            return expr.value
        if isinstance(expr, cst.Attribute):
            return expr.attr.value
        if isinstance(expr, cst.Subscript) and len(expr.slice) == 1:
            element = expr.slice[0].slice
            if isinstance(element, cst.Index):
                return RenameMembers._class_name(element.value)
        if isinstance(expr, cst.SimpleString):
            return expr.value.strip('\'"').rsplit('.', 1)[-1]
        return None

    def _known(self, name):
        return name if name in self.module.classes else None

    def _ref_class(self, cls_name, attr):
        cls_info = self.module.classes.get(cls_name)
        ref = cls_info.refs.get(attr) if cls_info is not None else None
        decl = getattr(ref, 'decl_type_expr', None)
        return self._known(decl.rsplit('.', 1)[-1]) if decl else None

    def _cast_class(self, call):
        func = call.func
        if (isinstance(func, cst.Attribute) and func.attr.value == 'cast'
                and isinstance(func.value, cst.Name) and func.value.value == CY_MOD and call.args):
            return self._known(self._class_name(call.args[0].value))
        return None

    def _receiver(self, expr):
        if isinstance(expr, cst.Name):
            if self._locals and expr.value in self._locals[-1]:
                return self._locals[-1][expr.value]
            if expr.value == 'self' and self._classes:
                return self._classes[-1]
            return None
        if isinstance(expr, cst.Attribute):
            owner = self._receiver(expr.value)
            return self._ref_class(owner, expr.attr.value) if owner else None
        if isinstance(expr, cst.Call):
            return self._cast_class(expr)
        return None

    # ---------------------------------------------------------------- scopes
    def visit_ClassDef(self, node):
        self._classes.append(node.name.value if node.name.value in self.module.classes else None)

    def leave_ClassDef(self, original, updated):
        name = self._classes.pop()
        if name is not None and self.config is not None and not self._classes:
            # the last pass: every earlier pass has seen the cells under their own names
            cls_info = self.module.classes[name]
            updated = rewrite_class(cls_info, updated, self.config)
        return updated

    def visit_FunctionDef(self, node):
        types_ = {}
        for param in (*node.params.params, *node.params.posonly_params, *node.params.kwonly_params):
            if param.annotation is not None:
                cls = self._known(self._class_name(param.annotation.annotation))
                if cls:
                    types_[param.name.value] = cls
        lines = node.body.body if isinstance(node.body, cst.IndentedBlock) else (node.body,)
        for line in lines:
            if not isinstance(line, (cst.SimpleStatementLine, cst.SimpleStatementSuite)):
                continue
            for small in line.body:
                if isinstance(small, cst.AnnAssign) and isinstance(small.target, cst.Name):
                    cls = self._known(self._class_name(small.annotation.annotation))
                    if cls is None and isinstance(small.value, cst.Call):
                        cls = self._cast_class(small.value)
                    if cls:
                        types_[small.target.value] = cls
                elif (isinstance(small, cst.Assign) and len(small.targets) == 1
                      and isinstance(small.targets[0].target, cst.Name) and isinstance(small.value, cst.Call)):
                    cls = self._cast_class(small.value)
                    if cls:
                        types_[small.targets[0].target.value] = cls
        self._locals.append(types_)
        self._functions.append(node)
        self._params.append(self._enum_params(node))

    def leave_FunctionDef(self, original, updated):
        self._locals.pop()
        self._functions.pop()
        self._params.pop()
        self._owners.pop()
        return updated

    # ---------------------------------------------------------------- enum parameters used as objects
    def _enum_params(self, node):
        """{parameter: enum} of a Cell formula's C-integer parameters traced as one IntEnum class: where one is
        used as an object, it is the member, as live holds it (its ``.name``, ``str``, ``repr``)."""
        from modelx_cython.enums import _traced_enum
        cls_info = self.module.classes.get(self._classes[-1]) if self._classes and self._classes[-1] else None
        name = node.name.value
        cell = cls_info.cells.get(name[3:] if name.startswith('_f_') else name) if cls_info is not None else None
        self._owners.append((cls_info.name, cell.name) if cell is not None else None)
        if cell is None or not cell.has_typeinfo():
            return {}
        found = {}
        for param in node.params.params:
            annotation = param.annotation and cst.Module([]).code_for_node(param.annotation.annotation)
            if annotation == f'{CY_MOD}.longlong' and param.name.value in cell.params:
                enum = _traced_enum(cell, param.name.value)
                if enum is not None:
                    found[param.name.value] = enum
        return found

    def leave_Name(self, original, updated):
        enum = self._params[-1].get(original.value) if self._params else None
        if enum is None:
            return updated
        if not self._shows_class(original):
            return updated
        self.shown.add((*self._owners[-1], original.value))
        return self._member_of(enum, updated)

    _SHOWING_BUILTINS = frozenset(('str', 'repr', 'format', 'ascii', 'type', 'isinstance', 'getattr', 'hasattr', 'id'))

    def _shows_class(self, node):
        """A site where the member's class shows: an attribute of it (``.name``), the first argument of
        ``str``/``repr``/``format``/``type``/``isinstance``/``getattr``/..., an f-string field or a ``%`` operand.
        Elsewhere the parameter stays the C integer, as in a formula that never shows its class."""
        parent = self._parent(node)
        if isinstance(parent, cst.Attribute):
            return parent.value is node
        if isinstance(parent, cst.FormattedStringExpression):
            return True
        if isinstance(parent, cst.BinaryOperation) and isinstance(parent.operator, cst.Modulo):
            return parent.right is node and isinstance(parent.left, (cst.SimpleString, cst.ConcatenatedString))
        if isinstance(parent, cst.Element) and isinstance(self._parent(parent), cst.Tuple):
            outer = self._parent(self._parent(parent))
            return (isinstance(outer, cst.BinaryOperation) and isinstance(outer.operator, cst.Modulo)
                    and isinstance(outer.left, (cst.SimpleString, cst.ConcatenatedString)))
        if isinstance(parent, cst.Arg):
            call = self._parent(parent)
            return (isinstance(call, cst.Call) and isinstance(call.func, cst.Name)
                    and call.func.value in self._SHOWING_BUILTINS and call.args and call.args[0] is parent)
        return False

    def _foreign_members(self, original):
        """Record a member constant of one class passed to a compiled Cell's parameter traced as another."""
        from modelx_cython.enums import _traced_enum
        func = original.func
        owner = self._receiver(func.value) if isinstance(func, cst.Attribute) else None
        cls_info = self.module.classes.get(owner) if owner else None
        cell = cls_info.cells.get(func.attr.value) if cls_info is not None else None
        if cell is None or not cell.has_typeinfo() or any(a.keyword or a.star for a in original.args):
            return
        for arg, param in zip(original.args, cell.params):
            value = arg.value
            given =self.constants.get(value.value) if isinstance(value, cst.Name) else None
            expected = _traced_enum(cell, param) if given else None
            if expected is not None and given != expected:
                owners = [o for o in self._owners if o]
                where = f'{owners[-1][0][len("_c_"):]}.{owners[-1][1]}' if owners else self.module.fqname
                self.foreign.append((owner, cell.name, param, where))

    # ---------------------------------------------------------------- renames
    def _new(self, receiver, name, prefix):
        owner = self._receiver(receiver)
        new = self.mapping.get(owner, {}).get(name) if owner else None
        return new if new is not None and new.startswith(prefix) else None

    def leave_Call(self, original, updated):
        func = original.func
        self._foreign_members(original)
        if isinstance(func, cst.Attribute):
            new = self._new(func.value, func.attr.value, CELL_PREF)
            if new:
                updated = updated.with_changes(func=updated.func.with_changes(attr=cst.Name(new)))
                if (func.attr.value in self.enums and self._object_use(original)
                        and not isinstance(self._parent(original), cst.IfExp)):
                    return self._member(func.attr.value, updated)
        return updated

    def leave_IfExp(self, original, updated):
        # an inline entry: `(entry(self, t) if exact else cast(T, self.cell(t)))`
        name = self._enum_of(original.orelse)
        if name is not None and self._object_use(original):
            return self._member(name, updated)
        return updated

    # ---------------------------------------------------------------- D103: enum results
    def _parent(self, node):
        return self.get_metadata(ParentNodeProvider, node, None)

    def _enum_of(self, expr):
        """The enum cell whose C value ``expr`` is (a call of it, possibly cast), else None."""
        if isinstance(expr, cst.Call):
            func = expr.func
            if (isinstance(func, cst.Attribute) and func.attr.value == 'cast'
                    and isinstance(func.value, cst.Name) and func.value.value == CY_MOD and len(expr.args) == 2):
                return self._enum_of(expr.args[1].value)
            if isinstance(func, cst.Attribute) and func.attr.value in self.enums and self._receiver(func.value):
                return func.attr.value
        if isinstance(expr, cst.IfExp):
            return self._enum_of(expr.orelse)
        return None

    def _member(self, name, expr):
        return self._member_of(self.enums[name], expr)

    def _member_of(self, enum, expr):
        module, qualname = enum
        self.wrapped += 1
        return cst.parse_expression(f'{RUNTIME}.enum_member({module!r}, {qualname!r}, _x)').with_changes(
            args=(cst.Arg(cst.SimpleString(repr(module))), cst.Arg(cst.SimpleString(repr(qualname))),
                  cst.Arg(expr.with_changes(lpar=(), rpar=()))))

    _TYPED_BUILTINS = {'int', 'float', 'bool', 'abs', 'min', 'max', 'round', 'range', 'len'}

    def _object_use(self, node):
        """Whether the value of ``node`` reaches Python as an object (D103 use sites)."""
        parent = self._parent(node)
        if isinstance(parent, cst.Attribute):
            return parent.value is node
        if isinstance(parent, cst.Element) and isinstance(self._parent(parent), cst.Tuple):
            # a tuple is usually a key (table, cache): its elements follow the tuple's own use
            return self._object_use(self._parent(parent))
        if isinstance(parent, (cst.Element, cst.StarredElement, cst.DictElement, cst.StarredDictElement,
                               cst.Yield)):
            return True
        if isinstance(parent, (cst.ListComp, cst.SetComp, cst.GeneratorExp)):
            return parent.elt is node
        if isinstance(parent, cst.DictComp):
            return parent.key is node or parent.value is node
        if isinstance(parent, cst.IfExp):
            return parent.test is not node and self._object_use(parent)
        if isinstance(parent, cst.Return):
            return self._returns_object(parent)
        if isinstance(parent, cst.Arg):
            call = self._parent(parent)
            return isinstance(call, cst.Call) and not self._typed_call(call)
        return False

    def _typed_call(self, call):
        func = call.func
        if isinstance(func, cst.Name):
            return func.value.startswith('_mx_') or func.value in self._TYPED_BUILTINS
        if isinstance(func, cst.Attribute):
            if func.attr.value.startswith('_mx_'):
                return True
            root = func.value
            while isinstance(root, (cst.Attribute, cst.Call, cst.Subscript)):
                root = root.func if isinstance(root, cst.Call) else root.value
            if isinstance(root, cst.Name) and (root.value.startswith('_mx_') or root.value == CY_MOD):
                return True     # a generated helper, a provider handle or a cast of one
            return self._receiver(func.value) is not None      # a cell or method of a compiled Space
        return False

    def _returns_object(self, node):
        while node is not None and not isinstance(node, (cst.FunctionDef, cst.Lambda)):
            node = self._parent(node)
        if not isinstance(node, cst.FunctionDef) or node.returns is None:
            return True
        annotation = cst.Module(body=[]).code_for_node(node.returns.annotation)
        return annotation == 'object'

    def leave_Attribute(self, original, updated):
        new = self._new(original.value, original.attr.value, REF_PREF)
        if new:
            return updated.with_changes(attr=cst.Name(new))
        return updated

    def leave_AnnAssign(self, original, updated):
        target = updated.target
        if (self._classes and self._classes[-1] and not self._locals and isinstance(target, cst.Name)):
            new = self.mapping.get(self._classes[-1], {}).get(target.value)
            if new and new.startswith(REF_PREF):
                return updated.with_changes(target=cst.Name(new))
        return updated




def finish(syntax, module):
    """The last pass over a generated module (after entry lowering and the formula passes):
    rename the members of table and enum cells and table References, add the Python members."""
    rename = RenameMembers(module, syntax.config_for_parsing)
    result = cst.MetadataWrapper(syntax, unsafe_skip_copy=True).visit(rename)
    for owner, cell, param, where in rename.foreign:
        if (owner, cell, param) in rename.shown:
            raise TypeError(f'{where}: passes a member of one IntEnum class to the parameter {param!r} of '
                            f'{cell}, traced as another IntEnum class and used there as an object, so its value '
                            'would differ from live modelx')
    return without_unused_runtime(result)


def without_unused_runtime(syntax):
    """``syntax`` without the table runtime import when no statement reads the runtime: a compiled model
    without table Cells runs without modelx_cython installed. Run after every pass that can add a use
    (the frame-cell binds of this pass included)."""
    from modelx_cython.syntax import walk
    imports = [stmt for stmt in syntax.body if isinstance(stmt, cst.SimpleStatementLine)
               and len(stmt.body) == 1 and isinstance(stmt.body[0], cst.ImportFrom)
               and any(alias.asname is not None and alias.asname.name.value == RUNTIME
                       for alias in stmt.body[0].names)]
    if not imports or any(isinstance(part, cst.Name) and part.value == RUNTIME
                          for stmt in syntax.body if stmt not in imports for part in walk(stmt)):
        return syntax
    return syntax.with_changes(body=tuple(stmt for stmt in syntax.body if stmt not in imports))
