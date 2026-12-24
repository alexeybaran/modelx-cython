# Copyright (c) 2023-2025 Fumito Hamamura <fumito.ham@gmail.com>

# This library is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation version 3.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library.  If not, see <http://www.gnu.org/licenses/>.

"""Lexical analysis of exported modelx modules using libcst.

This module parses the source code of the modules that make up an
exported modelx model and records their lexical (static) structure:
which classes are space classes (names prefixed ``_c_``), which methods
of those classes are cells, which names are refs assigned in
``_mx_assign_refs``, and which child spaces each space creates in its
``__init__``.

:class:`ModuleVisitor` performs the traversal and stores the results as
:class:`LexicalCellsInfo` and :class:`LexicalRefInfo` objects, which the
builder later combines with runtime trace information to produce the
typing information used by the Cython transformer.
"""

from dataclasses import dataclass, field
from typing import Union, Sequence, Mapping
from functools import cached_property
import libcst as cst
import libcst.matchers as m
from libcst.metadata import ParentNodeProvider, ScopeProvider, GlobalScope, ClassScope

from modelx_cython.consts import (
    FORMULA_PREF,
    GLOBAL_PREF,
    SPACE_PREF,
    MX_RECEIVER as MX_SELF,
    MX_ASSIGN_REFS,
    MX_LOCK,
    is_user_defined,
)


@dataclass(eq=False)
class LexicalBaseMemberInfo:
    module: str
    cls: str
    name: str

    @cached_property
    def fqname(self):
        return f"{self.module}.{self.cls}.{self.name}"


@dataclass(eq=False)
class LexicalCellsInfo(LexicalBaseMemberInfo):
    """Lexical signature of an exported Cell and its optional formula."""

    params: Sequence[str]
    params_with_defaults: Sequence[str] = ()
    param_defaults: Mapping[str, cst.BaseExpression] = field(default_factory=dict)

    def is_special(self):
        return self.name[:2] == self.name[-2:] == "__"

    @cached_property
    def fqname(self):
        prefix = "" if self.is_special() else FORMULA_PREF
        return f"{self.module}.{self.cls}.{prefix}{self.name}"

    @cached_property
    def method_fqname(self):
        return f"{self.module}.{self.cls}.{self.name}"


class LexicalRefInfo(LexicalBaseMemberInfo):
    """Reference assigned by the generated Space."""


class ParentScopeAddin:
    """Mixin adding parent-node and scope queries to a libcst visitor.

    Relies on the host visitor's ``get_metadata`` with
    :class:`ParentNodeProvider` and :class:`ScopeProvider` resolved.
    """

    def get_parent(self, node, level=0):
        """Return the ancestor of ``node`` that is ``level`` parents up.

        ``level=0`` returns ``node`` itself; each increment walks one
        step up via :class:`ParentNodeProvider`.
        """
        while level:
            node = self.get_metadata(ParentNodeProvider, node)
            level -= 1
        return node

    def _get_scope(self, node, level=0):
        """Return the scope of the ancestor ``level`` parents above
        ``node``."""
        return self.get_metadata(ScopeProvider, self.get_parent(node, level=level))

    def is_space_scope(self, node, level=0):
        """Return whether the node's scope is a space class body.

        Checks the scope of the ancestor ``level`` parents above
        ``node``.
        """
        scope = self._get_scope(node, level)
        return bool(
            isinstance(scope, ClassScope)
            and scope.name[: len(SPACE_PREF)] == SPACE_PREF
            and isinstance(scope.parent, GlobalScope)
        )


class ModuleVisitor(m.MatcherDecoratableVisitor, ParentScopeAddin):
    """Collect the lexical structure of one exported modelx module.

    Parses ``source`` with libcst and visits it immediately on
    construction, so all attributes below are fully populated when
    ``__init__`` returns.  Cells, refs, and child spaces are collected
    only from top-level space classes (names prefixed ``_c_``), while
    the ``classes`` list records every ``_c_``-prefixed class found
    anywhere in the module.
    """

    METADATA_DEPENDENCIES = (ScopeProvider, ParentNodeProvider)

    def __init__(self, module, source):
        """Parse ``source`` and visit it to collect member info."""
        super().__init__()
        self.module = module
        from modelx_cython.export_compat import ordinary_module
        self.source = source
        self.cells_info = {}
        self.ref_info = {}  # {class_name: {name: CombinedRefInfo}}
        self.classes = []
        self.spaces = {}  # Parent class name to list of child space names
        self.cimports = []
        self.formula_defs = {}  # {class_name: set of cells names with _f_ defs}
        self.closure_funcs = {}  # {class_name: set of method names containing closures}
        self.generator_funcs = {}  # {class_name: set of method names containing yield}
        self.param_rebinds = {}  # {class_name: {method name: {param: [binding]}}}
        self.local_bindings = {}  # (class, method) -> other formula bindings
        self.locked_classes = set()  # classes whose __init__ assigns _self._mx_lock
        self.wrapper = ordinary_module(source)
        self.wrapper.visit(self)
        self.kwarg_called_names = self._collect_kwarg_called_names()

    def _collect_kwarg_called_names(self):
        """Names of functions/methods called with keyword arguments anywhere
        in the module. Cython compiles C-level calls as positional-only, so
        cells called with keyword arguments must stay plain Python methods."""
        names = set()
        for call in m.findall(self.wrapper.module, m.Call()):
            if any(a.keyword is not None or a.star == "**" for a in call.args):
                func = call.func
                if isinstance(func, cst.Attribute):
                    names.add(func.attr.value)
                elif isinstance(func, cst.Name):
                    names.add(func.value)
        return names

    _closure_matcher = (
        m.FunctionDef() | m.Lambda() | m.GeneratorExp() | m.Yield())

    def _has_closure(self, funcdef: cst.FunctionDef) -> bool:
        """True if the function body contains a construct that Cython
        compiles as a closure (nested function, lambda, generator
        expression or yield), which is not supported inside cpdef
        (ccall) functions. cdef (cfunc) functions support closures."""
        return bool(m.findall(funcdef.body, self._closure_matcher))

    def _is_generator(self, funcdef: cst.FunctionDef) -> bool:
        """True if the function body contains a yield, which is not
        supported inside either cdef or cpdef functions. A yield inside
        a nested def is a rare false positive; the resulting fallback to
        a plain Python method is safe."""
        return bool(m.findall(funcdef.body, m.Yield()))

    @m.leave(m.ClassDef())
    def collect_classes(self, original_node):
        """Record every class whose name starts with ``_c_`` in
        ``self.classes``."""
        name = original_node.name.value
        if name[:len(SPACE_PREF)] == SPACE_PREF:
            self.classes.append(name)

    @m.call_if_inside(m.ClassDef())
    @m.visit(m.FunctionDef())
    def collect_methods(self, original_node):
        """Index direct Space members once, excluding nested Python scopes."""
        if not self.is_space_scope(original_node):
            return False
        cls = self.get_parent(original_node, level=2).name.value
        name = original_node.name.value
        if name in ("__init__", MX_ASSIGN_REFS):
            self._attributes(cls, original_node, name == MX_ASSIGN_REFS)
        elif name.startswith(FORMULA_PREF):
            self.formula_defs.setdefault(cls, set()).add(name[len(FORMULA_PREF):])
            if self._is_generator(original_node):
                self.generator_funcs.setdefault(cls, set()).add(name)
            self._collect_rebinds(cls, original_node)
        elif name == "__call__" or not name.startswith((GLOBAL_PREF, "__")):
            args = (original_node.params.posonly_params + original_node.params.params)[1:]
            defaults = {p.name.value: p.default for p in args if p.default is not None}
            if self._has_closure(original_node):
                self.closure_funcs.setdefault(cls, set()).add(name)
            self._collect_rebinds(cls, original_node)
            self.cells_info.setdefault(cls, {})[name] = LexicalCellsInfo(
                self.module, cls, name, [p.name.value for p in args], list(defaults), defaults)
        return False

    def _attributes(self, cls, method, refs):
        for line in method.body.body:
            if not isinstance(line, cst.SimpleStatementLine) or not isinstance(line.body[0], cst.Assign):
                continue
            target = line.body[0].targets[0].target
            if not (isinstance(target, cst.Attribute) and isinstance(target.value, cst.Name)
                    and target.value.value == MX_SELF):
                continue
            name = target.attr.value
            if refs:
                self.ref_info.setdefault(cls, {})[name] = LexicalRefInfo(self.module, cls, name)
            elif name == MX_LOCK:
                self.locked_classes.add(cls)
            elif is_user_defined(name):
                self.spaces.setdefault(cls, []).append(name)

    def _collect_rebinds(self, cls_name, funcdef: cst.FunctionDef):
        """Record in ``param_rebinds`` what the body of ``funcdef``
        binds to its parameters, if anything."""
        params = [p.name.value
                  for p in (funcdef.params.posonly_params + funcdef.params.params)[1:]]
        rebinds, locals_ = collect_bindings(funcdef, params)
        if locals_:
            self.local_bindings[cls_name, funcdef.name.value] = locals_
        if rebinds:
            self.param_rebinds.setdefault(cls_name, {})[
                funcdef.name.value] = rebinds


# ---------------------------------------------------------------------------
# Parameters a formula binds again
#
# A cells parameter is declared with the C type of the values the sample
# passed to it.  If the formula then binds the parameter to a value of
# another type -- ``rate = rate / 100`` for an integer ``rate`` --
# Cython rejects the formula ("Cannot assign type 'double' to 'long
# long'"), or, for ``t /= 2``, silently truncates the result.  The
# builder therefore types such a parameter ``object`` in the formula
# unless every value bound to it is provably of its C type (see
# :func:`modelx_cython.powers.demote_rebound_params`); this collects the
# bindings.

_AUG_OPS = {
    cst.AddAssign: cst.Add,
    cst.SubtractAssign: cst.Subtract,
    cst.MultiplyAssign: cst.Multiply,
    cst.DivideAssign: cst.Divide,
    cst.FloorDivideAssign: cst.FloorDivide,
    cst.ModuloAssign: cst.Modulo,
    cst.PowerAssign: cst.Power,
}


class _FormulaBindings(cst.CSTVisitor):
    """Collect parameter and local writes with the same scope rules."""

    def __init__(self, params):
        super().__init__()
        self.params = frozenset(params)
        self.rebinds = {}
        self.locals = {}
        self._nested = 0    # inside a nested def, class or lambda
        self._comp = 0      # inside a comprehension

    def _bind(self, name, value):
        bindings = self.rebinds if name in self.params else self.locals
        bindings.setdefault(name, []).append(value)

    def _bind_target(self, target, value, what):
        """Record what ``target`` binds: ``value`` for a name bound
        to a value the formula's own scope evaluates, else ``what``."""
        if self._nested:
            return  # the name is local to the nested scope
        if isinstance(target, cst.Name):
            if value is None or self._comp:
                value = what
            self._bind(target.value, value)
        elif isinstance(target, (cst.Tuple, cst.List)):
            for element in target.elements:
                self._bind_target(element.value, None, "unpacking")
        elif isinstance(target, cst.StarredElement):
            self._bind_target(target.value, None, "unpacking")
        # an attribute or a subscript binds no name

    # nested scopes: their own bindings do not rebind the parameters

    def visit_FunctionDef(self, node):
        if not self._nested:
            self._bind(node.name.value, "a nested def")
        self._nested += 1

    def leave_FunctionDef(self, original_node):
        self._nested -= 1

    def visit_ClassDef(self, node):
        if not self._nested:
            self._bind(node.name.value, "a nested class")
        self._nested += 1

    def leave_ClassDef(self, original_node):
        self._nested -= 1

    def visit_Lambda(self, node):
        self._nested += 1

    def leave_Lambda(self, original_node):
        self._nested -= 1

    def _enter_comp(self, node):
        self._comp += 1

    def _leave_comp(self, original_node):
        self._comp -= 1

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = (
        _enter_comp)
    leave_ListComp = leave_SetComp = leave_DictComp = leave_GeneratorExp = (
        _leave_comp)

    # bindings

    def visit_Assign(self, node):
        for target in node.targets:
            self._bind_target(target.target, node.value, "an assignment")

    def visit_AnnAssign(self, node):
        self._bind_target(node.target, None, "an annotated assignment")

    def visit_AugAssign(self, node):
        op = _AUG_OPS.get(type(node.operator))
        value = None
        if op is not None and isinstance(node.target, cst.Name):
            value = cst.BinaryOperation(
                left=cst.Name(node.target.value), operator=op(),
                right=node.value)
        self._bind_target(node.target, value, "an augmented assignment")

    def visit_NamedExpr(self, node):
        self._bind_target(node.target, node.value, "an assignment expression")

    def visit_For(self, node):
        # Preserve the iterator for local inference. A rebound parameter
        # stays conservative irrespective of the iterator's type.
        local = isinstance(node.target, cst.Name) and node.target.value not in self.params
        self._bind_target(node.target, node if local else None, "a for loop")

    def visit_CompFor(self, node):
        self._bind_target(node.target, None, "a comprehension")

    def visit_WithItem(self, node):
        if node.asname is not None:
            self._bind_target(node.asname.name, None, "a with statement")

    def visit_ExceptHandler(self, node):
        if node.name is not None:
            self._bind_target(node.name.name, None, "an except clause")

    def visit_ExceptStarHandler(self, node):
        if node.name is not None:
            self._bind_target(node.name.name, None, "an except clause")

    def visit_ImportAlias(self, node):
        if node.asname is not None:
            target = node.asname.name
        else:
            target = node.name
            while isinstance(target, cst.Attribute):
                target = target.value
        self._bind_target(target, None, "an import")

    def visit_Del(self, node):
        self._bind_target(node.target, None, "a del statement")

    def visit_Global(self, node):
        for item in node.names:
            self._bind(item.name.value, "a global statement")

    def visit_Nonlocal(self, node):
        for item in node.names:
            self._bind(item.name.value, "a nonlocal statement")

    def visit_MatchAs(self, node):
        if node.name is not None:
            self._bind_target(node.name, None, "a match pattern")

    def visit_MatchStar(self, node):
        if node.name is not None:
            self._bind_target(node.name, None, "a match pattern")

    def visit_MatchMapping(self, node):
        if node.rest is not None:
            self._bind_target(node.rest, None, "a match pattern")


def collect_bindings(funcdef: cst.FunctionDef, params):
    """Return parameter rebindings and local definitions from one CST visit."""
    visitor = _FormulaBindings(params)
    funcdef.body.visit(visitor)
    return visitor.rebinds, visitor.locals


def collect_param_rebinds(funcdef: cst.FunctionDef, params):
    """What the body of ``funcdef`` binds to the names in ``params``."""
    return collect_bindings(funcdef, params)[0]
