# Copyright (c) 2023-2026 Fumito Hamamura <fumito.ham@gmail.com>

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

"""Rewriting of ``**`` on C-typed operands into a real-valued call.

Cython gives ``**`` the semantics of Python's, so a C ``double`` base
raised to a fractional exponent has to be able to return a complex
number.  Unless the power is coerced to a C floating type directly,
Cython evaluates it on ``double complex`` and narrows the result back.
That is slower than a ``pow`` call, and it does not compile at all once
the result is compared, as in
``max((1 + rate(t)) ** (1 / 12) - 1, floor())``, which Cython rejects
with "complex types are unordered".

Native C powers can lose the type of an integer result. A signed
exponent makes the result depend on its value. Keep Python dispatch for
such integer powers. Use the real helper for proved floating exponents.

The proof is the conservative classifier below.  Every operand is
:data:`KIND_FLOAT`, :data:`KIND_INT` or :data:`KIND_UNKNOWN`, and only
numeric literals, numeric locals and parameters, calls to cells
the resolver reaches, scalar references and arithmetic over those are
ever known. Subscripts, module attributes and anything inside a construct that binds names of its own,
where a name can shadow a parameter of the cells -- is unknown, and an
unknown operand leaves the power exactly as modelx exported it.  A power
that is left alone therefore behaves as it does without this pass:
usually it compiles, and where it is compared it still fails, which is a
loud error rather than a wrong number.

The same classifier decides, in :func:`demote_rebound_params`, whether a
parameter that a formula binds again keeps its C type there: only if
every value bound to it is provably of that type.
"""
import logging
from typing import Dict, List, Mapping, Optional

import libcst as cst
import libcst.matchers as m

from modelx_cython.consts import CY_MOD, MX_POW, MX_RECEIVER, MX_SYS_MOD
from modelx_cython.parser import collect_bindings
from modelx_cython.typedefs import CY_FLOAT_T, CY_INT_T
from modelx_cython.usage import RESOLVED, CellsResolver, _extract_self_chain

_logger = logging.getLogger(__name__)

KIND_FLOAT = "float"
KIND_INT = "int"
KIND_UNKNOWN = "unknown"

# Expressions whose value carries the kind of their operands.  True
# division is excluded: it always produces a float in Python 3, which
# is what makes ``1 / 12`` a provably floating exponent.
_NUMERIC_OPS = (
    cst.Add, cst.Subtract, cst.Multiply, cst.FloorDivide, cst.Modulo,
    cst.Power,
)

# Constructs that introduce their own bindings.  A name bound by one of
# these can shadow a parameter of the cells, and the parameter's declared
# C type would not apply to it; rather than track the shadowing, no power
# inside one is ever rewritten.  A nested ``def`` or ``class`` belongs
# here as much as a comprehension does: modelx exports such a formula
# verbatim, and its body reaches Cython inside the ``@cfunc`` method.
_OPAQUE_SCOPES = (
    cst.ListComp, cst.SetComp, cst.DictComp, cst.GeneratorExp, cst.Lambda,
    cst.FunctionDef, cst.ClassDef,
)


def kind_of_type_expr(type_expr: str) -> str:
    """Classify a C-style type expression from :mod:`~modelx_cython.typedefs`.

    Only the exact scalar names count: ``bint`` is left unknown rather
    than treated as an integer, and a memoryview expression such as
    ``const double[:, :]`` does not match ``double``.
    """
    if type_expr == CY_FLOAT_T:
        return KIND_FLOAT
    elif type_expr == CY_INT_T:
        return KIND_INT
    else:
        return KIND_UNKNOWN


def build_kind_maps(module_infos: Mapping[str, object]):
    """Collect the kind of every cells return value and every ref."""
    cells_kinds: Dict[str, str] = {}
    ref_kinds: Dict[str, Dict[str, str]] = {}
    for info in module_infos.values():
        for cls_info in info.classes.values():
            for cells in cls_info.cells.values():
                cells_kinds[cells.fqname] = kind_of_type_expr(
                    cells.get_rettype_expr(c_style=True)
                )
            ref_kinds[cls_info.fqname] = {
                name: kind_of_type_expr(ref.get_type_expr(c_style=True))
                for name, ref in cls_info.refs.items()
            }
    return cells_kinds, ref_kinds


class OperandKind:
    """Conservative kind classifier for the operands of a ``**``."""

    def __init__(
        self,
        resolver: CellsResolver,
        cells_kinds: Mapping[str, str],
        ref_kinds: Mapping[str, Mapping[str, str]],
        cls_fqname: str,
        param_kinds: Mapping[str, str],
    ) -> None:
        self._resolver = resolver
        self._cells_kinds = cells_kinds
        self._ref_kinds = ref_kinds
        self._cls_fqname = cls_fqname
        self._param_kinds = param_kinds
        self._use_builtin_kinds = False

    def kind(self, expr: cst.BaseExpression) -> str:
        """Return the kind of ``expr``, or :data:`KIND_UNKNOWN`.

        Parentheses need no handling of their own: libcst attaches them
        to the expression node rather than wrapping it.
        """
        if isinstance(expr, cst.Float):
            return KIND_FLOAT
        elif isinstance(expr, cst.Integer):
            return KIND_INT
        elif isinstance(expr, cst.UnaryOperation):
            if isinstance(expr.operator, (cst.Plus, cst.Minus)):
                return self.kind(expr.expression)
            return KIND_UNKNOWN
        elif isinstance(expr, cst.BinaryOperation):
            return self._binop_kind(expr)
        elif isinstance(expr, cst.Name):
            return self._param_kinds.get(expr.value, KIND_UNKNOWN)
        elif isinstance(expr, cst.Call):
            return self._call_kind(expr)
        elif isinstance(expr, cst.Attribute):
            return self._ref_kind(expr)
        elif isinstance(expr, cst.IfExp):
            a, b = self.kind(expr.body), self.kind(expr.orelse)
            return a if a == b else KIND_UNKNOWN
        else:
            return KIND_UNKNOWN

    def _binop_kind(self, expr: cst.BinaryOperation) -> str:
        left = self.kind(expr.left)
        right = self.kind(expr.right)
        if KIND_UNKNOWN in (left, right):
            return KIND_UNKNOWN
        if (isinstance(expr.operator, cst.Power) and left == right == KIND_INT
                and not isinstance(expr.right, cst.Integer)):
            return KIND_UNKNOWN  # Fractional for a negative exponent.
        if isinstance(expr.operator, cst.Divide):
            return KIND_FLOAT       # true division, whatever the operands
        if isinstance(expr.operator, _NUMERIC_OPS):
            return KIND_FLOAT if KIND_FLOAT in (left, right) else KIND_INT
        return KIND_UNKNOWN

    def _call_kind(self, expr: cst.Call) -> str:
        if (self._use_builtin_kinds and isinstance(expr.func, cst.Name) and expr.func.value in ('min', 'max')
                and expr.func.value not in self._param_kinds and len(expr.args) >= 2
                and all(not arg.star and arg.keyword is None for arg in expr.args)):
            kinds = {self.kind(arg.value) for arg in expr.args}
            return kinds.pop() if len(kinds) == 1 else KIND_UNKNOWN
        chain = _extract_self_chain(expr.func)
        if not isinstance(chain, list):
            return KIND_UNKNOWN
        status, fqname = self._resolver.resolve_chain(self._cls_fqname, chain)
        if status != RESOLVED:
            return KIND_UNKNOWN
        return self._cells_kinds.get(fqname, KIND_UNKNOWN)

    def _ref_kind(self, expr: cst.Attribute) -> str:
        chain = _extract_self_chain(expr)
        # only ``_self.<ref>``: a longer chain would have to be followed
        # through child spaces, which this pass deliberately does not do
        if not isinstance(chain, list) or len(chain) != 1:
            return KIND_UNKNOWN
        return self._ref_kinds.get(self._cls_fqname, {}).get(
            chain[0], KIND_UNKNOWN
        )


def _local_kinds(writes, classifier, kinds):
    """Infer locals from all writes, using the same CST as parameter checks."""
    # Add every local before classifying calls. In particular an import,
    # assignment or loop target can shadow range, min or max.
    kinds.update(dict.fromkeys(writes, KIND_INT))
    classifier._use_builtin_kinds = True

    def binding_kind(value):
        if isinstance(value, cst.For):
            it = value.iter
            if (isinstance(it, cst.Call) and isinstance(it.func, cst.Name)
                    and it.func.value == "range" and "range" not in kinds):
                return KIND_INT
            return KIND_UNKNOWN
        if isinstance(value, cst.BaseExpression):
            return classifier.kind(value)
        return KIND_UNKNOWN

    while True:
        inferred = {}
        for name, values in writes.items():
            choices = {binding_kind(value) for value in values}
            kind = choices.pop() if len(choices) == 1 else KIND_UNKNOWN
            if kinds[name] == KIND_UNKNOWN or (kinds[name] == KIND_FLOAT and kind == KIND_INT):
                kind = KIND_UNKNOWN
            inferred[name] = kind
        if all(kinds[name] == kind for name, kind in inferred.items()):
            return
        kinds.update(inferred)


_COMPARE = {
    cst.LessThan: ("Py_LT", "Py_GT"), cst.GreaterThan: ("Py_GT", "Py_LT"),
    cst.LessThanEqual: ("Py_LE", "Py_GE"), cst.GreaterThanEqual: ("Py_GE", "Py_LE"),
    cst.Equal: ("Py_EQ", "Py_EQ"), cst.NotEqual: ("Py_NE", "Py_NE"),
}


class _NumericRewriter(cst.CSTTransformer):
    """Lower real powers and protect mixed integer/real comparisons."""

    def __init__(self, operand_kind: OperandKind) -> None:
        super().__init__()
        self._kind = operand_kind
        self._opaque_depth = 0
        self.rewritten = 0
        self.needs_locals = False
        self.declined: List[str] = []

    def on_visit(self, node: cst.CSTNode) -> bool:
        if isinstance(node, _OPAQUE_SCOPES):
            self._opaque_depth += 1
        return super().on_visit(node)

    def on_leave(self, original_node, updated_node):
        if isinstance(original_node, _OPAQUE_SCOPES):
            self._opaque_depth -= 1
        return super().on_leave(original_node, updated_node)

    def leave_Comparison(self, original_node, updated_node):
        # C promotes long long to double before comparing it, potentially
        # moving an event across a threshold. Preserve Python's integer
        # comparison without evaluating the middle of a chain twice.
        if self._opaque_depth:
            return updated_node
        operands = [original_node.left, *(p.comparator for p in original_node.comparisons)]
        kinds = [self._kind.kind(v) for v in operands]
        boxed = set()
        for i, target in enumerate(original_node.comparisons):
            if type(target.operator) not in _COMPARE:
                continue
            pair = kinds[i:i+2]
            if any(isinstance(v, (cst.Integer, cst.Float)) and abs(v.evaluated_value) < 2**53
                   for v in operands[i:i+2]):
                continue
            if KIND_UNKNOWN in pair:
                self.needs_locals = True
            elif set(pair) == {KIND_INT, KIND_FLOAT}:
                boxed.update((i, i + 1))
        if not boxed:
            return updated_node

        if (len(operands) == 2 and not m.findall(original_node, m.Power())
                and all(v.evaluated_value < 2**63 for v in m.findall(original_node, m.Integer()))):
            # Preserve argument order even when the real operand comes first.
            reverse = kinds[0] == KIND_FLOAT
            op = _COMPARE[type(original_node.comparisons[0].operator)][reverse]
            helper = "_mx_compare_reverse" if reverse else "_mx_compare"
            self.rewritten += 1
            return cst.Call(
                cst.Attribute(cst.Name(MX_SYS_MOD), cst.Name(helper)),
                [cst.Arg(updated_node.left), cst.Arg(updated_node.comparisons[0].comparator),
                 cst.Arg(cst.Attribute(cst.Name(MX_SYS_MOD), cst.Name(op)))],
                lpar=updated_node.lpar, rpar=updated_node.rpar,
            )

        def convert(i, expr):
            if i not in boxed:
                return expr
            return cst.Call(cst.Attribute(cst.Name(CY_MOD), cst.Name("cast")),
                            [cst.Arg(cst.Name("object")), cst.Arg(expr)])

        self.rewritten += 1
        return updated_node.with_changes(
            left=convert(0, updated_node.left),
            comparisons=[p.with_changes(comparator=convert(i, p.comparator))
                         for i, p in enumerate(updated_node.comparisons, 1)])

    def leave_BinaryOperation(self, original_node, updated_node):
        if not isinstance(original_node.operator, cst.Power):
            return updated_node
        if self._opaque_depth:
            # a name here may be bound by the enclosing comprehension,
            # lambda or nested def rather than by the cells, so nothing
            # can be typed from the parameters
            self.declined.append(
                cst.Module([]).code_for_node(original_node).strip()
            )
            return updated_node
        # classify the original operands: a nested power has already
        # been rewritten into a call in ``updated_node``
        base = self._kind.kind(original_node.left)
        exponent = self._kind.kind(original_node.right)
        if base == KIND_UNKNOWN and exponent == KIND_INT and not isinstance(original_node.right, cst.Integer):
            self.needs_locals = True
        if base == exponent == KIND_INT and not isinstance(original_node.right, cst.Integer):
            # Cython can promote the entire expression to double when the
            # sign is unknown, even if the result slot is a Python object.
            self.rewritten += 1
            return updated_node.with_changes(left=cst.Call(
                cst.Attribute(cst.Name(CY_MOD), cst.Name("cast")),
                [cst.Arg(cst.Name("object")), cst.Arg(updated_node.left)]))
        if exponent == KIND_FLOAT and base != KIND_UNKNOWN:
            self.rewritten += 1
            return cst.Call(
                func=cst.Attribute(
                    value=cst.Name(MX_SYS_MOD), attr=cst.Name(MX_POW)
                ),
                args=[
                    cst.Arg(value=self._as_double(updated_node.left, base)),
                    cst.Arg(value=updated_node.right),
                ],
                lpar=updated_node.lpar,
                rpar=updated_node.rpar,
            )
        if exponent in (KIND_FLOAT, KIND_UNKNOWN):
            self.declined.append(
                cst.Module([]).code_for_node(original_node).strip()
            )
        return updated_node

    @staticmethod
    def _as_double(expr, kind):
        """Cast an integer base explicitly.

        ``_mx_pow`` takes two doubles, and letting the C compiler narrow
        the base implicitly costs an MSVC C4244 warning on a build that
        was warning-free before.
        """
        if kind != KIND_INT:
            return expr
        return cst.Call(
            func=cst.Attribute(value=cst.Name(CY_MOD), attr=cst.Name("cast")),
            args=[
                cst.Arg(value=cst.Attribute(
                    value=cst.Name(CY_MOD), attr=cst.Name(CY_FLOAT_T))),
                cst.Arg(value=expr.with_changes(lpar=(), rpar=())),
            ],
        )


def rewrite_powers(
    node: cst.FunctionDef,
    resolver: Optional[CellsResolver],
    cells_kinds: Mapping[str, str],
    ref_kinds: Mapping[str, Mapping[str, str]],
    cls_fqname: str,
    cells,
) -> cst.FunctionDef:
    """Rewrite the provably real powers in one method body."""
    if resolver is None or node.params.params[0].name.value != MX_RECEIVER:
        return node
    param_kinds = _param_kinds(cells)
    classifier = OperandKind(resolver, cells_kinds, ref_kinds, cls_fqname, param_kinds)
    rewriter = _NumericRewriter(classifier)
    updated = node.body.visit(rewriter)
    if rewriter.declined or rewriter.needs_locals:
        writes = getattr(cells, "local_bindings", None)
        if writes is None:
            _, writes = collect_bindings(node, cells.params)
        _local_kinds(writes, classifier, param_kinds)
        rewriter = _NumericRewriter(classifier)
        updated = node.body.visit(rewriter)
    if rewriter.declined:
        _logger.info(
            f"'**' left as exported in {cells.formula_fqname}, so a "
            "fractional exponent there still compiles to complex "
            "arithmetic: " + "; ".join(rewriter.declined[:3])
        )
    if not rewriter.rewritten:
        return node
    return node.with_changes(body=updated)


def _param_kinds(cells) -> Dict[str, str]:
    """The kind of each parameter of ``cells`` in its formula."""
    param_kinds = {}
    if cells.has_args() and cells.has_typeinfo():
        for param in cells.params:
            param_kinds[param] = kind_of_type_expr(
                cells.get_argtype_expr(param, c_style=True, formula=True)
            )
    return param_kinds


# ---------------------------------------------------------------------------
# Parameters that a formula binds again
#
# A parameter keeps its C type in the formula only if every value the
# formula binds to it is provably of that type, by the classifier above.
# Otherwise Cython rejects the formula, as for ``rate = rate / 100`` with
# an integer ``rate`` ("Cannot assign type 'double' to 'long long'"), or,
# for ``t /= 2``, it compiles and truncates the quotient.  The bindings
# are collected by modelx_cython.parser.collect_param_rebinds.

def _rebind_fits(value, ctype: str, kind: OperandKind) -> bool:
    """Whether ``value``, bound to a parameter of C type ``ctype``, is
    provably of that type.

    A value of kind :data:`KIND_INT` fits a ``long long`` unless it has
    a ``**``, whose type Cython derives from the sign of the exponent
    (``2 ** -t`` is a double); one of kind :data:`KIND_INT` or
    :data:`KIND_FLOAT` fits a ``double``.  Nothing fits another C type,
    and a binding whose value is unknown (a for loop, unpacking, ...)
    fits none.
    """
    if not isinstance(value, cst.BaseExpression):
        return False
    if ctype == CY_INT_T:
        return (kind.kind(value) == KIND_INT
                and not m.findall(value, m.Power()))
    elif ctype == CY_FLOAT_T:
        return kind.kind(value) in (KIND_INT, KIND_FLOAT)
    return False


def demote_rebound_params(
    module_infos: Mapping[str, object],
    resolver: CellsResolver,
    cells_kinds: Mapping[str, str],
    ref_kinds: Mapping[str, Mapping[str, str]],
) -> None:
    """Type ``object`` the parameters a formula binds to other types.

    For every cells with type information whose formula binds one of
    its C-typed parameters again (see
    :attr:`~modelx_cython.builder.CombinedCellsInfo.param_rebinds`),
    each bound value must be provably of the parameter's C type (see
    :func:`_rebind_fits`), classified with the parameter types of the
    formula.  If one is not, the parameter is typed ``object`` in the
    formula with
    :meth:`~modelx_cython.builder.CombinedCellsInfo.demote_rebound_param`,
    which logs it.  A parameter typed ``object`` is unknown to the
    classifier, so the check is repeated until no parameter changes.

    Run once the return types of all cells are final, as they are for
    :func:`build_kind_maps`, and before any parameter type is read.
    """
    for info in module_infos.values():
        for cls_info in info.classes.values():
            for cells in cls_info.cells.values():
                if not (cells.param_rebinds and cells.has_typeinfo()):
                    continue
                changed = True
                while changed:
                    changed = False
                    kind = OperandKind(resolver, cells_kinds, ref_kinds,
                                       cls_info.fqname, _param_kinds(cells))
                    for param, values in cells.param_rebinds.items():
                        ctype = cells.get_argtype_expr(
                            param, c_style=True, formula=True)
                        if ctype == "object":
                            continue
                        for value in values:
                            if not _rebind_fits(value, ctype, kind):
                                cells.demote_rebound_param(
                                    param, _describe_rebind(value, ctype))
                                changed = True
                                break


def _describe_rebind(value, ctype: str) -> str:
    if isinstance(value, cst.BaseExpression):
        code = cst.Module([]).code_for_node(value).strip()
        return (f"the formula binds it to {code}, which is not provably "
                f"a {ctype}")
    return f"the formula binds it in {value}"
