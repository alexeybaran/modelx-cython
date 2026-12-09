"""Calls of declared compiled kernels through a Reference, compiled to C calls behind an identity check.

A *kernel module* is a compiled Cython module with a ``.pxd`` file beside it, named in the
model-level spec key ``native_kernels``.  A Reference whose sampled value is such a module, or
one of its functions, is a kernel Reference, and a formula's call

* ``self.<ref>.<name>(args)``, the Reference holding the module, or
* ``self.<ref>(args)``, the Reference holding the module's function ``<name>``,

of a function that the ``.pxd`` declares ``cpdef`` at its top level, with positional arguments
only, becomes::

    (_mx_kc_<i>.<name>(args) if self.<ref> is <the module or function> else <the call as written>)

``_mx_kc_<i>`` is the module cimported: the call is a C call with the arguments converted by
Cython to the declared C types (a C number, a typed memoryview acquired from an array, ...), so
no Python call and no boxing of C numbers. While the Reference holds the object the sample saw,
the C function runs; a Reference rebound to anything else is called as written, so a live or
exported model and a compiled model with another Reference value compute alike. A ``cpdef``
function returning a C number has the result of the call as written converted to that C type,
as the C call's result is.

The module object (and each function) the check compares is held in a C global of the compiled
module (``cdef object``), so the check is a pointer comparison of two C variables: no lookup in
the module's dict per call.

The C function is the one the Python name calls (a ``cpdef`` function's Python wrapper calls its C
body), so the result is the same, and Cython checks at import that the module loaded at run time
has the signatures of the ``.pxd`` it was compiled against.
"""
import importlib.util
import pathlib
import re

import libcst as cst

from .consts import CY_MOD, MX_SELF
from .scopes import OPAQUE_SCOPES

KERNELS = 'native_kernels'

# `cpdef [inline|api] <return type> <name>(` at the top level of a .pxd
_CPDEF = re.compile(r'^cpdef\s+(?:(?:inline|api)\s+)*(?P<ret>[^()=]*?)\s*\b(?P<name>[A-Za-z_]\w*)\s*\(',
                    re.MULTILINE)
_NUMERIC = {'double': 'double', 'float': 'double', 'long long': 'longlong', 'long': 'longlong',
            'int': 'longlong', 'Py_ssize_t': 'longlong', 'bint': 'bint'}


class KernelModule:
    """A kernel module: its name, the directory to cimport it from and its cpdef functions."""

    def __init__(self, name):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            raise ValueError(f"spec key {KERNELS!r}: module {name!r} is not importable")
        origin = pathlib.Path(spec.origin)
        pxd = origin.parent / (name.rsplit('.', 1)[-1] + '.pxd')
        if origin.name == '__init__.py' or not pxd.is_file():
            raise ValueError(f"spec key {KERNELS!r}: module {name!r} has no .pxd beside it "
                             f"({pxd}); a kernel module is a compiled Cython module whose .pxd "
                             "declares its cpdef functions")
        self.name = name
        self.pxd = pxd
        root = origin.parent
        for _ in range(name.count('.')):
            root = root.parent
        self.include_dir = str(root)
        text = pxd.read_text(encoding='utf-8')
        self.functions = {}     # name -> C return type
        for match in _CPDEF.finditer(text):
            ret = ' '.join(match.group('ret').replace('const ', '').split())
            self.functions[match.group('name')] = ret


def kernel_modules(names):
    """``{name: KernelModule}`` of the spec's ``native_kernels`` (a list of module names)."""
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"spec key {KERNELS!r} must be a list of module names")
    return {name: KernelModule(name) for name in names}


def sampled_kernel(value):
    """``(module name, function name or None)`` when ``value`` is a module or a module-level
    function the tracer can name, else None (recorded for every Reference; used only for the
    modules the spec declares)."""
    import types
    if isinstance(value, types.ModuleType):
        return value.__name__, None
    name = getattr(value, '__name__', None)
    module = getattr(value, '__module__', None)
    if isinstance(name, str) and isinstance(module, str):
        import sys
        mod = sys.modules.get(module)
        if mod is not None and getattr(mod, name, None) is value:
            return module, name
    return None


class _KernelCalls(cst.CSTTransformer):
    def __init__(self, refs, modules, aliases):
        self.refs, self.modules, self.aliases, self.count = refs, modules, aliases, 0

    def on_visit(self, node):
        return not isinstance(node, OPAQUE_SCOPES) and super().on_visit(node)

    def _target(self, func):
        """(module, function name, Reference name, guard object) of a kernel call, else None."""
        if (isinstance(func, cst.Attribute) and isinstance(func.value, cst.Attribute)
                and isinstance(func.value.value, cst.Name) and func.value.value.value == MX_SELF
                and func.value.attr.value in self.refs):
            module, function = self.refs[func.value.attr.value]
            if function is None and func.attr.value in self.modules[module].functions:
                return module, func.attr.value, func.value.attr.value, None
        if (isinstance(func, cst.Attribute) and isinstance(func.value, cst.Name)
                and func.value.value == MX_SELF and func.attr.value in self.refs):
            module, function = self.refs[func.attr.value]
            if function is not None and function in self.modules[module].functions:
                return module, function, func.attr.value, function
        return None

    def leave_Call(self, before, after):
        target = self._target(before.func)
        if target is None or any(arg.keyword is not None or arg.star for arg in before.args):
            return after
        module, function, ref, guard_function = target
        self.count += 1
        cimported, imported = self.aliases(module)
        args = [arg.with_changes(comma=cst.MaybeSentinel.DEFAULT) for arg in after.args]
        native = cst.Call(cst.Attribute(cst.Name(cimported), cst.Name(function)), args=args)
        # a function Reference compares with the function as the module had it at import
        guard_object = cst.Name(imported if guard_function is None
                                else self.aliases(module, guard_function))
        test = cst.Comparison(
            cst.Attribute(cst.Name(MX_SELF), cst.Name(ref)),
            [cst.ComparisonTarget(cst.Is(), guard_object)])
        written = after.with_changes(lpar=(), rpar=())
        c_type = _NUMERIC.get(self.modules[module].functions[function])
        if c_type is not None:
            written = cst.Call(cst.Attribute(cst.Name(CY_MOD), cst.Name('cast')),
                               args=(cst.Arg(cst.parse_expression(f'{CY_MOD}.{c_type}')),
                                     cst.Arg(written)))
        expr = cst.IfExp(test=test, body=native, orelse=written,
                         lpar=(cst.LeftParen(),), rpar=(cst.RightParen(),))
        if after.lpar:
            expr = expr.with_changes(lpar=after.lpar, rpar=after.rpar)
        return expr


def lower(node, cls_info, cells, modules, aliases):
    """The formula ``node`` with its kernel calls lowered, and the number lowered.

    ``modules`` is :func:`kernel_modules` of the spec; ``aliases(module)`` the names of the
    module cimported and imported in the generated module, and ``aliases(module, function)``
    the name of the module's function as imported."""
    if not modules:
        return node, 0
    refs = {}
    for name, ref in cls_info.refs.items():
        kernel = getattr(ref, 'kernel', None)
        if kernel is not None and kernel[0] in modules:
            refs[name] = kernel
    if not refs:
        return node, 0
    calls = _KernelCalls(refs, modules, aliases)
    return node.with_changes(body=node.body.visit(calls)), calls.count
