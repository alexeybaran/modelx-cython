"""Translate the historical and current modelx exporter naming protocols.

Only generated receivers and cache-result temporaries are adapted. All edits
use lexical bindings, leaving labels, attribute names and formula
text untouched. Legacy exports remain unmodified on disk.
"""
import ast
from contextlib import contextmanager
import importlib.util
import sys

import libcst as cst
import libcst.matchers as m
from libcst.metadata import ParentNodeProvider, ScopeProvider

from .consts import FORMULA_PREF, MX_RECEIVER, MX_SELF, MX_SPACE_MOD, MX_VAL, SPACE_PREF


def _receivers(tree):
    """Check every signature before emitting positional C method declarations."""
    found = set()
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name.startswith(SPACE_PREF):
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                if fn.args.posonlyargs:
                    raise ValueError(f"{cls.name}.{fn.name}: positional-only parameters are unsupported")
                if fn.args.args:
                    found.add(fn.args.args[0].arg)
    return found


def report_tree(source):
    """Use a single receiver spelling for the prepared formula AST."""
    tree = ast.parse(source)
    if MX_RECEIVER in _receivers(tree):
        wrapper = cst.metadata.MetadataWrapper(cst.parse_module(source), unsafe_skip_copy=True)
        edits = _rename_methods(wrapper, report=True)
        return ast.parse(wrapper.module.visit(_Rename(edits)).code)
    return tree


def fresh_name(name, reserved):
    while name in reserved:
        name += "_"
    return name


class _Rename(cst.CSTTransformer):
    def __init__(self, edits):
        self.edits = edits

    def leave_Name(self, original_node, updated_node):
        if original_node in self.edits:
            return updated_node.with_changes(value=self.edits[original_node])
        return updated_node


def _rename_methods(wrapper, *, cache_only=False, report=False):
    """Use binding identity, including captures from comprehensions and nested defs."""
    old, new = (MX_RECEIVER, MX_SELF) if report else (MX_SELF, MX_RECEIVER)
    edits = {}
    scopes = wrapper.resolve(ScopeProvider)
    parents = wrapper.resolve(ParentNodeProvider)
    for cls in wrapper.module.body:
        if not isinstance(cls, cst.ClassDef) or not cls.name.value.startswith(SPACE_PREF):
            continue
        for fn in cls.body.body:
            if not isinstance(fn, cst.FunctionDef):
                continue
            params = fn.params.posonly_params + fn.params.params
            if not params or params[0].name.value != old:
                continue
            scope = scopes[params[0]]
            if cache_only and not any(p.name.value == 'val' for p in params[1:]):
                continue
            names = {n.value for n in m.findall(fn, m.Name()) if n in scopes}
            if report and new in names:
                raise ValueError(f"{fn.name.value}: report cannot represent a user local named self")
            if not cache_only:
                receiver = fresh_name(new, names)
                for binding in scope[old]:
                    if binding.node is not params[0]:
                        raise ValueError(f"{fn.name.value}: cannot reassign the Space receiver")
                    edits[params[0].name] = receiver
                    edits.update((ref.node, receiver) for ref in binding.references)
                for stmt in m.findall(fn, m.Nonlocal()):
                    if scopes[stmt][old] == scope[old]:
                        edits.update((item.name, receiver) for item in stmt.names
                                     if item.name.value == old)

            if report:
                continue

            # A legacy cache miss can overwrite an argument named val. Only
            # replace the result store, cache RHS and return, never an index.
            for binding in scope["val"]:
                node = binding.node
                if not isinstance(node, cst.Name) or not isinstance(parents[node], cst.AssignTarget):
                    continue
                assign = parents[parents[node]]
                if not m.matches(assign, m.Assign(value=m.Call(func=m.Attribute(
                        value=m.Name(MX_SELF), attr=m.Name(FORMULA_PREF + fn.name.value))))):
                    continue
                result = fresh_name(MX_VAL, names)
                edits[node] = result
                for ref in binding.references:
                    use = parents[ref.node]
                    if isinstance(use, (cst.Return, cst.Assign)) and use.value is ref.node:
                        edits[ref.node] = result
    return edits


def ordinary_module(source, *, cache_only=False):
    """Upgrade legacy exports in memory without touching user bindings."""
    wrapper = cst.metadata.MetadataWrapper(cst.parse_module(source), unsafe_skip_copy=True)
    if MX_SELF in _receivers(ast.parse(source)):
        edits = _rename_methods(wrapper, cache_only=cache_only)
        if edits:
            wrapper = cst.metadata.MetadataWrapper(
                wrapper.module.visit(_Rename(edits)), unsafe_skip_copy=True)
    return wrapper


def ordinary_source(source, *, cache_only=False):
    return ordinary_module(source, cache_only=cache_only).module.code


class _SampleModule:
    """Serve corrected legacy cache code without modifying the user's package."""

    def __init__(self, modules):
        self.modules = modules

    def find_spec(self, fullname, path, target=None):
        if fullname in self.modules:
            return importlib.util.spec_from_file_location(fullname, self.modules[fullname][0], loader=self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        path, code = self.modules[module.__name__]
        exec(compile(code, str(path), 'exec', dont_inherit=True), module.__dict__)


@contextmanager
def protect_legacy_cache(model_path):
    """Check exported signatures and protect cache arguments before tracing."""
    overrides = {}
    for path in model_path.rglob(MX_SPACE_MOD + '.py'):
        source = path.read_text(encoding='utf-8')
        # Some exporters place the receiver after "/" in the formula
        # and omit a positional argument in its generated cache call.
        if MX_SELF not in _receivers(ast.parse(source)):
            continue
        if not any('val' in line and '(self,' in line and line.lstrip().startswith('def ')
                   for line in source.splitlines()):
            continue
        fixed = ordinary_source(source, cache_only=True)
        if fixed != source:
            name = '.'.join(path.relative_to(model_path.parent).with_suffix('').parts)
            if name in sys.modules:
                raise ValueError(f"{name}: legacy val collision in an already imported export. Re-export the model.")
            overrides[name] = path, fixed
    if not overrides:
        yield
        return
    loader = _SampleModule(overrides)
    sys.meta_path.insert(0, loader)
    try:
        yield
    finally:
        sys.meta_path.remove(loader)
