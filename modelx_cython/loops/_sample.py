"""Prove that a restricted sample calls the selected root on a fresh export."""

import ast
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
import sys

from ._ir import Unsupported


_PACKAGE_FILES = {"__init__.py", "_mx_model.py", "_mx_classes.py", "_mx_sys.py"}
_SNAPSHOT_FILES = _PACKAGE_FILES | {"_mx_pickled"}


def _snapshot(path, *, before):
    files = {child.name: child for child in path.iterdir()}
    expected = _SNAPSHOT_FILES | {"__pycache__"}
    if not before:
        expected.add("_mx_sys.pxd")
    if files.keys() - expected:
        raise ValueError("unexpected importable export files")
    cache = files.get("__pycache__")
    if cache is not None and (cache.is_symlink() or not cache.is_dir()):
        raise ValueError("unexpected bytecode cache type")
    if any(files[name].is_symlink() or not files[name].is_file()
           for name in files.keys() & _SNAPSHOT_FILES):
        raise ValueError("unexpected export file type")
    return {name: files[name].read_bytes() for name in files.keys() & _SNAPSHOT_FILES}


def _same_tree(node, expected):
    return ast.dump(node) == ast.dump(ast.parse(expected))


def _with_body(module, body):
    return ast.Module(body=body, type_ignores=module.type_ignores)


def _fresh_space(tree, lowering, root, space):
    if len(tree.body) != 4:
        return False
    imports, cells, params, cls = tree.body
    if not _same_tree(_with_body(tree, [imports, params]),
                      f"from . import _mx_sys\n_v_space_params_{space} = []"):
        return False
    if (not isinstance(cells, ast.Assign) or len(cells.targets) != 1
            or not isinstance(cells.targets[0], ast.Name)
            or cells.targets[0].id != f"_v_cells_names_{space}"
            or not isinstance(cells.value, ast.List)
            or any(not isinstance(node, ast.Constant) or type(node.value) is not str
                   for node in cells.value.elts)
            or not isinstance(cls, ast.ClassDef) or cls.name != root.site.cls):
        return False

    methods = {}
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef):
            # The planner checks that class attributes are confined to slots.
            # Their initializer must also be a literal tuple of names.
            if (not isinstance(fn, ast.Assign) or not isinstance(fn.value, ast.Tuple)
                    or any(not isinstance(node, ast.Constant) or type(node.value) is not str
                           for node in fn.value.elts)):
                return False
            continue
        sig = fn.args
        if (fn.decorator_list or fn.returns or sig.defaults or sig.kw_defaults
                or any(arg.annotation for arg in sig.posonlyargs + sig.args + sig.kwonlyargs)
                or sig.vararg or sig.kwarg
                or fn.name.startswith("__") and fn.name != "__init__"
                or fn.name.startswith("_mx_") and fn.name not in ("_mx_assign_refs", "_mx_copy_refs")):
            return False
        methods[fn.name] = fn

    init = methods.get("__init__")
    setup = ast.parse(f"""\
def __init__(_self, parent):
    _self._space = _self
    _self._parent = parent
    _self._model = parent._model
    _self._name = {space!r}
    _self._mx_spaces = {{}}
    _self._mx_cells = {{}}
    _self._mx_is_cells_set = False
    _self._mx_roots = []
""").body[0]
    if (init is None or ast.dump(init.args) != ast.dump(setup.args)
            or [ast.dump(stmt) for stmt in init.body[:len(setup.body)]]
            != [ast.dump(stmt) for stmt in setup.body]):
        return False
    cache_assignments = {}
    for stmt in init.body[len(setup.body):]:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return False
        dest, = stmt.targets
        if (not isinstance(dest, ast.Attribute) or not isinstance(dest.value, ast.Name)
                or dest.value.id != "_self" or dest.attr in cache_assignments
                or not dest.attr.startswith(("_v_", "_has_"))
                or ast.dump(stmt.value) not in _EMPTY_VALUES):
            return False
        cache_assignments[dest.attr] = ast.dump(stmt.value)
    expected = {f"_v_{cell.site.cell}": "{}" if cell.axes else "None" for cell in lowering.cells}
    expected[f"_has_{root.site.cell}"] = "False"
    if any(cache_assignments.get(name) != ast.dump(ast.parse(value, mode="eval").body)
           for name, value in expected.items()):
        return False

    refs = methods.get("_mx_assign_refs")
    if refs is None or [arg.arg for arg in refs.args.args] != ["_self", "io_data", "pickle_data"]:
        return False
    if refs.args.posonlyargs or refs.args.kwonlyargs:
        return False
    if len(refs.body) == 1 and isinstance(refs.body[0], ast.Pass):
        return not lowering.inputs
    owners = set()
    for stmt in refs.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return False
        dest, = stmt.targets
        source = stmt.value
        if (not isinstance(dest, ast.Attribute) or not isinstance(dest.value, ast.Name)
                or dest.value.id != "_self" or dest.attr.startswith("_") or dest.attr in owners
                or not isinstance(source, ast.Subscript) or not isinstance(source.value, ast.Name)
                or source.value.id != "pickle_data" or not isinstance(source.slice, ast.Constant)
                or type(source.slice.value) is not int):
            return False
        owners.add(dest.attr)
    return owners == {item.owner for item in lowering.inputs}


_EMPTY_VALUES = {ast.dump(ast.parse(value, mode="eval").body) for value in ("{}", "None", "False")}


def _imported(package):
    return any(name == package or name.startswith(package + ".") for name in sys.modules)


@dataclass(frozen=True)
class SampleProof:
    sample: Path
    text: bytes
    files: dict

    def matches(self, original, copied=None, *, before=False):
        try:
            return (self.sample.read_bytes() == self.text
                    and (not before or not _imported(original.name))
                    and _snapshot(original, before=before) == self.files
                    and (copied is None or _snapshot(copied, before=before) == self.files))
        except (OSError, ValueError):
            return False


def prove_sample(lowering, sources, path, sample_path):
    request, = lowering.roots
    root = next(cell for cell in lowering.cells if cell.id == request.cell)
    package = path.name
    space, _ = request.target.split(".")
    sample = Path(sample_path)
    try:
        text = sample.read_bytes()
        sample_tree = ast.parse(text, filename=str(sample))
    except (OSError, SyntaxError) as exc:
        raise Unsupported("unsupported_sample", request.target, site=root.site) from exc
    body = sample_tree.body
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and type(body[0].value.value) is str):
        body = body[1:]
    if (not package.isidentifier()
            or not _same_tree(_with_body(sample_tree, body),
                              f"from {package} import mx_model\nmx_model.{request.target}()")):
        raise Unsupported("unsupported_sample", request.target, site=root.site)
    if _imported(package):
        raise Unsupported("already_loaded_export", request.target, site=root.site)

    try:
        files = _snapshot(path, before=True)
        init = ast.parse(files["__init__.py"])
        model_code = files["_mx_model.py"]
        model = ast.parse(model_code)
        space_code = files["_mx_classes.py"]
        model_module = root.site.module.rsplit(".", 1)[0] + "._mx_model"
        system = find_spec("modelx")
        runtime = Path(system.origin).parent / "export" / "_mx_sys.py" if system else None
        if (runtime is None or runtime.read_bytes().replace(b"\r\n", b"\n")
                != files["_mx_sys.py"].replace(b"\r\n", b"\n")
                or space_code.decode("utf-8") != sources[root.site.module]
                or model_code.decode("utf-8") != sources[model_module]
                or not _same_tree(init, f"from ._mx_model import (mx_model, {package})")
                or not _same_tree(model, f"""\
from . import _mx_sys
from . import _mx_classes
class _c_{package}(_mx_sys.BaseModel):
    def __init__(_self):
        _self._parent = None
        _self._model = _self
        _self._name = {package!r}
        _self.{space} = _mx_classes._c_{space}(_self)
        _self._mx_spaces = {{{space!r}: _self.{space}}}
        _self._mx_load_io()
    def _mx_assign_refs(_self, io_data, pickle_data):
        pass
mx_model = {package} = _c_{package}()
""")
                or not _fresh_space(ast.parse(space_code), lowering, root, space)
                or (lowering.inputs and "_mx_pickled" not in files)):
            raise ValueError("unproven export initialization")
    except (KeyError, OSError, SyntaxError, ValueError) as exc:
        raise Unsupported("unsupported_export_boot", request.target, site=root.site) from exc
    return SampleProof(sample, text, files)
