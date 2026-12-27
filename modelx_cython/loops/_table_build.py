"""Build a native report sidecar without rewriting its Python export."""

import ast
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path

from ._ir import Unsupported


def _sources(path):
    return {file.relative_to(path).as_posix(): sha256(file.read_bytes()).hexdigest()
            for file in sorted(path.rglob("*.py"))}


def _cold_fields(initializer):
    dictionaries, flags, values = set(), set(), set()
    for stmt in initializer.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        lhs = stmt.targets[0]
        if not isinstance(lhs, ast.Attribute) or not isinstance(lhs.value, ast.Name):
            continue
        if lhs.value.id != "_self":
            continue
        name, value = lhs.attr, stmt.value
        if name.startswith("_v_") and isinstance(value, ast.Dict) and not value.keys:
            dictionaries.add(name)
        elif name.startswith("_v_") and isinstance(value, ast.Constant) and value.value is None:
            values.add(name[3:])
        elif name.startswith("_has_") and isinstance(value, ast.Constant) and value.value is False:
            flags.add(name[5:])
        elif name.startswith(("_v_", "_has_")):
            raise ValueError("unrecognized cache initialization")
    if values != flags:
        raise ValueError("unpaired cache initialization")
    return sorted(dictionaries), ["_has_" + name for name in sorted(flags)]


def _check_boot(methods, space):
    template = ast.parse(f"""\
def __init__(_self, parent):
    _self._space = _self
    _self._parent = parent
    _self._model = parent._model
    _self._name = {space!r}
    _self._mx_spaces = {{}}
    _self._mx_cells = {{}}
    _self._mx_is_cells_set = False
    _self._mx_itemspaces = {{}}
    _self._mx_roots = []
""").body[0]
    initializer = methods["__init__"]
    prefix = len(template.body)
    if (initializer.decorator_list or initializer.returns
            or ast.dump(initializer.args) != ast.dump(template.args)
            or list(map(ast.dump, initializer.body[:prefix])) != list(map(ast.dump, template.body))):
        raise ValueError("unrecognized item initializer")
    for stmt in initializer.body[prefix:]:
        target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
        if (not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name)
                or target.value.id != "_self" or not target.attr.startswith(("_v_", "_has_"))):
            raise ValueError("unrecognized item initialization statement")
    copy = methods["_mx_copy_refs"]
    args = ast.parse("def _mx_copy_refs(_self, base, base_root): pass").body[0].args
    if copy.decorator_list or copy.returns or ast.dump(copy.args) != ast.dump(args):
        raise ValueError("unrecognized reference copy signature")
    for stmt in copy.body:
        if isinstance(stmt, ast.Pass):
            continue
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Attribute):
            raise ValueError("unrecognized reference copy")
        field = stmt.targets[0].attr
        same = f"_self.{field} = base.{field}"
        allowed = [same]
        if isinstance(stmt.value, ast.IfExp) and isinstance(stmt.value.body, ast.Attribute):
            relative = stmt.value.body.attr
            allowed.append(f"_self.{field} = _self._parent.{relative} if base.{field}._mx_is_in(base_root) else base.{field}")
        if field.startswith("_") or ast.dump(stmt) not in {ast.dump(ast.parse(text).body[0]) for text in allowed}:
            raise ValueError("unrecognized reference copy")
    return _cold_fields(initializer)


def _attribute_path(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return (node.id, *reversed(parts)) if isinstance(node, ast.Name) else ()


def _reference_graph(tree, start):
    """Record generated bindings for the report host and every flat owner it reaches."""
    classes = {node.name[3:]: node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name.startswith("_c_")}
    owners, pending = {}, [start]
    while pending:
        space = pending.pop()
        if space in owners:
            continue
        methods = {node.name: node for node in classes[space].body if isinstance(node, ast.FunctionDef)}
        fields = {}
        for stmt in methods["_mx_assign_refs"].body:
            if isinstance(stmt, ast.Pass):
                continue
            target = _attribute_path(stmt.targets[0]) if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else ()
            if len(target) != 2 or target[0] != "_self" or target[1].startswith("_") or target[1] in fields:
                raise ValueError("unsupported export reference assignment")
            name, value = target[1], stmt.value
            attr = _attribute_path(value)
            if isinstance(value, ast.Constant) and type(value.value) in (bool, int, float, str, type(None)):
                fields[name] = ("type", type(value.value).__name__)
            elif (isinstance(value, ast.Call) and _attribute_path(value.func) == ("_mx_sys", "import_module")
                  and not value.keywords and len(value.args) == 1 and isinstance(value.args[0], ast.Constant)
                  and type(value.args[0].value) is str):
                fields[name] = ("module", value.args[0].value)
            elif len(attr) == 3 and attr[:2] == ("_self", "_parent"):
                fields[name] = ("owner", attr[2])
                pending.append(attr[2])
            else:
                raise ValueError("unsupported export reference value")
        copies = {}
        for stmt in methods["_mx_copy_refs"].body:
            if isinstance(stmt, ast.Pass):
                continue
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                raise ValueError("unsupported export reference copy")
            target = _attribute_path(stmt.targets[0])
            if len(target) != 2 or target[0] != "_self" or target[1] in copies:
                raise ValueError("unsupported export reference copy")
            name = target[1]
            if isinstance(stmt.value, ast.IfExp):
                attr = _attribute_path(stmt.value.body)
                if len(attr) != 3 or fields.get(name) != ("owner", attr[-1]):
                    raise ValueError("inconsistent relative export reference")
                expression = f"_self._parent.{attr[-1]} if base.{name}._mx_is_in(base_root) else base.{name}"
            else:
                expression = f"base.{name}"
            if ast.dump(stmt.value) != ast.dump(ast.parse(expression, mode="eval").body):
                raise ValueError("unsupported export reference copy")
            copies[name] = None
        if copies.keys() != fields.keys():
            raise ValueError("incomplete export reference copies")
        owners[space] = fields
    return owners


@dataclass(frozen=True)
class ReportBuild:
    generated: str
    metadata: dict

    def matches(self, original, copied=None, *, before=False):
        expected = self.metadata["sources"]
        return _sources(original) == expected and (copied is None or _sources(copied) == expected)

    def stage(self, path):
        from ._table_binding import _BOOK_ABI, _TABLE_MODULE

        metadata = dict(self.metadata, module=_TABLE_MODULE, book_abi=_BOOK_ABI)
        key = sha256((self.generated + json.dumps(metadata, sort_keys=True)).encode()).hexdigest()
        directory = path.parent / (path.name + "_loops")
        directory.mkdir(exist_ok=True)
        source = directory / (_TABLE_MODULE + ".py")
        manifest = json.dumps(dict(metadata, build_id=key),
                              sort_keys=True, allow_nan=False).encode("utf-8")
        fingerprint = sha256(manifest).hexdigest()
        source.write_text(self.generated + f"""

import cython as _mx_contract_cython
from hashlib import sha256 as _mx_contract_sha256
from pathlib import Path as _mx_contract_path

_mx_contract_digest = _mx_contract_cython.declare(object)
if _mx_contract_digest is None:
    _mx_contract_digest = _mx_contract_sha256(_mx_contract_path(__file__).read_bytes()).hexdigest()

def _mx_table_contract():
    return {fingerprint!r}, _mx_contract_digest
""", encoding="utf-8")
        (directory / "report.json").write_bytes(manifest)
        return source.relative_to(path.parent)


def inspect_report(plan, path, sources):
    report = plan.report
    root, = plan.roots
    cell = next(cell for cell in plan.cells if cell.id == root.cell)
    if (len(report.space) != 1 or not report.row_table or not path.name.isidentifier()
            or any(item.kind != "scalar" or not item.path for item in plan.inputs)):
        raise Unsupported("report_host_abi", root.target, site=cell.site)
    space, = report.space
    try:
        identity = _sources(path)
        for module, source in sources.items():
            name = "/".join(module.split(".")[1:]) + ".py"
            if identity.get(name) != sha256(source.encode("utf-8")).hexdigest():
                raise ValueError("changed report source")
        exporter = Path(find_spec("modelx").origin).parent / "export" / "_mx_sys.py"
        if exporter.read_text(encoding="utf-8") != (path / "_mx_sys.py").read_text(encoding="utf-8"):
            raise ValueError("unrecognized export runtime")
        tree = ast.parse(sources[cell.site.module])
        cls = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == cell.site.cls)
        methods = {fn.name: fn for fn in cls.body if isinstance(fn, ast.FunctionDef)}
        release = ast.parse("""\
def __delitem__(_self, item):
    del _self._mx_itemspaces[item]
""").body[0]
        if ast.dump(methods[release.name]) != ast.dump(release):
            raise ValueError("unrecognized item release")
        dictionaries, flags = _check_boot(methods, space)
        owner_refs = _reference_graph(tree, space)
    except (OSError, KeyError, StopIteration, SyntaxError, ValueError) as exc:
        raise Unsupported("report_factory_abi", root.target, site=cell.site) from exc

    metadata = dict(
        target=root.target, cls=cell.site.cls, space=space, parameter=report.parameter,
        index_name=report.index_name, max_rows=report.max_rows, pandas_ref=report.pandas_ref,
        labels=[output.label for output in plan.outputs], row_table=report.row_table,
        inputs=[(item.path, item.dtype) for item in plan.inputs],
        refs=[guard.args for guard in plan.guards if guard.kind == "reference"],
        thunks=[thunk.path for thunk in plan.thunks], sources=identity,
        cold_dicts=dictionaries, cold_flags=flags, owner_refs=owner_refs,
    )
    from ._emit_table import emit_table

    return ReportBuild(emit_table(plan), metadata)
