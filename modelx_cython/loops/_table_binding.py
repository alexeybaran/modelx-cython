"""Attest and bind native sidecars for canonical Python exports."""

import ast
import builtins
from dataclasses import dataclass
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES, SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import CodeType, FunctionType, MemberDescriptorType

from ._binding import bind_input, check_host
from ._ir import Unsupported


_TYPES = {"bool": bool, "i64": int, "f64": float, "str": str}
_METHOD_KINDS = {"staticmethod": staticmethod, "classmethod": classmethod, "property": property}
_BUILTINS = {name: vars(builtins)[name] for name in (
    "abs", "all", "bool", "dict", "float", "int", "len", "list", "max", "min",
    "range", "sum", "tuple", "type", "ValueError", "zip",
)}


def _member(owner, name):
    descriptor = next((vars(cls)[name] for cls in type(owner).__mro__ if name in vars(cls)), None)
    if type(descriptor) is not MemberDescriptorType:
        raise AttributeError(name)
    return descriptor.__get__(owner, type(owner))


def _follow(owner, path):
    for name in path:
        owner = _member(owner, name)
    return owner


def _attest_classes(path, module, source):
    code = compile(source, str(path), "exec", dont_inherit=True)
    classes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
    verified = set()
    namespace = vars(module)
    available = namespace.get("__builtins__", {})
    if type(available) is not dict:
        available = vars(available)
    if any(namespace.get(name, available.get(name)) is not obj for name, obj in _BUILTINS.items()):
        raise ValueError("changed built-in binding")
    for body in code.co_consts:
        if type(body) is not CodeType or body.co_name not in classes:
            continue
        cls = namespace.get(body.co_name)
        if type(cls) is not type or cls.__module__ != module.__name__:
            raise ValueError("changed export class")
        methods = {fn.co_name: fn for fn in body.co_consts if type(fn) is CodeType}
        for node in classes[body.co_name].body:
            if not isinstance(node, ast.FunctionDef):
                continue
            member = vars(cls).get(node.name)
            kind = FunctionType
            if node.decorator_list:
                decorator, = node.decorator_list
                kind = _METHOD_KINDS.get(getattr(decorator, "id", None))
            if type(member) is not kind:
                raise ValueError("changed export descriptor")
            if type(member) in (staticmethod, classmethod):
                member = member.__func__
            elif type(member) is property:
                member = member.fget
            defaults = tuple(ast.literal_eval(value) for value in node.args.defaults) or None
            if (type(member) is not FunctionType or member.__code__ != methods.get(node.name)
                    or member.__globals__ is not namespace or member.__defaults__ != defaults
                    or member.__kwdefaults__):
                raise ValueError("changed export method")
            if tuple(cell.cell_contents for cell in (member.__closure__ or ())) != (
                    (cls,) if member.__code__.co_freevars == ("__class__",) else ()):
                raise ValueError("changed export closure")
        verified.add(cls)
    return verified


@dataclass(frozen=True)
class _TableEntry:
    package: str
    path: Path
    metadata: dict

    def fail(self, reason):
        return Unsupported(reason, self.metadata["target"])

    def _authorize(self, host):
        check_host(self.metadata["target"], None)
        classes = set()
        try:
            for name, digest in self.metadata["sources"].items():
                path = self.path / name
                source = path.read_bytes()
                if sha256(source).hexdigest() != digest:
                    raise ValueError("changed export source")
                module_name = self.package + "." + name[:-3].replace("/", ".")
                if module_name.endswith(".__init__"):
                    module_name = module_name[:-9]
                module = sys.modules.get(module_name)
                if module is not None:
                    if Path(module.__file__).resolve() != path:
                        raise ValueError("changed export origin")
                    classes.update(_attest_classes(path, module, source))
            model = _member(host, "_model")
            if (type(model) not in classes or type(host) not in classes
                    or type(model).__getattribute__ is not object.__getattribute__
                    or type(host).__getattribute__ is not object.__getattribute__):
                raise ValueError("changed report owner")
            base = vars(model)[self.metadata["space"]]
            roots = _member(base, "_mx_roots")
            spaces = _member(base, "_mx_spaces")
            if (type(base) is not type(host) or _member(base, "_parent") is not model
                    or type(roots) is not list or roots or type(spaces) is not dict or spaces):
                raise ValueError("changed report base")
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            raise self.fail("report_export_changed") from exc

        from pandas.core.frame import DataFrame
        from pandas.core.indexes.base import Index

        pd = _follow(base, self.metadata["pandas_ref"])
        if (pd is not sys.modules.get("pandas") or vars(pd).get("DataFrame") is not DataFrame
                or vars(pd).get("Index") is not Index):
            raise self.fail("report_pandas_changed")
        return model, base, classes, pd

    def _cold(self, space):
        for name in self.metadata["cold_dicts"]:
            cache = _member(space, name)
            if type(cache) is not dict or cache:
                raise self.fail("warm_report_host")
        if any(_member(space, name) is not False for name in self.metadata["cold_flags"]):
            raise self.fail("warm_report_host")

    def _owner(self, host, path, model, base, classes):
        owner = _follow(host, path)
        if path:
            if type(owner) not in classes:
                raise self.fail("report_reference_changed")
            name = _member(owner, "_name")
            if (owner is not _follow(base, path)
                    or type(owner).__getattribute__ is not object.__getattribute__
                    or _member(owner, "_model") is not model or type(name) is not str
                    or vars(model).get(name) is not owner):
                raise self.fail("report_reference_changed")
        return owner

    def _inputs(self, host, model, base, classes, pd):
        roots = _member(host, "_mx_roots")
        key = _member(host, self.metadata["parameter"])
        registry = _member(base, "_mx_itemspaces")
        if (type(roots) is not list or len(roots) != 1 or roots[0] is not host
                or _member(host, "_parent") is not base or type(key) is not int or key < 0
                or type(registry) is not dict or any(type(item) is not int for item in registry)
                or registry.get(key) is not host):
            raise self.fail("report_item_host")
        self._cold(host)
        return self._bindings(host, model, base, classes, pd)

    def _bindings(self, host, model, base, classes, pd):
        if _follow(host, self.metadata["pandas_ref"]) is not pd:
            raise self.fail("report_pandas_changed")
        for path, dtype, expected in self.metadata["refs"]:
            val = _follow(host, path)
            if type(val) is not _TYPES[dtype] or val != expected:
                raise self.fail("report_reference_changed")
        for path in self.metadata["thunks"]:
            self._owner(host, path[:-1], model, base, classes)
        self._owner(host, self.metadata["row_table"][:-1], model, base, classes)
        return tuple(bind_input(_follow(host, path), "scalar", dtype, (), self.metadata["target"], None)
                     for path, dtype in self.metadata["inputs"])

    def _kernel(self):
        name = self.metadata["module"]
        directory = self.path.parent / (self.path.name + "_loops")
        for suffix in EXTENSION_SUFFIXES:
            file = directory / (name + suffix)
            if file.is_file():
                spec = spec_from_file_location(name, file)
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
                if module._mx_table_id != self.metadata["build_id"]:
                    raise self.fail("report_binary_identity")
                return module.run_rows
        raise self.fail("report_binary_missing")

    def bind(self, host):
        authorized = self._authorize(host)
        values = self._inputs(host, *authorized)
        return host, values, self._kernel(), authorized[-1]

    def _frame(self, pd, length, columns, *, total=False):
        index = (pd.RangeIndex(length, name=self.metadata["index_name"]) if total
                 else pd.Index(list(range(length)), name=self.metadata["index_name"]))
        values = columns if total or length else [[] for _ in columns]
        return pd.DataFrame(dict(zip(self.metadata["labels"], values)), index=index)

    def run(self, bound):
        host, inputs, run_rows, pd = bound
        length, columns = run_rows(host, inputs)
        return self._frame(pd, length, columns)

    def totals(self, host, count):
        if type(count) is not int or count < 0:
            raise self.fail("report_book_count")
        model, base, classes, pd = self._authorize(host)
        if host is not base:
            raise self.fail("report_base_host")
        self._cold(base)
        registry = _member(base, "_mx_itemspaces")
        if type(registry) is not dict or registry:
            raise self.fail("warm_report_factory")
        self._bindings(base, model, base, classes, pd)
        run_rows = self._kernel()
        path = self.metadata["row_table"]
        owner = self._owner(base, path[:-1], model, base, classes)
        table = getattr(owner, path[-1])()
        if type(table) is not pd.DataFrame or len(table) != count:
            raise self.fail("report_book_count")

        import numpy as np

        rates = np.zeros((self.metadata["max_rows"], len(self.metadata["labels"])))
        compensation = np.zeros_like(rates)
        end = 0
        for key in range(count):
            item = base(key)
            try:
                n, columns = run_rows(item, self._inputs(item, model, base, classes, pd))
                end = max(end, n)
                values = np.column_stack(columns) - compensation[:n]
                updated = rates[:n] + values
                compensation[:n] = (updated - rates[:n]) - values
                rates[:n] = updated
            finally:
                del base[key]
        return self._frame(pd, end, rates[:end].T, total=True)


def find_table(host, targets):
    cls = type(host)
    if type(cls) is not type or len(targets) != 1:
        return None
    module = sys.modules.get(cls.__module__)
    if module is None or vars(module).get(cls.__name__) is not cls:
        return None
    spec = vars(module).get("__spec__")
    if spec is None or not isinstance(spec.loader, SourceFileLoader) or not cls.__module__.endswith("._mx_classes"):
        return None
    path = Path(spec.origin).resolve().parent
    manifest = path.parent / (path.name + "_loops") / "report.json"
    if not manifest.is_file():
        return None
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata["cls"] != cls.__name__ or metadata["target"].rsplit(".", 1)[-1] != targets[0]:
        return None
    return _TableEntry(cls.__module__.rsplit(".", 1)[0], path, metadata)
