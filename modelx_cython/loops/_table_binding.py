"""Attest and bind native sidecars for canonical Python exports."""

import ast
import builtins
from dataclasses import dataclass
from dis import get_instructions
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader, ModuleSpec, SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from threading import RLock
from types import CodeType, FunctionType, GetSetDescriptorType, MappingProxyType, MemberDescriptorType, ModuleType

from ._binding import bind_input, check_host
from ._ir import Unsupported


_TYPES = {"bool": bool, "i64": int, "f64": float, "str": str}
_REFERENCE_TYPES = {cls.__name__: cls for cls in (*_TYPES.values(), type(None))}
_TABLE_MODULE = "_mx_table"
_FIELDS = frozenset("""target cls space parameter index_name max_rows pandas_ref labels row_table
    inputs refs thunks sources cold_dicts cold_flags owner_refs module build_id""".split())
_METHOD_KINDS = {"staticmethod": staticmethod, "classmethod": classmethod, "property": property}
_BUILTINS = {name: vars(builtins)[name] for name in (
    "abs", "all", "bool", "dict", "float", "int", "len", "list", "max", "min",
    "range", "sum", "tuple", "type", "ValueError", "zip",
)}
_native_images = {}
_native_lock = RLock()


def _freeze_metadata(value):
    if type(value) is dict:
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(_freeze_metadata(item) for item in value)
    return value


def _member(owner, name):
    cls = type(owner)
    if type(cls) is type:
        for parent in cls.__mro__:
            if name in vars(parent):
                slot = vars(parent)[name]
                if type(slot) is MemberDescriptorType and slot.__name__ == name and slot.__objclass__ is parent:
                    return slot.__get__(owner, cls)
                break
    raise AttributeError(name)


def _follow(owner, path):
    for name in path:
        owner = _member(owner, name)
    return owner


def _literal_match(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(actual) == len(expected) and all(_literal_match(a, b) for a, b in zip(actual, expected))
    return type(expected) in _REFERENCE_TYPES.values() and actual == expected


def _safe_constants(values):
    for value in values:
        if type(value) is CodeType:
            if not _safe_constants(value.co_consts):
                return False
        elif type(value) in (tuple, frozenset):
            if not _safe_constants(value):
                return False
        elif type(value) is slice:
            if not _safe_constants((value.start, value.stop, value.step)):
                return False
        elif type(value) not in (*_REFERENCE_TYPES.values(), bytes, complex, type(Ellipsis)):
            return False
    return True


def _class_layout(cls, declared, base, code, namespace, path):
    actual = vars(cls)
    if any(type(name) is not str for name in actual):
        raise ValueError("unsupported export class attribute name")
    expected = {"__module__": namespace["__name__"], "__doc__": ast.get_docstring(declared, clean=False)}
    functions, annotations, slots = {}, set(), ()
    explicit_slots = False
    for node in declared.body:
        if isinstance(node, ast.FunctionDef):
            if declared.name.startswith("_c_") and node.name in ("__new__", "__getattribute__", "__getattr__", "__setattr__"):
                raise ValueError("unsupported export class method")
            functions[node.name] = node
        elif isinstance(node, ast.AnnAssign) and node.simple and node.value is None:
            annotations.add(node.target.id)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "__slots__":
                slots = ast.literal_eval(node.value)
                if (type(slots) is not tuple or len(set(slots)) != len(slots)
                        or any(type(slot) is not str or slot.startswith("__") for slot in slots)):
                    raise ValueError("unsupported export slots")
                explicit_slots = True
                expected[name] = slots
            elif (name == "path" and declared.name == "BaseModel" and path.name == "_mx_sys.py"
                  and ast.dump(node.value) == ast.dump(ast.parse("pathlib.Path(__file__).parent", mode="eval").body)):
                if type(actual.get(name)) is not type(path) or actual[name] != path.parent:
                    raise ValueError("changed export path")
            else:
                raise ValueError("unsupported export class attribute")
        elif not (isinstance(node, ast.Pass) or (isinstance(node, ast.Expr)
                  and isinstance(node.value, ast.Constant) and type(node.value.value) is str)):
            raise ValueError("unsupported export class declaration")

    descriptors = dict.fromkeys(slots, MemberDescriptorType)
    if not explicit_slots:
        if base.__dictoffset__ == 0:
            descriptors["__dict__"] = GetSetDescriptorType
        if base.__weakrefoffset__ == 0:
            descriptors["__weakref__"] = GetSetDescriptorType
    for name, kind in descriptors.items():
        slot = actual.get(name)
        if type(slot) is not kind or slot.__name__ != name or slot.__objclass__ is not cls:
            raise ValueError("changed export slot")

    # CPython emits these names in class code. Do not fetch annotations or
    # evaluate their deferred functions.
    previous = None
    for instruction in get_instructions(code):
        if instruction.opname == "STORE_NAME" and instruction.argval in ("__firstlineno__", "__static_attributes__"):
            expected[instruction.argval] = previous.argval
        previous = instruction
    methods = {fn.co_name: fn for fn in code.co_consts if type(fn) is CodeType}
    annotations_present = set()
    if annotations:
        if "__annotate__" in methods:
            annotate = actual.get("__annotate_func__")
            if (type(annotate) is not FunctionType or annotate.__globals__ is not namespace
                    or not _safe_constants(annotate.__code__.co_consts)
                    or annotate.__code__ != methods["__annotate__"]):
                raise ValueError("changed export annotation function")
            annotations_present.add("__annotate_func__")
        if "__annotate__" not in methods or "__annotations__" in actual:
            mapping = actual.get("__annotations__")
            if type(mapping) is not dict or any(type(key) is not str for key in mapping) or mapping.keys() != annotations:
                raise ValueError("changed export annotations")
            annotations_present.add("__annotations__")

    names = expected.keys() | descriptors.keys() | functions.keys() | annotations_present
    if declared.name == "BaseModel" and path.name == "_mx_sys.py":
        names.add("path")
    if actual.keys() != names or any(not _literal_match(actual[name], value) for name, value in expected.items()):
        raise ValueError("changed export class shape")
    return functions, methods


def _attest_classes(path, module, source, runtime):
    code = compile(source, str(path), "exec", dont_inherit=True)
    classes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
    verified = {}
    namespace = vars(module)
    if any(type(name) is not str for name in namespace):
        raise ValueError("unsupported export global name")
    available = namespace.get("__builtins__", {})
    if type(available) is ModuleType:
        available = vars(available)
    if type(available) is not dict or any(namespace.get(name, available.get(name)) is not obj for name, obj in _BUILTINS.items()):
        raise ValueError("changed built-in binding")
    for body in code.co_consts:
        if type(body) is not CodeType or body.co_name not in classes:
            continue
        declared = classes[body.co_name]
        cls = namespace.get(declared.name)
        if type(cls) is not type or cls.__name__ != declared.name or cls.__qualname__ != declared.name:
            raise ValueError("changed export class")
        if declared.decorator_list or declared.keywords or len(declared.bases) > 1:
            raise ValueError("unsupported export inheritance")
        base = object
        if declared.bases:
            parent, = declared.bases
            if isinstance(parent, ast.Name) and parent.id in classes:
                base = namespace.get(parent.id)
            elif (isinstance(parent, ast.Attribute) and isinstance(parent.value, ast.Name)
                    and parent.value.id == "_mx_sys" and namespace.get("_mx_sys") is runtime):
                base = vars(runtime).get(parent.attr)
            else:
                raise ValueError("unsupported export base class")
        if type(base) is not type or len(cls.__bases__) != 1 or cls.__bases__[0] is not base:
            raise ValueError("changed export ancestry")
        functions, methods = _class_layout(cls, declared, base, body, namespace, path)
        for node in functions.values():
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
                if member.fset is not None or member.fdel is not None:
                    raise ValueError("changed export property")
                member = member.fget
            if (type(member) is not FunctionType or not _safe_constants(member.__code__.co_consts)
                    or member.__code__ != methods.get(node.name)
                    or member.__globals__ is not namespace or member.__kwdefaults__ is not None):
                raise ValueError("changed export method")
            defaults = tuple(ast.literal_eval(value) for value in node.args.defaults)
            actual = () if member.__defaults__ is None else member.__defaults__
            if not _literal_match(actual, defaults):
                raise ValueError("changed export defaults")
            closure = member.__closure__ or ()
            if closure and (member.__code__.co_freevars != ("__class__",)
                            or len(closure) != 1 or closure[0].cell_contents is not cls):
                raise ValueError("changed export closure")
        initializer = functions.get("__init__")
        fields = set()
        if initializer is not None:
            for node in initializer.body:
                if isinstance(node, ast.Assign):
                    fields.update(target.attr for target in node.targets if isinstance(target, ast.Attribute)
                                  and isinstance(target.value, ast.Name) and target.value.id == "_self")
        verified[cls] = base, fields
    return verified


def _attest_mros(classes):
    for cls in classes:
        actual = cls.__mro__
        for owner in actual[:-1]:
            if owner is not cls or owner not in classes:
                raise ValueError("unsupported export ancestor")
            cls = classes[owner][0]
        if cls is not object or actual[-1] is not object:
            raise ValueError("changed export MRO")


@dataclass(frozen=True)
class _TableEntry:
    package: str
    path: Path
    metadata: dict
    manifest_path: Path
    manifest_digest: str
    binary_path: Path
    binary_digest: str
    run_rows: object

    def fail(self, reason):
        return Unsupported(reason, self.metadata["target"])

    def _check_artifacts(self):
        try:
            manifest = self.manifest_path.read_bytes()
        except OSError as exc:
            raise self.fail("report_manifest_missing") from exc
        if sha256(manifest).hexdigest() != self.manifest_digest:
            raise self.fail("report_manifest_identity")
        try:
            binary = self.binary_path.read_bytes()
        except OSError as exc:
            raise self.fail("report_binary_missing") from exc
        if sha256(binary).hexdigest() != self.binary_digest:
            raise self.fail("report_binary_identity")

    def _authorize(self, host):
        self._check_artifacts()
        check_host(self.metadata["target"], None)
        classes = {}
        runtime = sys.modules.get(self.package + "._mx_sys")
        try:
            for name, digest in self.metadata["sources"].items():
                path = self.path / name
                if path.resolve() != path or self.path not in path.parents:
                    raise ValueError("unexpected export source location")
                source = path.read_bytes()
                if sha256(source).hexdigest() != digest:
                    raise ValueError("changed export source")
                module_name = self.package + "." + name[:-3].replace("/", ".")
                if module_name.endswith(".__init__"):
                    module_name = module_name[:-9]
                module = sys.modules.get(module_name)
                if module is not None:
                    origin = vars(module).get("__file__") if type(module) is ModuleType else None
                    if type(origin) is not str or Path(origin).resolve() != path:
                        raise ValueError("changed export origin")
                    classes.update(_attest_classes(path, module, source, runtime))
            _attest_mros(classes)
            if type(host) not in classes:
                raise ValueError("unknown report host")
            model = _member(host, "_model")
            if (type(type(model)) is not type or type(model) not in classes
                    or classes[type(model)][0] is not vars(runtime)["BaseModel"]):
                raise ValueError("changed report owner")
            record = object.__getattribute__(model, "__dict__")
            fields = classes[type(model)][1]
            if (type(record) is not dict or any(type(key) is not str for key in record)
                    or record.keys() - {"path"} != fields or type(record.get("path", self.path)) is not type(self.path)
                    or record["_model"] is not model or record["_parent"] is not None):
                raise ValueError("changed report instance")
            base = record[self.metadata["space"]]
            roots = _member(base, "_mx_roots")
            spaces = _member(base, "_mx_spaces")
            if (type(base) is not type(host) or _member(base, "_parent") is not model
                    or type(roots) is not list or roots or type(spaces) is not dict or spaces):
                raise ValueError("changed report base")
            self._verify_spaces(model, classes)
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            raise self.fail("report_export_changed") from exc

        from pandas.core.frame import DataFrame
        from pandas.core.indexes.base import Index

        pd = _follow(base, self.metadata["pandas_ref"])
        if (pd is not sys.modules.get("pandas") or vars(pd).get("DataFrame") is not DataFrame
                or vars(pd).get("Index") is not Index):
            raise self.fail("report_pandas_changed")
        return model, base, classes, pd

    def _verify_spaces(self, model, classes):
        children = vars(model)["_mx_spaces"]
        if type(children) is not dict or any(type(name) is not str for name in children):
            raise self.fail("report_owner_changed")
        runtime = vars(sys.modules[self.package + "._mx_sys"])
        for name, references in self.metadata["owner_refs"].items():
            owner = vars(model)[name]
            cls = type(owner)
            if (type(cls) is not type or cls not in classes or cls.__name__ != "_c_" + name
                    or children.get(name) is not owner or _member(owner, "_parent") is not model
                    or _member(owner, "_model") is not model
                    or classes[cls][0] is not runtime["BaseSpace"]):
                raise self.fail("report_owner_changed")
            spaces = _member(owner, "_mx_spaces")
            if type(spaces) is not dict or spaces:
                raise self.fail("report_owner_changed")
            self._verify_refs(owner, references, model)

    def _verify_refs(self, owner, references, model):
        for name, (kind, expected) in references.items():
            try:
                value = _member(owner, name)
            except AttributeError as exc:
                raise self.fail("report_reference_changed") from exc
            if kind == "type":
                valid = type(value) is _REFERENCE_TYPES[expected]
            elif kind == "owner":
                valid = value is vars(model)[expected]
            else:
                valid = type(value) is ModuleType and value is sys.modules.get(expected)
            if not valid:
                raise self.fail("report_reference_changed")

    def _cold(self, space):
        caches = set()
        for name in self.metadata["cold_dicts"]:
            cache = _member(space, name)
            if type(cache) is not dict or cache or id(cache) in caches:
                raise self.fail("warm_report_host")
            caches.add(id(cache))
        if any(_member(space, name) is not False for name in self.metadata["cold_flags"]):
            raise self.fail("warm_report_host")

    def _owner(self, host, path, model, base, classes):
        owner = _follow(host, path)
        if path:
            if type(type(owner)) is not type or type(owner) not in classes:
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
        self._verify_refs(host, self.metadata["owner_refs"][self.metadata["space"]], model)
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

    def bind(self, host):
        authorized = self._authorize(host)
        values = self._inputs(host, *authorized)
        return host, values, authorized[-1]

    def _frame(self, pd, length, columns, *, total=False):
        index = pd.Index(list(range(length)), name=self.metadata["index_name"])
        values = columns if total or length else [[] for _ in columns]
        return pd.DataFrame(dict(zip(self.metadata["labels"], values)), index=index)

    def run(self, bound):
        host, inputs, pd = bound
        length, columns = self.run_rows(host, inputs)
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
                n, columns = self.run_rows(item, self._inputs(item, model, base, classes, pd))
                end = max(end, n)
                values = np.column_stack(columns) - compensation[:n]
                updated = rates[:n] + values
                compensation[:n] = (updated - rates[:n]) - values
                rates[:n] = updated
            finally:
                del base[key]
        return self._frame(pd, end, rates[:end].T, total=True)


def _load_native(path, fingerprint, target):
    # A loader may retain the first mapping after a file at this path changes.
    # The extension reports its initialization snapshot before we retain it.
    with _native_lock:
        try:
            digest = sha256(path.read_bytes()).hexdigest()
            if path in _native_images:
                original, contract, run_rows = _native_images[path]
                if digest != original:
                    raise ValueError("a different report image was loaded from this path")
            else:
                name = path.parent.name + "." + _TABLE_MODULE
                native = sys.modules.get(name)
                if native is not None:
                    namespace = vars(native) if type(native) is ModuleType else {}
                    spec = namespace.get("__spec__")
                    if (type(spec) is not ModuleSpec or type(spec.loader) is not ExtensionFileLoader
                            or type(spec.origin) is not str):
                        raise ValueError("unexpected report module origin")
                    if Path(spec.origin).resolve() != path:
                        native = None
                if native is None:
                    spec = spec_from_file_location(name, path)
                    native = module_from_spec(spec)
                    spec.loader.exec_module(native)
                contract, loaded = native._mx_table_contract()
                if (type(contract) is not str or type(loaded) is not str or loaded != digest
                        or sha256(path.read_bytes()).hexdigest() != digest):
                    raise ValueError("the loaded report image differs from the file")
                run_rows = native.run_rows
                _native_images[path] = digest, contract, run_rows
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            raise Unsupported("report_binary_identity", target) from exc
    if contract != fingerprint:
        raise Unsupported("report_manifest_identity", target)
    return digest, run_rows


def find_table(host, targets):
    cls = type(host)
    if type(cls) is not type or len(targets) != 1:
        return None
    namespace = vars(cls)
    if any(type(key) is not str for key in namespace):
        return None
    name = namespace.get("__module__")
    if type(name) is not str or not name.endswith("._mx_classes"):
        return None
    module = sys.modules.get(name)
    if type(module) is not ModuleType or vars(module).get(cls.__name__) is not cls:
        return None
    spec = vars(module).get("__spec__")
    if type(spec) is not ModuleSpec or type(spec.loader) is not SourceFileLoader or type(spec.origin) is not str:
        return None
    path = Path(spec.origin).resolve().parent
    directory = path.parent / (path.name + "_loops")
    manifest = directory / "report.json"
    binary = next((directory / (_TABLE_MODULE + suffix) for suffix in EXTENSION_SUFFIXES
                   if (directory / (_TABLE_MODULE + suffix)).is_file()), None)
    if not manifest.is_file() and binary is None:
        return None
    if binary is None:
        raise Unsupported("report_binary_missing", targets[0])
    try:
        payload = manifest.read_bytes()
    except OSError as exc:
        raise Unsupported("report_manifest_missing", targets[0]) from exc
    fingerprint = sha256(payload).hexdigest()
    if binary != binary.resolve():
        raise Unsupported("report_binary_identity", targets[0])
    binary_digest, run_rows = _load_native(binary, fingerprint, targets[0])
    metadata = json.loads(payload)
    if type(metadata) is not dict or metadata.keys() != _FIELDS or metadata["module"] != _TABLE_MODULE:
        raise Unsupported("report_manifest_schema", targets[0])
    if metadata["cls"] != cls.__name__ or metadata["target"].rsplit(".", 1)[-1] != targets[0]:
        return None
    return _TableEntry(name.rsplit(".", 1)[0], path, _freeze_metadata(metadata),
                       manifest, fingerprint, binary, binary_digest, run_rows)
