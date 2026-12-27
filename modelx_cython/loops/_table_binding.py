"""Attest and bind native sidecars for canonical Python exports."""

import ast
import builtins
from dataclasses import dataclass, field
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
_BOOK_ABI = 1
_FIELDS = frozenset("""target cls space parameter index_name max_rows pandas_ref labels row_table
    inputs refs thunks sources cold_dicts cold_flags owner_refs module build_id""".split())
_METHOD_KINDS = {"staticmethod": staticmethod, "classmethod": classmethod, "property": property}
_BUILTINS = {name: vars(builtins)[name] for name in (
    "abs", "all", "bool", "dict", "float", "int", "len", "list", "max", "min",
    "OverflowError", "range", "sum", "tuple", "type", "ValueError", "zip",
)}
_native_images = {}
_native_lock = RLock()
_ABSENT = object()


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
            slot = vars(parent).get(name, _ABSENT)
            if slot is not _ABSENT:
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


@dataclass
class _MethodShape:
    kind: type
    code: CodeType
    defaults: tuple
    verified_code: CodeType = None

    def verify(self, method, cls, namespace):
        if type(method) is not self.kind:
            raise ValueError("changed export descriptor")
        if self.kind in (staticmethod, classmethod):
            method = method.__func__
        elif self.kind is property:
            if method.fset is not None or method.fdel is not None:
                raise ValueError("changed export property")
            method = method.fget
        if (type(method) is not FunctionType or method.__globals__ is not namespace
                or method.__kwdefaults__ is not None):
            raise ValueError("changed export method")
        code = method.__code__
        if code is not self.verified_code:
            if not _safe_constants(code.co_consts) or code != self.code:
                raise ValueError("changed export method")
            self.verified_code = code
        defaults = () if method.__defaults__ is None else method.__defaults__
        if not _literal_match(defaults, self.defaults):
            raise ValueError("changed export defaults")
        closure = method.__closure__ or ()
        if closure and (code.co_freevars != ("__class__",)
                        or len(closure) != 1 or closure[0].cell_contents is not cls):
            raise ValueError("changed export closure")
        return method


@dataclass(frozen=True)
class _ClassShape:
    name: str
    base_path: tuple
    literals: dict
    slots: object
    annotations: frozenset
    annotate: object
    methods: dict
    fields: frozenset

    @classmethod
    def analyze(cls, node, code, path):
        if node.decorator_list or node.keywords or len(node.bases) > 1:
            raise ValueError("unsupported export inheritance")
        base_path = ()
        if node.bases:
            base, = node.bases
            if isinstance(base, ast.Name):
                base_path = (base.id,)
            elif (isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                  and base.value.id == "_mx_sys"):
                base_path = (base.value.id, base.attr)
            else:
                raise ValueError("unsupported export base class")

        literals = {"__doc__": ast.get_docstring(node, clean=False)}
        slots, methods, annotations, fields = None, {}, set(), set()
        bodies = {fn.co_name: fn for fn in code.co_consts if type(fn) is CodeType}
        for statement in node.body:
            if isinstance(statement, ast.FunctionDef):
                name = statement.name
                if node.name.startswith("_c_") and name in ("__new__", "__getattribute__", "__getattr__", "__setattr__"):
                    raise ValueError("unsupported export class method")
                kind = FunctionType
                if statement.decorator_list:
                    decorator, = statement.decorator_list
                    kind = _METHOD_KINDS.get(getattr(decorator, "id", None))
                    if kind is None:
                        raise ValueError("unsupported export descriptor")
                defaults = tuple(ast.literal_eval(value) for value in statement.args.defaults)
                methods[name] = _MethodShape(kind, bodies.get(name), defaults)
                if name == "__init__":
                    for assignment in statement.body:
                        if isinstance(assignment, ast.Assign):
                            fields.update(target.attr for target in assignment.targets if isinstance(target, ast.Attribute)
                                          and isinstance(target.value, ast.Name) and target.value.id == "_self")
            elif isinstance(statement, ast.AnnAssign) and statement.simple and statement.value is None:
                annotations.add(statement.target.id)
            elif isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                name = statement.targets[0].id
                if name == "__slots__":
                    slots = ast.literal_eval(statement.value)
                    if (type(slots) is not tuple or any(type(slot) is not str or slot.startswith("__") for slot in slots)
                            or len(set(slots)) != len(slots)):
                        raise ValueError("unsupported export slots")
                    literals[name] = slots
                elif not (name == "path" and node.name == "BaseModel" and path.name == "_mx_sys.py"
                          and ast.dump(statement.value) == ast.dump(ast.parse("pathlib.Path(__file__).parent", mode="eval").body)):
                    raise ValueError("unsupported export class attribute")
            elif not (isinstance(statement, ast.Pass) or (isinstance(statement, ast.Expr)
                      and isinstance(statement.value, ast.Constant) and type(statement.value.value) is str)):
                raise ValueError("unsupported export class declaration")

        # These values are emitted by CPython alongside the class members.
        previous = None
        for instruction in get_instructions(code):
            if instruction.opname == "STORE_NAME" and instruction.argval in ("__firstlineno__", "__static_attributes__"):
                literals[instruction.argval] = previous.argval
            previous = instruction
        return cls(node.name, base_path, literals, slots, frozenset(annotations),
                   bodies.get("__annotate__"), methods, frozenset(fields))

    def verify(self, cls, base, namespace, path, check_builtins):
        actual = vars(cls)
        if any(type(name) is not str for name in actual):
            raise ValueError("unsupported export class attribute name")
        descriptors = dict.fromkeys(self.slots or (), MemberDescriptorType)
        if self.slots is None:
            if base.__dictoffset__ == 0:
                descriptors["__dict__"] = GetSetDescriptorType
            if base.__weakrefoffset__ == 0:
                descriptors["__weakref__"] = GetSetDescriptorType
        for name, kind in descriptors.items():
            slot = actual.get(name)
            if type(slot) is not kind or slot.__name__ != name or slot.__objclass__ is not cls:
                raise ValueError("changed export slot")

        names = self.literals.keys() | descriptors.keys() | self.methods.keys() | {"__module__"}
        if self.name == "BaseModel" and path.name == "_mx_sys.py":
            names.add("path")
            if type(actual.get("path")) is not type(path) or actual["path"] != path.parent:
                raise ValueError("changed export path")
        if self.annotations:
            if self.annotate is not None:
                annotate = actual.get("__annotate_func__")
                if (type(annotate) is not FunctionType or annotate.__globals__ is not namespace
                        or not _safe_constants(annotate.__code__.co_consts) or annotate.__code__ != self.annotate):
                    raise ValueError("changed export annotation function")
                names.add("__annotate_func__")
            if self.annotate is None or "__annotations__" in actual:
                mapping = actual.get("__annotations__")
                if type(mapping) is not dict or any(type(key) is not str for key in mapping) or mapping.keys() != self.annotations:
                    raise ValueError("changed export annotations")
                names.add("__annotations__")
        if (actual.keys() != names or not _literal_match(actual["__module__"], namespace["__name__"])
                or any(not _literal_match(actual[name], value) for name, value in self.literals.items())):
            raise ValueError("changed export class shape")
        for name, method in self.methods.items():
            function = method.verify(actual[name], cls, namespace)
            check_builtins(getattr(function, "__builtins__", None))


def _analyze_source(path, source):
    code = compile(source, str(path), "exec", dont_inherit=True)
    classes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
    return {body.co_name: _ClassShape.analyze(classes[body.co_name], body, path) for body in code.co_consts
            if type(body) is CodeType and body.co_name in classes}


def _attest_classes(path, module, shapes, runtime):
    verified = {}
    namespace = vars(module)
    if any(type(name) is not str for name in namespace):
        raise ValueError("unsupported export global name")
    available = namespace.get("__builtins__", {})
    if type(available) is ModuleType:
        available = vars(available)
    checked_builtins = {}

    def check_builtins(mapping):
        if mapping is None or id(mapping) in checked_builtins:
            return
        if type(mapping) is not dict or any(namespace.get(name, mapping.get(name)) is not obj for name, obj in _BUILTINS.items()):
            raise ValueError("changed built-in binding")
        checked_builtins[id(mapping)] = mapping

    check_builtins(available)
    for name, shape in shapes.items():
        cls = namespace.get(name)
        if type(cls) is not type or cls.__name__ != name or cls.__qualname__ != name:
            raise ValueError("changed export class")
        base = object
        if len(shape.base_path) == 1 and shape.base_path[0] in shapes:
            base = namespace.get(shape.base_path[0])
        elif len(shape.base_path) == 2 and namespace.get("_mx_sys") is runtime:
            base = vars(runtime).get(shape.base_path[1])
        elif shape.base_path:
            raise ValueError("unsupported export base class")
        if type(base) is not type or len(cls.__bases__) != 1 or cls.__bases__[0] is not base:
            raise ValueError("changed export ancestry")
        shape.verify(cls, base, namespace, path, check_builtins)
        verified[cls] = base, shape.fields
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
    owner_paths: tuple
    source_shapes: dict = field(default_factory=dict, repr=False, compare=False)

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
                    if name not in self.source_shapes:
                        self.source_shapes[name] = _analyze_source(path, source)
                    classes.update(_attest_classes(path, module, self.source_shapes[name], runtime))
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
        for path in self.owner_paths:
            self._owner(host, path, model, base, classes)
        values = []
        for path, dtype in self.metadata["inputs"]:
            value = _follow(host, path)
            if dtype == "pyint":
                if type(value) is not int:
                    raise self.fail("input_scalar_type")
            else:
                value = bind_input(value, "scalar", dtype, (), self.metadata["target"], None)
            values.append(value)
        return tuple(values)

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
        inputs = self._bindings(base, model, base, classes, pd)
        path = self.metadata["row_table"]
        owner = self._owner(base, path[:-1], model, base, classes)
        table = getattr(owner, path[-1])()
        if type(table) is not pd.DataFrame or len(table) != count:
            raise self.fail("report_book_count")

        def validate(item):
            return self._inputs(item, model, base, classes, pd)

        end, rates = self.run_rows(base, inputs, count=count, validate=validate)
        return self._frame(pd, end, rates.T, total=True)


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
    if type(metadata) is not dict or metadata.keys() - {"book_abi"} != _FIELDS or metadata["module"] != _TABLE_MODULE:
        raise Unsupported("report_manifest_schema", targets[0])
    if metadata["cls"] != cls.__name__ or metadata["target"].rsplit(".", 1)[-1] != targets[0]:
        return None
    abi = metadata.get("book_abi")
    if type(abi) is not int or abi != _BOOK_ABI:
        raise Unsupported("report_book_abi", targets[0])
    metadata = _freeze_metadata(metadata)
    owner_paths = tuple(dict.fromkeys(path[:-1] for path in (*metadata["thunks"], metadata["row_table"])))
    return _TableEntry(name.rsplit(".", 1)[0], path, metadata, manifest, fingerprint,
                       binary, binary_digest, run_rows, owner_paths)
