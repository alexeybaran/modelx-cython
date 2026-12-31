"""Build a named-report manifest and bind the installed native report library."""

from collections.abc import Mapping
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import threading


_BOOK_MAGIC = b"MXRBK1\0\0"
_KEYS = {
    "monthly_sum": (("month", "month", "MXR_U64"),),
    "policy_sum": (("input_position", "ordinal", "MXR_U64"), ("point_id", "id", "MXR_I64")),
}


def _literal(value):
    if type(value) is not str or not value or any(ord(char) < 32 for char in value):
        raise ValueError("expected nonempty text without control characters")
    return json.dumps(value, ensure_ascii=False)


def _is_digest(value):
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def emit_config(manifest, reports, *, source_id, build_id, max_months,
                scenario_id="base", passthrough=()):
    """Return results_config.inc and the compatible hex book schema.

    The ordered report mapping declares a reduction plus output columns. Each
    column maps its report name to (projection or passthrough name, unit).
    """
    computed = tuple(manifest["outputs"])
    prebound = tuple(passthrough)
    outputs = computed + prebound
    slots = {name: index for index, name in enumerate(outputs)}
    if not 1 <= len(computed) <= 64 or len(slots) != len(outputs) or not 1 <= len(reports) <= 64:
        raise ValueError("invalid prepared outputs or report count")
    if type(max_months) is not int or not 0 <= max_months < 2**32:
        raise ValueError("invalid horizon limit")
    inputs = manifest["inputs"]
    binding = manifest["binding_identity"]
    if not _is_digest(binding):
        raise ValueError("invalid semantic binding identity")
    if any(item["axis"] not in (None, "t") for item in inputs):
        raise ValueError("unsupported projection input axis")
    monthly = sum(item["axis"] == "t" for item in inputs)
    packed = {"version": 1, "binding": binding, "inputs": inputs,
              "max_months": max_months, "passthrough": prebound}
    schema = hashlib.sha256(json.dumps(packed, sort_keys=True, allow_nan=False).encode()).hexdigest()
    lines = [
        f"constexpr char book_schema[] = {_literal(schema)};",
        f"constexpr char source_id[] = {_literal(source_id)};",
        f"constexpr char build_id[] = {_literal(build_id)};",
        f"constexpr char scenario_id[] = {_literal(scenario_id)};",
        f"constexpr uint32_t max_months = {max_months};",
        f"constexpr uint32_t scalar_inputs = {len(inputs) - monthly};",
        f"constexpr uint32_t monthly_inputs = {monthly};",
        f"constexpr uint32_t computed_outputs = {len(computed)};",
        f"constexpr uint32_t prebound_outputs = {len(prebound)};",
    ]
    declarations = []
    for index, (name, spec) in enumerate(reports.items()):
        reduction = spec["reduction"]
        keys = _KEYS.get(reduction)
        columns = spec["columns"]
        if keys is None or not columns or set(columns).intersection(key[0] for key in keys):
            raise ValueError("invalid report reduction or columns")
        fields = [(field, unit, code, 1) for field, unit, code in keys]
        ordinals = []
        for column, (output, unit) in columns.items():
            if output not in slots:
                raise ValueError(f"undeclared projection output {output!r}")
            fields.append((column, unit, "MXR_F64", 0))
            ordinals.append(str(slots[output]))
        lines.append(f"constexpr mxr_field_v1 fields_{index}[] = {{")
        lines.extend(f"    {{{_literal(field)}, {_literal(unit)}, {code}, {is_key}}},"
                     for field, unit, code, is_key in fields)
        lines.append("};")
        lines.append(f"constexpr uint32_t outputs_{index}[] = {{{', '.join(ordinals)}}};")
        declarations.append(f"    {{{{{_literal(name)}, fields_{index}, {len(fields)}, 1}}, "
                            f"reduction::{reduction}, outputs_{index}}},")
    return "\n".join([*lines, "constexpr report reports[] = {", *declarations, "};", ""]), schema


def write_book(path, schema, rows):
    """Write (point_id, months, tau, inputs, month-major passthrough) rows in order."""
    if not _is_digest(schema):
        raise ValueError("invalid book schema")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_BOOK_MAGIC + schema.encode("ascii"))
            count_at = stream.tell()
            stream.write(struct.pack("<Q", 0))
            count = 0
            for point_id, months, tau, values, passthrough in rows:
                if type(point_id) is not int or type(months) is not int:
                    raise ValueError("expected integer policy key and horizon")
                stream.write(struct.pack("<qIIQ", point_id, months, len(tau), len(values)))
                for sequence in (tau, values, passthrough):
                    stream.write(struct.pack(f"<{len(sequence)}d", *sequence))
                count += 1
            stream.seek(count_at)
            stream.write(struct.pack("<Q", count))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


class _Field(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("unit", ct.c_char_p),
                ("type", ct.c_uint32), ("is_key", ct.c_uint32)]


class _Schema(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("fields", ct.POINTER(_Field)),
                ("field_count", ct.c_uint32), ("schema_version", ct.c_uint32)]


class _View(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("length", ct.c_uint64),
                ("stride_bytes", ct.c_uint64), ("type", ct.c_uint32), ("reserved", ct.c_uint32)]


class _Identity(ct.Structure):
    _fields_ = [(name, ct.c_char_p) for name in ("source", "build", "book", "scenario")]
    _fields_ += [("request_mask", ct.c_uint64)]


_TYPES = {1: "d", 2: "q", 3: "Q"}


def _api(path):
    library = ct.CDLL(str(Path(path).resolve(strict=True)))
    pointer, text, count = ct.c_void_p, ct.c_char_p, ct.c_uint32
    schema = ct.POINTER(_Schema)
    signatures = {
        "report_count": (count,),
        "describe": (ct.c_int32, count, ct.POINTER(schema)),
        "open": (ct.c_int32, text, ct.POINTER(pointer)),
        "rebind": (ct.c_int32, pointer, text),
        "close": (None, pointer),
        "run": (ct.c_int32, pointer, ct.POINTER(text), count, ct.POINTER(pointer)),
        "release": (None, pointer),
        "column": (ct.c_int32, pointer, text, text, ct.POINTER(_View)),
        "get_identity": (ct.c_int32, pointer, ct.POINTER(_Identity)),
    }
    for name, (restype, *args) in signatures.items():
        fn = getattr(library, f"mxr_{name}_v1")
        fn.argtypes = args
        fn.restype = restype
    return library


def _check(status, operation):
    if status == 1:
        raise ValueError(f"{operation} rejected by prepared report contract")
    if status:
        raise RuntimeError(f"{operation} failed in native report library ({status})")


def _book_path(path):
    encoded = str(Path(path).resolve()).encode("utf-8")
    if b"\0" in encoded:
        raise ValueError("book path contains a null character")
    return encoded


class _Owner:
    def __init__(self, library):
        self.library = library
        self.handle = ct.c_void_p()

    def __del__(self):
        if self.handle:
            self.library.mxr_release_v1(self.handle)


class Table(Mapping):
    def __init__(self, owner, name, fields, version):
        self._owner = owner
        self._name = name
        self._fields = fields
        self.schema_version = version

    @property
    def schema(self):
        """Map each field name to (memoryview format, unit, is_key)."""
        return dict(self._fields)

    def __iter__(self):
        return iter(self._fields)

    def __len__(self):
        return len(self._fields)

    def __getitem__(self, field):
        expected_format, _, _ = self._fields[field]
        view = _View()
        _check(self._owner.library.mxr_column_v1(self._owner.handle, self._name.encode("utf-8"),
                                                 field.encode("utf-8"), ct.byref(view)), "column")
        if _TYPES.get(view.type) != expected_format or view.stride_bytes != 8 or view.reserved:
            raise RuntimeError("invalid prepared column layout")
        buffer_type = ct.c_ubyte * (view.length * view.stride_bytes)
        buffer = buffer_type.from_address(view.data) if view.length else buffer_type()
        buffer.owner = self._owner
        return memoryview(buffer).cast("B").cast(expected_format).toreadonly()


class Result(Mapping):
    def __init__(self, owner, schemas, names):
        self._owner = owner
        self._tables = {name: Table(owner, name, *schemas[name]) for name in names}

    def __iter__(self):
        return iter(self._tables)

    def __len__(self):
        return len(self._tables)

    def __getitem__(self, name):
        return self._tables[name]

    @property
    def identity(self):
        info = _Identity()
        _check(self._owner.library.mxr_get_identity_v1(self._owner.handle, ct.byref(info)), "identity")
        identity = {name: getattr(info, name).decode("utf-8")
                    for name in ("source", "build", "book", "scenario")}
        identity["request_mask"] = info.request_mask
        return identity


class Model:
    def __init__(self, library, book):
        self._library = library
        self._handle = ct.c_void_p()
        self._lock = threading.Lock()
        self._schemas = {}
        for index in range(library.mxr_report_count_v1()):
            descriptor = ct.POINTER(_Schema)()
            _check(library.mxr_describe_v1(index, ct.byref(descriptor)), "schema")
            schema = descriptor.contents
            fields = {field.name.decode("utf-8"): (_TYPES[field.type], field.unit.decode("utf-8"),
                                                   bool(field.is_key))
                      for field in schema.fields[:schema.field_count]}
            self._schemas[schema.name.decode("utf-8")] = fields, schema.schema_version
        _check(library.mxr_open_v1(_book_path(book), ct.byref(self._handle)), "open")

    @property
    def reports(self):
        return tuple(self._schemas)

    def run(self, names):
        if isinstance(names, (str, bytes)):
            raise ValueError("expected a sequence of report names")
        names = tuple(names)
        if any(type(name) is not str or name not in self._schemas for name in names):
            raise ValueError("unknown prepared report")
        request = (ct.c_char_p * len(names))(*(name.encode("utf-8") for name in names))
        owner = _Owner(self._library)
        with self._lock:
            status = self._library.mxr_run_v1(self._handle, request, len(request), ct.byref(owner.handle))
        _check(status, "run")
        return Result(owner, self._schemas, names)

    def rebind(self, book):
        with self._lock:
            try:
                path = _book_path(book)
            except (OSError, RuntimeError, TypeError, ValueError):
                self._library.mxr_rebind_v1(self._handle, None)
                raise
            _check(self._library.mxr_rebind_v1(self._handle, path), "rebind")

    def close(self):
        with self._lock:
            if self._handle:
                self._library.mxr_close_v1(self._handle)
                self._handle = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


def open_model(library, book):
    """Load a prepared report library and bind a compatible book with no build step."""
    return Model(_api(library), book)
