"""Emit standalone Python and Cython from the checked numeric slice plan."""

import ast
from inspect import getsource
from math import prod
from pathlib import Path
import subprocess
import sys
from sysconfig import get_config_var
from textwrap import indent

from .numeric import _Emitter
from .program import scalar


_C_TYPE = {"bool": "bint", "int": "long long", "float": "double"}
_SCALAR_SOURCE = getsource(scalar)


class _RowReads(ast.NodeTransformer):
    def __init__(self, occurrences, slots, locals_):
        self.occurrences, self.slots, self.locals = occurrences, slots, locals_

    def attribute(self, name):
        return ast.Attribute(ast.Name("self", ast.Load()), name, ast.Load())

    def visit_Name(self, node):
        return ast.Name(self.locals[node.id], node.ctx)

    def visit_Call(self, node):
        args = [self.visit(arg) for arg in node.args]
        read = self.occurrences.get(node.func.id)
        if read is None:
            return ast.Call(node.func, args, [])
        target = read["producer"]
        if read["kind"] == "ref":
            return self.attribute(target)
        if read["kind"] == "input":
            metadata = [ast.Constant(value) for value in (read["id"], target, read["type"])]
            axes = ast.Tuple([ast.Constant(name) for name in read["axes"]], ast.Load())
            return ast.Call(self.attribute("_external"),
                            [*metadata, ast.Tuple(args, ast.Load()), axes], [])
        prefix = "_get_" if target in self.slots else "_"
        return ast.Call(self.attribute(prefix + target), args, [])


def _row_class(cells, emitter, refs, axes, slots, cython, program_identity):
    native, method = ("cdef class", "cdef object") if cython else ("class", "def")
    code = ["cdef list _values", "cdef dict _keys, _raw_inputs",
            "cdef object _input_reader"] if cython else []
    if cython:
        code += [f"cdef {_C_TYPE[kind]} {name}" for name, kind in refs.items()]
    init = [f"if row.get('program_identity') != {program_identity!r}:",
            '    raise ValueError("row program identity mismatch")',
            f"self._values = [None] * {len(slots)}",
            "self._keys = dict(row['keys'])",
            "self._raw_inputs = dict(row['values'])",
            "self._input_reader = row.get('read_input')"]
    for name, kind in refs.items():
        init.append(f"self.{name} = scalar(self._raw_inputs[{name!r}], {kind!r}, {name!r})")
    code.append("def __init__(self, row):\n" + indent("\n".join(init), "    "))
    shapes = {}
    for cell in cells:
        for read in cell["occurrences"]:
            if read["kind"] == "input":
                shapes.setdefault(read["producer"], set()).add(tuple(read["axes"]))
    ambiguous = tuple(producer for producer, keys in shapes.items() if len(keys) > 1)
    code.append(f"""{method} _external(self, occurrence, producer, kind, keys, axes):
    if self._input_reader is not None:
        return scalar(self._input_reader(occurrence, *keys), kind, producer)
    if producer in {ambiguous!r}:
        raise ValueError("raw input has inconsistent key shapes")
    for key, axis in zip(keys, axes, strict=True):
        if axis not in self._keys or key != self._keys[axis]:
            raise ValueError("raw input key differs from its bound coordinate")
    return scalar(self._raw_inputs[producer], kind, producer)""")
    bodies = []
    for cell in cells:
        symbol, params, kind = cell["symbol"], cell["params"], cell["type"]
        locals_ = {name: f"cell_var_{name}" for name in (*cell["locals"], *(p["name"] for p in params))}
        rewrite = _RowReads(emitter.occurrences, slots, locals_)
        body = ast.unparse(rewrite.visit(emitter.trees[symbol]))
        args = [locals_[item["name"]] for item in params]
        prefix = "def"
        if cython:
            prefix = f"cdef {_C_TYPE[kind]}"
            args = [f"{_C_TYPE[item['type']]} {arg}" for item, arg in zip(params, args, strict=True)]
            declarations = [f"cdef {_C_TYPE[t]} {locals_[name]}" for name, t in cell["locals"].items()]
            body = "\n".join([*declarations, body])
        code.append(f"{prefix} _{symbol}({', '.join(['self', *args])}):\n" + indent(body, "    "))
        if symbol in slots:
            keys = ", ".join(f"self._keys[{item['axis']!r}]" for item in params)
            bodies.append(f"index == {slots[symbol]}:\n"
                          f"    value = scalar(self._{symbol}({keys}), {kind!r}, {symbol!r})")
            signature = "self"
            check = ""
            if params:
                axis = params[0]["axis"]
                signature += ", key"
                check = (f"    if scalar(key, {axes[axis]!r}, {axis!r}) != self._keys[{axis!r}]:\n"
                         '        raise ValueError("generated Cell key differs from its bound coordinate")\n')
            code.append(f"{prefix} _get_{symbol}({signature}):\n{check}"
                        f"    return self._read({slots[symbol]})")
    code.append(f"{method} _read(self, index):\n"
                "    value = self._values[index]\n"
                "    if value is None:\n        return self._publish(index)\n    return value")
    dispatch = "if " + "\nelif ".join(bodies) + '\nelse:\n    raise IndexError(index)'
    code.append(f"{method} _publish(self, index):\n" + indent(dispatch
                + "\nself._values[index] = value\nreturn value", "    "))
    return native + " _Row:\n" + indent("\n\n".join(code), "    ")


def _report_source(indexes, cython):
    annotation = "    cdef _Row row\n" if cython else ""
    return (f"def report(name, rows):\n{annotation}    selected = {indexes!r}[name]\n"
            "    ordered = []\n    for item in rows:\n"
            "        _slot(item['keys'])\n        row = _Row(item)\n"
            "        ordered.append(tuple([row._read(i) for i in selected]))\n    return tuple(ordered)")


def _dense_source(size, indexes, cython):
    annotation = "        cdef _Row row\n" if cython else ""
    return f"""class _Dense:
    def __init__(self, rows):
        self._coordinates = [None] * {size}
        self._hits = self._misses = 0
        for item in rows:
            index = _slot(item["keys"])
            if self._coordinates[index] is not None:
                raise ValueError("duplicate bound coordinate")
            self._coordinates[index] = _Row(item)

    def cell(self, name, keys):
{annotation}        index = {indexes!r}[name]
        row = self._coordinates[_slot(keys)]
        if row is None:
            raise KeyError("unbound coordinate")
        hit = row._values[index] is not None
        value = row._read(index)
        self._hits += hit
        self._misses += not hit
        return value

    def cache_info(self):
        return self._hits, self._misses

bind = _Dense"""


def _source(program, domains, contract, reports, cython):
    if contract not in ("recursive", "report") or bool(reports) != (contract == "report"):
        raise ValueError("invalid prepared contract or report selection")
    if any(not fields for fields in reports.values()):
        raise ValueError("a report requires at least one output")
    outputs = tuple(dict.fromkeys(field for report in reports.values() for field in report))
    emitter = _Emitter(program)
    checked = emitter.select("scheduled" if reports else "dense", outputs)
    program_identity = checked["binding_identity"]
    axes = program["axis"]
    if axes.keys() != domains.keys():
        raise ValueError("each axis requires a declared domain")
    layout = {}
    for name, domain in domains.items():
        size = len(domain)
        layout[name] = {scalar(key, axes[name], name): i for i, key in enumerate(domain)}
        if not layout[name] or len(layout[name]) != size:
            raise ValueError(f"empty or duplicate domain for {name}")
    cells = [cell for cell in program["cells"] if cell["symbol"] in checked["operations"]]
    names = {cell["name"]: cell["symbol"] for cell in cells}
    order = checked["schedule"]["order"] if reports else checked["cacheable"]
    slots = dict(zip(order, range(len(order))))
    refs = {item["symbol"]: item["type"] for item in program["refs"] if any(
        read["producer"] == item["symbol"] for read in checked["occurrences"]
    )}
    checked_axes = [(name, axes[name], positions) for name, positions in layout.items()]
    slot = f"""{'cdef object ' if cython else ''}_layout = {checked_axes!r}

def _slot(keys):
    if keys.keys() != set({tuple(axes)!r}):
        raise ValueError("key schema mismatch")
    index = 0
    for name, kind, positions in _layout:
        raw = keys[name]
        key = scalar(raw, kind, name)
        if key != raw or key not in positions:
            raise ValueError(f"key outside declared domain for {{name}}")
        index = index * len(positions) + positions[key]
    return index"""
    if reports:
        indexes = {name: tuple(slots[names[field]] for field in outputs) for name, outputs in reports.items()}
        entry, api = "report", _report_source(indexes, cython)
    else:
        indexes = {name: slots[names[name]] for name in checked["cells"]}
        entry, api = "bind", _dense_source(prod(map(len, layout.values())), indexes, cython)
    row = _row_class(cells, emitter, refs, axes, slots, cython, program_identity)
    code = "\n\n".join([_SCALAR_SOURCE, slot, row, api])
    if not cython:
        code = "def _prepare():\n" + indent(code + f"\nreturn {entry}", "    ")
        code += f"\n\n{entry} = _prepare()\ndel _prepare"
    return ("import math\nfrom math import ceil\nfrom numbers import Integral, Real\n"
            f"program_identity = {program_identity!r}\n\n" + code + "\n")


def export(program, folder, domains, *, contract, reports=None, cython=False):
    """Write one prepared artifact from trusted, resolved build-host inputs."""
    selected = {name: tuple(fields) for name, fields in (reports or {}).items()}
    source = _source(program, domains, contract, selected, cython)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    name = f"prepared_{contract}_{'cy' if cython else 'py'}"
    path = folder / (name + (".pyx" if cython else ".py"))
    path.write_text(source, encoding="utf-8")
    if not cython:
        return path
    script = f"""
from Cython.Build import cythonize
from setuptools import Extension, setup
options = dict(language_level=3, infer_types=False, cdivision=False)
modules = cythonize([Extension({name!r}, [{path.name!r}])], compiler_directives=options)
setup(name={name!r}, ext_modules=modules,
      script_args=["build_ext", "--build-lib", ".", "--build-temp", "objects"])
"""
    subprocess.run([sys.executable, "-B", "-c", script], cwd=folder, check=True)
    return folder / (name + get_config_var("EXT_SUFFIX"))
