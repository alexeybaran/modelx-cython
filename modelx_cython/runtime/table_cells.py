"""Python access to the table cells of a compiled model (api-tables).

A compiled table cell keeps the value its formula returned: a plain pandas DataFrame, which compiled code reads
through the table prepared from it (``runtime._tables``), or a native table. Python callers see it through a
per-name property generated on the Space class: ``space.cell()`` and ``space.cell[()]`` return the value, the
same object on every call, as live modelx returns the cached value.

As upstream modelx-cython, a compiled model offers no clear and no assignment of a table cell; its References
are plain attributes.
"""

import threading

_lock = threading.Lock()
_NO_FRAME = object()
_binders = {}       # top-level package of a compiled model -> its runtime _tables.bind
_renewers = {}      # top-level package of a compiled model -> its runtime _tables.renew


def register_prepared(bind=None, package=None, renew=None):
    with _lock:
        if bind is not None:
            _binders[package] = bind
        if renew is not None:
            _renewers[package] = renew


def new_model(space):
    """A top-level Space of a new model is created: frames are prepared again at their first read in it (a frame
    edited in place since an earlier model prepared it is read as it is now)."""
    renew = _renewers.get(type(space).__module__.split('.')[0])
    if renew is not None:
        renew()


def bind_frame(space, value):
    """T-4: prepare ``value`` (a frame cell's computed frame) as it is now, never from a copy prepared earlier for
    the same object, and return what an item reading it holds (T-4.2): its PreparedTable, or a table whose every
    slot is -1 (not a preparable frame); None when the model has no fast reads."""
    bind = _binders.get(type(space).__module__.split('.')[0])
    return bind(value) if bind is not None else None


_enums = {}


def enum_member(module, qualname, value):
    """The member of the IntEnum ``module.qualname`` whose value is ``value`` (D103).

    A compiled cell holds an admitted enum as its C integer; this is what a Python caller,
    an object-valued use or a collected output receives, as in live modelx.
    """
    cls = _enums.get((module, qualname))
    if cls is None:
        import importlib
        cls = importlib.import_module(module)
        for part in qualname.split('.'):
            cls = getattr(cls, part)
        _enums[module, qualname] = cls
    member = cls._value2member_map_.get(value)
    return member if member is not None else value      # no member's value: the integer the formula computed

_module_enums = {}  # (top-level package of a compiled model, qualname) -> IntEnum class held in a model module


def register_module_enums(space, module, expected):
    """A module Reference of a compiled Space is bound (modelx new_module): each IntEnum class whose members
    the build compiled to C constants must still have those members, and is registered by qualname for its
    compiled package (``module_enum_member``). A module edited after the build raises."""
    package = type(space).__module__.split('.')[0]
    for qualname, members in expected.items():
        cls = module
        for part in qualname.split('.'):
            cls = getattr(cls, part, None)
        found = getattr(cls, '__members__', None)
        if found is None or {name: int(member) for name, member in found.items()} != members:
            raise TypeError(f'enum definition {qualname!r} of a model module differs from the one the model was '
                            'compiled with; rebuild the model')
        with _lock:
            _module_enums[package, qualname] = cls


def check_module_constants(module, expected):
    """A module Reference of int constants (a label family) is bound: the constants the build compiled to C
    constants must have their build values. A module edited after the build raises."""
    found = {name: getattr(module, name, None) for name in expected}
    if found != expected or any(type(value) is not int for value in found.values()):
        raise TypeError('a label module differs from the one the model was compiled with: '
                        f'{sorted(name for name in expected if found[name] != expected[name])}; rebuild the model')


def module_enum_member(space, qualname, value):
    """``enum_member`` for an IntEnum class held in a model module, which has no importable module name."""
    cls = _module_enums[type(space).__module__.split('.')[0], qualname]
    member = cls._value2member_map_.get(value)
    return member if member is not None else value


def frame_of(table, path):
    """What a Python caller gets for an internal table, the same object on every request, equal to what
    live modelx returns (D130): the plain DataFrame the table was admitted from (a formula's result or
    an assigned frame), which may be edited in place (compiled code reads the edit after a clear); for a
    table the model text builds with the helper (``pdn.table``), the helper Table itself, as live.

    Only the standard provider's ``NativeTable`` has a frame; another provider's object (bound by its own
    result binder) is returned as it is, as before D101.
    """
    frame = getattr(table, '_mx_python_frame', _NO_FRAME)
    if frame is _NO_FRAME:
        return table
    return frame


class TableCell:
    """What ``space.cell`` gives a Python caller for a compiled table cell."""
    __slots__ = ('_space', '_name', '_path')

    def __init__(self, space, name, path):
        self._space, self._name, self._path = space, name, path

    def __call__(self):
        return frame_of(self._space._mx_table_cell_value(self._name), self._path)

    def __getitem__(self, key):
        if key != ():
            raise KeyError(f'{self._path} has no parameters: use {self._path}[()]')
        return self()

    @property
    def name(self):
        return self._name

    def __repr__(self):
        return f'<compiled table cell {self._path}>'
