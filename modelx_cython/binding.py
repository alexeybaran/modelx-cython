"""Bind the inputs of a model of the same structure to a compiled model: compile small, run large.

A model compiled from a small model (a short horizon, a small book) with its ranges declared in
the spec for the largest model it will run computes any model of the same structure once that
model's inputs are its References: :func:`bind` sets every data Reference of each static Space of
the compiled model from the same Space of an exported (or live) model, before anything is
calculated, as ItemSpaces copy their References from the static Spaces when they are created.

The compiled package records what the sample saw in each Reference (``_mx_refs.json``, written by
:func:`describe_refs` when the model is translated), and a value whose kind the compiled Cells
were typed for differently is refused with an error naming the Space, the Reference, the value's
kind and the sampled one:

* an array must have the sampled dtype and number of dimensions (its shape is free: a longer
  horizon is a longer array), as Cells that return it or slices of it were typed for them;
* a number must be of the sampled kind: an integer where the sample had an integer (a float
  where it had a float, an integer being accepted), a bool where it had a bool;
* a Reference to a Space, a module or a class is not data and is left as it is.

A Space or a data Reference of the source that the compiled model does not have means the two
models differ in structure, and is an error, as is binding a compiled model that has made
ItemSpaces already (their References would keep the old values). A value outside a range the
compiled Cells were declared for is reported when a Cell is called with it, naming the Cell, the
argument, the value and the range (see the spec's ``cells_param_size``).
"""
import json
import numbers
import pathlib
import sys
import types

REFS_FILE = '_mx_refs.json'


class BindError(ValueError):
    """Inputs that do not fit the compiled model."""


# Translation side

def _kind(type_, array):
    if array is not None:
        return 'array'
    if type_ is None or type_ is type(None):
        return 'none'
    if issubclass(type_, bool):
        return 'bool'
    if issubclass(type_, numbers.Integral):
        return 'int'
    if issubclass(type_, numbers.Real):
        return 'float'
    if issubclass(type_, str):
        return 'str'
    if issubclass(type_, types.ModuleType):
        return 'module'
    return 'object'


def describe_refs(module_infos):
    """``{Space path: {Reference: {...}}}`` of what the sample saw in each Reference of each
    translated Space class, for :func:`bind`."""
    from .consts import MODULE_PREF, SPACE_PREF
    out = {}
    for info in module_infos.values():
        spaces = [part[len(MODULE_PREF):] for part in info.fqname.split('.')[1:-1]]
        for cls_name, cls_info in info.classes.items():
            path = '.'.join((*spaces, cls_name[len(SPACE_PREF):]))
            refs = out.setdefault(path, {})
            for name, ref in cls_info.refs.items():
                array = getattr(ref, 'array', None)
                entry = {'kind': 'space' if ref.mx_class else _kind(ref.type_, array)}
                if ref.type_ is not None:
                    entry['type'] = f'{ref.type_.__module__}.{ref.type_.__qualname__}'
                if array is not None:
                    entry['dtype'], entry['ndim'] = array
                refs[name] = entry
    return out


# Run-time side

def _is_data(value):
    """A Reference value that is input data (not a Space, a module or a class)."""
    if isinstance(value, (types.ModuleType, type)):
        return False
    return not hasattr(value, '_space') and not hasattr(value, '_mx_spaces')


def _record(target):
    module = sys.modules.get(type(target).__module__)
    path = pathlib.Path(getattr(module, '__file__', '') or '').parent / REFS_FILE
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except OSError:
        raise BindError(f'{type(target).__module__}: no {REFS_FILE} in the package; bind needs a '
                        'model compiled by modelx-cython with this version or later') from None


def _check(where, value, seen):
    """The reason ``value`` does not fit the sampled ``seen``, or None."""
    kind = seen.get('kind')
    if kind == 'array':
        import numpy as np
        if not isinstance(value, np.ndarray):
            return f'the compiled model was traced with an array, got {type(value).__name__}'
        if value.dtype.str != seen['dtype'] or value.ndim != seen['ndim']:
            return (f"the compiled model was traced with a {np.dtype(seen['dtype'])} array of "
                    f"{seen['ndim']} dimension(s), got {value.dtype} of {value.ndim}")
    elif kind == 'bool':
        if not isinstance(value, (bool,)) and type(value).__name__ != 'bool_':
            return f'the compiled model was traced with a bool, got {type(value).__name__}'
    elif kind == 'int':
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            return f'the compiled model was traced with an integer, got {type(value).__name__} {value!r}'
    elif kind == 'float':
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return f'the compiled model was traced with a float, got {type(value).__name__}'
    return None


def _items(space, path, out):
    if getattr(space, '_mx_itemspaces', None):
        out.append(f'{path} ({len(space._mx_itemspaces)})')
    for name, child in (getattr(space, '_mx_spaces', None) or {}).items():
        _items(child, f'{path}.{name}', out)


def bind(target, source):
    """Set the data References of the compiled model ``target`` from the model ``source``.

    ``source`` is a model of the same structure: an exported model (or a compiled one) whose
    static Spaces have the same names and References. Every Reference of a static Space of
    ``source`` that holds data (not a Space, a module or a class) is set on the same Space of
    ``target``, after checking it against what the sample saw (see the module docstring).
    Space parameters, which only ItemSpaces have, are left alone. Returns the number of
    References set.

    Raises
    ------
    BindError
        ``target`` has made ItemSpaces already; a Space or a data Reference of ``source`` is not
        in ``target``; or values do not fit the compiled Cells (every such Reference is named).
    """
    made = []
    for name, space in target._mx_spaces.items():
        _items(space, name, made)
    if made:
        raise BindError('bind the inputs before calculating: ItemSpaces exist in '
                        + ', '.join(made) + ' and keep the References they were made with')
    record = _record(target)
    errors, pending = [], []

    def walk(t, s, path):
        cls = type(s)
        module = sys.modules.get(cls.__module__)
        params = set(getattr(module, '_v_space_params_' + cls.__name__[3:], ()) or ())
        children = set(getattr(s, '_mx_spaces', None) or {})
        seen = record.get(path, {})
        for name in getattr(cls, '__slots__', ()) or ():
            if name.startswith('_') or name in children or name in params or not hasattr(s, name):
                continue
            value = getattr(s, name)
            if not _is_data(value):
                continue
            if name not in seen and not hasattr(t, name):
                errors.append(f'{path}.{name}: the compiled model has no such Reference')
                continue
            reason = _check(f'{path}.{name}', value, seen.get(name, {}))
            if reason:
                errors.append(f'{path}.{name}: {reason}')
            else:
                pending.append((t, name, value, f'{path}.{name}'))
        for name in sorted(children):
            child = getattr(t, name, None)
            if child is None or not hasattr(child, '_mx_spaces'):
                errors.append(f'{path}.{name}: the compiled model has no such Space')
                continue
            walk(child, getattr(s, name), f'{path}.{name}')

    for name in source._mx_spaces:
        child = getattr(target, name, None)
        if child is None or not hasattr(child, '_mx_spaces'):
            errors.append(f'{name}: the compiled model has no such Space')
            continue
        walk(child, getattr(source, name), name)
    if errors:
        raise BindError('the inputs do not fit the compiled model: ' + '; '.join(errors))
    for t, name, value, where in pending:
        try:
            setattr(t, name, value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BindError(f'{where}: {exc}') from exc
    return len(pending)


def bind_mapping(target, mapping):
    """Set data References of the compiled model ``target`` from ``mapping``.

    ``mapping`` maps a static Space's dotted path (``'Liab'``, ``'Path.Run'``) to a dict of
    Reference names and values, or a dotted ``'Space.Reference'`` directly to a value. Each value
    is checked against what the sample saw, as :func:`bind` does, and a model that has made
    ItemSpaces already is refused. Returns the number of References set.
    """
    made = []
    for name, space in target._mx_spaces.items():
        _items(space, name, made)
    if made:
        raise BindError('bind the inputs before calculating: ItemSpaces exist in '
                        + ', '.join(made) + ' and keep the References they were made with')
    flat = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            for name, v in value.items():
                flat[f'{key}.{name}'] = v
        else:
            flat[key] = value
    record = _record(target)
    errors, pending = [], []
    for where, value in flat.items():
        path, _, name = where.rpartition('.')
        space = target
        for part in path.split('.'):
            space = getattr(space, '_mx_spaces', {}).get(part)
            if space is None:
                break
        if space is None or not path:
            errors.append(f'{where}: the compiled model has no Space {path!r}')
            continue
        seen = record.get(path, {})
        if name not in seen and not hasattr(space, name):
            errors.append(f'{where}: the compiled model has no such Reference')
            continue
        reason = _check(where, value, seen.get(name, {}))
        if reason:
            errors.append(f'{where}: {reason}')
        else:
            pending.append((space, name, value, where))
    if errors:
        raise BindError('the inputs do not fit the compiled model: ' + '; '.join(errors))
    for space, name, value, where in pending:
        try:
            setattr(space, name, value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise BindError(f'{where}: {exc}') from exc
    return len(pending)
