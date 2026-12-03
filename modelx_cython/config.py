# Copyright (c) 2023-2025 Fumito Hamamura <fumito.ham@gmail.com>

# This library is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation version 3.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library.  If not, see <http://www.gnu.org/licenses/>.

"""Translation-spec handling for mx2cy.

This module defines :class:`TransSpec`, a thin wrapper around the
user-supplied spec dictionary read from the spec file passed to the
``mx2cy`` command (``--spec``).  The spec lets the user customize how
spaces and cells are translated to Cython, for example by fixing a
cells return type or declaring maximum cells parameter sizes.
"""

from typing import Union, Sequence, Mapping
from dataclasses import dataclass
from modelx_cython.consts import (
    FILE_PREF,
    GLOBAL_PREF,
    MODULE_PREF,
    SPACE_PREF,
)


@dataclass(frozen=True)
class CompilerPolicy:
    """Resolve dependent diagnostic options once, before code generation."""
    automatic_optimizations: bool
    dense_bounds_proofs: bool
    dense_miss_binding: bool
    dense_one_axis: bool
    propagate_exact_receiver: bool
    native_cache_hits: str
    # '# cython: infer_types=True' on generated model modules (spec key infer_types, default on).
    infer_types: bool = True
    # the default number of worker threads of a compiled collect() (collect.py)
    collect_workers: int = 1
    # declare every compiled Space class final (spec key final_spaces, default off): no Python
    # override check in a cpdef method, direct calls; such a class cannot be subclassed
    final_spaces: bool = False
    # compiled Cython modules whose cpdef functions a Cell calls natively through a Reference
    # (spec key native_kernels: a list of module names; native_kernels.py)
    native_kernels: tuple = ()
    # stop the build when a cached Cell's numeric argument has no range in cells_param_size
    # (spec key require_declared_ranges, default off): a range from the sample only covers the
    # sample, not a larger model bound later
    require_declared_ranges: bool = False
    @classmethod
    def resolve(cls, data):
        automatic = data.get('automatic_optimizations', True)
        miss = data.get('dense_miss_binding', automatic)
        values = dict(automatic_optimizations=automatic,
            dense_bounds_proofs=data.get('dense_bounds_proofs', automatic),
            dense_miss_binding=miss, dense_one_axis=data.get('dense_one_axis', automatic),
            propagate_exact_receiver=data.get('propagate_exact_receiver', automatic and miss),
            native_cache_hits=data.get('native_cache_hits', 'auto' if automatic and miss else 'none'),
            infer_types=data.get('infer_types', True),
            collect_workers=data.get('collect_workers', 1),
            final_spaces=data.get('final_spaces', False),
            native_kernels=data.get('native_kernels', ()),
            require_declared_ranges=data.get('require_declared_ranges', False))
        for name, value in values.items():
            if name not in ('native_cache_hits', 'collect_workers', 'native_kernels') and type(value) is not bool:
                raise ValueError(f'{name} must be a boolean')
        kernels = values['native_kernels']
        if not isinstance(kernels, (list, tuple)) or not all(type(k) is str for k in kernels):
            raise ValueError('native_kernels must be a list of module names')
        values['native_kernels'] = tuple(kernels)
        if type(values['collect_workers']) is not int or values['collect_workers'] < 1:
            raise ValueError('collect_workers must be a positive integer')
        if type(values['native_cache_hits']) is not str or values['native_cache_hits'] not in (
                'none', 'scalar', 'dense', 'both', 'auto'):
            raise ValueError('native_cache_hits must be none, scalar, dense, both or auto')
        if not miss:
            if values['propagate_exact_receiver']:
                raise ValueError('propagate_exact_receiver requires dense_miss_binding')
            if values['native_cache_hits'] != 'none':
                raise ValueError('native_cache_hits requires dense_miss_binding')
        return cls(**values)


class SpecError(ValueError):
    """A spec entry that does not match the model."""


def undeclared_ranges(report):
    """``Space.Cell(argument)`` of every cached Cell's numeric argument whose range the admission
    report (:func:`modelx_cython.admission.describe`) does not list as declared."""
    out = []
    for key, entry in report.items():
        if entry.get('cache') == 'scalar':
            continue
        declared = entry.get('declared_sizes') or {}
        for argument, c_type in (entry.get('arguments') or {}).items():
            if c_type in ('long long', 'long', 'int', 'double') and argument not in declared:
                cls, formula = key.split('._mx_classes.')[-1].split('.')[-2:]
                spaces = [p[len(MODULE_PREF):] for p in key.split('._mx_classes.')[0].split('.')[1:]]
                cell = formula[len('_f_'):] if formula.startswith('_f_') else formula
                out.append(f"{'.'.join((*spaces, cls[len(SPACE_PREF):], cell))}({argument})")
    return sorted(out)


def _spec_path(path):
    return ''.join(f"['spaces'][{name!r}]" for name in path) or 'the model level'


def space_tree(model_path):
    """``{Space name: {child name: ...}}`` of the exported model package at ``model_path``, read
    from its layout: the classes ``_c_<Space>`` of a package's ``_mx_classes.py`` are the Spaces
    of its level, and the children of ``<Space>`` are in the subpackage ``_m_<Space>``."""
    import pathlib
    import re
    pattern = re.compile(r'^class ' + SPACE_PREF + r'(\w+)\(', re.MULTILINE)

    def level(directory):
        module = directory / '_mx_classes.py'
        names = pattern.findall(module.read_text(encoding='utf-8')) if module.is_file() else []
        return {name: level(directory / (MODULE_PREF + name)) for name in names}

    return level(pathlib.Path(model_path))


class TransSpec:
    """Wrapper around the user-supplied translation-spec dictionary.

    The spec is a nested dict (read from the spec file with
    a safe literal decoder) in which each nesting level describes one
    space.  A space-level dict may have these keys:

    * ``"spaces"``: dict mapping child space names (without prefixes)
      to their own space-level dicts.
    * ``"cells_param_size"``: dict mapping a cells parameter name (or
      a tuple of parameter names) to its maximum size (or a tuple of
      sizes).  Used to size the fixed-length caches generated for
      cells with parameters; sampled maximum arguments can enlarge
      but not shrink these sizes. Also read at the model level (top of
      the spec) and in enclosing Spaces: the nearest declaration of a key
      wins. A tuple key applies to Cells with exactly that parameter
      tuple; a single-name key bounds that parameter's axis of every
      cached Cell in scope whose parameter tuple has no tuple entry.
    * ``"cells"``: dict mapping cells names to per-cells dicts.
    * ``"collect_workers"`` (model level, default 1): the worker threads of a
      compiled ``collect()``; ``_mx_collect_workers`` set on the compiled model
      object overrides it at run time (the *Collect* section of the
      free-threading page).
    * ``"cells_params"`` (deprecated): older form of
      ``"cells_param_size"``; maps a parameter name (or tuple) to a
      dict with a ``"size"`` key.  Consulted only when
      ``"cells_param_size"`` is absent.

    A per-cells dict may have:

    * ``"native_numeric_cache"``: override automatic selection of native numeric
      key storage for an eligible cell. Other signatures use dictionaries.
      Both support compiled model pickling. Setting ``"numeric_cache_capacity"``
      also opts in unless ``"native_numeric_cache"`` is false.
    * ``"dense_window"``: a sequence of half-open ``(lower, stop)`` pairs
      in parameter order for a dense cache. The physical window must
      fit inside the existing logical bounds. A declared window overrides
      the automatic dense storage size ceiling for an eligible cached Cell.
      Exact spill keeps the original logical domain available.
    * ``"memoize_power"``: enable a one-entry exact-operand memo for the
      existing typed power helper on a privately owned policy Space.
    * ``"return_type"``: either a type name accepted by
      :data:`modelx_cython.typedefs.str_to_type` (``"bool"``,
      ``"int"``, ``"float"``, ``"str"``, ``"object"``) that overrides
      the traced return type, or ``"memoryview"``, which forces a
      typed-memoryview return type for a real-valued numpy array
      return regardless of the usage analysis.  A spec return type
      takes effect only when the sample run produced type
      information for the cells; otherwise it is ignored (with a
      warning for ``"memoryview"``) and the return type falls back
      to ``object``.

    The ``"space_params"`` and ``"param_type"`` keys are defined
    below but are not currently consumed by the pipeline.

    The top-level ``"dense_one_axis"`` experiment separates checked and proven
    calls to an existing one-axis dense cache body.
    ``"propagate_exact_receiver"`` carries the receiver fact through those
    entries and private dense formula calls.
    ``"infer_types"`` (default true): C type inference (``# cython: infer_types=True``) in
    generated model modules; false keeps Cython's default (no inference of C types for untyped
    locals).
    ``"native_cache_hits"`` defaults to ``"auto"`` when automatic optimization
    and dense miss binding are enabled. It selects scalar hits and already-proven
    dense hits; explicit alternatives are ``"none"``, ``"scalar"``, ``"dense"``
    and ``"both"``. Hits require ``"dense_miss_binding"``. Misses retain their
    original entry and Cython exception handling.
    ``"automatic_optimizations": False`` disables automatic selection and the
    default dense entry optimizations on every platform. Individual diagnostic
    options can override these defaults, subject to their dependencies.

    Attributes
    ----------
    SPACES : str
        Key ``"spaces"`` holding child space specs.
    SPACE_PARAMS : str
        Key ``"space_params"`` (currently unused).
    CELLS : str
        Key ``"cells"`` holding per-cells specs.
    CELLS_PARAM_SIZE : str
        Key ``"cells_param_size"`` holding max parameter sizes.
    CELLS_PARAMS : str
        Deprecated key ``"cells_params"``.
    SIZE : str
        Deprecated key ``"size"`` used inside ``"cells_params"``.
    RET_T : str
        Key ``"return_type"`` in a per-cells spec.
    RET_MEMORYVIEW : str
        Value ``"memoryview"`` for ``"return_type"`` forcing
        memoryview emission.
    PARAM_T : str
        Key ``"param_type"`` (currently unused).
    """

    SPACES = "spaces"
    SPACE_PARAMS = "space_params"
    CELLS = "cells"
    CELLS_PARAM_SIZE = "cells_param_size"
    CELLS_PARAMS = "cells_params"   # deprecated
    SIZE = "size"   # deprecated
    RET_T = "return_type"
    DENSE_WINDOW = "dense_window"
    RET_MEMORYVIEW = "memoryview"   # RET_T value forcing memoryview emission
    PARAM_T = "param_type"

    def __init__(self, data: dict) -> None:
        """Store the spec dictionary.

        Parameters
        ----------
        data : dict
            The nested spec dictionary as described in the class
            docstring.
        """
        
        self._data = data
        self.policy = CompilerPolicy.resolve(data)
        self.automatic_optimizations = self.policy.automatic_optimizations

    def check_spaces(self, tree) -> None:
        """Raise :exc:`SpecError` for each ``"spaces"`` entry naming no Space at its level.

        ``tree`` maps each Space of the model to the tree of its child Spaces
        (:func:`space_tree`). A spec entry for a Space that is not a child of the level it is
        written at would be ignored: the Space's declared ranges would be missing and inferred
        from the sample instead. The error names the entry's path in the spec and, when a Space
        of that name is elsewhere in the model, where it is."""
        found = {}

        def index(level, path):
            for name, children in level.items():
                found.setdefault(name, []).append(path + (name,))
                index(children, path + (name,))

        index(tree, ())
        errors = []

        def walk(data, level, path):
            spaces = data.get(self.SPACES)
            if spaces is None:
                return
            if not isinstance(spaces, dict):
                errors.append(f"{_spec_path(path)}['spaces'] must be a dict, not {type(spaces).__name__}")
                return
            for name, child in spaces.items():
                entry = _spec_path(path + (name,))
                where = '.'.join(path) or 'the model'
                if name not in level:
                    message = f"spec entry {entry}: {where} has no child Space {name!r}"
                    places = ['.'.join(p) for p in found.get(name, ())]
                    if places:
                        message += (f"; a Space {name!r} is at {', '.join(places)}: write its entry in "
                                    f"the 'spaces' of {' or '.join(repr('.'.join(p[:-1]) or 'the model') for p in found[name])}")
                    errors.append(message)
                elif not isinstance(child, dict):
                    errors.append(f"spec entry {entry} must be a dict, not {type(child).__name__}")
                else:
                    walk(child, level[name], path + (name,))

        walk(self._data, tree, ())
        if errors:
            raise SpecError('; '.join(errors))

    def get_declared_sizes(self, object_path: str):
        """Return ``(tuples, names)`` of the ``"cells_param_size"`` entries in
        force for a Space: ``{parameter tuple: (sizes, where)}`` and
        ``{parameter name: (size, where)}``. The model level comes first, then
        each enclosing Space down to the addressed one; a nearer declaration
        of the same key wins. A level without ``"cells_param_size"`` uses its
        deprecated ``"cells_params"`` sizes, as for one Space."""
        tuples, names = {}, {}

        def merge(data, where):
            declared = data.get(self.CELLS_PARAM_SIZE)
            if declared is None:
                declared = {keys: config[self.SIZE]
                            for keys, config in data.get(self.CELLS_PARAMS, {}).items()
                            if self.SIZE in config}
            for keys, stops in declared.items():
                if isinstance(keys, tuple):
                    tuples[keys] = tuple(_declared_stop(keys, k, v) for k, v in zip(keys, stops)), where
                else:
                    names[keys] = _declared_stop(keys, keys, stops), where

        merge(self._data, 'model')
        data, path = self._data, []
        for name in object_path.split(".")[1:]:
            for prefix in (MODULE_PREF, SPACE_PREF):
                if name[:len(prefix)] == prefix:
                    name = name[len(prefix):]
                    break
            else:
                continue
            data = (data.get(self.SPACES) or {}).get(name) or {}
            if not data:
                break
            path.append(name)
            merge(data, '.'.join(path))
        return tuples, names

    def get_declared_lowers(self, object_path: str):
        """Return ``(tuples, names)`` of the declared lower bounds in force for a Space, with the same
        precedence as :meth:`get_declared_sizes`: ``{parameter tuple: {parameter: lower}}`` and
        ``{parameter name: lower}``. A declaration is a size (lower bound: today's default) or a
        ``(lower, stop)`` pair; only pairs appear here."""
        tuples, names = {}, {}

        def merge(data):
            declared = data.get(self.CELLS_PARAM_SIZE)
            if declared is None:
                declared = {keys: config[self.SIZE]
                            for keys, config in data.get(self.CELLS_PARAMS, {}).items()
                            if self.SIZE in config}
            for keys, stops in declared.items():
                if isinstance(keys, tuple):
                    tuples[keys] = {k: _declared_lower(keys, k, v)
                                    for k, v in zip(keys, stops) if _declared_lower(keys, k, v) is not None}
                elif _declared_lower(keys, keys, stops) is not None:
                    names[keys] = _declared_lower(keys, keys, stops)
                else:
                    names.pop(keys, None)

        merge(self._data)
        data = self._data
        for name in object_path.split(".")[1:]:
            for prefix in (MODULE_PREF, SPACE_PREF):
                if name[:len(prefix)] == prefix:
                    name = name[len(prefix):]
                    break
            else:
                continue
            data = (data.get(self.SPACES) or {}).get(name) or {}
            if not data:
                break
            merge(data)
        return tuples, names

    def get_spec(self, object_path: str):
        """Return the space-level spec dict for a dotted object path.

        The first component of *object_path* (the model package name)
        is discarded.  Each remaining component is interpreted by its
        prefix: components starting with ``_mx_`` (module file names
        such as ``_mx_classes``) are skipped; components starting
        with ``_m_`` (subpackage) or ``_c_`` (space class) have their
        prefix stripped and are looked up under the ``"spaces"`` key
        of the current level.  Components with no recognized prefix
        are ignored.

        Parameters
        ----------
        object_path : str
            Dotted path of a module, class, or space in the exported
            model package.

        Returns
        -------
        dict
            The spec dict for the addressed space, or an empty dict
            if any looked-up name is missing from the spec.

        Examples
        --------
        Paths such as the following address the ``Projection`` space
        and the ``Parent.Child`` space respectively::

            PkgName._mx_classes._c_Projection
            PkgName._m_Parent._m_Child
        """
        def get_subspace(data, name):
            """Return the child-space spec *name* of *data*, or {}."""
            spaces = data.get(self.SPACES)
            if spaces and spaces.get(name):
                return spaces.get(name)
            else:
                return {}
            
        names = object_path.split(".")[1:]  # Remove first
        data = self._data
        while names:
            name = names.pop(0)
            if name[:len(FILE_PREF)] == FILE_PREF:
                continue
            elif name[:len(MODULE_PREF)] == MODULE_PREF:
                name = name[len(MODULE_PREF):]
                data_ = get_subspace(data, name)
                if data_:
                    data = data_
                else:
                    return {}
            elif name[:len(SPACE_PREF)] == SPACE_PREF:
                name = name[len(SPACE_PREF):]
                data_ = get_subspace(data, name)
                if data_:
                    data = data_
                else:
                    return {}

        return data


def _declared_pair(keys, key, value):
    """A declaration ``(lower, stop)`` of two ints with lower < stop, else None (a plain size)."""
    if isinstance(value, (tuple, list)):
        if (len(value) != 2 or not all(type(v) is int for v in value) or not value[0] < value[1]):
            raise ValueError(f'cells_param_size {keys!r}: {key} must be a size or a (lower, stop) pair of '
                             f'ints with lower < stop, got {value!r}')
        return tuple(value)
    return None


def _declared_stop(keys, key, value):
    pair = _declared_pair(keys, key, value)
    return value if pair is None else pair[1]


def _declared_lower(keys, key, value):
    pair = _declared_pair(keys, key, value)
    return None if pair is None else pair[0]
