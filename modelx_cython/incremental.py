"""Reuse the compiled modules of the previous build whose generated sources did not change.

``mx2cy --incremental`` translates as usual into a fresh ``<model>_cy`` package, the previous
one having been renamed ``<model>_cy_BAK1``.  Every generated source file (``.py``, ``.pyx``,
``.pxd``) that is byte for byte the previous build's gets the previous file's modification time
back, and a module whose source is unchanged gets the previous build's C source and extension
module, with their times.  Cython then regenerates the C source only of a module whose source,
or a ``.pxd`` it cimports, changed, and setuptools compiles only the extension modules older
than their C source: a change in one Space recompiles its module and the modules that cimport a
declaration it changed, not the rest of the model.

Nothing is reused unless the previous build was made by the same toolchain with the same
options: :func:`fingerprint` (Python, Cython, modelx-cython, the C compiler variables of the
environment and the build options) is written to ``_mx_build.json`` in the package and must be
equal.
"""
import json
import logging
import os
import pathlib
import shutil
import sys
import sysconfig

_logger = logging.getLogger(__name__)

BUILD_FILE = '_mx_build.json'
SOURCE_SUFFIXES = ('.py', '.pyx', '.pxd')
_ENVIRONMENT = ('CC', 'CXX', 'CFLAGS', 'CPPFLAGS', 'LDFLAGS', 'LDSHARED', 'ARCHFLAGS', 'CYTHON_FORCE_REGEN')


def fingerprint(**options):
    """What a compiled module depends on besides its sources."""
    import Cython
    import modelx_cython
    return {
        'python': sys.version,
        'ext_suffix': sysconfig.get_config_var('EXT_SUFFIX'),
        'cython': Cython.__version__,
        'modelx_cython': modelx_cython.__version__,
        'environment': {name: os.environ.get(name) for name in _ENVIRONMENT},
        'options': dict(sorted(options.items())),
    }


def write_fingerprint(package, value):
    (pathlib.Path(package) / BUILD_FILE).write_text(json.dumps(value, indent=1, sort_keys=True),
                                                     encoding='utf-8')


def _same(a: pathlib.Path, b: pathlib.Path) -> bool:
    try:
        return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def _extension(source: pathlib.Path):
    """The extension module built from ``source`` in place, if any."""
    found = [p for p in source.parent.glob(source.stem + '.*')
             if p.suffix in ('.so', '.pyd') and p.name.split('.')[0] == source.stem]
    return found[0] if len(found) == 1 else None


def reuse_unchanged(previous, current, modules, value):
    """Carry the compiled modules of ``previous`` over to ``current`` (see the module docstring).

    Parameters
    ----------
    previous, current : path-like
        The previous build's package and the package just translated.
    modules : sequence of path-like
        The module sources to compile, relative to the parent of ``current``.
    value : dict
        The :func:`fingerprint` of this build, already written to ``current``.

    Returns
    -------
    tuple of lists
        The modules reused and the modules to compile, as relative paths.
    """
    previous, current = pathlib.Path(previous), pathlib.Path(current)
    root = current.parent
    modules = [pathlib.PurePath(m) for m in modules]
    try:
        before = json.loads((previous / BUILD_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        before = None
    if before != json.loads(json.dumps(value)):
        if previous.exists():
            _logger.info(f"incremental build: {previous.name} was built by another toolchain or "
                         "with other options; every module is compiled")
        return [], [m.as_posix() for m in modules]

    for path in current.rglob('*'):
        if path.suffix in SOURCE_SUFFIXES and path.is_file():
            old = previous / path.relative_to(current)
            if _same(path, old):
                stat = old.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    reused, compiled = [], []
    for module in modules:
        source = root / module
        old = previous / source.relative_to(current)
        c_file, old_c = source.with_suffix('.c'), old.with_suffix('.c')
        extension = _extension(old)
        if _same(source, old) and old_c.exists() and extension is not None:
            shutil.copy2(old_c, c_file)
            for sibling in (old.with_suffix('.html'),):
                if sibling.exists():
                    shutil.copy2(sibling, source.with_suffix('.html'))
            shutil.copy2(extension, source.parent / extension.name)
            reused.append(module.as_posix())
        else:
            compiled.append(module.as_posix())
    _logger.info(f"incremental build: {len(reused)} modules reused from {previous.name}: {reused}; "
                 f"{len(compiled)} to compile: {compiled} (and any module that cimports a "
                 "declaration that changed)")
    return reused, compiled
