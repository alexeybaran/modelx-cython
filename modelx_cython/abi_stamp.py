"""The interpreter and native kernel layouts a compiled model was built for, checked when it is imported.

A compiled model's extension modules hold the layout of every ``cdef class`` and struct of the
kernel modules they cimport (spec key ``native_kernels``) and are built for one interpreter ABI.
Imported elsewhere they fail late and unclearly: an extension suffix of another interpreter is a
bare ``ModuleNotFoundError``; a kernel rebuilt with a changed ``.pxd`` gives at most Cython's
``RuntimeWarning: ... size changed`` and then reads its objects with the old layout.

The build writes ``_mx_abi.json`` (the Python version, ``EXT_SUFFIX``, whether the GIL is
disabled, and the sha256 of each kernel module's ``.pxd``) and puts a check before the first
statement of the package's ``__init__.py``.  Importing the package then raises ``ImportError``
naming what differs: another interpreter (version, extension suffix, GIL or free-threaded), or a
kernel whose ``.pxd`` is missing or not the one the model was compiled against.  The check uses
the standard library only and does not import the kernels (it finds them with
``importlib.util.find_spec``).
"""
import hashlib
import json
import pathlib
import sys
import sysconfig

ABI_FILE = '_mx_abi.json'
MARK = '# modelx-cython: interpreter and kernel check'


def _pxd_hash(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def stamp(kernels):
    """The stamp of this interpreter and of ``kernels`` (``{name: KernelModule}``)."""
    return {
        'python': list(sys.version_info[:2]),
        'implementation': sys.implementation.name,
        'ext_suffix': sysconfig.get_config_var('EXT_SUFFIX'),
        'gil_disabled': bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
        'kernels': {name: _pxd_hash(k.pxd) for name, k in sorted(kernels.items())},
    }


CHECK = f'''{MARK}
def _mx_check_abi():
    import hashlib, importlib.util, json, pathlib, sys, sysconfig
    here = pathlib.Path(__file__).resolve().parent
    want = json.loads((here / {ABI_FILE!r}).read_text(encoding='utf-8'))
    have = dict(python=list(sys.version_info[:2]), implementation=sys.implementation.name,
                ext_suffix=sysconfig.get_config_var('EXT_SUFFIX'),
                gil_disabled=bool(sysconfig.get_config_var('Py_GIL_DISABLED')))
    differ = [k for k in have if have[k] != want[k]]
    if differ:
        def name(d):
            return (f"{{d['implementation']}} {{d['python'][0]}}.{{d['python'][1]}}"
                    f"{{' free-threaded' if d['gil_disabled'] else ''}} ({{d['ext_suffix']}})")
        raise ImportError(f"compiled model {{__name__!r}} was built for {{name(want)}}; this "
                          f"interpreter is {{name(have)}} ({{', '.join(differ)}} differ): rebuild the "
                          f"model with this interpreter")
    for kernel, digest in want['kernels'].items():
        spec = importlib.util.find_spec(kernel)
        if spec is None or not spec.origin:
            raise ImportError(f"compiled model {{__name__!r}}: native kernel {{kernel!r}} is not "
                              f"importable")
        pxd = pathlib.Path(spec.origin).parent / (kernel.rsplit('.', 1)[-1] + '.pxd')
        if not pxd.is_file():
            raise ImportError(f"compiled model {{__name__!r}}: native kernel {{kernel!r}} has no "
                              f".pxd beside it ({{pxd}}) to check against the build")
        if hashlib.sha256(pxd.read_bytes()).hexdigest() != digest:
            raise ImportError(f"compiled model {{__name__!r}} was compiled against another "
                              f"{{kernel}}.pxd than the one at {{pxd}} (the layout of its classes "
                              f"and structs may differ): rebuild the model against this kernel")


_mx_check_abi()
del _mx_check_abi
'''


def install(package, kernels):
    """Write the stamp into ``package`` and the check at the top of its ``__init__.py``."""
    package = pathlib.Path(package)
    (package / ABI_FILE).write_text(json.dumps(stamp(kernels), indent=1, sort_keys=True),
                                    encoding='utf-8')
    init = package / '__init__.py'
    text = init.read_text(encoding='utf-8') if init.is_file() else ''
    if MARK in text:
        text = text[text.index('del _mx_check_abi\n') + len('del _mx_check_abi\n'):]
    init.write_text(CHECK + text, encoding='utf-8')
