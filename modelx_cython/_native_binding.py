# SPDX-License-Identifier: LGPL-3.0-only
"""One build identity for an exported host, its projections and auxiliary scans."""

from hashlib import sha256
import json
import sysconfig

import Cython
from ._export_evidence import MANIFEST

class ReportSources(list):
    """Relative module paths plus the preflight for the generated setup script."""


def _digest(files):
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def seal_report(package, modules, units=None):
    """Bind all reports to the same inputs. Leave a Python host untouched."""
    paths = [package.parent / rel for rel in modules]
    reports = [p for p in paths if p.suffix == ".pyx"]
    helper = package / "_mx_prepared_inputs.py"
    if units is not None and helper.is_file():
        paths.append(helper)
    host = list(package.rglob("*.py")) if units is None else []
    inputs = [*paths, *host, *package.rglob("*.pxd"), *package.glob("_mx_loop_arithmetic.h")]
    manifest = package / MANIFEST
    if manifest.is_file():
        inputs.append(manifest)

    def hashes(files):
        return {p.relative_to(package.parent).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}

    sources = hashes(host) if host else {u.fqname: sha256(u.source.encode()).hexdigest() for u in units}
    record = dict(export=_digest(sources), generated=_digest(hashes(inputs)),
                  host="python" if host else "native", cython=Cython.__version__,
                  soabi=sysconfig.get_config_var("SOABI"))
    fingerprint = _digest(record)
    targets = {}
    for path in paths:
        name = ".".join(path.relative_to(package.parent).with_suffix("").parts)
        targets[name] = "report" if path in reports else "helper" if path == helper else "native"
        with path.open("a", encoding="utf-8") as file:
            file.write(f"\n_mx_native_id = {fingerprint!r}\n")
    for report in reports:
        with report.open("a", encoding="utf-8") as file:
            file.write(f"""
def _mx_verify_binding():
    from hashlib import sha256
    from importlib import import_module
    from importlib.machinery import EXTENSION_SUFFIXES
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parent.parent
    for filename, digest in {hashes(host)!r}.items():
        path = root / filename
        name = '.'.join(Path(filename).with_suffix('').parts).removesuffix('.__init__')
        loaded = sys.modules.get(name)
        if ((loaded is not None and Path(loaded.__file__).resolve() != path)
                or not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest):
            raise ImportError("Incompatible exported report source " + filename)
    for name, kind in {targets!r}.items():
        # A sibling scan can load first. The second import checks the pair.
        if name == __name__ or kind == "report" and name not in sys.modules:
            continue
        module = import_module(name)
        if (getattr(module, '_mx_native_id', None) != _mx_native_id or
                kind != 'helper' and not module.__file__.endswith(tuple(EXTENSION_SUFFIXES))):
            raise ImportError("Incompatible prepared report binding for " + name +
                              ". Rebuild the model and report together.")

_mx_verify_binding()
""")
        plan = package / ("_mx_scan_plan.json" if report.stem == "_mx_prepared_scan"
                          else "_mx_prepared_plan.json")
        data = json.loads(plan.read_bytes())
        data["native_binding"] = dict(record, fingerprint=fingerprint)
        plan.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        inputs.append(plan)
    result = ReportSources(modules)
    result.preflight = f"""
from hashlib import sha256
from pathlib import Path
import Cython
import sysconfig

if Cython.__version__ != {record['cython']!r} or sysconfig.get_config_var("SOABI") != {record['soabi']!r}:
    raise RuntimeError("Cython or Python ABI changed. Translate the prepared report again.")
for path, digest in {hashes(inputs)!r}.items():
    if sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Prepared report source changed at {{path}}. Translate the model again.")
"""
    return result
