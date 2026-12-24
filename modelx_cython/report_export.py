# SPDX-License-Identifier: LGPL-3.0-only
"""Stage a selected native report alongside an intact exported Python package.

The ordinary CLI also translates the Cell methods. This entry point is for
hosts which want to leave those methods in the original exported Python.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

from ._native_binding import seal_report
from ._export_evidence import export_for_reports
from .builder import ModuleInfo
from .config import TransSpec
from .parser import ModuleVisitor
from .prepared_loops import stage_prepared_loop
from .report_contract import THRESHOLD_OPERATORS
from .tracer import MxCallTraceLogger


def stage_exported_report(package, model, settings, *, threshold=None):
    """Generate sources and a checked plan, optionally with a first-hit scan.

    The callers own the host-side economic rule mapping the first hit into
    a boundary. They provide the resulting vector at report binding time.
    """
    package = Path(package)
    module = package.name + '._mx_classes'
    if type(model).__module__.split('.')[0] != package.name:
        raise ValueError("The model must belong to the exported package")
    source = package / '_mx_classes.py'
    host = sys.modules.get(module)
    if host is None or Path(host.__file__).resolve() != source.resolve():
        raise ValueError("Load the exported Python classes from the package being staged")
    text = source.read_text(encoding='utf-8')
    spec = TransSpec(settings)
    options = spec.prepared_loop
    if not options:
        raise ValueError("Select outputs in prepared_loop before staging a report")
    if options["planner"].get("kind") == "generic":
        if threshold is not None:
            raise ValueError("A first-hit scan requires a monthly report")
        units = [SimpleNamespace(fqname=".".join(path.relative_to(package.parent).with_suffix("").parts),
                                 source=path.read_text(encoding="utf-8"))
                 for path in sorted(package.rglob("_mx_classes.py"))]
        return seal_report(package, [stage_prepared_loop(package, units, options, model)])
    visitor = ModuleVisitor(module, text)
    info = ModuleInfo(module, visitor, MxCallTraceLogger(package.name), spec)
    unit = SimpleNamespace(source=text, module_info=info, visitor=visitor, fqname=module)
    outputs = []
    if threshold is not None:
        scan = TransSpec(dict(settings, prepared_loop=threshold)).prepared_loop
        policy = options['planner']
        if (scan['space'] != options['space']
                or not any(scan['planner'].get(name) for name in THRESHOLD_OPERATORS)
                or not policy.get('bound_override')
                or policy['bound_override'] != scan['planner'].get('bound_override')):
            raise ValueError("The first-hit report must share the bound policy Cell")
        outputs.append(stage_prepared_loop(package, [unit], scan, model, scan=True))
    outputs.append(stage_prepared_loop(package, [unit], options, model))
    return seal_report(package, outputs)
