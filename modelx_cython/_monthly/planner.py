# SPDX-License-Identifier: LGPL-3.0-only
"""One front end for both monthly execution strategies."""

from . import schedule
from .accesses import Unsupported
from .calls import prepare_calls
from .capture import capture
from .export_schedule import Exporter
from .model import Model, TypeInfer, specialise


def export_report(request, *, fixed):
    """Bind, specialize and type the selected formulas before choosing their order."""
    model = Model(request if fixed else dict(request, dense_phases={}))
    prepare_calls(model)
    instances, roots = specialise(model, prefixes=fixed)
    TypeInfer(model, instances).run()
    exporter = Exporter(model, instances, roots)
    if not fixed:
        return exporter.demand()

    scheduled = schedule.build(model, instances, roots)
    # A varying key on a recursive path needs storage. Reuse an existing
    # integer capacity from the ordinary Cell declaration, and re-prove the
    # schedule with that axis. Do not densify stateless helpers.
    domains = request.get("sized_monthly_domains", {})
    dense = request.get("dense_phases", {})
    if inferred := sorted((scheduled.needs_dense & domains.keys()) - dense.keys()):
        updated = dict(request, dense_phases={**dense, **{name: domains[name] for name in inferred}})
        plan = export_report(updated, fixed=True)
        plan["inferred_dense_phases"] = sorted(set(inferred) | set(plan.get("inferred_dense_phases", ())))
        return plan
    if request.get("capture_events"):
        rewrite = capture(scheduled, request)
        if rewrite is None:
            raise Unsupported("capture_events requires an eligible, strictly historical policy-date read")
        updated, records = rewrite
        plan = export_report(updated, fixed=True)
        plan["captures"] = records
        return plan
    if scheduled.problems:
        raise Unsupported("; ".join(dict.fromkeys(scheduled.problems)))
    return exporter.fixed(scheduled)
