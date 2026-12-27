"""Join a statically admitted request to the actual U0 build."""

from modelx_cython.consts import FORMULA_PREF
from modelx_cython.parser import ModuleVisitor
from modelx_cython.typedefs import normalize_type

from ._emit import emit, inspect_abi
from ._ir import Unsupported
from ._plan import plan
from ._sample import prove_sample


_PYTHON_TYPES = {"bool": bool, "i64": int, "f64": float}


def preflight(sources, targets, spec, model_path, sample_path):
    lowering = plan(sources, targets, spec)
    if lowering.report is not None:
        from ._table_build import inspect_report

        return lowering, inspect_report(lowering, model_path, sources)
    proof = prove_sample(lowering, sources, model_path, sample_path)
    # U0 keeps keyword-called methods at the Python boundary, even when
    # the keyword call appears in a formula outside this request.
    keyword_calls = set().union(*(ModuleVisitor(name, source).kwarg_called_names
                                  for name, source in sources.items()))
    for cell, _ in _required_cells(lowering):
        if cell.site.cell in keyword_calls:
            raise Unsupported("keyword_call_abi", targets[0], site=cell.site)
    return lowering, proof


def _required_cells(lowering):
    """Every point in a nonempty demand interval must occur on a successful call."""
    root = lowering.roots[0]
    domains = {guard.args[0]: guard.args[1:] for guard in lowering.guards
               if guard.kind == "domain"}
    for cell in lowering.cells:
        start, stop = domains.get(cell.id, (0, 0))
        if cell.id == root.cell or start < stop:
            yield cell, stop


def finish(lowering, logger, module_infos):
    """Use the unmodified trace and the same declarations U0 will generate."""
    root = lowering.roots[0]
    for cell, stop in _required_cells(lowering):
        site = cell.site
        name = ".".join((site.module, site.cls, FORMULA_PREF + site.cell))
        observed = logger.cells_info.get(name)
        if observed is None or any(observed.max_args.get(axis, -1) < stop - 1 for axis in cell.axes):
            raise Unsupported("incomplete_sample_trace", root.target, site=site)
        if (observed.ret_type.is_array or normalize_type(observed.ret_type.value_type)
                is not normalize_type(_PYTHON_TYPES[cell.type])):
            raise Unsupported("trace_types_changed", root.target, site=site)
    return emit(lowering, inspect_abi(lowering, module_infos), mode="require")
