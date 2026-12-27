"""Join a statically admitted loop request to the ordinary U0 build."""

from dataclasses import dataclass

from modelx_cython.builder import ModuleInfo
from modelx_cython.config import TransSpec
from modelx_cython.consts import FORMULA_PREF, MX_SPACE_MOD
from modelx_cython.parser import ModuleVisitor
from modelx_cython.tracer import MxCallTraceLogger, ReturnTypeInfo
from modelx_cython.typedefs import normalize_type

from ._emit import emit, inspect_abi
from ._ir import Unsupported
from ._plan import plan


_PYTHON_TYPES = {"bool": bool, "i64": int, "f64": float}


@dataclass(frozen=True)
class _StaticTypes:
    arg_types: dict
    max_args: dict
    ret_type: ReturnTypeInfo


def _static_types(lowering):
    for cell in lowering.cells:
        site = cell.site
        fqname = ".".join((site.module, site.cls, FORMULA_PREF + site.cell))
        yield fqname, _StaticTypes({axis: int for axis in cell.axes}, {},
                                   ReturnTypeInfo(_PYTHON_TYPES[cell.type])), site


@dataclass(frozen=True)
class Translation:
    lowering: object
    abi: object
    fragments: object

    def apply_static_types(self, logger):
        """Use proved types for untraced Cells and check trace evidence when present."""
        target = self.lowering.roots[0].target
        for fqname, static, site in _static_types(self.lowering):
            observed = logger.cells_info.get(fqname)
            if observed is None:
                logger.cells_info[fqname] = static
                continue
            same_args = list(observed.arg_types) == list(static.arg_types) and all(
                normalize_type(actual) == normalize_type(static.arg_types[name])
                for name, actual in observed.arg_types.items())
            if (not same_args or observed.ret_type.is_array
                    or normalize_type(observed.ret_type.value_type)
                    != normalize_type(static.ret_type.value_type)):
                raise Unsupported("trace_types_changed", target, site.key, site)

    def check_abi(self, module_infos):
        if inspect_abi(self.lowering, module_infos) != self.abi:
            root = self.lowering.roots[0]
            site = next(cell.site for cell in self.lowering.cells if cell.id == root.cell)
            raise Unsupported("abi_changed", root.target, site=site)


def preflight(sources, targets, spec, finalize_modules):
    """Build and validate the native fragments without importing the model."""
    lowering = plan(sources, targets, spec)
    logger = MxCallTraceLogger(next(iter(sources)).split(".")[0])
    spec = TransSpec(spec)
    for fqname, static, _ in _static_types(lowering):
        logger.cells_info[fqname] = static
    modules = {}
    selected = {cell.site.module for cell in lowering.cells}
    for module, source in sources.items():
        if module.endswith("." + MX_SPACE_MOD) or module in selected:
            visitor = ModuleVisitor(module, source)
            modules[module] = ModuleInfo(module, visitor, logger, spec)
    finalize_modules(modules)
    abi = inspect_abi(lowering, modules)
    return Translation(lowering, abi, emit(lowering, abi, mode="require"))
