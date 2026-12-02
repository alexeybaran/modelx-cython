"""Lower typed reductions using existing CST nodes and binding metadata."""
import libcst as cst

from .admission import untyped_entry


def formula_lines(formula):
    """Map a node of ``formula`` to its line in it (1 = the ``def`` line; 0 if not found)."""
    from libcst.metadata import MetadataWrapper, PositionProvider
    try:
        positions = MetadataWrapper(cst.Module(body=[formula]), unsafe_skip_copy=True).resolve(PositionProvider)
        first = positions[formula.name].start.line
    except Exception:        # a formula assembled by an earlier pass may not round-trip
        return lambda node: 0
    return lambda node: positions[node].start.line - first + 1 if node in positions else 0

