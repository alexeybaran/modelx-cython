"""Public export adapter for the pinned SEC benchmark's build.export API."""
import ast
import json
from textwrap import dedent

ENTRY = """
import sys
sys.setrecursionlimit(20000)
from modelx_cython.cli import entry_point_main
entry_point_main()
"""

# Exercise every published report call on each shipped policy for mx2cy tracing.
SAMPLE = """
from {name}_nomx import mx_model

for row in range(len(mx_model.Data.model_point_table())):
    policy = mx_model.Projection[row]
    for month in range(policy.proj_len()):
        for method, keys in {calls!r}:
            values = [getattr(policy, key) if isinstance(key, str) else key for key in keys]
            getattr(policy, method)(month, *values)
"""


def reachable_cells(space, report):
    """Follow local formula references from the SEC columns and policy horizon."""
    columns = json.loads(report.read_text())["calls"].values()
    todo = {"proj_len", *(column[0] for column in columns)}
    visited = set()
    cells = space.cells
    while todo:
        current = todo.pop()
        visited.add(current)
        formula = ast.parse(dedent(cells[current].formula.source))
        todo.update(node.id for node in ast.walk(formula)
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id in cells and node.id not in visited)
    return visited, set(cells) - visited
