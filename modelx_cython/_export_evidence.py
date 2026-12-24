# SPDX-License-Identifier: LGPL-3.0-only
"""Record live Space construction before modelx discards it during export."""

from hashlib import sha256
import json
from pathlib import Path

from ._formula_semantics import inert_space_formula


MANIFEST = "_mx_report_export.json"


def _sources(package):
    return {path.relative_to(package).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(package.rglob("*.py"))
            if path.name.startswith("_mx_") and not path.name.startswith("_mx_prepared_")}


def export_for_reports(model, path):
    """Export a live model with Space evidence into a previously unused path."""
    package = Path(path)
    if package.exists():
        raise FileExistsError(package)
    spaces = {}

    def collect(owner, prefix=""):
        for name, space in owner.spaces.items():
            path = prefix + name
            formula = space.formula
            spaces[path] = formula is None or inert_space_formula(formula.source)
            collect(space, path + ".")

    collect(model)
    model.export(package)
    (package / MANIFEST).write_text(
        json.dumps(dict(version=1, sources=_sources(package), static_spaces=spaces),
                   indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return package


def verified_spaces(package, spaces):
    manifest = package / MANIFEST
    if not manifest.is_file():
        return None
    evidence = json.loads(manifest.read_text(encoding="utf-8"))
    if evidence.get("version") != 1 or evidence.get("sources") != _sources(package):
        raise ValueError("Report export evidence is stale. Use export_for_reports on a fresh package")
    classified = evidence["static_spaces"]
    for name in spaces:
        if classified.get(name) is not True:
            raise ValueError(f"{name}: cannot verify dynamic Space construction. "
                             "Declare scenario-indexed data for a static Space or use ordinary Cells")
    return sha256(manifest.read_bytes()).hexdigest()
