"""Count the implementation once in each source tree. Report generated Cython separately.

Run after build with the same environment as run.sh. PREVMC optionally points
to the earlier ISL tree. Its planner defaults to ISLPLAN unless PREVPLAN is
given. PREVWORK optionally supplies that build's generated report sources.
"""

import ast
import csv
import hashlib
import json
import os
from pathlib import Path


def count(path):
    data = path.read_bytes()
    source = data.decode("utf-8")
    lines = source.splitlines()
    doc = set()
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    first = node.body[0]
                    doc.update(range(first.lineno, first.end_lineno + 1))
    code = sum(1 for n, text in enumerate(lines, 1)
               if text.strip() and not text.lstrip().startswith("#") and n not in doc)
    return dict(physical=len(lines), code=code, sha256=hashlib.sha256(data).hexdigest())


def production(compiler, planner):
    trees = {
        "modelx_cython": (Path(compiler) / "modelx_cython", {".py", ".pxd"}),
        "looptool": (Path(planner) / "devnotes/platform-study/gpu-pilot/looptool", {".py"}),
    }
    return {group: {f.name: count(f) for f in root.iterdir()
                    if f.is_file() and f.suffix in suffixes}
            for group, (root, suffixes) in trees.items()}


def generated(work, route):
    files = {}
    for name in Path(__file__).with_name("products.txt").read_text().split():
        package = Path(work) / name / route / (name + "_nomx_cy")
        expected = {"_mx_prepared_loop.pyx"}
        if name in {"ULB_UK_SEC", "WP_UK_SEC"}:
            expected.add("_mx_prepared_scan.pyx")
        actual = {f.name for f in package.glob("*.pyx")}
        if expected != actual:
            raise ValueError(f"Check the generated files for {name} in {package}. Found {sorted(actual)}")
        for f in actual:
            files[f"{name}/{f}"] = count(package / f)
    return files


def summarize(trees):
    summary = {}
    rows = []
    for group in ("modelx_cython", "looptool", "generated"):
        files = {key: tree.get(group, {}) for key, tree in trees.items()}
        summary[group] = {
            key: {metric: sum(v[metric] for v in paths.values()) for metric in ("physical", "code")}
            for key, paths in files.items() if paths
        }
        for name in sorted(set().union(*files.values())):
            row = dict(group=group, file=name)
            for key, paths in files.items():
                for metric in ("physical", "code", "sha256"):
                    row[f"{key}_{metric}"] = paths.get(name, {}).get(metric)
            rows.append(row)
    summary["production"] = {
        key: {metric: sum(summary[g][key][metric] for g in ("modelx_cython", "looptool"))
              for metric in ("physical", "code")}
        for key in trees
    }
    return summary, rows


def main():
    work = Path(os.environ["WORK"])
    planner = os.environ["ISLPLAN"]
    trees = {"commit": production(os.environ["OLDMC"], os.environ["OLDPLAN"])}
    if "PREVMC" in os.environ:
        trees["previous"] = production(os.environ["PREVMC"], os.getenv("PREVPLAN", planner))
        if "PREVWORK" in os.environ:
            trees["previous"]["generated"] = generated(os.environ["PREVWORK"], "isl")
    trees["unified"] = production(os.environ["ISLMC"], planner)
    candidate = os.environ.get("ISLMC_CANDIDATE")
    if candidate:
        package = Path(os.environ["ISLMC"]) / "modelx_cython"
        for file in sorted(package.rglob("*.py")):
            relative = file.relative_to(package)
            if len(relative.parts) > 1 and relative.parts[0] != "tests":
                trees["unified"]["modelx_cython"][relative.as_posix()] = count(file)
    trees["commit"]["generated"] = generated(work, "loop")
    trees["unified"]["generated"] = generated(work, "isl")
    summary, rows = summarize(trees)
    summary["method"] = {
        "production": "Top-level modelx_cython .py and .pxd plus top-level looptool .py. "
                      "Excludes tests, packaging, benchmark scripts and staged copies.",
        "generated": "19 report kernels and two fund-date scans, separate from production.",
        "code": "Physical lines excluding blank lines, comment-only lines and Python AST docstrings. "
                "Only .py files have Python docstrings stripped.",
        "missing": "Blank CSV fields indicate a file absent from that version or unavailable prior output.",
    }
    if candidate:
        summary["method"]["production"] += " Includes candidate compiler subpackages."
    with (work / "size.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (work / "size.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["production"]))


if __name__ == "__main__":
    main()
