"""Run the generic reference planner on exported formulas in a private build directory."""

import json
from pathlib import Path
import shutil
import sys


def _stage(work, study):
    pilot = study / "gpu-pilot"
    shutil.copyfile(study / "verified/derive.py", work / "derive.py")
    shutil.copyfile(pilot / "backends/reference/precision.py", work / "precision.py")
    shutil.copytree(pilot / "looptool", work / "looptool", ignore=shutil.ignore_patterns("__pycache__"))
    # The reference typing patch updates both neutral JSON and the C++ ABI.
    # Only the neutral export runs here.
    (work / "cpp").mkdir()
    shutil.copyfile(pilot / "backends/cpp/gen.py", work / "cpp/gen.py")


def make_plan(request, work):
    study = Path(request["study"])
    sys.path.insert(0, str(study / "end-to-end-trial/py"))
    from compiler import e, lower, patch, save, strict_types

    _stage(work, study)
    cfg = dict(name="model", model_dir=".", fold_references=True, space=request["space"],
               item_param=request["item_param"], time_param=request["time_param"],
               horizon_cell=request["horizon_cell"], dense_phases=request["dense_phases"])
    save(work / "model_config.json", cfg)
    save(work / "refs.json", {"refs": request["refs"]})
    save(work / "data.json", request["data"])
    save(work / "formulas.json", {cfg["space"]: request["formulas"]})
    results = request["results"]
    save(work / "results.json", dict(results, timing_policies=results["points"]))
    lower.typed_keys(work)
    patch(work / "precision.py", 'if op == "local": return bp',
          'if op in ("local","param"): return bp')
    strict_types(work)

    if not cfg['dense_phases']:
        try:
            e.run(work, sys.executable, "-E", "-s", "derive.py")
            return
        except RuntimeError:
            pass
    patch(work / "looptool/model.py", 'if c.kind == TIME and len(c.params) > 1:',
          '''if callee in model.cfg.get("dense_phases", {}):
            return callee, (GENERIC,), ("dense",)
        if len(c.params) > 1 and (c.kind == TIME or c.kind == KEYED and
                any(cells[n.func.id].kind == TIME for n in cell_calls(c.fdef, cells))):''')
    patch(work / "looptool/schedule.py", 'if callee.generic:',
          'if callee.generic and callee.cell.name not in cfg.get("dense_phases", {}):')
    patch(work / "looptool/schedule.py", 'raises_own = {k: month_raise(i) for k, i in insts.items()}',
          'raises_own = {k: any(isinstance(n, ast.Raise) for n in ast.walk(i.fdef)) for k, i in insts.items()}')
    patch(work / "looptool/schedule.py", 'for c in edges.get(k, ()) if pure.get(c))',
          'for c in edges.get(k, set()) | {d for _, d in insts[k].calls} if pure.get(c))')
    sys.path[:0] = [str(work), str(Path(__file__).parent)]
    from _demand_planner import export_report

    try:
        plan = export_report(work, request["math_refs"], fixed=True)
    except Exception as fixed_error:
        try:
            plan = export_report(work, request["math_refs"])
        except Exception as error:
            raise error from fixed_error
        plan["fallback_reason"] = str(fixed_error)
    (work / "schedule").mkdir(exist_ok=True)
    save(work / "schedule/model.json", plan)


if __name__ == "__main__":
    make_plan(json.load(sys.stdin), Path(sys.argv[1]))
