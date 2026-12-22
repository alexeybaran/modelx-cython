"""Run the generic reference planner on exported formulas in a private build directory."""

import json
from pathlib import Path
import shutil
import sys


def _stage(work, study):
    # Both isolated interpreters must use the invoking compiler's engine.
    shared = work / "modelx_cython"
    shared.mkdir()
    (shared / "__init__.py").touch()
    for filename in ("_isl.py", "consts.py"):
        shutil.copyfile(Path(__file__).with_name(filename), shared / filename)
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
               horizon_cell=request["horizon_cell"], dense_phases=request["dense_phases"],
               start_cell=request.get("start_cell"))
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
          '''if len(c.params) > 1 and (c.kind == TIME or c.kind == KEYED and
                any(cells[n.func.id].kind == TIME for n in cell_calls(c.fdef, cells))):''')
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
