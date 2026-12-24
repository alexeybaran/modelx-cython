"""Qualify full Japanese SEC exports against live result_cf frames.

Use an independent upstream reference for both adjusted and unmodified models. See JAPAN.md. Run only on trusted model sources and reference files.
"""
import argparse
from contextlib import closing
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


# Benchmark contracts only. Each entry describes an unchanged upstream model.
FIXED = {
    "Annuity": dict(capture_events=True, reuse_budget_bytes=8192),
    "Cancer": dict(policy_bounds={"cycle_months": [1, 24]}),
    "Endowment": dict(reuse_budget_bytes=4464),
    "FXWholeLife": dict(bind_horizon=True, bind_policy_cells=["target_month"]),
    "IncomeTerm": dict(policy_bounds={"guar_m": [24, 60], "t_entry": [0, 120],
                                      "duration_mth_init": [-120, 898], "term_m": [12, 840]}),
    "LTC": dict(policy_bounds={"annuity_max": [2, 10]}, triangular_phases=["care_surv"]),
    "Medical": {},
    "Term": dict(memoized_keys=["premium_mth_pp_k", "prem_rate_m_k"]),
}
DYNAMIC = {"Annuity": "pols_if_frac", "WholeLife": "pols_if_apl"}
ADJUSTED = {
    **FIXED,
    "Medical": dict(reuse_budget_bytes=4608),
    "Term": dict(memoized_keys=[*FIXED["Term"]["memoized_keys"], "pool_survival"]),
    "FXWholeLife": dict(**FIXED["FXWholeLife"], reuse_budget_bytes=1384, bound_override="target_month"),
    "WholeLife": dict(memoized_keys=["loan_apl_pp", "loan_pp", "apl_fail_month"], reuse_budget_bytes=8192),
}
FLAGS = "-O1 -g0 -ffp-contract=off -fno-fast-math"
NATIVE_FLAGS = FLAGS.replace("-O1", "-O3 -march=native")


def prepare(root, work, name, *, reference=None):
    """Keep the live reference independent of any changes to the candidate."""
    import modelx as mx

    parent = root / "lifelib/libraries/jplib/products"
    product, = parent.glob(f"*/{name}")
    for path in [*product.parent.glob("*.csv"), product.parent / "spec_sec.py"]:
        shutil.copyfile(path, work / path.name)
    with closing(mx.read_model(product)) as model:
        model.export(work / (name + "_nomx"))
        if reference is not None:
            def inputs(folder):
                return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in folder.glob("*.csv")}

            if inputs(work) != inputs(reference):
                raise ValueError(f"CSV inputs differ from the reference for {name}")
            return
        frames = []
        for i in range(len(model.Data.model_point_table())):
            frames.append(model.Projection[i].result_cf())
            del model.Projection[i]
    with (work / "live.pkl").open("wb") as file:
        pickle.dump({"result_cf": frames}, file)


def build(dest, mode, *, native=False):
    flags = FLAGS.replace("-O1", "-O3") if mode == "demand" else FLAGS
    if native:
        flags = NATIVE_FLAGS
    env = dict(os.environ, CFLAGS=flags, CXXFLAGS=flags)
    with (dest.parent / "build.log").open("w") as log:
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                       cwd=dest.parent, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    importlib.invalidate_caches()
    return importlib.import_module(dest.name + "._mx_prepared_loop")


def prepare_report(report, model, *, scan=None, verify=False):
    """Bind the FX target date from the same observation as the original Cell."""
    projection, data = model.Projection, model.Data
    if scan is None:
        return report.PreparedLoop(projection)
    count = len(data.model_point_table())
    # Keep the original validated exclusive projection end for formula
    # reads. The target scan itself includes that end as a possible hit.
    stops = np.fromiter((projection[row].proj_len() + 1 for row in range(count)),
                        dtype=np.int64, count=count)
    starts = stops.copy()
    enabled = np.flatnonzero(data.target_on())
    starts[enabled] = np.fromiter((projection[int(row)].t_entry() for row in enabled),
                                  dtype=np.int64, count=len(enabled))
    dates = scan.PreparedLoop(projection, stops).first_at_or_above(starts, 1.)
    dates = np.where(dates >= 0, dates, stops)
    if verify:
        np.testing.assert_array_equal(dates, [projection[i].target_month() for i in range(count)])
    return report.PreparedLoop(projection, dates)


def compare(report, model, frames, *, scan=None):
    prepared = prepare_report(report, model, scan=scan, verify=True)
    shape = len(frames), len(report.QUANTITIES), max(map(len, frames))
    expected = np.zeros(shape)
    for i, frame in enumerate(frames):
        if list(report.QUANTITIES) != list(frame.columns) or list(frame.index) != list(range(len(frame))):
            raise AssertionError(f"Unmatched report labels at policy {i}")
        active = np.s_[:, :len(frame)]
        values = frame.to_numpy(dtype=np.float64).T
        expected[i, :, :len(frame)] = values
    # Portfolio aggregation can use any reduction tree within the SEC
    # comparison tolerance. The policy cube is still checked independently.
    total = np.sum(expected, axis=0)
    for _ in range(2):
        np.testing.assert_allclose(prepared.shipped(), expected, rtol=1e-10, atol=1e-6, equal_nan=False)
    for reduce in (prepared.totals, prepared.compensated_totals):
        np.testing.assert_allclose(reduce(len(frames)), total, rtol=1e-10, atol=1e-6, equal_nan=False)
    return hashlib.sha256(expected.tobytes()).hexdigest(), prepared.workspace_bytes


def refusal(call):
    try:
        call()
    except ValueError as exc:
        return exc.args[0]
    raise AssertionError("Invalid input accepted")


def invalid_inputs(model, report, plan, write, header, rows, *, scan=None):
    results = {}
    for column, value in (("sex", "invalid"), ("issue_age", "-1")):
        first = rows[0].copy()
        first[header.index(column)] = value
        write([first, *rows[1:]])
        reference = refusal(lambda: model().Projection[0].result_cf())
        actual = refusal(lambda: prepare_report(report, model(), scan=scan).shipped())
        # Host Data validation propagates its own message. A lowered raise
        # reports the policy, error flag and failing projection Cell ID.
        if actual != reference:
            ids = plan["errors"]["cell_ids"]
            if actual != (0, plan["errors"]["flags"].get("RAISE", 8), ids["proj_len"]):
                raise AssertionError((column, reference, actual))
        results[column] = {"reference": reference, "prepared": actual}
    return results


def qualify(source, work, product, mode, *, models=None):
    from full_export import stage
    name = product + "_JP_SEC"
    if mode == "prepare":
        prepare(source, work, name)
        return
    source = source / name
    with (source / "live.pkl").open("rb") as file:
        frames = pickle.load(file)["result_cf"]
    months = max(map(len, frames))
    if mode == "adjusted":
        spec = ADJUSTED[product]
        scan = None
        if product == "FXWholeLife":
            scan = dict(space="Projection", planner=dict(spec, months=months + 1, horizon_cell="target_month",
                        bind_policy_cells=["proj_len"], quantities={"hit": "target_hit"}, first_at_or_above="hit"))
        with TemporaryDirectory(dir=work.parent) as temp:
            prepare(models, Path(temp), name, reference=source)
            model, dest = stage(Path(temp), work, name, "isl", spec, months, scan=scan)
        return verify(model, dest, "isl", frames, native=True, target_scan=scan is not None)
    if mode == "reject":
        message = refusal(lambda: stage(source, work, name, "isl", {}, months))
        if "Fixed ISL report unavailable" not in message or DYNAMIC[product] not in message:
            raise AssertionError(message)
        (work / "refusal.txt").write_text(message + "\n", encoding="utf-8")
        return {"name": name, "refused": DYNAMIC[product]}
    model, dest = stage(source, work, name, mode, FIXED[product] if mode == "isl" else {}, months)
    return verify(model, dest, mode, frames)


def verify(model, dest, mode, frames, *, native=False, target_scan=False):
    work = dest.parent
    plan = json.loads((dest / "_mx_prepared_plan.json").read_bytes())
    if (plan.get("mode", plan.get("scheduler")) != mode or "fallback_reason" in plan
            or bool(plan["month"]["cells"]) != (mode == "isl")):
        raise AssertionError("Unexpected report engine")
    report = build(dest, mode, native=native)
    scan = importlib.import_module(dest.name + "._mx_prepared_scan") if target_scan else None
    digest, workspace = compare(report, model(), frames, scan=scan)
    if (workspace is not None) != (mode == "isl"):
        raise AssertionError("Unexpected projection workspace contract")
    table = work / "model_point_table_sec.csv"
    original = table.read_bytes()
    with table.open(newline="", encoding="utf-8") as file:
        header, *rows = csv.reader(file)

    def write(records):
        with table.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([header, *records])

    try:
        write(reversed(rows))
        compare(report, model(), frames[::-1], scan=scan)
        errors = invalid_inputs(model, report, plan, write, header, rows, scan=scan)
    finally:
        table.write_bytes(original)
    if compare(report, model(), frames, scan=scan) != (digest, workspace):
        raise AssertionError("Rebinding changed the results or projection workspace")
    result = dict(name=work.name, engine=mode, policies=len(frames), columns=len(report.QUANTITIES),
                  months=max(map(len, frames)), policy_months=sum(map(len, frames)), values=sum(f.size for f in frames),
                  phases=len(plan["month"]["cells"]), prefixes=plan.get("isl_prefixes", []),
                  demand_cells=len(plan.get("demand_cells", [])), workspace_bytes=workspace, cube_sha256=digest,
                  source_sha256=hashlib.sha256((dest / "_mx_classes.py").read_bytes()).hexdigest(),
                  refusals=errors)
    (work / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "isl", "reject", "demand", "adjusted"])
    parser.add_argument("--models", type=Path, help="adjusted lifelib checkout, used only with adjusted")
    parser.add_argument("source", type=Path, help="lifelib checkout for prepare, trusted reference directory otherwise")
    parser.add_argument("work", type=Path, help="new output directory")
    parser.add_argument("products", nargs="*", help="optional subset, e.g. Cancer LTC")
    args = parser.parse_args()
    if (args.mode == "adjusted") != (args.models is not None):
        parser.error("Provide --models exactly when using adjusted")
    cases = {"prepare": {**FIXED, **DYNAMIC}, "isl": FIXED, "demand": DYNAMIC, "reject": DYNAMIC,
             "adjusted": ADJUSTED}
    selected = args.products or list(cases[args.mode])
    if not set(selected).issubset(cases[args.mode]):
        parser.error(f"Choose from {list(cases[args.mode])} for this mode")
    sys.setrecursionlimit(30000)
    for product in selected:
        work = args.work.resolve() / (product + "_JP_SEC")
        work.mkdir(parents=True)
        result = qualify(args.source.resolve(), work, product, args.mode, models=args.models)
        print(product, args.mode, result or "ready", flush=True)


if __name__ == "__main__":
    main()
