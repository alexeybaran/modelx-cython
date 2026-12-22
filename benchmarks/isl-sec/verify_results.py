"""Check saved SEC evidence offline. This does not rebuild or time native code."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PRODUCTS = set((HERE / "products.txt").read_text().split())
SCANS = {"ULB_UK_SEC", "WP_UK_SEC"}
EXCLUDE = {"emit_cuda.py", "emit_ilgpu.py"}


def check(ok, what):
    if not ok:
        raise ValueError(f"Verification failed for {what}")


def load(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def rows(root, name):
    with (root / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_sources(root):
    hashes = load(root, "generated-sha256")
    same = load(root, "same-code")
    audit = load(root, "audit")
    receipts = load(root, "verification")
    timings = load(root, "timings")
    check(len(PRODUCTS) == 19 and all(set(d) == PRODUCTS for d in
          [same, audit["products"], receipts, timings]), "product coverage")
    check(len(hashes) == 118, "generated file count")
    for name, v in receipts.items():
        check(v["shape"][0] * timings[name]["copies"] == timings[name]["policies"]
              and math.prod(v["shape"]) == v["padded_size"]
              and v["date_search"] == (name in SCANS), name)
        files = {"_mx_loop_arithmetic.h", "_mx_prepared_loop.pyx", "_mx_prepared_plan.json"}
        if name in SCANS:
            files.add("_mx_prepared_scan.pyx")
        check(set(same[name]) == files, f"{name} prior ISL files")
        for route in ("loop", "isl"):
            a = audit["products"][name][route]
            check(v[route]["exact_shipped"] and v[route]["max_aggregate_error"] == 0
                  and a["quantities"] == v["quantities"] and a["mode"] == "fixed", f"{name} {route}")
            if route == "isl":
                check(a["status"] == "ACYCLIC" and a["scheduler"] == "isl", name)
            base = f"generated/{name}/{route}/"
            check(a["plan_sha256"] == hashes[base + "_mx_prepared_plan.json"], base)
            for key in ("report", "scan") if name in SCANS else ("report",):
                check(a[key]["sha256"] == hashes[base + a[key]["file"]], base + key)
            for file in files:
                digest = hashlib.sha256((root / base / file).read_bytes()).hexdigest()
                check(hashes[base + file] == digest, base + file)
                if route == "isl":
                    check(same[name][file] == dict(final=digest, compiled_source=digest,
                                                  prior_isl=digest), f"previous ISL {name}/{file}")
    summary = load(root, "summary")
    check(sum(v["source_patch_reversed_and_equal"] for v in receipts.values())
          == summary["adjusted_sources_checked"] == 8, "adjusted sources")
    check(sum(v["nonpadding"] for v in receipts.values()) == summary["live_values"]
          and sum(v["shape"][0] for v in receipts.values()) == summary["shipped_policies"]
          and sum(t["policies"] for t in timings.values()) == summary["portfolio_size"], "portfolio")
    return summary


def verify_size(root):
    sizes = load(root, "size")
    files = rows(root, "size")
    check(len({(f["group"], f["file"]) for f in files}) == len(files), "duplicate size rows")
    check({f["file"] for f in files if f["group"] == "looptool"} >= EXCLUDE, "GPU emitters")
    adjusted = []
    for version in ("commit", "previous", "unified"):
        for f in files:
            physical, code, digest = (f[version + "_" + k] for k in ("physical", "code", "sha256"))
            if physical or code or digest:
                check(re.fullmatch("[0-9a-f]{64}", digest) and 0 <= int(code) <= int(physical), f["file"])
            if f["group"] == "generated":
                name, file = f["file"].split("/")
                path = root / "generated" / name / ("loop" if version == "commit" else "isl") / file
                check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, str(path))
        for group in ("modelx_cython", "looptool", "generated", "production"):
            groups = {"modelx_cython", "looptool"} if group == "production" else {group}
            for metric in ("physical", "code"):
                total = sum(int(f[version + "_" + metric] or 0) for f in files if f["group"] in groups)
                check(total == sizes[group][version][metric], f"{group} {version} {metric}")
        excluded = sum(int(f[version + "_code"]) for f in files
                       if f["group"] == "looptool" and f["file"] in EXCLUDE)
        adjusted.append(sizes["production"][version]["code"] - excluded)
    return adjusted


def verify_timings(root):
    # Use an isolated interpreter so compare_orders.py always runs its assertions.
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        shutil.copyfile(root / "timings.json", out / "timings.json")
        subprocess.run([sys.executable, "-I", "-S", HERE / "compare_orders.py", root, out],
                       check=True, stdout=subprocess.DEVNULL)
        for name in ("both-orders", "order-comparison"):
            check(rows(out, name) == rows(root, name), name)
        check(len(rows(out, "both-orders")) == 228, "observation count")
        summary = load(root, "order-summary")
        expected = load(out, "order-summary")
        # Different math libraries may round the geometric mean by one ulp.
        for block in ("primary", "mirrored", "combined"):
            for key in ("geomean", "projection_geomean"):
                check(math.isclose(summary[block].pop(key), expected[block].pop(key),
                                   rel_tol=1e-14), f"{block} {key}")
        check(summary == expected, "order-summary")
        return summary["combined"], rows(out, "order-comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=HERE / "results")
    root = parser.parse_args().results.resolve()
    summary = verify_sources(root)
    commit, previous, unified = verify_size(root)
    combined, products = verify_timings(root)
    print(f"Verified 118 generated files, 59 prior ISL matches, {summary['live_values']:,} "
          "cash flows in saved receipts and 228 exact timed aggregates.")
    print(f"Code lines excluding only emit_cuda.py and emit_ilgpu.py: "
          f"commit {commit:,}, previous ISL {previous:,}, unified ISL {unified:,}")
    print(f"{'Product':20} {'Policies':>8} {'Commit s':>9} {'ISL s':>9} {'Paired':>9} {'ISL wins':>9}")
    for p in products:
        print(f"{p['product']:20} {int(p['policies']):8,d} {float(p['combined_loop_s']):9.3f} "
              f"{float(p['combined_isl_s']):9.3f} {float(p['combined_paired']):8.3f}x "
              f"{p['isl_pair_wins']:>7}/6")
    print(f"Sum of product medians {combined['commit_s']:.3f} s vs {combined['isl_s']:.3f} s "
          f"({combined['isl_change_pct']:+.2f}%). Paired speedup is median commit/ISL.")


if __name__ == "__main__":
    main()
