"""Screen independently pinned prototype evidence. No release decision is granted here."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

CPU = ("fast_python", "fast_recursive", "fast_loop", "cpp_cpu")
REQUIRED = {(name, "fp64") for name in CPU} | {
    ("cpp_cpu", "fp32"), ("cpp_gpu", "fp64"), ("cpp_gpu", "fp32")
}
MIN_SPEED = 0.90
MAX_RATIO = 1 / MIN_SPEED
SCOPES = ("kernel", "end_to_end")
SIDES = ("control", "precision", "unit", "n", "work")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


POC7_REVISION = "04ed423a047a0e8154727513223024a58da04fbe"
POC7_BOOKS = (
    ("myga", "myga-base", 11200, 16),
    ("va", "base-2", 6647, 20),
    ("ulsg", "ulsg-base", 9000, 15),
)


def require_poc7(cases):
    seen = set()
    required = set()
    for model, variant, n, outputs in POC7_BOOKS:
        name = f"cpp_cpu/poc7/P/{model}/{variant}/fp64/policies/{n}"
        required.add(name)
        c = cases.get(name, {})
        expected = dict(control="cpp_cpu", precision="fp64", unit="policies", n=n,
                        revision=POC7_REVISION, outputs=outputs, route="P")
        require(all(c.get(k) == v for k, v in expected.items()), f"Missing or changed {name}")
        require(type(c["outputs"]) is int and digest(c.get("work")) and c["work"] not in seen,
                f"Invalid work or output count {name}")
        seen.add(c["work"])
    require({k for k in cases if k.startswith("cpp_cpu/poc7/")} == required,
            "Expected one PoC 7 base per product")


def collect(inventory, plan, run):
    kind = inventory["kind"]
    require(kind in ("measured", "synthetic") and run["kind"] == kind, "Evidence kind mismatch")
    cases = inventory["cases"]
    require(isinstance(cases, dict) and isinstance(plan["cases"], dict) and
            set(cases) == set(plan["cases"]) and digest(plan["host"]), "Case mismatch or missing host")
    require({(c["control"], c["precision"]) for c in cases.values()} == REQUIRED,
            "Incomplete or unknown prototype/precision matrix")
    if kind == "measured":
        require_poc7(cases)
    groups, receipts = {}, set()
    for name, c in cases.items():
        require(all(isinstance(v, str) and v and v == v.strip() for v in (name, c["unit"])) and
                type(c["n"]) is int and c["n"] > 0, "Invalid case, unit or count")
        builds = plan["cases"][name]
        require(set(builds) == {"candidate", "previous"} and
                all(digest(v) for v in (c["work"], c["target"], *builds.values())), name)
        require(builds["candidate"] not in (c["target"], builds["previous"]), f"Self comparison {name}")
        for ref in ("aa", "target", "previous"):
            for p in ((1,) if c["control"] == "cpp_gpu" else (1, 2, 4, 8)):
                groups[name, ref, p] = {}

    for row in run["pairs"]:
        name, ref, p = row["case"], row["ref"], row["p"]
        key = name, ref, p
        require(type(p) is int and key in groups, f"Unexpected group {key}")
        c, series, i = cases[name], groups[key], row["i"]
        require(type(i) is int and 1 <= i <= 20 and i not in series, f"Invalid pair {key} {i}")
        require(row["order"] in ("AB", "BA"), "Invalid order")
        builds = plan["cases"][name]
        base = builds["previous"] if ref == "previous" else c["target"]
        for side, build in (("A", base), ("B", base if ref == "aa" else builds["candidate"])):
            x = row[side]
            label = f"{key} #{i} {side}"
            require(x["build"] == build and x["host"] == plan["host"] and type(x["n"]) is int and
                    all(x[k] == c[k] for k in SIDES), f"Workload, host or build mismatch {label}")
            cpu = x["worker_cpu_s"]
            require(type(x["processes"]) is int and x["processes"] == 1 and
                    isinstance(cpu, list) and len(cpu) == p and all(map(positive, cpu)), f"Workers {label}")
            if c["control"] == "cpp_gpu":
                require(x["device_complete"] is True, f"Unsynchronized GPU {label}")
            receipt = x["receipt"]
            require(digest(receipt) and receipt not in receipts, f"Invalid or reused receipt {label}")
            receipts.add(receipt)
            require(x["correct"] is True and x["consumed"] is True, f"Unverified output {label}")
            require(all(positive(x[k]) for k in SCOPES) and x["kernel"] <= x["end_to_end"],
                    f"Times {label}")
        series[i] = row
    return groups


def evaluate(inventory, plan, run):
    groups = collect(inventory, plan, run)
    code = run["code"]
    for k in ("previous", "added", "removed", "candidate"):
        require(type(code[k]) is int and code[k] >= 0, f"Invalid code.{k}")
    delta = code["added"] - code["removed"]
    require(code["previous"] + delta == code["candidate"] and code["removed"] <= code["previous"],
            "Inconsistent line counts")

    results, failures, holds, warnings = [], [], [], []
    single = {}
    for (name, ref, p), series in groups.items():
        c = inventory["cases"][name]
        gpu = c["control"] == "cpp_gpu"
        rows = list(series.values())
        require(len(rows) == 20 and sum(r["order"] == "AB" for r in rows) == 10,
                f"Incomplete or unbalanced {name} {ref} {p}T")
        for scope in SCOPES:
            label = f"{name} {ref} {p}T {scope}"
            ratios = sorted(r["B"][scope] / r["A"][scope] for r in rows)
            require(all(map(positive, ratios)), f"Invalid ratios {label}")
            m, upper = median(ratios), ratios[14]
            times = [median(r[side][scope] for r in rows) for side in ("A", "B")]
            if p == 1:
                single[name, ref, scope] = m, times
            m1, t1 = single[name, ref, scope]
            scale = m1 / m
            speed = times[0] / times[1]  # equal n, ratio of throughput based on median times
            if ref == "aa":
                if not (0.98 <= m <= 1.02 and upper <= 1.05):
                    holds.append(f"Unstable control {label}")
            else:
                # Equivalent to speed < MIN_SPEED, without rounding 1/(1/0.90) below the floor.
                if times[1] > times[0] / MIN_SPEED or m > MAX_RATIO:
                    failures.append(f"Regression {label}")
                elif upper > MAX_RATIO:
                    holds.append(f"Unstable upper tail {label}")
                if speed < 1 or m > 1:
                    warnings.append(f"Track loss {label}")
                if not gpu and scale < 0.95:
                    warnings.append(f"Review scaling {label}")
            summary = dict(case=name, ref=ref, p=p, scope=scope, m=m, upper15=upper,
                           slower_pairs=sum(r > 1 for r in ratios), throughput_ratio=speed,
                           **{k: c[k] for k in SIDES})
            if not gpu:
                summary["relative_scaling"] = scale
            for side, t, initial in zip(("A", "B"), times, t1):
                summary[side] = dict(seconds=t, units_s=c["n"] / t)
                if not gpu:
                    summary[side].update(speedup=initial / t, efficiency=initial / t / p)
                if scope == "end_to_end":
                    summary[side]["cpu_wall"] = median(
                        sum(r[side]["worker_cpu_s"]) / r[side][scope] for r in rows)
            results.append(summary)
    screen = "FAIL" if failures else "HOLD" if holds else "SCREEN_PASS"
    return dict(status="SYNTHETIC" if inventory["kind"] == "synthetic" else screen,
                numerical_screen=screen, release_approved=False, code=code, delta=delta,
                failures=failures, holds=holds, warnings=warnings, results=results)


def unique(items):
    d = dict(items)
    require(len(items) == len(d), "Duplicate JSON key")
    return d


def check(inventory, registry, evidence, inventory_pin, registry_pin):
    require(hashlib.sha256(inventory).hexdigest() == inventory_pin, "Inventory changed")
    require(hashlib.sha256(registry).hexdigest() == registry_pin, "Registry changed")
    run = json.loads(evidence, object_pairs_hook=unique)
    require(run["registry_sha256"] == registry_pin and run["inventory_sha256"] == inventory_pin,
            "Wrong campaign")
    return dict(inventory_sha256=inventory_pin, registry_sha256=registry_pin,
                **evaluate(json.loads(inventory, object_pairs_hook=unique),
                           json.loads(registry, object_pairs_hook=unique), run))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for f in ("inventory", "registry", "evidence"):
        cli.add_argument(f, type=Path)
    cli.add_argument("--inventory-sha256", required=True)
    cli.add_argument("--registry-sha256", required=True)
    args = cli.parse_args()
    try:
        result = check(args.inventory.read_bytes(), args.registry.read_bytes(), args.evidence.read_bytes(),
                       args.inventory_sha256, args.registry_sha256)
        print(json.dumps(result, indent=2, allow_nan=False))
        sys.exit({"SCREEN_PASS": 0, "SYNTHETIC": 3}.get(result["status"], 1))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as error:
        print(f"Invalid evidence: {error}", file=sys.stderr)
        sys.exit(2)
