"""Build one isolated M1 fixture artifact in a fresh directory."""
import argparse
from pathlib import Path
import shutil

from .fixture import make
from .planner import export, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("python", "cpp", "cpp-batch", "cuda"))
    parser.add_argument("contract", choices=("report", "recursive"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("F0", "F1", "F2"), default="F0")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--schedule", choices=("forward", "ordinary", "reverse"), default="forward")
    args = parser.parse_args()
    if args.target == "cpp-batch" and args.contract != "report":
        parser.error("Batch delivery requires the report contract")
    model = make(args.variant)
    try:
        plan = prepare(model, args.contract, profile=args.profile, schedule=args.schedule,
                       native=args.target != "python")
    finally:
        model.close()
    dest = args.output.resolve()
    if Path(__file__).resolve().parents[2] in dest.parents:
        parser.error("Choose an output directory outside this checkout")
    dest.mkdir(parents=True, exist_ok=False)
    if args.target == "python":
        export(plan, dest)
    elif args.target.startswith("cpp"):
        from .cpp import emit

        source = emit(plan, dest, batch=args.target == "cpp-batch")
        if args.contract == "report" and args.target == "cpp":
            hosts = Path(__file__).resolve().parents[1] / "native"
            for name in ("mx.h", "check.sh", "check.ps1", "static-check.sh", "verify.c", "forecast.cpp", "dashboard.c"):
                shutil.copyfile(hosts / name, dest / name)
            shutil.copyfile(source, dest / "mx.cpp")
    else:
        from .cuda_build import build

        build(plan, dest)
    print(plan["identity"], dest)


if __name__ == "__main__":
    main()
