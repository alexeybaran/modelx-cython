"""Run alternating CSV-to-report benchmarks for products in a portable manifest."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    parser.add_argument("--reps",type=int,default=5)
    parser.add_argument("--financial-tolerance",action="store_true")
    parser.add_argument("products",nargs="*")
    args=parser.parse_intermixed_args()
    manifest=args.manifest.resolve()
    output=args.output.resolve()
    selected=args.products or sorted(json.loads(manifest.read_text()))
    assert args.reps>0
    assert args.cpu in os.sched_getaffinity(0)
    output.mkdir(parents=True,exist_ok=True)
    paired=Path(__file__).with_name("paired.py")
    env=dict(os.environ,ORDINARY_WORK=str(output),ORDINARY_MANIFEST=str(manifest),
             REPS=str(args.reps),RUN="portable",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             ORDINARY_BENCH_TOLERANCE="financial" if args.financial_tolerance else "exact")
    with (output/"portable-summary.csv").open("w",newline="",encoding="utf-8") as stream:
        summary=csv.writer(stream)
        summary.writerow(["product","policies","pairs","upstream_kpol_s","candidate_kpol_s",
                          "elapsed_speedup","cpu_speedup","maximum_report_abs_error"])
        for product in selected:
            subprocess.run(["taskset","-c",str(args.cpu),sys.executable,str(paired),
                            product,"ordinary"],env=env,check=True)
            receipt=json.loads((output/"portable"/product/"verified.json").read_text())
            medians={}
            for side in ("current","upstream"):
                subset=[s for s in receipt["samples"] if s["side"]==side]
                medians[side]={clock:statistics.median(s["total_"+clock] for s in subset)
                               for clock in ("wall_s","cpu_s")}
            upstream,current=medians["upstream"],medians["current"]
            count=receipt["policies"]
            summary.writerow([product,count,args.reps,count/upstream["wall_s"]/1000,
                              count/current["wall_s"]/1000,upstream["wall_s"]/current["wall_s"],
                              upstream["cpu_s"]/current["cpu_s"],
                              max(s["max_error"] for s in receipt["samples"])])
            stream.flush()


if __name__=="__main__":
    main()
