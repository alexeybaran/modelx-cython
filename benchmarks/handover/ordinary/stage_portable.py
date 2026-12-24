"""Stage original SEC formulas, independent reports and physical benchmark books."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import shutil
import sys

import modelx as mx


def stage_book(source, book, product, points, copies):
    (book/(product+"_nomx")).mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.csv")):
        target = book/path.name
        if not path.name.endswith("_sec.csv"):
            shutil.copyfile(path,target)
            continue
        with path.open(newline="",encoding="utf-8-sig") as stream:
            reader=csv.DictReader(stream)
            fields=reader.fieldnames
            rows=list(reader)
        if "point_id" not in fields:
            shutil.copyfile(path,target)
            continue
        assert all(1 <= int(row["point_id"]) <= points for row in rows), path
        with target.open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            for block in range(copies):
                for row in rows:
                    result=dict(row,point_id=block*points+int(row["point_id"]))
                    for field in ("source_policy_id","policy_id"):
                        if block and result.get(field):
                            result[field]+=f"-copy{block}"
                    writer.writerow(result)
    with (book/"model_point_table_sec.csv").open(newline="",encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==len({row["point_id"] for row in rows})==points*copies
    assert len(rows)==len({row["policy_id"] for row in rows})


def stage(args, runner, model_dir, historical):
    product = model_dir.name
    files = args.work/"inputs"/product
    files.mkdir(parents=True, exist_ok=True)
    upstream = (args.upstream_builds/product).resolve()
    current = (args.candidate_builds/product).resolve()
    for build, mode in ((upstream, args.upstream_mode), (current, args.candidate_mode)):
        package, extension = ("_nomx_cy", "_mx_classes") if mode == "ordinary" else ("_nomx", "_mx_prepared_loop")
        binary = build/(product+package)
        if len(list(binary.glob(extension+"*.so"))) != 1:
            raise FileNotFoundError(f"Expected a single {extension} extension in {binary}")
    model=mx.read_model(model_dir)
    try:
        table=model.Data.model_point_table()
        ids=range(len(table)) if tuple(model.Projection.parameters)==("idx",) else table.index
        frames=[model.Projection[index].result_cf() for index in ids]
    finally:
        model.close()
    with (files/"live.pkl").open("wb") as stream:
        pickle.dump({"result_cf":frames},stream)
    points=len(frames)
    copies=args.copies
    if product in historical:
        copies,remainder=divmod(historical[product],points)
        assert not remainder, (product,historical[product],points)
    assert copies>0
    book=files/"book"
    stage_book(runner.parent,book,product,points,copies)
    return dict(upstream_build=str(upstream),candidate_build=str(current),reference_dir=str(files),
                upstream_mode=args.upstream_mode,candidate_mode=args.candidate_mode,
                runner=str(runner),book=str(book),policies=points*copies,copies=copies)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libraries",type=Path,required=True,help="The pinned upstream lifelib/libraries directory")
    parser.add_argument("--upstream-builds",type=Path,required=True)
    parser.add_argument("--candidate-builds",type=Path,required=True)
    parser.add_argument("--upstream-mode", choices=["ordinary", "prepared"], default="ordinary")
    parser.add_argument("--candidate-mode", choices=["ordinary", "prepared"], default="ordinary")
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--copies",type=int,default=10)
    parser.add_argument("--historical-counts",type=Path)
    parser.add_argument("products",nargs="*")
    args=parser.parse_intermixed_args()
    sys.setrecursionlimit(50000)
    args.libraries=args.libraries.resolve()
    args.upstream_builds=args.upstream_builds.resolve()
    args.candidate_builds=args.candidate_builds.resolve()
    args.work=args.work.resolve()
    historical={}
    if args.historical_counts:
        with args.historical_counts.open(newline="",encoding="utf-8") as stream:
            historical={row["product"]:int(row["policies"]) for row in csv.DictReader(stream)}
    args.work.mkdir(parents=True,exist_ok=True)
    manifest_path=args.work/"ordinary-manifest.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    known={path.name:(runner,path) for runner in sorted(args.libraries.glob("*lib/products/*/run_sec.py"))
           for path in sorted(runner.parent.glob("*_SEC")) if (path/"_system.json").is_file()}
    selected=args.products or sorted(known)
    for product in selected:
        manifest[product]=stage(args,*known[product],historical)
        manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
        print(product,manifest[product]["policies"],manifest_path,flush=True)


if __name__=="__main__":
    main()
