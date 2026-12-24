"""Measure fresh ordinary or prepared SEC reports against independent frames.

Use upstream run_sec.py's portfolio layout and check both report tables.
"""
from pathlib import Path
import ast
import gc
import hashlib
import importlib
import json
import os
import pickle
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.setrecursionlimit(50000)
name, kind = sys.argv[1:3]
root = Path(os.environ.get("ORDINARY_WORK", Path.cwd()))
out = root / os.environ.get("RUN", kind) / name
out.mkdir(parents=True, exist_ok=True)
jp = "_JP_" in name
package = name + "_nomx"
binary_package = package + "_cy"
jp_o1 = (kind in {"ordinary","one-pass"} and os.environ.get("JP_CONTROL","o1") == "o1")
manifest = os.environ.get("ORDINARY_MANIFEST")
allow_tolerance = os.environ.get("ORDINARY_BENCH_TOLERANCE") == "financial"
if manifest:
    settings = json.loads(Path(manifest).read_text())[name]
    orig_pkg, new_pkg, references, source, book = map(Path,(settings[key] for key in
        ("upstream_build","candidate_build","reference_dir","runner","book")))
    count, copies = settings["policies"], settings["copies"]
    modes = {side: settings.get(key, "ordinary") for side, key in
             (("upstream", "upstream_mode"), ("current", "candidate_mode"))}
else:
    modes = dict.fromkeys(("upstream", "current"), "ordinary")
    upstream = Path(os.environ["UP"])
    archive = Path(os.environ["A"])
    frozen = Path(os.environ["F"])
    japan = Path(os.environ["J"])
    orig_pkg = ((archive / "japan/upstream-jp/build" if jp_o1 else japan / "up3build") if jp else archive / "up") / name
    new_pkg = root / os.environ.get("ORDINARY_BUILD","builds") / name
    references = frozen / "full/public" / name
    products = json.loads((frozen/"jp.json").read_text()) if jp else None
    if products is None:
        reports = os.environ.get("SEC_BENCHMARK_SOURCES")
        if reports is None:
            reports = Path(importlib.util.find_spec("current").origin).parent
        products = json.loads((Path(reports)/"reports.json").read_text())
    source = upstream / products[name]["product"] / "run_sec.py"
    if kind in {"ordinary", "one-pass"}:
        timing = archive / "recur" / name / "timing"
        book = timing / "book"
        receipt = json.loads((timing / "verified.json").read_text())
        count, copies = receipt["n"], receipt["copies"]
    elif kind == "large" and jp:
        book = {
            "Annuity_JP_SEC": Path(os.environ["R"]) / "annuity-book",
            "Endowment_JP_SEC": archive / "tuned/scaled" / name,
        }.get(name, archive / "japan/upstream-jp/scaled" / name)
        if (japan / "books" / name).is_dir():
            book = japan / "books" / name
        receipt = json.loads((book / "book.json").read_text())
        count, copies = receipt["policies"], receipt["copies"]
    elif kind == "large":
        receipt = json.loads((archive / "scale10k" / name / "verified.json").read_text())
        count, copies = receipt["n"], receipt["copies"]
        book = archive / "replicated" / name / "books" / str(copies)
    else:
        raise ValueError(f"Unknown kind {kind!r}")

control_book = os.environ.get("ORDINARY_CONTROL_BOOK")
if control_book:
    book = Path(control_book)
    receipt = json.loads((book / "book.json").read_text())
    assert receipt["product"] == name
    count, copies = receipt["policies"], receipt["copies"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_report(path):
    tree = ast.parse(path.read_text())
    scope = dict(np=np, pd=pd)
    def compile_statements(statements):
        return compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec")
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "add":
            exec(compile_statements([stmt]), scope)
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) in ("COUNTS", "PER_POLICY"):
            exec(compile_statements([stmt]), scope)
    target, = [x for x in ast.walk(tree) if isinstance(x, ast.Assign)
               and ast.unparse(x.targets[0]) == "block"
               and ast.unparse(x.value).startswith("pd.DataFrame(total")]
    branch, = [x for x in tree.body if isinstance(x, ast.If) and target in x.body]
    select, = [x for x in ast.walk(branch) if isinstance(x, ast.Assign)
               and ast.unparse(x.targets[0]) == "columns" and "df.columns" in ast.unparse(x)]
    selection = compile_statements([select])
    lines = []
    for stmt in branch.body[branch.body.index(target):]:
        if (isinstance(stmt, ast.Assign)
                and ast.unparse(stmt.targets[0]) in ("block", "years", "annual", "counts")) or (
                isinstance(stmt, (ast.Expr, ast.For)) and "annual.insert(" in ast.unparse(stmt)):
            lines.append(stmt)
    assert len(lines) >= 4 and "annual.insert" in ast.unparse(lines[-1])
    reporting = compile_statements(lines)
    def columns(frame):
        env = dict(scope, df=frame)
        exec(selection, env)
        return env["columns"]
    def report(total, labels):
        env = dict(scope, total=total, columns=labels)
        exec(reporting, env)
        return env["block"], env["annual"]
    return scope["add"], columns, report, "\n".join(ast.unparse(x) for x in [select, *lines])


add, columns, report, expression = extract_report(source)


def clocks():
    return time.process_time_ns(), time.perf_counter_ns()


def cpu_quota_state():
    state = {}
    for name in ("cpu.max", "cpu.stat"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            state[name] = path.read_text().splitlines()
    return state


def worker(side):
    folder = orig_pkg if side == "upstream" else new_pkg
    ordinary = modes[side] == "ordinary"
    module = binary_package if ordinary else package
    sys.path.insert(0, str(folder))
    model = getattr(importlib.import_module(module+"._mx_model"), "_c_"+name)
    native = importlib.import_module(module + ("._mx_classes" if ordinary else "._mx_prepared_loop"))
    extension = Path(native.__file__)
    assert extension.parent == folder/module and extension.suffix == ".so"
    scan = None
    if not ordinary:
        scan_name = module + "._mx_prepared_scan"
        if importlib.util.find_spec(scan_name):
            scan = importlib.import_module(scan_name)
        if jp:
            from japan import prepare_report
        else:
            from benchmark import loop_report
    if not manifest and jp and side == "upstream":
        if jp_o1:
            assert (orig_pkg/"ordinary.ok").is_file()
            source_binary = japan / "up3build" / name / binary_package
        else:
            assert (orig_pkg/"done").is_file()
            source_binary = archive / "japan/upstream-jp/build" / name / binary_package
        for generated in ("_mx_classes.c", "_mx_sys.c"):
            assert sha(orig_pkg/binary_package/generated) == sha(source_binary/generated)
    with (references/"live.pkl").open("rb") as stream:
        refs = pickle.load(stream)["result_cf"]
    assert count == len(refs)*copies
    expected_columns = columns(refs[0])
    assert all(list(frame.columns) == list(refs[0].columns) for frame in refs)
    frames = [frame[expected_columns].to_numpy() for frame in refs]
    horizon = max(map(len, frames))
    expected = np.zeros((horizon,len(expected_columns)))
    norm = np.zeros_like(expected)
    for _ in range(copies):
        for frame in frames:
            add(expected,norm,frame)
    desired = report(expected,expected_columns)
    reading = None

    def audit(event, args):
        if event == "open" and reading is not None and isinstance(args[0],str) and args[0].endswith(".csv"):
            reading.add(args[0])

    sys.addaudithook(audit)
    print(json.dumps(dict(side=side, mode=modes[side], binary=sha(extension),
                          scan_binary=sha(Path(scan.__file__)) if scan else None, columns=expected_columns,
                          months=horizon,years=len(desired[1]), monthly_values=expected.size,
                          annual_values=desired[1].size)),flush=True)
    for _ in sys.stdin:
        gc.collect()
        reading = set()
        start = clocks()
        m = model()
        m.path = book/package
        table = m.Data.model_point_table()
        assert len(table) == count
        loaded = clocks()
        if ordinary:
            key = {label:i for i,label in enumerate(table.index)}
            gc.freeze()
            if kind == "one-pass":
                total = comp = labels = None
            else:
                horizons = {}
                for label,i in key.items():
                    horizons[label] = m.Projection[i].proj_len()
                    del m.Projection[i]
                    gc.collect()
                total = np.zeros((max(horizons.values()),0))
                comp = labels = None
            gc.freeze()
            ready = clocks()
            for label,i in key.items():
                proj = m.Projection[i]
                frame = proj.result_cf()
                if labels is None:
                    labels = columns(frame)
                    total = np.zeros((len(frame) if kind == "one-pass" else len(total),len(labels)))
                    comp = np.zeros_like(total)
                elif kind == "one-pass" and len(frame) > len(total):
                    padding = ((0, len(frame)-len(total)), (0,0))
                    total = np.pad(total,padding)
                    comp = np.pad(comp,padding)
                add(total,comp,frame[labels].to_numpy())
                del proj,frame,m.Projection[i]
                gc.collect()
        else:
            if jp:
                prepared = prepare_report(native, m, scan=scan)
            else:
                prepared = loop_report(name, module, m)
            ready = clocks()
            fields = list(native.QUANTITIES)
            labels = columns(pd.DataFrame(columns=fields))
            totals = prepared.totals(count).T
            total = totals[:, [fields.index(label) for label in labels]]
            block_tail = total[horizon:]
            total = total[:horizon]
        projected = clocks()
        block,annual = report(total,labels)
        end = clocks()
        opened, reading = reading, None
        if ordinary:
            gc.unfreeze()
        else:
            tolerance = dict(atol=1e-6, rtol=1e-10) if allow_tolerance else dict(atol=0., rtol=0.)
            np.testing.assert_allclose(block_tail, 0., equal_nan=False, **tolerance)
        assert (book/"model_point_table_sec.csv").resolve() in {Path(p).resolve() for p in opened}
        assert labels == expected_columns
        errors=[]
        for actual, expected_frame in zip((block,annual),desired):
            pd.testing.assert_frame_equal(actual,expected_frame,check_exact=not allow_tolerance,
                                          rtol=1e-10,atol=1e-6,
                                          check_index_type=True,check_column_type=True)
            assert np.isfinite(actual.to_numpy()).all()
            errors.append(float(np.max(np.abs(actual.to_numpy()-expected_frame.to_numpy()))))
        record = dict(side=side,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      csv_files=sorted({Path(p).name for p in opened}),
                      max_error=max(errors),report_sha256=[hashlib.sha256(v.to_numpy().tobytes()).hexdigest() for v in (block,annual)])
        for label, (first,last) in zip(("point_table","setup","projection","tables","total"),
                                      ((start,loaded),(loaded,ready),(ready,projected),(projected,end),(start,end))):
            for i, unit in enumerate(("cpu_s","wall_s")):
                record[label+"_"+unit]=(last[i]-first[i])*1e-9
        print(json.dumps(record),flush=True)
        del table,m,block,annual,total
        if ordinary:
            del comp
            if kind != "one-pass":
                del horizons
        else:
            del prepared,totals,block_tail


def run():
    assert len(os.sched_getaffinity(0)) == 1
    result = dict(product=name,kind=kind,policies=count,copies=copies,affinity=list(os.sched_getaffinity(0)),
                  worker_sha256=sha(Path(__file__)),runner_sha256=sha(source),book_path=str(book),
                  control_book=bool(control_book),csv={p.name:sha(p) for p in sorted(book.glob("*.csv"))},
                  report_builder=expression,samples=[],cpu_quota_before=cpu_quota_state(),
                  tolerance=dict(rtol=1e-10,atol=1e-6) if allow_tolerance else None)
    if not manifest and not jp and kind in {"ordinary","one-pass"}:
        original = json.loads((archive/"e2e/ordinary"/name/"verified.json").read_text())
        if not control_book:
            assert result["csv"] == original["csv"]
    workers = {}
    try:
        for side in ("upstream","current"):
            p = workers[side] = subprocess.Popen([sys.executable,__file__,name,kind,side],
                                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            line = p.stdout.readline()
            if not line:
                raise RuntimeError((name,side,p.wait()))
            result[side] = json.loads(line)
        if not manifest and not jp and kind in {"ordinary","one-pass"}:
            assert result["upstream"]["binary"] == original["upstream"]["binary"]
        order = ["upstream","current"]
        if sum(map(ord,name))%2:
            order.reverse()
        for pair in range(1,1+int(os.environ.get("REPS", "5"))):
            observations = []
            for side in order:
                p = workers[side]
                print(pair,file=p.stdin,flush=True)
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError((name,side,p.wait()))
                record = json.loads(line)
                result["samples"].append(dict(pair=pair,**record))
                observations.append(record)
                (out/"partial.json").write_text(json.dumps(result,indent=2)+"\n")
                print(name,count,kind,pair,side,round(record["total_wall_s"],4),
                      round(record["total_cpu_s"],4),flush=True)
            if set(modes.values()) == {"ordinary"}:
                assert observations[0]["csv_files"] == observations[1]["csv_files"]
            if not allow_tolerance:
                assert observations[0]["report_sha256"] == observations[1]["report_sha256"]
            order.reverse()
        result["cpu_quota_after"] = cpu_quota_state()
        (out/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
    finally:
        for p in workers.values():
            p.stdin.close()
            p.wait()


if __name__ == "__main__":
    if len(sys.argv) > 3:
        worker(sys.argv[3])
    else:
        run()
