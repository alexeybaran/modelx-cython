"""Price a forward book and backward reserve, varying the trial discount factor.

Use a new directory per compiler and pass --reuse to time an existing build.
The entire policy vector must match the independent NumPy paths at every trial.
"""

import argparse
from contextlib import closing
import importlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import modelx as mx
import numpy as np


def projection(model, count, term):
    book = model.new_space("Book")
    book.npol = count
    book.term = term
    book.survival = np.linspace(.990, .999, count)
    book.face = np.arange(count, dtype=float) + 1000.
    book.df = .997
    book.new_cells("lives", "def lives(p,t): return 1. if t == 0 else lives(p,t-1) * survival[p]")
    book.new_cells("claims", "def claims(p,t): return lives(p,t) * (1.-survival[p]) * face[p]")
    book.new_cells("liability", """
def liability(p,t):
    return claims(p,t) if t == term-1 else claims(p,t) + df * liability(p,t+1)
""")
    return book


def build(work, name, cache, count):
    options = dict(kind="generic", trial_cache=cache, parameters={"npol": "Book.npol", "term": "Book.term"},
                   axes={"p": "npol", "t": "term"},
                   inputs={"survival": dict(source="Book.survival", shape=["npol"]),
                           "face": dict(source="Book.face", shape=["npol"]),
                           "df": dict(source="Book.df", trial=True)},
                   outputs={"opening": dict(cell="Book.liability", at={"t": 0})})
    work.mkdir(parents=True)
    with closing(mx.new_model(name)) as model:
        projection(model, count, 60)
        model.export(work / name)
    (work / "spec.py").write_text(repr(dict(prepared_loop=dict(planner=options))))
    (work / "sample.py").write_text(f"from {name} import mx_model\nmx_model.Book.liability(0,0)\n")
    start = perf_counter()
    subprocess.run([sys.executable, "-m", "modelx_cython", name, "--sample", "sample.py",
                    "--spec", "spec.py"], cwd=work, check=True)
    (work / "build_seconds").write_text(str(perf_counter() - start))


def measure(work, name, cache, term, repeats):
    model = importlib.import_module(name + "_cy").mx_model
    prepared = importlib.import_module(name + "_cy._mx_prepared_loop").PreparedReport
    book = model.Book
    book.term = term
    count = book.npol
    start = perf_counter()
    report = prepared(model)
    bind = perf_counter() - start

    def paths():
        lives = np.ones(count)
        decrement = 1. - book.survival
        claims = []
        for _ in range(term):
            claims.append(lives * decrement * book.face)
            lives *= book.survival
        return claims

    def vector(factor):
        rows = list(saved) if saved is not None else paths()
        pv = rows.pop()
        while rows:
            pv = rows.pop() + factor * pv
        return pv

    def native(factor):
        return report.run(trial={"df": factor})["opening"]

    saved = None
    start = perf_counter()
    reference = native(.997)
    first = perf_counter() - start
    np.testing.assert_array_equal(reference, vector(.997))
    if term == 60:
        with closing(mx.new_model()) as live:
            source = projection(live, count, term)
            for p in (0, 1, count // 2, count - 1):
                assert reference[p] == source.liability(p, 0)
    if cache == "retain":
        saved = paths()
    times = {"native": [], "numpy": []}
    operations = [("native", native), ("numpy", vector)]
    for i in range(repeats):
        factor = (.998, .996, .997)[i % 3]
        values = {}
        for label, fn in operations:
            start = perf_counter()
            values[label] = fn(factor)
            times[label].append(perf_counter() - start)
        np.testing.assert_array_equal(values["native"], values["numpy"])
        operations.reverse()
    result = dict(cache=cache, term=term, count=count, bind_s=bind, first_s=first, samples_s=times,
                  median_s={k: median(v) for k, v in times.items()}, memory=report.memory_stats(),
                  build_s=float((work / "build_seconds").read_text()))
    report.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--repeats", type=int, default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true")
    mode.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("Use a positive even number of trials")
    results = []
    for cache in ("retain", "recompute"):
        work = args.work.resolve() / cache
        name = "Trials" + cache.capitalize()
        if not args.reuse:
            build(work, name, cache, 1024)
        if not args.build_only:
            sys.path.insert(0, str(work))
            for term in (60, 360, 720):
                row = measure(work, name, cache, term, args.repeats)
                print(cache, term, row["memory"]["workspace_bytes"], row["median_s"], flush=True)
                results.append(row)
    if results:
        (args.work / "trials.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
