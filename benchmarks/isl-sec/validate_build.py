"""Check rebuilt artifacts against the recorded source inputs before benchmarking."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

reference = Path(__file__).resolve().parent / "results"
work = Path(os.environ["WORK"])
prior = Path(os.environ["PREVWORK"])
exports = json.loads((reference / "export-sha256.json").read_bytes())
generated = json.loads((reference / "generated-sha256.json").read_bytes())


def verify(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Source mismatch at {path}. Expected {expected}, got {digest}")
    return digest


def product(name):
    for rel, expected in exports[name].items():
        verify(work / name / "loop" / rel, expected)
    same = {}
    for rel, expected in generated.items():
        _, model, variant, file = rel.split("/")
        if model != name:
            continue
        path = Path(name) / variant / (name + "_nomx_cy") / file
        digest = verify(work / path, expected)
        if variant == "isl":
            old = verify(prior / path, expected)
            same[file] = dict(final=digest, compiled_source=digest, prior_isl=old)
    return same


def size_contract(rows, candidate):
    if not candidate:
        return rows
    # Candidate accounting may add or change compiler source. Keep every
    # generated-source and pinned original/prior measurement under comparison.
    contract = []
    for row in rows:
        if row["group"] == "modelx_cython":
            row = {key: value for key, value in row.items() if not key.startswith("unified_")}
            if not any(value for key, value in row.items() if key not in ("group", "file")):
                continue
        contract.append(row)
    return contract


if __name__ == "__main__":
    if len(sys.argv) > 1:
        product(sys.argv[1])
    else:
        matches = {name: product(name) for name in exports}
        if matches != json.loads((reference / "same-code.json").read_bytes()):
            raise ValueError("Different prior or current ISL sources")
        (work / "same-code.json").write_text(json.dumps(matches, indent=2) + "\n")
        def size_rows(root):
            with (root / "size.csv").open(newline="") as f:
                return list(csv.DictReader(f))
        candidate = os.environ.get("ISLMC_CANDIDATE")
        if size_contract(size_rows(work), candidate) != size_contract(size_rows(reference), candidate):
            raise ValueError("Production or generated code changed. Compare the two size.csv files.")
        count_scope = "pinned source counts" if candidate else "all source counts"
        print(f"Verified {sum(map(len, exports.values()))} export and binding files, "
              f"{len(generated)} generated sources and plans, previous ISL and {count_scope}.")
