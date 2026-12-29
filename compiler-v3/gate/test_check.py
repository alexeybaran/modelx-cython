"""Synthetic fixtures only. No production benchmark data."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import check


def sha(value):
    return hashlib.sha256(value).hexdigest()


def encode(value):
    return json.dumps(value).encode()


def fixture():
    inventory = dict(kind="synthetic", cases={})
    registry = dict(host="e" * 64, cases={})
    pairs = []
    for control, precision in sorted(check.REQUIRED):
        name = f"synthetic-{control}-{precision}"
        gpu = control == "cpp_gpu"
        work = dict(control=control, precision=precision, unit="rows", n=1000, work=sha(name.encode()))
        inventory["cases"][name] = dict(**work, target="b" * 64)
        registry["cases"][name] = dict(previous="c" * 64, candidate="d" * 64)
        for ref in ("aa", "target", "previous"):
            for p in ((1,) if gpu else (1, 2, 4, 8)):
                for i in range(1, 21):
                    row = dict(case=name, ref=ref, p=p, i=i, order="AB" if i % 2 else "BA")
                    for side in ("A", "B"):
                        build = "c" if ref == "previous" else "b"
                        if side == "B" and ref != "aa":
                            build = "d"
                        receipt = sha(f"{name}-{ref}-{p}-{i}-{side}".encode())
                        row[side] = dict(**work, host=registry["host"], build=build * 64, processes=1,
                                         worker_cpu_s=[7 / p] * p, receipt=receipt, correct=True,
                                         consumed=True, kernel=4 / p, end_to_end=8 / p)
                        if gpu:
                            row[side]["device_complete"] = True
                    pairs.append(row)
    run = dict(kind="synthetic", inventory_sha256=sha(encode(inventory)),
               registry_sha256=sha(encode(registry)), pairs=pairs,
               code=dict(previous=200, added=20, removed=30, candidate=190))
    return inventory, registry, run


class Tests(unittest.TestCase):
    def setUp(self):
        self.inv, self.plan, self.run_data = fixture()
        self.pairs = self.run_data["pairs"]

    def report(self):
        return check.evaluate(self.inv, self.plan, self.run_data)

    def test_synthetic_only(self):
        a, b = encode(self.inv), encode(self.plan)
        result = check.check(a, b, encode(self.run_data), sha(a), sha(b))
        self.assertEqual((result["status"], result["delta"], len(result["results"])),
                         ("SYNTHETIC", -10, 132))
        self.assertEqual(result["numerical_screen"], "SCREEN_PASS")
        self.assertFalse(result["release_approved"])
        self.assertEqual(len(self.pairs), 1320)
        self.assertEqual(result["results"][-1]["B"]["speedup"], 8)
        self.run_data["kind"] = "measured"
        with self.assertRaises(ValueError):
            self.report()

    def test_bad_inputs(self):
        for field, wrong in (("correct", False), ("consumed", 1), ("processes", 2),
                             ("worker_cpu_s", [1, 1]), ("worker_cpu_s", [0]), ("host", "1" * 64),
                             ("work", "2" * 64), ("build", "3" * 64), ("kernel", 9),
                             ("n", 2000), ("unit", "months"), ("precision", "fp64"),
                             ("kernel", float("nan")), ("end_to_end", float("inf")),
                             ("receipt", self.pairs[0]["A"]["receipt"])):
            with self.subTest(field=field):
                side = self.pairs[1]["B"]
                old, side[field] = side[field], wrong
                with self.assertRaises(ValueError):
                    self.report()
                side[field] = old

    def test_bad_matrix(self):
        for field, wrong in (("i", 2), ("order", "BA"), ("p", 16), ("ref", "unknown")):
            old, self.pairs[0][field] = self.pairs[0][field], wrong
            with self.assertRaises(ValueError):
                self.report()
            self.pairs[0][field] = old
        self.pairs.pop()  # one missing 8-thread comparison
        with self.assertRaises(ValueError):
            self.report()

    def test_inventory_coverage(self):
        for key in ("synthetic-cpp_cpu-fp32", "synthetic-cpp_gpu-fp32"):
            inv, plan, run = fixture()
            plan["cases"].pop(key)
            with self.assertRaises(ValueError):
                check.evaluate(inv, plan, run)
            inv["cases"].pop(key)
            run["pairs"] = [r for r in run["pairs"] if r["case"] != key]
            with self.assertRaises(ValueError):
                check.evaluate(inv, plan, run)

    def test_gpu_completion(self):
        next(r for r in self.pairs if r["A"]["control"] == "cpp_gpu")["B"]["device_complete"] = False
        with self.assertRaises(ValueError):
            self.report()

    def test_bad_pin_or_code(self):
        a, b = encode(self.inv), encode(self.plan)
        with self.assertRaises(ValueError):
            check.check(a + b" ", b, encode(self.run_data), sha(a), sha(b))
        self.run_data["code"]["candidate"] += 1
        with self.assertRaises(ValueError):
            self.report()

    def test_noise(self):
        for row in self.pairs:
            if row["ref"] == "aa":
                row["B"]["kernel"] *= 1.03
        self.assertEqual(self.report()["numerical_screen"], "HOLD")

    def test_thresholds(self):
        for speed, verdict in [(0.900, "SCREEN_PASS"), (0.890, "FAIL"), (0.905, "SCREEN_PASS")]:
            for row in self.pairs:
                if row["ref"] == "previous" and row["p"] == 8:
                    row["B"]["kernel"] = row["A"]["kernel"] / speed
            result = self.report()
            self.assertTrue(result["warnings"])
            self.assertEqual(result["numerical_screen"], verdict)

    def test_one_gpu_regression(self):
        for row in self.pairs:
            if row["ref"] == "target" and row["case"] == "synthetic-cpp_gpu-fp32":
                row["B"]["end_to_end"] *= 1.12
        self.assertEqual(len(self.report()["failures"]), 1)

    def test_tail(self):
        for row in self.pairs:
            if row["ref"] == "target" and row["p"] == 2 and row["i"] <= 6:
                row["B"]["end_to_end"] *= 1.12
        self.assertEqual(self.report()["numerical_screen"], "HOLD")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--demo":
        folder = Path(sys.argv[2])
        folder.mkdir(exist_ok=False)
        inv, registry, run = fixture()
        for name, doc in (("inventory", inv), ("registry", registry), ("run", run)):
            (folder / f"synthetic_{name}.json").write_bytes(encode(doc))
        print(sha(encode(inv)), sha(encode(registry)))
    else:
        unittest.main()
