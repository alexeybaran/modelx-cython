"""Replay the versioned delivery boundary against a small independent ledger."""

import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from m1.results import emit_config, open_model, write_book


_WORKER = r"""
#include <cmath>
#include <cstdint>
#include <vector>

using row_data = std::vector<double>;

extern "C" int32_t mxn_v1_bind(uint32_t months, const double *, uint32_t tau,
                               const double *in, uint64_t n, void **out) noexcept {
    *out = nullptr;
    if (tau || n != months + 1) return 1;
    for (uint64_t i = 0; i < n; ++i)
        if (!std::isfinite(in[i])) return 1;
    try {
        *out = new row_data(in, in + n);
    } catch (...) {
        return 2;
    }
    return 0;
}

extern "C" void mxn_v1_close(void *row) noexcept {
    delete static_cast<row_data *>(row);
}

extern "C" int32_t mxn_v1_project(const void *row, double *out, uint64_t n,
                                  uint64_t outputs) noexcept {
    const auto &in = *static_cast<const row_data *>(row);
    if (n != (in.size() - 1) * 2) return 1;
    for (size_t t = 0; t + 1 < in.size(); ++t) {
        double cost = in[0] * in[t + 1];
        if (outputs & 1) out[2 * t] = cost;
        if (outputs & 2) {
            if (cost > 30) return 2;
            out[2 * t + 1] = 20.0 - cost;
        }
    }
    return 0;
}
"""

_CXX_CLIENT = r"""
#include "results.h"
#include <cassert>
#include <memory>

int main(int argc, char **argv) {
    assert(argc == 5);
    assert(mxr_report_count_v1() == 2);
    const mxr_schema_v1 *schema = nullptr;
    assert(mxr_describe_v1(0, &schema) == MXR_OK && schema->field_count == 12);
    mxr_model_v1 *model = nullptr;
    assert(mxr_open_v1(argv[1], &model) == MXR_OK);
    mxr_result_v1 *result = nullptr;
    const char *names[] = {"policy_cost", "monthly_cash"};
    assert(mxr_run_v1(model, names, 2, &result) == MXR_OK);
    mxr_retain_v1(result);
    std::shared_ptr<mxr_result_v1> retained(result, mxr_release_v1);
    mxr_release_v1(result);
    mxr_view_v1 view{};
    assert(mxr_column_v1(retained.get(), "policy_cost", "point_id", &view) == MXR_OK);
    assert(view.length == 3 && view.type == MXR_I64 && view.stride_bytes == sizeof(int64_t));
    auto ids = static_cast<const int64_t *>(view.data);
    assert(mxr_rebind_v1(model, argv[2]) == MXR_OK);
    assert(mxr_run_v1(model, names, 1, &result) == MXR_OK);
    assert(mxr_column_v1(result, "monthly_cash", "cost", &view) == MXR_INVALID && !view.data);
    assert(mxr_column_v1(result, "policy_cost", "cost", &view) == MXR_OK);
    auto costs = static_cast<const double *>(view.data);
    assert(view.length == 3 && view.type == MXR_F64);
    assert(mxr_rebind_v1(model, argv[3]) == MXR_OK);
    auto failed = result;
    assert(mxr_run_v1(model, names + 1, 1, &failed) == MXR_FAILED && !failed);
    assert(mxr_rebind_v1(model, argv[4]) == MXR_INVALID);
    failed = result;
    assert(mxr_run_v1(model, names, 1, &failed) == MXR_INVALID && !failed);
    assert(mxr_rebind_v1(model, argv[2]) == MXR_OK);
    assert(mxr_run_v1(model, names, 1, &failed) == MXR_OK);
    mxr_release_v1(failed);
    mxr_close_v1(model);
    assert(ids[0] == (INT64_C(1) << 60) + 7 && ids[1] == -9);
    assert(costs[0] == 0 && costs[1] == 36 && costs[2] == 22);
    mxr_release_v1(result);
}
"""

_C_CLIENT = r"""
#include "results.h"
#include <assert.h>
#include <stddef.h>

int main(void) {
    const mxr_schema_v1 *schema = NULL;
    assert(mxr_describe_v1(1, &schema) == MXR_OK);
    assert(schema->schema_version == 1 && schema->field_count == 3);
    assert(schema->fields[0].type == MXR_U64 && schema->fields[0].is_key);
    assert(mxr_describe_v1(2, &schema) == MXR_INVALID && schema == NULL);
    return 0;
}
"""

_EXTERNAL = tuple(f"stage_{i}" for i in range(9))
_REPORTS = {
    "monthly_cash": {"reduction": "monthly_sum", "columns": {
        **{name: (name, "currency") for name in _EXTERNAL},
        "cost": ("Projection.cost", "currency"), "net": ("Projection.net", "currency"),
    }},
    "policy_cost": {"reduction": "policy_sum", "columns": {
        "cost": ("Projection.cost", "currency"),
    }},
}

_ROWS = (
    (2**60 + 7, 3, (), (2, 0, 2.5, 3), tuple(range(1, 28))),
    (-9, 2, (), (3, 7, 5), tuple(range(50, 68))),
    (12, 0, (), (1,), ()),
)


@unittest.skipUnless(shutil.which("cl.exe" if os.name == "nt" else "c++"), "requires a C++17 compiler")
class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = os.environ.get("MXR_TEST_OUT")
        if archive:
            Path(archive).mkdir(parents=True, exist_ok=True)
            cls.root = Path(tempfile.mkdtemp(prefix="delivery-", dir=archive))
        else:
            folder = tempfile.TemporaryDirectory()
            cls.addClassCleanup(folder.cleanup)
            cls.root = Path(folder.name)
        stage = cls.root / "staged"
        stage.mkdir()
        manifest = {"binding_identity": "1" * 64, "inputs": [{"axis": None}, {"axis": "t"}],
                    "outputs": ["Projection.cost", "Projection.net"]}
        config, schema = emit_config(manifest, _REPORTS, source_id="formula-v1",
                                     build_id="boundary-test", max_months=3, passthrough=_EXTERNAL)
        (stage / "results_config.inc").write_text(config, encoding="utf-8")
        (stage / "worker.cpp").write_text(_WORKER, encoding="utf-8")
        (stage / "client.cpp").write_text(_CXX_CLIENT, encoding="utf-8")
        (stage / "client.c").write_text(_C_CLIENT, encoding="utf-8")
        source = Path(__file__).with_name("results.cpp").resolve()
        if os.name == "nt":
            cls.dll_name = "prepared.dll"
            cls.executable = ".exe"
            cl = ["cl.exe", "/nologo", "/W4", "/WX", "/I" + str(source.parent), "/MT"]
            cpp = [*cl, "/std:c++17", "/EHsc", "/fp:strict", "/utf-8"]
            cls.build([*cpp, "/LD", "/I.", str(source), "worker.cpp", "/Fe:prepared.dll"], stage)
            cls.build([*cpp, "client.cpp", "prepared.lib", "/Fe:consumer.exe"], stage)
            cls.build([*cl, "/std:c11", "client.c", "prepared.lib", "/Fe:discovery.exe"], stage)
        else:
            cls.dll_name = "libprepared.so"
            cls.executable = ""
            cpp = ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + str(source.parent)]
            cls.build([*cpp, "-fPIC", "-fvisibility=hidden", "-shared", "-I.", str(source),
                       "worker.cpp", "-o", cls.dll_name], stage)
            link = ["-L.", "-lprepared", "-Wl,-rpath,$ORIGIN"]
            cls.build([*cpp, "client.cpp", *link, "-o", "consumer"], stage)
            cls.build(["cc", "-std=c11", "-I" + str(source.parent), "client.c", *link,
                       "-o", "discovery"], stage)
        cls.initial = write_book(cls.root / "book-a.bin", schema, _ROWS)
        first = _ROWS[0]
        changed = (*first[:3], (4, *first[3][1:]), first[4])
        cls.rebound = write_book(cls.root / "book-b.bin", schema, (_ROWS[2], _ROWS[1], changed))
        cls.empty = write_book(cls.root / "empty.bin", schema, ())
        _, stale = emit_config({**manifest, "binding_identity": "2" * 64}, _REPORTS,
                               source_id="formula-v1", build_id="boundary-test",
                               max_months=3, passthrough=_EXTERNAL)
        cls.incompatible = write_book(cls.root / "stale-program.bin", stale, _ROWS)
        cls.late_invalid = write_book(cls.root / "bad-values.bin", schema, (
            _ROWS[0], (*_ROWS[1][:3], (float("inf"), *_ROWS[1][3][1:]), _ROWS[1][4]),
        ))
        cls.unrequested_input = write_book(cls.root / "bad-prebound.bin", schema, (
            _ROWS[0], (*_ROWS[1][:4], (float("inf"), *_ROWS[1][4][1:])),
        ))
        cls.unrequested_root = write_book(cls.root / "bad-net.bin", schema, (
            (14, 1, (), (2, 20), tuple(range(9))),
        ))
        cls.truncated = cls.root / "truncated.bin"
        cls.truncated.write_bytes(cls.initial.read_bytes()[:-1])
        cls.hash = hashlib.sha256((stage / cls.dll_name).read_bytes()).hexdigest()
        cls.installed = stage.rename(cls.root / "installed")
        cls.image = cls.installed / cls.dll_name

    @staticmethod
    def build(command, directory):
        subprocess.run(command, cwd=directory, check=True)

    def _python_check(self, method):
        if os.name != "nt":
            getattr(self, method)()
            return
        # ctypes keeps the DLL loaded. Let Windows release it before fixture cleanup,
        # including when a test failure retains a result owner in its traceback.
        paths = ("image", "initial", "rebound", "empty", "incompatible", "late_invalid",
                 "truncated", "unrequested_root", "unrequested_input")
        fixture = {name: str(getattr(self, name).resolve()) for name in paths}
        subprocess.run([sys.executable, "-B", "-m", "m1.test_results", "--python-check",
                        method, self.hash, json.dumps(fixture)],
                       cwd=Path(__file__).resolve().parents[1], check=True)

    def test_schema_selection_order_and_rebind(self):
        self._python_check("_check_schema_selection_order_and_rebind")

    def _check_schema_selection_order_and_rebind(self):
        self.assertEqual(self.initial.read_bytes()[72:], self.incompatible.read_bytes()[72:])
        with self.assertRaises(ValueError):
            open_model(self.image, self.incompatible)
        with patch.dict(os.environ, {"PATH": ""}), open_model(self.image, self.initial) as model:
            self.assertEqual(model.reports, tuple(_REPORTS))
            with self.assertRaises(ValueError):
                model.run(["Projection.cost"])
            joint = model.run(["policy_cost", "monthly_cash"])
            detail = joint["policy_cost"]
            cash = joint["monthly_cash"]
            self.assertEqual(tuple(cash), ("month", *_EXTERNAL, "cost", "net"))
            self.assertEqual(tuple(detail), ("input_position", "point_id", "cost"))
            self.assertEqual(detail.schema["point_id"], ("q", "id", True))
            self.assertEqual(cash.schema["cost"], ("d", "currency", False))
            self.assertEqual(cash.schema_version, 1)
            self.assertEqual(cash["month"].tolist(), [0, 1, 2])
            self.assertEqual(cash["cost"].tolist(), [21, 20, 6])
            self.assertEqual(cash["net"].tolist(), [19, 20, 14])
            for i, name in enumerate(_EXTERNAL):
                self.assertEqual(cash[name].tolist(), [51 + 2*i, 69 + 2*i, 19 + i])
            self.assertEqual(detail["input_position"].tolist(), [0, 1, 2])
            self.assertEqual(detail["point_id"].tolist(), [2**60 + 7, -9, 12])
            self.assertEqual(detail["cost"].tolist(), [11, 36, 0])
            self.assertEqual(sum(detail["cost"]), sum(cash["cost"]))
            for name, expected in joint.items():
                separate = model.run([name])
                self.assertEqual(list(separate), [name])
                self.assertEqual({key: separate[name][key].tolist() for key in expected},
                                 {key: expected[key].tolist() for key in expected})
            with self.assertRaises(KeyError):
                cash["Projection.cost"]
            for names in ([], ["Projection.cost"], ["monthly_cash", "monthly_cash"]):
                with self.assertRaises(ValueError):
                    model.run(names)
            with self.assertRaises(AttributeError):
                getattr(ctypes.CDLL(str(self.image)), "mxn_v1_project")
            assert joint.identity["request_mask"] == 3
            for invalid in (self.incompatible, self.late_invalid, self.truncated, "\0"):
                with self.assertRaises(ValueError):
                    model.rebind(invalid)
                with self.assertRaises(ValueError):
                    model.run(["policy_cost"])
                self.assertEqual(detail["cost"].tolist(), [11, 36, 0])
                model.rebind(self.initial)
                self.assertEqual(model.run(["policy_cost"]).identity["book"], joint.identity["book"])
            model.rebind(self.rebound)
            new = model.run(["policy_cost"])
            self.assertNotEqual(new.identity["book"], joint.identity["book"])
            self.assertEqual(new.identity["build"], joint.identity["build"])
            self.assertEqual(new["policy_cost"]["point_id"].tolist(), [12, -9, 2**60 + 7])
            self.assertEqual(new["policy_cost"]["cost"].tolist(), [0, 36, 22])
            held = detail["cost"][1:]
            self.assertTrue(held.readonly)
            model.rebind(self.empty)
            self.assertEqual(model.run(["monthly_cash"])["monthly_cash"]["month"].tolist(), [])
        del joint, detail, cash, expected
        gc.collect()
        self.assertEqual(held.tolist(), [36, 0])
        self.assertEqual(hashlib.sha256(self.image.read_bytes()).hexdigest(), self.hash)

    def test_only_selected_roots_are_demanded(self):
        self._python_check("_check_only_selected_roots_are_demanded")

    def _check_only_selected_roots_are_demanded(self):
        with open_model(self.image, self.unrequested_root) as model:
            self.assertEqual(model.run(["policy_cost"])["policy_cost"]["cost"].tolist(), [40])
            for names in (["monthly_cash"], ["policy_cost", "monthly_cash"]):
                with self.assertRaises(RuntimeError):
                    model.run(names)
            self.assertEqual(model.run(["policy_cost"])["policy_cost"]["cost"].tolist(), [40])
            model.rebind(self.unrequested_input)
            self.assertEqual(model.run(["policy_cost"])["policy_cost"]["cost"].tolist(), [11, 36])
            with self.assertRaises(ValueError):
                model.run(["monthly_cash"])

    def test_c_and_cpp(self):
        cases = (
            ("discovery", []),
            ("consumer", [self.initial, self.rebound, self.unrequested_root, self.incompatible]),
        )
        for client, arguments in cases:
            subprocess.run([self.installed / (client + self.executable), *arguments],
                           cwd=self.root, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--python-check"]:
        method, digest, fixture = sys.argv[2:]
        test = TestResults()
        test.hash = digest
        for name, path in json.loads(fixture).items():
            setattr(test, name, Path(path))
        getattr(test, method)()
    else:
        unittest.main()
