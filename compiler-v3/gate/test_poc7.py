"""Coverage tests for the additional CPU reference."""
import hashlib
import unittest

import check


class Poc7Tests(unittest.TestCase):
    def setUp(self):
        self.cases = {}
        for model, variant, rows, outputs in check.POC7_BOOKS:
            key = f"cpp_cpu/poc7/P/{model}/{variant}/fp64/policies/{rows}"
            self.cases[key] = dict(control="cpp_cpu", precision="fp64", unit="policies",
                                   n=rows, route="P", revision=check.POC7_REVISION,
                                   outputs=outputs, work=hashlib.sha256(key.encode()).hexdigest())

    def test_required(self):
        self.assertEqual(len(self.cases), 3)
        check.require_poc7(self.cases)
        for key in self.cases:
            with self.assertRaises(ValueError):
                check.require_poc7({k: v for k, v in self.cases.items() if k != key})

    def test_extra_edit(self):
        with self.assertRaises(ValueError):
            check.require_poc7({**self.cases, "cpp_cpu/poc7/P/myga/myga-transfer": {}})

    def test_substitution(self):
        key = "cpp_cpu/poc7/P/myga/myga-base/fp64/policies/11200"
        for field, value in (("revision", "1298d14f"), ("outputs", 11), ("route", "other"),
                             ("work", list(self.cases.values())[1]["work"])):
            with self.assertRaises(ValueError):
                check.require_poc7({**self.cases, key: {**self.cases[key], field: value}})
