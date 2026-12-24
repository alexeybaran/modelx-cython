"""The instance of the exported methods is named ``_self``.

modelx names the instance of the methods it exports ``_self``
(fumitoh/modelx#299), so that a formula can use the name ``self`` for a
parameter or a local variable.  modelx-cython looks for that name,
``MX_SELF``, where it parses, traces and rewrites the exported code, and
writes it in the code and the declarations it generates.
"""
import os
import re
import subprocess
import sys

from modelx_cython.consts import MX_RECEIVER as MX_SELF
from modelx_cython.tests._generated import formula_calls


SAMPLE = '''\
from SelfName_nomx import mx_model as m

for i in range(1, 4):
    m.S.param(i)
    m.S.local_var(i)
    m.S.reads_self(i)
    m.P[i].twice()
'''


def test_the_name():
    assert MX_SELF == "_self"


def test_formulas_that_use_self_and__self(tmp_path):
    """``self`` as a parameter and as a local variable, and ``_self`` read.

    The model is translated, not compiled, so that the test costs seconds.
    The instance is ``_self`` in every method and in every declaration, and
    the parameter named ``self`` is typed like any other parameter.
    """
    import modelx as mx
    from modelx.export import transformer
    if getattr(transformer, 'SELF_NAME', 'self') != '_self':
        import pytest
        pytest.skip("This exporter does not support user parameters named self")


    m = mx.new_model("SelfName")
    s = m.new_space("S")
    s.new_cells("a", formula="lambda x: 10.0 * x")
    s.new_cells("param", formula="lambda self: a(self) + self")
    s.new_cells("local_var", formula=(
        "def local_var(x):\n"
        "    self = x + 1\n"
        "    return a(self)"))
    s.new_cells("reads_self", formula="lambda x: _self.a(x) + 1")
    p = m.new_space("P", formula="lambda self: None")
    p.new_cells("twice", formula="lambda: 2 * self")
    m.export(tmp_path / "SelfName_nomx")
    m.close()
    (tmp_path / "sample.py").write_text(SAMPLE)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython",
         str(tmp_path / "SelfName_nomx"),
         "--sample", str(tmp_path / "sample.py"), "--no-spec",
         "--translate-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    out = tmp_path / "SelfName_nomx_cy"
    src = formula_calls((out / "_mx_classes.py").read_text(encoding="utf-8"))
    pxd = (out / "_mx_classes.pxd").read_text(encoding="utf-8")

    # the formulas
    assert ("    def _f_param(_self, self: _mx_cy.longlong) -> _mx_cy.double:\n"
            "        return _self.a(self) + self\n") in src
    assert ("    def _f_local_var(_self, x: _mx_cy.longlong) -> _mx_cy.double:\n"
            "        self = x + 1\n"
            "        return _self.a(self)\n") in src
    assert ("    def _f_reads_self(_self, x: _mx_cy.longlong) -> _mx_cy.double:\n"
            "        return _self.a(x) + 1\n") in src
    # a parameter of a Space named self
    assert "    def __call__(_self, self: _mx_cy.longlong):\n" in src

    # the declarations
    assert "    cdef double _f_param(_c_S _self, long long self)\n" in pxd
    assert "    cpdef double param(_c_S _self, long long self)\n" in pxd
    assert "    cpdef long long twice(_c_P _self)\n" in pxd
    assert ("    cpdef _mx_copy_refs(_c_S _self, object base, "
            "object base_root)\n") in pxd

    # no method and no declaration is left with self as its instance
    assert not re.search(r"def \w+\(self\b", src)
    assert set(re.findall(r"\(_c_\w+ (\w+)", pxd)) == {"_self"}


def test_receiver_rename_uses_lexical_bindings():
    from modelx_cython.export_compat import ordinary_source

    source = """class _c_Book:
    credit = 7
    def _f_due(self, t):
        def pay(self):
            return 100 if self else 0
        def capture(_self, _self_):
            return self.credit + _self + _self_
        return (pay(t), capture(t, 1), [self for self in (t,)], (lambda self: self)(t))
    def _f_other(self, _self):
        return self.credit + _self
    def value(self, _mx_val):
        val = self._f_value(_mx_val)
        self._v_value[_mx_val] = val
        return val
"""
    translated = ordinary_source(source)
    assert "def _f_due(_self__, t)" in translated
    assert "_mx_val_ = _self._f_value(_mx_val)" in translated
    for text in (source, translated):
        namespace = {}
        exec(text, namespace)
        book = namespace["_c_Book"]()
        assert book._f_due(0) == (0, 8, [0], 0)
        assert book._f_due(1) == (100, 9, [1], 1)
        assert book._f_other(1) == 8


def test_prepared_receiver_preserves_nested_bindings():
    from modelx_cython.export_compat import report_tree

    tree = report_tree("""class _c_Book:
    def _f_quote(_self, t):
        def inner(_self):
            return _self
        return _self.amount() + inner(t)
""")
    fn = tree.body[0].body[0]
    assert fn.args.args[0].arg == "self"
    assert fn.body[0].body[0].value.id == "_self"
    assert fn.body[1].value.left.func.value.id == "self"


def test_unsupported_positional_only_exported_method():
    import pytest
    from modelx_cython.export_compat import ordinary_source, report_tree

    for receiver in ("self", "_self"):
        for params in (f"{receiver}, i, /", f"{receiver}, /, i"):
            source = (f"class _c_S:\n    def other({receiver}): return 1\n"
                      f"    def amount({params}): return i\n")
            for parse in (ordinary_source, report_tree):
                with pytest.raises(ValueError, match=r"_c_S.amount: positional-only"):
                    parse(source)


def test_reject_reordered_positional_only_receiver_before_tracing(tmp_path):
    import pytest
    from modelx_cython.export_compat import protect_legacy_cache

    path = tmp_path / "_mx_classes.py"
    path.write_text("""class _c_S:
    def _f_amount(i, /, self, t=1): return i+t
    def amount(self, i, /, t=1): return self._f_amount(t)
""")
    with pytest.raises(ValueError, match=r"_c_S._f_amount: positional-only"):
        with protect_legacy_cache(tmp_path):
            pytest.fail("sample should not run")
