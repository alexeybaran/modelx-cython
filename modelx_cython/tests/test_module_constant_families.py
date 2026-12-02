"""Label families held as modules of int constants: tracing and the widening of a compared parameter."""
import types

import libcst as cst

from modelx_cython.builder import _widen_to_families
from modelx_cython.tracer import RuntimeValueInfo


def _model_module(source):
    module = types.ModuleType('<unnamed module>')       # the name modelx gives a module held in the model
    exec(source, module.__dict__)
    return module


def test_a_model_module_records_its_public_int_constants():
    info = RuntimeValueInfo(_model_module('BEF_WD = 0\nEOM = 2\n_PRIVATE = 9\nFLAG = True\nRATE = 0.5\nBIG = 1 << 40\n'))
    assert info.module_constants == {'BEF_WD': 0, 'EOM': 2}


def test_an_importable_module_is_not_a_label_family():
    importable = types.ModuleType('settings')
    importable.N = 3
    assert RuntimeValueInfo(importable).module_constants == {}


class _Runtime:
    def __init__(self, maxima):
        self.max_args = dict(maxima)
        self.min_args, self.observed_min_args, self.observed_max_args = {}, {}, dict(maxima)
        self.has_negative_args = False

    def widen_to_family(self, arg, low, high):
        self.max_args[arg] = max(self.max_args[arg], high)


def _formula(text):
    return cst.parse_module(text).body[0]


def test_a_parameter_compared_with_one_family_takes_its_range():
    families = {'AvTiming': {'BEF_WD': 0, 'BEF_INV': 1, 'EOM': 2}, 'Kind': {'DEATH': 0, 'LAPSE': 5}}
    rt = _Runtime({'t': 3, 'timing': 1, 'kind': 0, 'other': 0})
    _widen_to_families(rt, _formula(
        'def _f_x(self, t, timing, kind, other):\n'
        '    a = 1.0 if timing == self.AvTiming.BEF_WD else 2.0\n'
        '    b = kind in (self.Kind.DEATH, self.Kind.LAPSE)\n'
        '    c = other == self.AvTiming.EOM or other == self.Kind.LAPSE\n'     # two families: left as traced
        '    return a + b + c + t\n'), families)
    assert rt.max_args == {'t': 3, 'timing': 2, 'kind': 5, 'other': 0}
