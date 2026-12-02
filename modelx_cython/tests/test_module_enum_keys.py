"""Enum definitions reached through a module Reference: tracing and the definition keys of member reads."""
import types
from enum import IntEnum

import libcst as cst

from modelx_cython.enums import definition_key, member_key
from modelx_cython.tracer import RuntimeValueInfo


def _module():
    module = types.ModuleType('<unnamed module>')
    exec('from enum import IntEnum, Enum\n'
         'class Kind(IntEnum):\n    DEATH = 0\n    LAPSE = 1\n'
         'class Colour(Enum):\n    RED = 1\n'
         'class Loud(IntEnum):\n    A = 0\n    def __str__(self):\n        return "a"\n',
         module.__dict__)
    module.Imported = Imported          # defined elsewhere: not a class of this module
    return module


class Imported(IntEnum):
    X = 0


def test_a_module_reference_records_its_enum_safe_int_enums():
    info = RuntimeValueInfo(_module())
    assert info.module_enums == {'Kind': ('<unnamed module>', 'Kind', {'DEATH': 0, 'LAPSE': 1})}
    assert info.enum is None and not info.enum_safe
    assert RuntimeValueInfo(Imported).module_enums == {}


def _expr(text):
    return cst.parse_expression(text)


def test_definition_keys_of_member_reads():
    assert member_key(_expr('self.Kind.DEATH'), 'C') == ('C', 'Kind', 'DEATH')
    assert member_key(_expr('self.enums.Kind.DEATH'), 'C') == ('C', 'enums.Kind', 'DEATH')
    assert member_key(_expr('self.a.b.c.d'), 'C') is None
    assert member_key(_expr('other.Kind.DEATH'), 'C') is None
    assert member_key(_expr('self._mx_definition_enums.Kind.DEATH'), 'C') == ('C', '_mx_definition_enums.Kind',
                                                                             'DEATH')
    assert member_key(_expr('self._mx_definition_enums.Kind.DEATH'), 'C', fields=True) == ('C', 'enums.Kind',
                                                                                          'DEATH')
    assert definition_key(_expr('self.enums')) == 'enums'


def test_an_importable_module_is_not_a_definition():
    import http
    assert RuntimeValueInfo(http).module_enums == {}        # http defines HTTPStatus; it is left as it is
