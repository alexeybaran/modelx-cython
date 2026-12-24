# Copyright (c) 2023-2025 Fumito Hamamura <fumito.ham@gmail.com>

# This library is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation version 3.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library.  If not, see <http://www.gnu.org/licenses/>.

"""Naming conventions shared across the mx2cy translation pipeline.

A modelx model exported with ``Model.export()`` is a pure-Python
package whose generated names follow fixed prefixes.  This module
centralizes those prefixes and the well-known names derived from
them, so that the tracer, parser, builder, and transformer all agree
on how to recognize and generate names.
"""


FILE_PREF = "_mx_"
GLOBAL_PREF = "_mx_"
MODULE_PREF = "_m_"
SPACE_PREF = "_c_"
FORMULA_PREF = "_f_"
VAR_PREF = "_v_"
HAS_PREF = "_has_"
MX_SELF = "self"  # canonical name in report expressions
MX_RECEIVER = "_self"  # modelx export protocol and ordinary code generation

MX_MODEL_MOD = FILE_PREF + "model"
MX_SPACE_MOD = FILE_PREF + "classes"
MX_SYS_MOD = FILE_PREF + "sys"

MX_ASSIGN_REFS = GLOBAL_PREF + "assign_refs"
MX_COPY_REFS = GLOBAL_PREF + "copy_refs"
MX_LOCK = GLOBAL_PREF + "lock"
MX_VAL = GLOBAL_PREF + "val"
MX_POW = GLOBAL_PREF + "pow"
BASE_MODEL = "BaseModel"
SPACE_PARAMS = VAR_PREF + "space_params"
CY_MOD = GLOBAL_PREF + "cy"


def is_user_defined(name: str):
    """Generated names start with an underscore."""
    return not name.startswith("_")
