import numpy as np
from VaryingIntegralArgTypes_nomx_cy import mx_model as m

assert m.Space1.foo(1) == 1
assert m.Space1.foo(np.int64(2)) == 2
assert type(m.Space1.foo(1)) is int
assert type(m.Space1.foo(np.int64(2))) is np.int64
# Crossing the signed boundary behaves differently in Python and NumPy.
with np.errstate(over="ignore"):
    assert m.Space1.foo(np.int64(2)) + np.iinfo(np.int64).max == np.iinfo(np.int64).min + 1
assert m.Space1.foo(1) + np.iinfo(np.int64).max == 2**63
