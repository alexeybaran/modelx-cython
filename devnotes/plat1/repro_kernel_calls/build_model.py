import sys, numpy as np, modelx as mx
sys.path.insert(0, 'kpkg')
from mxkern import kern
m = mx.new_model('Kern7')
s = m.new_space('S')
s.K = kern
s.step = kern.step
s.arr = np.arange(600.0)
s.np = np
s.new_cells('g', '''def g(t):
    v = 0.0
    for j in range(10):
        v += K.step(arr, t + j)
    return v
''')
s.new_cells('h', '''def h(t):
    v = 0.0
    for j in range(10):
        v += step(arr, t + j)
    return v
''')
s.new_cells('sc', '''def sc(t):
    v = 0.0
    for j in range(10):
        v += K.scale(t * 1.0, j * 1.0)
    return v
''')
s.new_cells('base', '''def base(t):
    v = 0.0
    for j in range(10):
        v += arr[(t + j) % 600] * 2.0
    return v
''')
s.new_cells('rates', lambda: np.arange(600.0))
s.new_cells('vec', lambda t: np.full(4, t * 1.0))
s.new_cells('use_vec', '''def use_vec(t):
    v = 0.0
    for j in range(10):
        v += vec(t)[j % 4]
    return v
''')
s.new_cells('g2', '''def g2(t):
    v = 0.0
    for j in range(10):
        v += K.step(rates(), t + j)
    return v
''')
m.export('Kern7_nomx')
