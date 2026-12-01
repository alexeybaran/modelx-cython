"""A single-parameter Space takes a tuple subscript as its arguments and releases deleted items.

As in modelx, ``P[(k,)]`` is ``P[k]`` and ``del P[(k,)]`` deletes it. The exported ``__delitem__`` of a
single-parameter Space first turns a 1-tuple subscript into the key, then ends with the
``del self._mx_itemspaces[item]`` that the compiler replaces by the release of the removed item.
"""
import itertools
import json
import subprocess
import sys
import textwrap

import modelx as mx

PROBE = textwrap.dedent('''\
    import json
    from exported_cy import mx_model as m
    P = m.P
    out = {'values': [P[(3,)].v(), P[3].v()],
           'same': P[(3,)] is P[3]}
    item = P[3]
    out['held'] = item._mx_roots == [item]
    del P[(3,)]
    out['released'] = item._mx_roots == []
    out['recreated'] = P[3] is not item and P[3].v() == 3
    try:
        del P[(1, 2)]
        out['wrong_length'] = 'deleted'
    except KeyError:
        out['wrong_length'] = 'KeyError'
    print(json.dumps(out))
    ''')


def test_single_parameter_tuple_subscript(tmp_path):
    model = mx.new_model('SingleParam')
    try:
        p = model.new_space('P', formula=lambda x: None)
        p.new_cells('v', 'lambda: x')
        live = [p[(3,)].v(), p[3].v()]
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.P[3].v(); m.P[4].v()\n',
                                        encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                   cwd=tmp_path, check=True, capture_output=True)
    source = (tmp_path / 'exported_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    lines = source[source.index('    def __delitem__'):].splitlines()
    delitem = '\n'.join([lines[0]] + [ln for ln in itertools.takewhile(
        lambda ln: ln.startswith(' ' * 8), lines[1:])])
    assert '_mx_release_item_' in delitem, delitem
    assert 'item = item[0]' in delitem, delitem
    out = json.loads(subprocess.run([sys.executable, '-c', PROBE], cwd=tmp_path, check=True,
                                    capture_output=True, text=True).stdout)
    assert out['values'] == live
    assert out['same'] and out['held'] and out['released'] and out['recreated']
    assert out['wrong_length'] == 'KeyError'
