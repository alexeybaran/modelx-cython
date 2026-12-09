"""Deleting an item whose Space holds a Reference to itself frees the item by its reference count.

Inside an item, modelx rebinds a Reference to the item's own base Space to the item
(``_mx_copy_refs``: ``self.me = self if base_.me._mx_is_in(base_root) else base_.me``), so the item
holds itself.  The release of a deleted item (``item_roots``) sets each such Reference that holds
the item to None, with ``_space`` and ``_mx_roots``; with the cyclic GC off, the item is gone once
the last outside reference is dropped.
"""
import json
import subprocess
import sys
import textwrap

import modelx as mx

PROBE = textwrap.dedent('''\
    import gc, json, sys
    gc.disable()
    from exported_cy import mx_model as m
    P = m.P
    item = P[3]
    out = {'value': item.v(), 'self_ref': item.me is item, 'other': P[4].me is P[4]}
    del P[3]
    out['cleared'] = item.me is None
    out['freed'] = sys.getrefcount(item) == 2 and gc.get_referrers(item) == [globals()]
    out['kept'] = P[4].me is P[4] and P[4].v() == 4
    out['recreated'] = P[3].me is P[3] and P[3].v() == 3
    print(json.dumps(out))
    ''')


def test_self_reference_released(tmp_path):
    model = mx.new_model('SelfRef')
    try:
        p = model.new_space('P', formula=lambda x: None)
        p.me = p
        p.new_cells('v', 'lambda: x')
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text('from exported import mx_model as m\nm.P[3].v(); m.P[4].v()\n',
                                        encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec'],
                   cwd=tmp_path, check=True, capture_output=True)
    source = (tmp_path / 'exported_cy' / '_mx_classes.py').read_text(encoding='utf-8')
    release = source[source.index('def _mx_release_root__c_P('):].split('\n\n')[0]
    assert 'if root.me is root:' in release, release
    out = json.loads(subprocess.run([sys.executable, '-c', PROBE], cwd=tmp_path, check=True,
                                    capture_output=True, text=True).stdout)
    assert out == {'value': 3, 'self_ref': True, 'other': True, 'cleared': True, 'freed': True,
                   'kept': True, 'recreated': True}, out
