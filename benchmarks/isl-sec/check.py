"""Share compiled class bindings and check the two native loops on every shipped policy."""
from pair import *
import hashlib,shutil,numpy as np
name=sys.argv[1]
work=root/name
pkg=name+'_nomx_cy'
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
hashes={}
for p in (work/'loop'/pkg).glob('*.so'):
    if not p.name.startswith('_mx_prepared'):
        target=work/'isl'/pkg/p.name
        shutil.copy2(p,target)
        assert digest(p)==digest(target)
        hashes[p.name]=digest(p)
assert all(any(k.startswith(prefix) for k in hashes) for prefix in ('_mx_classes','_mx_sys'))
for p in [*list((work/'loop').glob('*.csv')),work/'loop'/'live-values.npy',work/'loop'/'report.json']:
    assert digest(p)==digest(work/'isl'/p.name)
for key in variants:
    assert (work/key/'native.ok').is_file()
    assert len(list((work/key/pkg).glob('_mx_prepared_loop*.so')))==1
book=benchmark.stage(work,name,1)
live=np.load(work/'loop'/'live-values.npy')
meta=json.loads((work/'loop'/'report.json').read_text())
receipt=dict(shape=list(live.shape),nonpadding=sum(meta['horizons'])*len(meta['quantities']),
             padded_size=int(live.size),live_sha256=digest(work/'loop'/'live-values.npy'),bindings=hashes,
             quantities=meta['quantities'],date_search=name in ('ULB_UK_SEC','WP_UK_SEC'))
for v in variants:
    row=run(name,v,book,True)
    assert row['policies']==len(live)
    receipt[v]=dict(exact_shipped=True,max_aggregate_error=row['max_abs_error'])
    print(name,v,'verified',live.shape,flush=True)
(work/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
(work/'verified.ok').touch()
