"""Sensitivity check with the same worker, reversing the starting order for each product."""
from pair import *
from statistics import median
assert len(os.sched_getaffinity(0))==1
primary=json.loads((root/'timings.json').read_bytes())
assert len(primary)==len(benchmark.PRODUCTS)
for name,record in primary.items():
    work=root/name
    dst=work/'mirror.json'
    if dst.exists():continue
    book=benchmark.stage(work,name,record['copies'])
    import hashlib
    assert record['csv_sha256']=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in book.glob('*.csv')}
    samples=[]
    for i in range(3):
        order=variants[:: -1 if i%2==0 else 1]
        samples.append({v:run(name,v,book,False) for v in order})
        print(name, i+1, *(f"{v}={samples[-1][v]['total_s']:.5f}" for v in variants),flush=True)
    dst.write_text(json.dumps(samples,indent=2)+'\n')
    print(name,'paired',round(median(s['loop']['total_s']/s['isl']['total_s'] for s in samples),4),flush=True)
(root/'mirrored.json').write_text(json.dumps({m:json.loads((root/m/'mirror.json').read_bytes()) for m in primary},indent=2)+'\n')
