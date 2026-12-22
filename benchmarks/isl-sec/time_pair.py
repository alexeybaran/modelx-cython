"""Paired timing on the benchmark's published portfolios. Run after all builds."""
from pair import *
from statistics import median
import platform
import hashlib
def bench(name):
    work=root/name
    assert (work/'verified.ok').is_file()
    copies=benchmark.PRODUCTS[name]['copies']
    book=benchmark.stage(work,name,copies)
    samples=[]
    for i in range(3):
        order=variants[::1 if i%2==0 else -1]
        samples.append({v:run(name,v,book,False) for v in order})
        print(name, i+1, *(f"{v}={samples[-1][v]['total_s']:.5f}" for v in variants),flush=True)
        (work/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    count=samples[0]['loop']['policies']
    assert all(s[v]['policies']==count for s in samples for v in variants)
    medians={v:{k:median(row[v][k] for row in samples) for k in ('total_s','preparation_s','projection_s')} for v in variants}
    speed={v:count/medians[v]['total_s'] for v in variants}
    paired=[s['loop']['total_s']/s['isl']['total_s'] for s in samples]
    d=dict(copies=copies,policies=count,policies_per_second=speed,speedup=median(paired),
           medians=medians,paired_ratios=paired,samples=samples,
           csv_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in book.glob('*.csv')})
    (work/'timing.json').write_text(json.dumps(d,indent=2)+'\n')
    print(name, count, f"paired {d['speedup']:.4f}x", flush=True)
    return d
if __name__=='__main__':
    cpu=list(os.sched_getaffinity(0))
    assert len(cpu)==1, 'select one CPU via taskset'
    names=sys.argv[1:] or list(benchmark.PRODUCTS)
    assert all((root/name/'verified.ok').is_file() for name in names)
    print(platform.platform(),sys.version,cpu,flush=True)
    for name in names:
        if not (root/name/'timing.json').exists():
            bench(name)
        evidence={m:json.loads((root/m/'timing.json').read_text()) for m in benchmark.PRODUCTS if (root/m/'timing.json').is_file()}
        (root/'timings.json').write_text(json.dumps(evidence,indent=2)+'\n')
