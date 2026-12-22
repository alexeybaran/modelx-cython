"""Collect auditable benchmark evidence, medians, and raw samples."""
import csv,sys,json,shutil,hashlib
from pathlib import Path
from statistics import median, geometric_mean
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=True)
def load(path): return json.loads(path.read_bytes())
def dump(name,r): (out/name).write_text(json.dumps(r,indent=2)+'\n')
audit=load(root/'audit.json')
timings=load(root/'timings.json')
assert len(timings)==19 and set(timings)==set(audit['products'])
checks={}
rows=[]
raw=[]
generated={}
for name,case in timings.items():
    work=root/name
    info=load(work/'verification.json')
    info['source_patch_reversed_and_equal']=(work/'reverse.ok').is_file()
    checks[name]=info
    ai=audit['products'][name]
    assert ai['isl']['status']=='ACYCLIC' and ai['loop']['status'] in ('ACYCLIC','CYCLIC','UNREACHABLE_CYCLE')
    assert ai['isl']['quantities']==ai['loop']['quantities']==info['quantities']
    assert case['policies']==info['shape'][0]*case['copies']
    assert len(case['samples'])==3
    for i,sample in enumerate(case['samples']):
        assert list(sample)==(['loop','isl'] if i%2==0 else ['isl','loop'])
        for j,(variant,s) in enumerate(sample.items()):
            assert s['max_abs_error']==0 and s['policies']==case['policies']
            assert abs(s['preparation_s']+s['projection_s']-s['total_s'])<1e-7
            raw.append(dict(product=name,pair=i+1,position=j+1,variant=variant,**s))
    ratios=[s['loop']['total_s']/s['isl']['total_s'] for s in case['samples']]
    assert median(ratios)==case['speedup']
    row=dict(product=name,shipped=info['shape'][0],columns=info['shape'][1],months=info['shape'][2],
             active_values=info['nonpadding'],copies=case['copies'],policies=case['policies'])
    for variant in ('loop','isl'):
        for k in ('total_s','preparation_s','projection_s'):
            row[variant+'_'+k]=median(s[variant][k] for s in case['samples'])
        row[variant+'_policies_per_second']=case['policies']/row[variant+'_total_s']
        row[variant+'_call_graph']=ai[variant]['status']
        row[variant+'_phases']=ai[variant]['phases']
        pkg=work/variant/(name+'_nomx_cy')
        for src in [*pkg.glob('_mx_prepared*.pyx'),pkg/'_mx_prepared_plan.json',pkg/'_mx_loop_arithmetic.h']:
            dest=out/'generated'/name/variant/src.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest)
            generated[str(dest.relative_to(out))]=hashlib.sha256(src.read_bytes()).hexdigest()
    row.update(paired_speedup=median(ratios),paired_min=min(ratios),paired_max=max(ratios),
               isl_time_change_pct=100*(1/median(ratios)-1),
               projection_speedup=median(s['loop']['projection_s']/s['isl']['projection_s'] for s in case['samples']),
               exact_shipped=all(info[v]['exact_shipped'] for v in ('loop','isl')),
               exact_book=True,isl_prefixes=','.join(ai['isl']['lowered_prefixes']))
    rows.append(row)
for filename,records in [('by-product.csv',rows),('all-runs.csv',raw)]:
    with (out/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
dump('verification.json',checks)
dump('generated-sha256.json',generated)
for f in ['timings.json','audit.json','environment.json','isl-tests.log','prefix-and-isl-tests.log','timing.log']:
    if (root/f).is_file():shutil.copy2(root/f,out/f)
summary=dict(
    models=len(rows),shipped_policies=sum(r['shipped'] for r in rows),
    live_values=sum(r['active_values'] for r in rows),
    tensor_values=sum(r['padded_size'] for r in checks.values()),
    adjusted_sources_checked=sum(r['source_patch_reversed_and_equal'] for r in checks.values()),
    portfolio_size=sum(r['policies'] for r in rows),runs=len(raw),
    loop_total_s=sum(r['loop_total_s'] for r in rows),isl_total_s=sum(r['isl_total_s'] for r in rows),
    paired_geomean=geometric_mean(r['paired_speedup'] for r in rows),
    paired_median=median(r['paired_speedup'] for r in rows),
    projection_geomean=geometric_mean(r['projection_speedup'] for r in rows),
    isl_faster_medians=sum(r['paired_speedup']>1 for r in rows),
    isl_faster_all_pairs=[r['product'] for r in rows if r['paired_min']>1],
    loop_faster_all_pairs=[r['product'] for r in rows if r['paired_max']<1])
summary['suite_speedup']=summary['loop_total_s']/summary['isl_total_s']
dump('summary.json',summary)
print(json.dumps(summary,indent=2))
