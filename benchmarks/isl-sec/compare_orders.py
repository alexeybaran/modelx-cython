"""Summarize the original three pairs, three mirrored pairs and balanced six-pair sample."""
import csv, sys, shutil, json
from pathlib import Path
from statistics import geometric_mean, median
root,out=map(Path,sys.argv[1:])
primary=json.loads((out/'timings.json').read_bytes())
other=json.loads((root/'mirrored.json').read_bytes())
assert set(primary)==set(other) and len(primary)==19
shutil.copy2(root/'mirrored.json',out/'mirrored.json')
if (root/'mirror.log').is_file():shutil.copy2(root/'mirror.log',out/'mirror.log')
rows=[];all_samples=[]
for m,case in primary.items():
    assert len(other[m])==len(case['samples'])==3
    samples=case['samples']+other[m]
    rec={'product':m,'policies':case['policies']}
    for i,pair in enumerate(samples):
        assert list(pair)==(['loop','isl'] if i%2==0 else ['isl','loop'])
        for j,(v,row) in enumerate(pair.items()):
            assert row['policies']==case['policies'] and row['max_abs_error']==0
            assert abs(row['total_s']-row['projection_s']-row['preparation_s'])<1e-7
            all_samples.append(dict(product=m,block='published_order' if i<3 else 'mirrored',
                                    pair=i+1,position=j+1,variant=v,**row))
    for key,block in [('primary',samples[:3]),('mirrored',samples[3:]),('combined',samples)]:
        ratios=[p['loop']['total_s']/p['isl']['total_s'] for p in block]
        rec[key+'_paired']=median(ratios)
        rec[key+'_projection_paired']=median(p['loop']['projection_s']/p['isl']['projection_s'] for p in block)
        for v in ('loop','isl'):
            rec[key+'_'+v+'_s']=median(p[v]['total_s'] for p in block)
            rec[key+'_'+v+'_projection_s']=median(p[v]['projection_s'] for p in block)
    rec['min_paired']=min(ratios); rec['max_paired']=max(ratios)
    rec['isl_pair_wins']=sum(x>1 for x in ratios)
    rec['agrees']=(rec['primary_paired']>1)==(rec['mirrored_paired']>1)
    rows.append(rec)
result={}
for key in ('primary','mirrored','combined'):
    base=sum(r[key+'_loop_s'] for r in rows)
    isl=sum(r[key+'_isl_s'] for r in rows)
    result[key]=dict(commit_s=base,isl_s=isl,isl_change_pct=(isl/base-1)*100,suite_ratio=base/isl,
                     geomean=geometric_mean(r[key+'_paired'] for r in rows),
                     projection_geomean=geometric_mean(r[key+'_projection_paired'] for r in rows),
                     isl_wins=sum(r[key+'_paired']>1 for r in rows))
result['same_direction']=[r['product'] for r in rows if r['agrees']]
result['combined'].update(isl_pair_wins=sum(r['isl_pair_wins'] for r in rows),
  all_isl=[r['product'] for r in rows if r['isl_pair_wins']==6],
  all_commit=[r['product'] for r in rows if r['isl_pair_wins']==0])
(out/'order-summary.json').write_text(json.dumps(result,indent=2)+'\n')
for f,records in [('order-comparison.csv',rows),('both-orders.csv',all_samples)]:
    with (out/f).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
print(json.dumps(result,indent=2))
