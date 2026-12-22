"""Prepare exactly the benchmark's loop route, deferring extension builds until replay/scan is final."""
import ast,json,os,sys,time,subprocess
from pathlib import Path
sys.setrecursionlimit(20000)
import build,schedule
from sec_build import ENTRY
from importlib.metadata import version
name=sys.argv[1]
work=Path(os.environ['WORK'])/name/'loop'
case=build.PRODUCTS[name]
reference=Path(os.environ['OLDPLAN'])
assert subprocess.check_output(['git','-C',str(reference),'rev-parse','HEAD'],text=True).strip()==build.PLANNER_REVISION
product=build.LIBRARY/case['product']
settings=ast.literal_eval((product/'spec_sec.py').read_text())
settings['prepared_loop']=dict(space='Projection',planner=dict(case['planner'],reference_checkout=str(reference)))
(work/'spec.py').write_text(repr(settings)+'\n')
start=time.monotonic()
print('libcst',version('libcst'),flush=True)
if '--emit-only' not in sys.argv:
    build.run([sys.executable,'-c',ENTRY,name+'_nomx','--sample','sample.py','--spec','spec.py','--translate-only'],work,'compile.log')
print('translated',time.monotonic()-start,flush=True)
schedule.compile_extensions=lambda *args: None
schedule.replay_schedule(name,work,product/name,settings)
pkg=work/(name+'_nomx_cy')
plan=json.loads((pkg/'_mx_prepared_plan.json').read_text())
if plan.get('mode','fixed')!='fixed':
    raise ValueError(str(plan.get('fallback_reason'))[:500])
if name in ('ULB_UK_SEC','WP_UK_SEC'):
    from fund_scan import compile_scan
    compile_scan(name,work,settings)
    setup=work/'setup.py'
    text=setup.read_text()
    marker=f'"{pkg.name}/_mx_prepared_loop.pyx"'
    assert marker in text
    setup.write_text(text.replace(marker,marker+',\n        '+marker.replace('loop.pyx','scan.pyx')))
print('ok',len(plan['month']['cells']),time.monotonic()-start,flush=True)
(work/'translated.ok').touch()
