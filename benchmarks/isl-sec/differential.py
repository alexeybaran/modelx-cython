"""Compare predecessor helpers on deterministic synthetic inputs, including matching errors."""
import os
from pathlib import Path
import sys, json, random, operator, copy, math
from modelx_cython.prepared_loops import _validate, lower_prefixes
sys.setrecursionlimit(20000)

class Break(Exception):pass
class Return(Exception):pass
class Eval:
    def __init__(self,p,env):
        self.cells={c['name']:c for c in p['keyed_functions']}
        self.cache={}
        self.env=env
    def call(self,name,*args):
        if name=='annuity_pp_sched_pm':
            return math.sin(0.001*args[0])*73.53
        if name=='rpi_index':
            return 5.0*math.cos(0.2*args[0])+2.5
        if (name,*args) in self.cache:return self.cache[(name,*args)]
        c=self.cells[name]
        shape=c.get('memo_shape')
        pars=dict(zip(c['params'],args));loc={}
        def ex(x):
            op=x['op']
            if op=='param':return pars[x['name']]
            if op=='local':return loc[x['name']]
            if op=='const':return x['value']
            if op=='const_ref':return self.env[x['name']]
            if op=='prefix_hit':return (x['name'],ex(x['index'])) in self.cache
            if op=='prefix_value':return self.cache[x['name'],ex(x['index'])]
            if op=='call_keyed':return self.call(x['name'], *map(ex,x['args']))
            if op=='select':return ex(x['a'] if ex(x['c']) else x['b'])
            if op=='not':return not ex(x['x'])
            f={'min':min,'max':max,'div_checked':operator.truediv}.get(op) or getattr(operator,op)
            return f(ex(x['a']),ex(x['b']))
        def run(block):
            for v in block:
                tag=v['s']
                if tag=='return':raise Return(ex(v['x']))
                elif tag=='raise':raise ValueError(v['cell_id'])
                elif tag=='if':run(v['then'] if ex(v['c']) else v['else'])
                elif tag=='let':loc[v['name']]=ex(v['x'])
                elif tag=='range':
                    for i in range(ex(v['start']),ex(v['stop']),v['step']):
                        loc[v['name']]=i;run(v['body'])
                elif tag=='while':
                    try:
                        while ex(v['c']):run(v['body'])
                    except Break:pass
                elif tag=='break':raise Break
                elif tag=='prefix_store':
                    k=ex(v['index'])
                    if 0<=k<self.cells[v['name']]['memo_shape'][0]:
                        self.cache[(v['name'],k)]=ex(v['x'])
                else:raise AssertionError(tag)
        try:run(c['stmts'])
        except Return as r:
            if shape and 0<=args[0]<shape[0]: self.cache[(name,*args)]=r.args[0]
            return r.args[0]
        raise AssertionError(name)

def trial(n):
    orig=json.load(open(Path(os.environ['WORK'],n,'loop',n+'_nomx_cy','_mx_prepared_plan.json')))
    alt=copy.deepcopy(orig)
    names=lower_prefixes(alt)
    assert names
    _validate(alt,{})
    checks=0;errors=0
    g=random.Random(224)
    for mode in range(5):
        for j,base in enumerate([-1,0,1,5,12,39]):
            env=dict(duration_mth_init=base, income_start_mth=base//2,annual_income_first=8.,cola_rate=.035,
                     policy_year_init=base,is_level=mode==0,is_fixed=mode in [1,4],is_lpi5=mode==2,
                     annual_income_init=13.,rpi_peak_init=1.5,escalation_rate=(1e307 if mode==4 else .062))
            A,B=Eval(orig,env),Eval(alt,env)
            def result(e,n,k):
                try:return e.call(n,k)
                except ValueError as e:return ('error',*e.args)
            for name in names:
                keys=[-1,0,1,base,base+1,base-1,128,127]+[g.randrange(0,70) for _ in range(15)]
                for k in keys:
                    x,y=result(A,name,k),result(B,name,k)
                    assert x==y,(n,env,name,k,x,y)
                    assert A.cache==B.cache,(n,env,name,k,len(A.cache),len(B.cache))
                    checks+=1
                    if isinstance(x,tuple):errors+=1
    print(n,checks,errors,'cache and results exact',flush=True)
for n in ['PA_UK_SEC','DIA_US_SEC','SPIA_US_SEC']:trial(n)
