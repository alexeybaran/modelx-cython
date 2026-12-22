"""Run only the repository's untimed source identity check on adjusted product formulas."""
from pathlib import Path
import os,sys,numpy as np
sys.setrecursionlimit(20000)
import build
name=sys.argv[1]
case=build.PRODUCTS[name]
src=build.LIBRARY/case['product']
work=Path(os.environ['WORK'])/name
patch=build.ROOT/'baseline'/(name+'.patch')
model=build.baseline_model(name,src,work/'shipped',patch)
expected=build.export(name,src,model,work/'original_source',case['planner'])
np.testing.assert_array_equal(np.load(work/'loop'/'live-values.npy'),expected)
print(name,'equal',expected.shape,flush=True)
(work/'reverse.ok').touch()
