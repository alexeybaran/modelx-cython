"""Use the pinned benchmark's live modelx export and reachability analysis."""
import sys,os,json,time
from pathlib import Path
sys.setrecursionlimit(20000)
import build
name=sys.argv[1]
case=build.PRODUCTS[name]
src=build.LIBRARY/case['product']
work=Path(os.environ['WORK'])/name
start=time.monotonic()
v=build.export(name,src,src/name,work/'loop',case['planner'])
print(name,v.shape,v.sum(),time.monotonic()-start,flush=True)
(work/'export.ok').touch()
