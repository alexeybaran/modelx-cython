"""Pass a pruned SEC export to the compiler's standard report staging entry point."""
import ast
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

sys.setrecursionlimit(20000)
sys.path.insert(0, os.environ['ISLMC'])
import build
from modelx_cython.builder import ModuleInfo
from modelx_cython.config import TransSpec
from modelx_cython.parser import ModuleVisitor
from modelx_cython.prepared_loops import stage_prepared_loop
from modelx_cython.tracer import MxCallTraceLogger

name = sys.argv[1]
case = build.PRODUCTS[name]
product = build.LIBRARY / case['product']
parent = Path(os.environ['WORK']) / name
work, source = parent / 'isl', parent / 'loop'
export = name + '_nomx'
package = work / (export + '_cy')
package.mkdir(parents=True, exist_ok=True)
shutil.copytree(source/export, work/export, dirs_exist_ok=True)
for file in [*source.glob('*.csv'), source/'live-values.npy', source/'report.json']:
    shutil.copy2(file, work/file.name)
settings = ast.literal_eval((product/'spec_sec.py').read_text())
planner = dict(case['planner'], reference_checkout=os.environ['ISLPLAN'], require_isl=True)
settings['prepared_loop'] = dict(space='Projection', planner=planner)
(work/'spec.py').write_text(repr(settings))
sys.path.insert(0, str(work))
model = importlib.import_module(export+'._mx_model').mx_model
module = export+'._mx_classes'
text = (work/export/'_mx_classes.py').read_text()
visitor = ModuleVisitor(module, text)
config = TransSpec(settings)
info = ModuleInfo(module, visitor, MxCallTraceLogger(export), config)
unit = SimpleNamespace(fqname=package.name+'._mx_classes', source=text, visitor=visitor, module_info=info)
stage_prepared_loop(work/'spec.py', package, [unit], config.prepared_loop, model)
plan = json.loads((package/'_mx_prepared_plan.json').read_bytes())
assert plan['scheduler']=='isl' and plan.get('mode','fixed')=='fixed'
if name in ('ULB_UK_SEC', 'WP_UK_SEC'):
    from scan_isl import stage
    stage(name,work,settings)
print(name, len(plan['month']['cells']), plan['isl_prefixes'])
(work/'translated.ok').touch()
