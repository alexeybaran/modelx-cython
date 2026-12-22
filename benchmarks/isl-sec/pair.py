"""Drive only the loop branch of the pinned, unmodified SEC worker."""
import json,os,subprocess,sys
from pathlib import Path
import benchmark
root=Path(os.environ['WORK']).resolve()
variants=('loop','isl')
def run(name,variant,book,verify):
    assert variant in variants
    cmd=[sys.executable,benchmark.__file__,'worker',name,'loop',str(root/name/variant),
         str(book),str(int(verify))]
    row=json.loads(subprocess.check_output(cmd,text=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')))
    assert row['max_abs_error']==0.0
    return row
