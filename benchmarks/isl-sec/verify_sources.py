"""Check input file bytes and report the build environment."""
from pathlib import Path
import hashlib, os, sys, platform, subprocess, json, importlib.metadata
kit=Path(__file__).resolve().parent
data=json.loads((kit/'results/revisions.json').read_text())
def check_blobs(path,blobs):
    for rel,git_hash in blobs.items():
        b=(path/rel).read_bytes()
        actual=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        if git_hash!=actual: raise ValueError(f'{path/rel} differs from benchmark inputs')
    return len(blobs)
if not __debug__:
    raise SystemExit("Validation needs Python assertions enabled")
if sys.version_info[:2] != (3, 12):
    raise SystemExit("Use CPython 3.12")
for var, pin in [('OLDMC', 'original'), ('NEWROOT', 'lifelib'), ('OLDPLAN', 'planner')]:
    actual = subprocess.check_output(['git', '-C', os.environ[var], 'rev-parse', 'HEAD'], text=True).strip()
    if actual != data[pin]:
        raise ValueError(f"{var} points to {actual}, expected {data[pin]}")
export_key = ('public_export_blobs' if Path(os.environ['NEWTK']).resolve() == kit/'public_export' else 'toolkit_blobs')
meta={'blobs':{}, 'export':export_key}
for directory,subdir,key in [('NEWROOT','','lifelib_blobs'),('NEWTK','',export_key),('OLDMC','modelx_cython','mxall'),('OLDPLAN','devnotes/platform-study','planner_blobs')]:
    meta['blobs'][key]=check_blobs(Path(os.environ[directory])/subdir,data[key])
meta.update(compiler={x:subprocess.check_output([x,'--version'],text=True).splitlines()[0] for x in ['gcc','g++']},
            flags={k:os.environ[k] for k in ['CFLAGS','CXXFLAGS']},python=sys.version,
            packages={k:importlib.metadata.version(k) for k in (l.split('==')[0] for l in
                  (kit/'compiler/requirements-tests.txt').read_text().splitlines() if '==' in l)},
            cpu=next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),
            machine=platform.machine(),system=platform.system())
for line in (kit/'compiler/requirements-tests.txt').read_text().splitlines():
    if '==' in line:
        name, expected = line.split('==')
        if meta['packages'][name] != expected:
            raise ValueError(f"Install {line} before running")
print(json.dumps(meta,indent=2))
