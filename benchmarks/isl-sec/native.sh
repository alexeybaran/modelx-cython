set -eu
m="$1"; variant="$2"
output="$WORK/$m/$variant"
cd "$output"
if [ "$variant" = loop ];then
  python setup.py build_ext --inplace >native.log 2>&1
else
  test -f ../loop/translated.ok
  pkg="${m}_nomx_cy"
  cp ../loop/"$pkg"/*.py ../loop/"$pkg"/*.pxd "$pkg"/
  python - <<'PY' >native.log 2>&1
from pathlib import Path
from schedule import compile_extensions
wd=Path.cwd()
modules=list(wd.glob('*_cy/_mx_prepared*.pyx'))
assert modules
compile_extensions(wd,modules)
PY
fi
touch native.ok
