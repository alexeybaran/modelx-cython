#!/usr/bin/env bash
# Item 7 reproducer: a Cell calling a compiled kernel 10 times for each of 600 t (6,000 calls),
# exported, compiled as before (no native_kernels) and compiled with native_kernels.
# usage: bash run.sh WORKDIR   (prints ns per inner call, min of 7 fresh models, and checksums)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; PY=${PY:-python}
mkdir -p "$W"; cp -r "$HERE"/kpkg "$HERE"/*.py "$W"/; cd "$W"
(cd kpkg && $PY setup.py build_ext --inplace -q)
export PYTHONPATH=$PWD/kpkg
$PY build_model.py
mkdir -p plain native; cp -r Kern7_nomx sample.py bench.py plain/; cp -r Kern7_nomx sample.py bench.py native/
echo "{'cells_param_size': {'t': 600}}" > plain/spec.py
echo "{'cells_param_size': {'t': 600}, 'native_kernels': ['mxkern.kern']}" > native/spec.py
for d in plain native; do (cd $d && ln -sfn ../kpkg kpkg && $PY -m modelx_cython Kern7_nomx > build.log 2>&1); done
$PY bench.py Kern7_nomx
for d in plain native; do (cd $d && echo -n "$d: " && taskset -c 0 $PY bench.py Kern7_nomx_cy); done
