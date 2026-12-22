#!/usr/bin/env bash
# Start from sibling checkouts documented in README.md. Use an empty destination.
set -euo pipefail
cd "$(dirname "$0")"
NEWTK="${NEWTK:-$PWD/public_export}"
: "${NEWROOT:?}" "${OLDMC:?}" "${OLDPLAN:?}" "${WORK:?}"
export NEWROOT NEWTK OLDMC OLDPLAN WORK
export PYTHONNOUSERSITE=1
[ -z "${PYTHONOPTIMIZE:-}" ] || { echo "Unset PYTHONOPTIMIZE for verification." >&2; exit 2; }
unset MODELX_CYTHON_REFERENCE PREVPLAN
for path in "$NEWROOT" "$NEWTK" "$OLDMC" "$OLDPLAN" "$WORK"; do
    [[ "$path" == /* ]] || { echo "Use absolute paths for all inputs and WORK" >&2; exit 2; }
done
mkdir -p "$WORK"
test -z "$(ls -A "$WORK")" || { echo 'Use an empty work directory'; exit 1; }
export ISLMC="$WORK/isl-mx" ISLPLAN="$WORK/isl-planner"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CC=gcc CXX=g++ LDSHARED="gcc -shared"
export CFLAGS="-O3 -march=native -ffp-contract=off -g0 -fwrapv -fno-math-errno" CXXFLAGS="-O3 -march=native -ffp-contract=off -g0 -fwrapv -fno-math-errno"
export PYTHONPATH="$NEWROOT/benchmarks/sec:$NEWTK:$OLDMC"
ulimit -s unlimited
python verify_sources.py > "$WORK/environment.json"
export PREVMC="$WORK/prior-mx" PREVWORK="$WORK/prior"
mkdir -p "$ISLMC" "$PREVWORK"
# The prior planner adapter checks that its input has a valid Git HEAD.
git clone --quiet --shared --no-checkout "$OLDPLAN" "$ISLPLAN"
cp -r "$OLDMC/modelx_cython" "$ISLMC/"
cp -r "$OLDMC/doc" "$ISLMC/"
cp "$OLDMC/pyproject.toml" "$ISLMC/"
git -C "$ISLPLAN" checkout HEAD -- LICENSE.txt devnotes/platform-study
patch --batch -d "$ISLMC" -p1 --fuzz=0 < compiler/modelx-cython.patch
patch --batch -d "$ISLPLAN" -p1 --fuzz=0 < compiler/lifelib.patch
cp -r "$ISLMC" "$PREVMC"
patch --batch --reverse -d "$PREVMC" -p1 --fuzz=0 < compiler/from-7cd57ee-kit.patch
# An optional working compiler can be checked against the pinned generated
# source and numerical evidence while the original and prior builds stay pinned.
if [[ -n "${ISLMC_CANDIDATE:-}" ]]; then
    [[ "$ISLMC_CANDIDATE" == /* && -f "$ISLMC_CANDIDATE/modelx_cython/_isl.py" ]] || {
        echo 'ISLMC_CANDIDATE must be an absolute compiler checkout path.'
        exit 1
    }
    cp -r "$ISLMC_CANDIDATE/modelx_cython/." "$ISLMC/modelx_cython/"
fi
echo "Running compiler checks in $WORK"
(
    export PYTHONPATH="$ISLMC:$ISLPLAN/devnotes/platform-study/gpu-pilot:$PYTHONPATH"
    export MODELX_CYTHON_REFERENCE="$ISLPLAN"
    export CFLAGS="-O0 -g0" CXXFLAGS="-O0 -g0" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    python -m pytest -q -p no:cacheprovider "$ISLMC"/modelx_cython/tests/test*isl*.py \
      "$ISLPLAN/devnotes/platform-study/gpu-pilot/looptool/tests/test_isl.py" > "$WORK/isl-tests.log"
    python -m pytest -q -p no:cacheprovider "$ISLMC"/modelx_cython/tests/test_{config,parser,usage,builder,tracer,powers}.py > "$WORK/compiler-tests.log"
    python scalar_smoke.py "$ISLMC" "$WORK/scalar" > "$WORK/scalar.log"
    python -m pytest -q -p no:cacheprovider "$ISLMC/modelx_cython/tests/test_prepared_loops.py" > "$WORK/prepared-tests.log"
)
build_pair(){
  set -euo pipefail
  local m="$1"
  python export_one.py "$m"
  if test -f "$NEWROOT/benchmarks/sec/baseline/$m.patch";then python reverse.py "$m";fi
  python original.py "$m"
  python unified_report.py "$m"
  # Regenerate prior sources for size and identity checks only. No third timed variant.
  mkdir "$PREVWORK/$m"
  ln -s "$WORK/$m/loop" "$PREVWORK/$m/loop"
  ISLMC="$PREVMC" WORK="$PREVWORK" python unified_report.py "$m"
  python validate_build.py "$m"
  bash native.sh "$m" loop
  bash native.sh "$m" isl
  python check.py "$m"
}
export -f build_pair
echo "Generating, compiling and checking 19 products. See $WORK/<product>.log"
xargs -n1 -P "${JOBS:-3}" bash -ec '
  trap "echo Failed. Inspect \"\$WORK/\$1.log\" >&2" EXIT
  build_pair "$1" >"$WORK/$1.log" 2>&1
  trap - EXIT
  echo "$1 verified"
' _ < products.txt
python audit.py --output "$WORK" --benchmark "$NEWROOT/benchmarks/sec" > "$WORK/audit.json"
PYTHONPATH="$ISLMC:$PYTHONPATH" python differential.py > "$WORK/differential.log"
python measure.py
python validate_build.py
cpu="${CPU:-$(python -c 'import os; print(max(os.sched_getaffinity(0)))')}"
taskset -c "$cpu" python -u time_pair.py | tee "$WORK/timing.log"
taskset -c "$cpu" python -u mirror.py | tee "$WORK/mirror.log"
python collect.py "$WORK" "$WORK/results"
python compare_orders.py "$WORK" "$WORK/results"
cp "$WORK"/{size.json,size.csv,compiler-tests.log,scalar.log,prepared-tests.log,differential.log} "$WORK/results/"
cp "$WORK/same-code.json" "$WORK/results/"
cp results/{export-sha256.json,revisions.json} "$WORK/results/"
python verify_results.py "$WORK/results"
echo "Results: $WORK/results"
