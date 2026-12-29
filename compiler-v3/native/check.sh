#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 0 ]]; then
    build=$(mktemp -d)
    trap 'rm -rf "$build"' EXIT
else
    mkdir -- "$1"
    build=$(cd "$1" && pwd)
fi
cd "$(dirname "$0")"
flags=(-O2 -Wall -Wextra -Werror -ffp-contract=off)
g++ -std=c++17 "${flags[@]}" -fopenmp -fPIC -fvisibility=hidden -c mx.cpp -o "$build/mx.o"
g++ -std=c++17 "${flags[@]}" -fopenmp forecast.cpp "$build/mx.o" -o "$build/forecast"
g++ -shared -fopenmp "$build/mx.o" -Wl,-soname,libmxprobe.so.1 -o "$build/libmxprobe.so.1"
for host in verify dashboard; do
    gcc -std=c11 "${flags[@]}" "$host.c" -L"$build" -Wl,-rpath,'$ORIGIN' \
        -l:libmxprobe.so.1 -lm -o "$build/$host"
done
cd "$build"
for file in forecast libmxprobe.so.1 dashboard verify; do
    deps=$(ldd "./$file")
    syms=$(nm -D "./$file")
    if grep -Eiq 'libpython|not found|[[:space:]]_?Py[A-Z_]' <<<"$deps $syms"; then exit 1; fi
done
# Check the report-only ABI and reject unrecognized CLI requests before output.
test "$(nm -D --defined-only libmxprobe.so.1 | awk '{print $NF}')" = mx_project_v1
for request in cell precs succs overwrite undeclared_report; do
    if printf '1 0 1 100 3\n' | ./forecast "$request" >unexpected; then exit 1; fi
    test ! -s unexpected
    if printf '1 0 1 100 3 %s\n' "$request" | ./forecast >unexpected; then exit 1; fi
    test ! -s unexpected
done
if ldd ./forecast | grep 'libmxprobe'; then exit 1; fi
readelf -d ./dashboard | grep 'NEEDED.*libmxprobe.so.1'
run=(env -i PATH=/nonexistent OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=8)
"${run[@]}" ./verify >ref
printf '2 0.01 5\n100 0\n250 1\n100 3\n500 12\n120 120\n' | "${run[@]}" ./forecast >rows
printf '1 1 -0.01\n3 3 0.01\n3 2 0.02\n4 4 -1\n' | "${run[@]}" ./dashboard >events
paste ref rows | awk 'NF!=2 || ($1-$2)^2>1e-12 {exit 1} END {if(NR!=5) exit 1}'
awk 'NR==FNR {s+=$1; next}
     FNR==1 && $1=="show" && $2==1 && $3>0 && $3<s {ok++}
     FNR==2 && $1=="show" && $2==3 && ($3-s)^2<=1e-12 {ok++}
     FNR==3 && $0=="stale 2" {ok++}
     FNR==4 && $0=="error 2" {ok++}
     END {if (ok!=4 || FNR!=4) exit 1}' ref events
cat events
echo "Native smoke checks passed"
