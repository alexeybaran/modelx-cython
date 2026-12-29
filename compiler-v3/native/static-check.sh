#!/usr/bin/env bash
set -euo pipefail
# Optional GNU/Linux single-file CLI check. Requires static toolchain libraries.
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
bash check.sh "$tmp/build"
cd "$tmp/build"
g++ -std=c++17 -O2 -ffp-contract=off -static -fopenmp "$OLDPWD/forecast.cpp" mx.o -o forecast-static
if readelf -d forecast-static | grep NEEDED; then exit 1; fi
printf '2 0.01 5\n100 0\n250 1\n100 3\n500 12\n120 120\n' | env -i PATH=/nonexistent OMP_THREAD_LIMIT=8 ./forecast-static >static-rows
diff rows static-rows
echo 'Static CLI passed'
