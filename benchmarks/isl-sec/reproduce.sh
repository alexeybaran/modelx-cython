#!/usr/bin/env bash
# Fetch immutable public inputs, install the isolated environment and run from scratch.
set -euo pipefail
if (( $# > 1 )); then echo "Usage: bash reproduce.sh [new-directory]" >&2; exit 2; fi
if (( $# )); then
    mkdir -- "$1"
    dest=$(cd "$1" && pwd -P)
else
    dest=$(mktemp -d "${TMPDIR:-/tmp}/isl-sec.XXXXXXXX")
fi
cd "$(dirname "$0")"
echo "Reproduction directory: $dest"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE NEWTK MODELX_CYTHON_REFERENCE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python3.12 verify_results.py
export OLDMC="$dest/modelx-cython" NEWROOT="$dest/lifelib" OLDPLAN="$dest/planner" WORK="$dest/work"
read -r mc ll plan < <(python3.12 -c 'import json; r=json.load(open("results/revisions.json")); print(r["original"], r["lifelib"], r["planner"])')
get_revision() {
    git init --quiet "$1"
    git -C "$1" remote add origin "https://github.com/alexeybaran/$2.git"
    git -C "$1" fetch --quiet --depth=1 --no-tags origin "$3"
    git -C "$1" checkout --quiet --detach "$3"
}
get_revision "$OLDMC" modelx-cython "$mc"
get_revision "$NEWROOT" lifelib "$ll"
git -C "$NEWROOT" fetch --quiet --depth=1 --no-tags origin "$plan"
git -C "$NEWROOT" worktree add --quiet --detach "$OLDPLAN" "$plan"
python3.12 -m venv "$dest/venv"
export PATH="$dest/venv/bin:$PATH"
python -m pip install -r compiler/requirements.lock
python -m pip install --no-deps --no-build-isolation -e "$OLDMC"
python -m pip check
bash run.sh
