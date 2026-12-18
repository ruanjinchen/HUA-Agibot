#!/usr/bin/env bash
# Run CPU inference, record a new exercise and replay its torques from reset.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) == Darwin ]]; then unset MUJOCO_GL PYOPENGL_PLATFORM; fi
export OPENBLAS_NUM_THREADS=1
python=${PYTHON:-.venv/bin/python}
if [[ ! -x "$python" && -z "${PYTHON:-}" ]]; then python=python3; fi
root=${HUA_RUNS_ROOT:-runs}
mkdir -p "$root"
folder=$(mktemp -d "$root/check-a3.XXXXXXXX")
echo "Saving run in $folder"
"$python" -m hua.a3 check
"$python" -m hua.a3 demo --output "$folder/kitchen"
"$python" -m hua.a3 verify "$folder/kitchen" > "$folder/verified.json"
"$python" - "$folder" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
summary = json.loads((folder / "kitchen/summary.json").read_bytes())
score = json.loads((folder / "verified.json").read_bytes())
print(json.dumps(score, indent=2))
if (summary["model_calls"] or summary["rejected"] or not score["exercise_passed"]
        or not all(score["exercise_checks"].values())):
    raise SystemExit("A3 exercise failed")
print("A3 offline exercise and independent replay passed.")
PY
