#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
$PY -m evaluation.eval_buildingqa score
$PY scripts/tables.py
