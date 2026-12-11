#!/usr/bin/env bash
# E1 / E5 / E9 contexts of all BuildingQA questions with the shipped checkpoints, compared with the shipped contexts.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
OUT=${OUT:-runs/contexts/buildingqa}
$PY -m retriever.contexts --configs E1 E5 E9 --out "$OUT"
$PY scripts/compare_contexts.py --a artifacts/contexts/buildingqa --b "$OUT"
