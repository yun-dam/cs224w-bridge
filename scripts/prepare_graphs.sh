#!/usr/bin/env bash
# Gold rows and graph inputs of the BuildingQA evaluation buildings (needs data/BuildingQA, see setup_data.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
$PY -m evaluation.gold
$PY -m retriever.clean --buildings buildingqa
$PY -m retriever.graph --buildings buildingqa
$PY -m retriever.qt_schema --buildings b59
