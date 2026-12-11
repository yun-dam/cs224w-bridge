#!/usr/bin/env bash
# Retrain the three retriever checkpoints from the Build2SPARQL training buildings.
#   data:  source graphs -> cleaned graphs -> graph tensors -> query labels, synthetic queries -> training samples
#   GNN:   gnn_base -> gnn_brick                       (Brick retriever,  "deepest" typing)
#          gnn_base -> gnn_s223_base -> gnn_s223        (223P retriever,   "specific" typing)
#   QT:    qt_base  -> qt_s223                          (223P query-template decoder)
# Checkpoints: runs/checkpoints/<name>.pt (+ <name>.jsonl training log).
# Needs data/Build2SPARQL_v1.0/<building>.json (see README) and data/BuildingQA (scripts/setup_data.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
PROCS=${PROCS:-8}
CK=runs/checkpoints

# ---- data
$PY -m retriever.acquire --buildings training
$PY -m retriever.clean --buildings training
$PY -m retriever.graph --buildings training
$PY -m retriever.labels --buildings training --procs "$PROCS"
$PY -m retriever.synth --buildings training --procs "$PROCS"
$PY -m retriever.synth_long --buildings training --procs "$PROCS"
$PY -m retriever.prep --typing deepest --out brick
$PY -m retriever.prep --typing specific --paraphrase-long long_paraphrased --out s223
$PY -m retriever.qt_schema --buildings training
$PY -m retriever.qt_labels --buildings training --procs "$PROCS"

# ---- GNN retriever (NBFNet-QC, d 64, 6 relation and 6 entity layers, lambda_path 0.5, batch 16)
$PY -m retriever.train --prep brick --name gnn_base --lr 5e-4 --epochs 20 --patience 3
$PY -m retriever.train --prep brick --name gnn_brick --init $CK/gnn_base.pt --buildings brick \
    --lr 2e-4 --epochs 20 --patience 3
$PY -m retriever.train --prep s223 --name gnn_s223_base --init $CK/gnn_base.pt --deg-norm \
    --lr 3e-4 --epochs 8 --patience 2
$PY -m retriever.train --prep s223 --name gnn_s223 --init $CK/gnn_s223_base.pt --deg-norm --buildings s223 \
    --lr 5e-4 --epochs 20 --patience 3

# ---- query-template decoder (d 128, 4 encoder and 2 decoder layers, 4 heads, batch 16)
$PY -m retriever.qt_train --name qt_base --lr 3e-4 --epochs 12 --patience 3
$PY -m retriever.qt_train --name qt_s223 --init $CK/qt_base.pt --buildings s223 --lr 1.5e-4 --epochs 10 --patience 3

echo "checkpoints in $CK: gnn_brick.pt gnn_s223.pt qt_s223.pt"
echo "contexts with them: python -m retriever.contexts --brick-ckpt $CK/gnn_brick.pt --s223-ckpt $CK/gnn_s223.pt --qt-ckpt $CK/qt_s223.pt --out runs/contexts/retrained"
