#!/usr/bin/env bash
# Train NBFNet-QC and the six comparison models for one seed, then evaluate them on the test split.
#   blog/code/experiments/seed_chain.sh SEED            (0, 1, 2 for Table 3)
#   ONLY="compgcn_qc_l2 compgcn_qc_l6" blog/code/experiments/seed_chain.sh SEED   trains only those names
# Seed 0 names carry no _s0 suffix; aggregate_seeds.py groups them with _s1 / _s2.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=$1; PY=${PYTHON:-python}; E=blog/code/experiments; L=runs/logs; mkdir -p $L
SFX=$([ "$S" = 0 ] && echo "" || echo "_s$S")
train() { [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $1 "* ]] && return 0
          $PY $E/train_baseline.py --name $1$SFX --seed $S "${@:2}" > $L/train_$1$SFX.log 2>&1; }
train contextgnn    --encoder contextgnn
train compgcn_l2    --encoder compgcn --layers 2
train compgcn_l6    --encoder compgcn --layers 6
train gcn_norel_l6  --encoder gcn --layers 6
train mlp_text      --encoder mlp
train compgcn_qc_l2 --encoder compgcn_qc --layers 2
train compgcn_qc_l6 --encoder compgcn_qc --layers 6
$PY $E/eval_baseline.py --models contextgnn$SFX compgcn_l2$SFX compgcn_l6$SFX gcn_norel_l6$SFX mlp_text$SFX \
    compgcn_qc_l2$SFX compgcn_qc_l6$SFX --out runs/exp/retriever_eval_baselines$SFX.json > $L/eval_baselines$SFX.log 2>&1
echo "seed $S done"
