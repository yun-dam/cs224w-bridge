#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
if [ $# -lt 2 ]; then
  echo "usage: scripts/run_eval.sh LLM CONFIG [RUN ...]"
  echo "  LLM:    gemini-2.5-flash | gemini-4-hydrogen | gpt-oss-120b | nemotron-super-3 | qwen-3.8-flash-next"
  echo "  CONFIG: E0 | E1 | E5 | E9"
  exit 1
fi
LLM=$1; CONFIG=$2; shift 2
RUNS=${*:-1 2 3}
unset BKGQA_PROVIDER BKGQA_FC LLM_SEED LLM_REASONING_EFFORT
case $LLM in
  gemini-2.5-flash)    export BKGQA_MODEL=gemini-2.5-flash BKGQA_LOCATION=${BKGQA_LOCATION:-us-central1} ;;
  gemini-4-hydrogen)   export BKGQA_MODEL=gemini-4-hydrogen BKGQA_LOCATION=global BKGQA_FC=1 ;;
  gpt-oss-120b)        export BKGQA_PROVIDER=openai LLM_MODEL=${LLM_MODEL:-gpt-oss-120b} LLM_REASONING_EFFORT=medium ;;
  nemotron-super-3)    export BKGQA_PROVIDER=openai LLM_MODEL=${LLM_MODEL:-nemotron-super-3} ;;
  qwen-3.8-flash-next) export BKGQA_PROVIDER=openai LLM_MODEL=${LLM_MODEL:-qwen-3.8-flash-next} ;;
  *) echo "unknown LLM $LLM"; exit 1 ;;
esac
if [ "${BKGQA_PROVIDER:-}" != openai ]; then : "${GOOGLE_CLOUD_PROJECT:?set GOOGLE_CLOUD_PROJECT}"; fi
CTX=${CONTEXTS:-artifacts/contexts/buildingqa}
for run in $RUNS; do
  [ "${BKGQA_PROVIDER:-}" = openai ] && export LLM_SEED=$run
  $PY -m evaluation.eval_buildingqa --tag "_$LLM" --refiner --store Oxigraph --ctx-dir "$CTX" \
      run --config "$CONFIG" --run "$run" --workers "${WORKERS:-4}" ${RERUN_ERRORS:+--rerun-errors "$RERUN_ERRORS"}
done
