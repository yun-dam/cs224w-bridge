#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ ! -d data/BuildingQA ]; then
  git clone https://github.com/INFERLab/BuildingQA.git data/BuildingQA
fi
git -C data/BuildingQA checkout b792a62
