#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
weights=()
if [[ $# -gt 0 ]]; then weights=(--weights "$1"); fi
python src/train.py pet v1
for dataset in pet flowers; do
  for pool in cls patch; do
    python src/train.py "$dataset" v2 --pool "$pool" "${weights[@]}"
  done
  ranks=(8)
  if [[ "$dataset" == pet ]]; then ranks=(4 8 16); fi
  for rank in "${ranks[@]}"; do
    python src/train.py "$dataset" v4 --rank "$rank" "${weights[@]}"
  done
done
