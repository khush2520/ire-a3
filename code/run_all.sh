#!/usr/bin/env bash
# Run the benchmarks and generate figures and standalone result tables.
# Usage:
#   bash run_all.sh          # full run on SIFT 1M + GloVe-100
#   bash run_all.sh --quick  # small subset (first 100k vectors), < 15 min on a laptop
set -euo pipefail

QUICK=0
if [[ "${1:-}" == "--quick" ]]; then
  QUICK=1
fi

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

# 1. Fetch data (idempotent)
"$PYTHON" scripts/download_data.py

# 2. Part 1: exact baseline + unit tests
"$PYTHON" -m pytest tests/ -q

# 3. Run all experiments
if [[ "$QUICK" -eq 1 ]]; then
  "$PYTHON" scripts/run_all.py --quick
else
  "$PYTHON" scripts/run_all.py
fi

if [[ "$QUICK" -eq 1 ]]; then
  echo "Done. Quick-mode measurements are in ../results/results_quick.csv."
else
  echo "Done. Full-run measurements are in ../results/results.csv."
fi
