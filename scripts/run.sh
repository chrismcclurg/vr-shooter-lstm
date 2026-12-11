#!/usr/bin/env bash
# Train every model from raw data, then score the retrained weights.
#   bash scripts/run.sh
# Set up and activate the environment first (see the main README).
# Finished training runs are skipped, so an interrupted run can be restarted.
# For a completely fresh retrain, delete results/retrain/ first.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

rm -rf data/cache                       # never reuse inputs derived from older weights
python -m pytest -q

mkdir -p results/retrain
{
    python src/train.py
    python src/evaluate.py --weights results/retrain/weights
} 2>&1 | tee -a results/retrain/run.log

echo "Results are in results/retrain/ (comparison.csv, per_subject.csv, tests.csv)"
