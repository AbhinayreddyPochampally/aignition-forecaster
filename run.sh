#!/usr/bin/env bash
set -euo pipefail

# AIgnition probabilistic forecaster - single entry point.
# Usage:   ./run.sh <DATA_DIR> <MODEL_PATH> <OUTPUT_PATH>
# Defaults let it run locally with no arguments.

DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

mkdir -p "$(dirname "$OUTPUT_PATH")"

# 1. Generate features (normalize + validate the CSVs in DATA_DIR)
python src/generate_features.py --data-dir "$DATA_DIR" --out features.csv

# 2. Load the pickled model and write probabilistic predictions
python src/predict.py --features features.csv --model "$MODEL_PATH" --output "$OUTPUT_PATH"

echo "Done. Predictions written to $OUTPUT_PATH"
