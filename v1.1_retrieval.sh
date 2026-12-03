#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CASES="${CASES:-$ROOT/artifacts/evaluation/cmedqa2_test_4000.jsonl}"
BGE_MODEL_PATH="${BGE_MODEL_PATH:-$ROOT/models/bge-small-zh-v1.5}"
BGE_DEVICE="${BGE_DEVICE:-cuda}"
OUTPUT_DIR="$ROOT/artifacts/experiments/v1.1_retrieval"

mkdir -p "$OUTPUT_DIR"
LEGACY_RANKINGS="$ROOT/artifacts/evaluation/v1.2.0_full_dense_retrieval.jsonl"
if [[ ! -f "$OUTPUT_DIR/rankings.jsonl" && -f "$LEGACY_RANKINGS" ]]; then
  cp "$LEGACY_RANKINGS" "$OUTPUT_DIR/rankings.jsonl"
fi

"$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
  --cases "$CASES" \
  --retrieval-mode dense \
  --retrieval-only \
  --bge-model-path "$BGE_MODEL_PATH" \
  --bge-device "$BGE_DEVICE" \
  --version v1.1.0-retrieval \
  --output "$OUTPUT_DIR/rankings.jsonl" \
  --metrics "$OUTPUT_DIR/metrics.json" \
  --resume
