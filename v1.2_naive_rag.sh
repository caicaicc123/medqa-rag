#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CASES="${CASES:-$ROOT/artifacts/evaluation/cmedqa2_test_4000.jsonl}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-$ROOT/models/Qwen2.5-7B-Instruct}"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
DEVICE="${DEVICE:-cuda}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
OUTPUT_DIR="$ROOT/artifacts/experiments/v1.2_naive_rag"
RANKINGS="$ROOT/artifacts/experiments/v1.1_retrieval/rankings.jsonl"

if [[ ! -f "$RANKINGS" ]]; then
  bash "$ROOT/v1.1_retrieval.sh"
fi

mkdir -p "$OUTPUT_DIR"
LEGACY_PREDICTIONS="$ROOT/artifacts/evaluation/v1.2.0_full_dense_rag.jsonl"
if [[ ! -f "$OUTPUT_DIR/predictions.jsonl" && -f "$LEGACY_PREDICTIONS" ]]; then
  cp "$LEGACY_PREDICTIONS" "$OUTPUT_DIR/predictions.jsonl"
fi

"$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
  --cases "$CASES" \
  --retrieval-mode dense \
  --reuse-retrieval "$RANKINGS" \
  --qwen-model-path "$QWEN_MODEL_PATH" \
  --qwen-model-id "$QWEN_MODEL_ID" \
  --device "$DEVICE" \
  --attn-implementation "$ATTN_IMPLEMENTATION" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --version v1.2.0-naive-rag \
  --output "$OUTPUT_DIR/predictions.jsonl" \
  --metrics "$OUTPUT_DIR/metrics.json" \
  --resume
