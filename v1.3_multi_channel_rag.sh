#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CASES="${CASES:-$ROOT/artifacts/evaluation/cmedqa2_test_4000.jsonl}"
BGE_MODEL_PATH="${BGE_MODEL_PATH:-$ROOT/models/bge-small-zh-v1.5}"
BGE_DEVICE="${BGE_DEVICE:-cuda}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-$ROOT/models/Qwen2.5-7B-Instruct}"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
DEVICE="${DEVICE:-cuda}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
OUTPUT_DIR="$ROOT/artifacts/experiments/v1.3_multi_channel_rag"
EVAL_LEXICAL_INDEX="$ROOT/artifacts/cmedqa2/cmedqa2.eval_answers.lexical.sqlite"

if [[ ! -f "$EVAL_LEXICAL_INDEX" ]]; then
  echo "Missing lexical index: $EVAL_LEXICAL_INDEX" >&2
  echo "Build it with scripts/build_lexical_index.py; see README." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
LEGACY_RANKINGS="$ROOT/artifacts/evaluation/v1.3.0_full_multi_channel_retrieval.jsonl"
LEGACY_PREDICTIONS="$ROOT/artifacts/evaluation/v1.3.0_full_multi_channel_rag.jsonl"
if [[ ! -f "$OUTPUT_DIR/rankings.jsonl" && -f "$LEGACY_RANKINGS" ]]; then
  cp "$LEGACY_RANKINGS" "$OUTPUT_DIR/rankings.jsonl"
fi
if [[ ! -f "$OUTPUT_DIR/predictions.jsonl" && -f "$LEGACY_PREDICTIONS" ]]; then
  cp "$LEGACY_PREDICTIONS" "$OUTPUT_DIR/predictions.jsonl"
fi

"$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
  --cases "$CASES" \
  --retrieval-mode multi_channel \
  --retrieval-only \
  --bge-model-path "$BGE_MODEL_PATH" \
  --bge-device "$BGE_DEVICE" \
  --version v1.3.0-multi-channel-retrieval \
  --output "$OUTPUT_DIR/rankings.jsonl" \
  --metrics "$OUTPUT_DIR/retrieval_metrics.json" \
  --resume

"$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
  --cases "$CASES" \
  --retrieval-mode multi_channel \
  --reuse-retrieval "$OUTPUT_DIR/rankings.jsonl" \
  --qwen-model-path "$QWEN_MODEL_PATH" \
  --qwen-model-id "$QWEN_MODEL_ID" \
  --device "$DEVICE" \
  --attn-implementation "$ATTN_IMPLEMENTATION" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --version v1.3.0-multi-channel-rag \
  --output "$OUTPUT_DIR/predictions.jsonl" \
  --metrics "$OUTPUT_DIR/metrics.json" \
  --resume
