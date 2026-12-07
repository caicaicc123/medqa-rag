#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CASES="${CASES:-$ROOT/artifacts/evaluation/cmedqa2_test_4000.jsonl}"
BGE_MODEL_PATH="${BGE_MODEL_PATH:-$ROOT/models/bge-small-zh-v1.5}"
BGE_DEVICE="${BGE_DEVICE:-cuda}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-$ROOT/models/Qwen2.5-0.5B-Instruct}"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen/Qwen2.5-0.5B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-$ROOT/outputs/qwen2.5-0.5b-medical-lora}"
DEVICE="${DEVICE:-cuda}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
RANKINGS="${RANKINGS:-$ROOT/artifacts/experiments/v1.3_multi_channel_rag/rankings.jsonl}"
OUTPUT_DIR="$ROOT/artifacts/experiments/v1.5_rag_lora"

if [[ ! -f "$ADAPTER_PATH/adapter_config.json" ]]; then
  echo "Missing LoRA adapter: $ADAPTER_PATH" >&2
  echo "Run bash v1.4_lora_train.sh first." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
if [[ ! -f "$RANKINGS" ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
    --cases "$CASES" \
    --retrieval-mode multi_channel \
    --retrieval-only \
    --bge-model-path "$BGE_MODEL_PATH" \
    --bge-device "$BGE_DEVICE" \
    --version v1.5.0-multi-channel-retrieval \
    --output "$OUTPUT_DIR/rankings.jsonl" \
    --metrics "$OUTPUT_DIR/retrieval_metrics.json" \
    --resume
  RANKINGS="$OUTPUT_DIR/rankings.jsonl"
fi

"$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
  --cases "$CASES" \
  --retrieval-mode multi_channel \
  --reuse-retrieval "$RANKINGS" \
  --adapter-path "$ADAPTER_PATH" \
  --qwen-model-path "$QWEN_MODEL_PATH" \
  --qwen-model-id "$QWEN_MODEL_ID" \
  --device "$DEVICE" \
  --attn-implementation "$ATTN_IMPLEMENTATION" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --version v1.5.0-multi-channel-rag-lora \
  --output "$OUTPUT_DIR/predictions.jsonl" \
  --metrics "$OUTPUT_DIR/metrics.json" \
  --resume
