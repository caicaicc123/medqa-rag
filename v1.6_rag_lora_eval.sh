#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CASES="${CASES:-$ROOT/artifacts/evaluation/cmedqa2_test_4000.jsonl}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-$ROOT/models/Qwen2.5-0.5B-Instruct}"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen/Qwen2.5-0.5B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-$ROOT/outputs/qwen2.5-0.5b-medical-rag-lora}"
DEVICE="${DEVICE:-cuda}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
RANKINGS="${RANKINGS:-$ROOT/artifacts/experiments/v1.3_multi_channel_rag/rankings.jsonl}"
OUTPUT_DIR="$ROOT/artifacts/experiments/v1.6_rag_lora"

if [[ ! -f "$ADAPTER_PATH/adapter_config.json" ]]; then
  echo "Missing RAG LoRA adapter: $ADAPTER_PATH" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
"$PYTHON_BIN" "$ROOT/scripts/run_rag_eval.py" \
  --cases "$CASES" \
  --retrieval-mode multi_channel \
  --reuse-retrieval "$RANKINGS" \
  --adapter-path "$ADAPTER_PATH" \
  --qwen-model-path "$QWEN_MODEL_PATH" \
  --qwen-model-id "$QWEN_MODEL_ID" \
  --device "$DEVICE" \
  --attn-implementation "$ATTN_IMPLEMENTATION" \
  --compact-rag-prompt \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --version v1.6.0-rag-aware-lora \
  --output "$OUTPUT_DIR/predictions.jsonl" \
  --metrics "$OUTPUT_DIR/metrics.json" \
  --resume
