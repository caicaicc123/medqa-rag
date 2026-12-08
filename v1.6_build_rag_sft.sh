#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
BGE_MODEL_PATH="${BGE_MODEL_PATH:-$ROOT/models/bge-small-zh-v1.5}"
BGE_DEVICE="${BGE_DEVICE:-cuda}"
OUTPUT="${OUTPUT:-$ROOT/data/processed/cMedQA2/rag_sft_train.jsonl}"

"$PYTHON_BIN" "$ROOT/scripts/build_rag_sft.py" \
  --bge-model-path "$BGE_MODEL_PATH" \
  --bge-device "$BGE_DEVICE" \
  --output "$OUTPUT" \
  --stats "$ROOT/artifacts/experiments/v1.6_rag_lora/rag_sft_stats.json"
