#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-$ROOT/models/Qwen2.5-0.5B-Instruct}"
RAG_SFT_FILE="${RAG_SFT_FILE:-$ROOT/data/processed/cMedQA2/rag_sft_train.jsonl}"
INIT_ADAPTER="${INIT_ADAPTER:-$ROOT/outputs/qwen2.5-0.5b-medical-lora}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/qwen2.5-0.5b-medical-rag-lora}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

if [[ ! -f "$RAG_SFT_FILE" ]]; then
  echo "Missing RAG SFT file: $RAG_SFT_FILE" >&2
  echo "Run bash v1.6_build_rag_sft.sh first." >&2
  exit 1
fi
if [[ ! -f "$INIT_ADAPTER/adapter_config.json" ]]; then
  echo "Missing initial adapter: $INIT_ADAPTER" >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  EXTRA_ARGS+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

"$PYTHON_BIN" "$ROOT/scripts/train_lora.py" \
  --model-path "$MODEL_PATH" \
  --rag-sft-file "$RAG_SFT_FILE" \
  --init-adapter "$INIT_ADAPTER" \
  --output-dir "$OUTPUT_DIR" \
  --version v1.6.0 \
  --max-seq-length "$MAX_SEQ_LENGTH" \
  --per-device-batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps "$GRAD_ACCUM" \
  --learning-rate "$LEARNING_RATE" \
  --num-train-epochs "$NUM_EPOCHS" \
  --max-steps "$MAX_STEPS" \
  --save-steps "$SAVE_STEPS" \
  --compact-rag-prompt \
  --no-gradient-checkpointing \
  "${EXTRA_ARGS[@]}"
