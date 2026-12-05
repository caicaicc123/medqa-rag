#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-$ROOT/models/Qwen2.5-0.5B-Instruct}"
DATA_DIR="${DATA_DIR:-$ROOT/data/processed/cMedQA2}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/qwen2.5-0.5b-medical-lora}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LEARNING_RATE="${LEARNING_RATE:-0.0002}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"

EXTRA_ARGS=()
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  EXTRA_ARGS+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi
if [[ "$GRADIENT_CHECKPOINTING" == "0" ]]; then
  EXTRA_ARGS+=(--no-gradient-checkpointing)
fi

"$PYTHON_BIN" "$ROOT/scripts/train_lora.py" \
  --model-path "$MODEL_PATH" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --max-seq-length "$MAX_SEQ_LENGTH" \
  --per-device-batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps "$GRAD_ACCUM" \
  --learning-rate "$LEARNING_RATE" \
  --num-train-epochs "$NUM_EPOCHS" \
  --max-steps "$MAX_STEPS" \
  --save-steps "$SAVE_STEPS" \
  "${EXTRA_ARGS[@]}"
