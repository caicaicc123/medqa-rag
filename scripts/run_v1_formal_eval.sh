#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${ROOT_DIR}"

"${PYTHON_BIN}" scripts/build_eval_cases.py
"${PYTHON_BIN}" scripts/evaluate_v1_baseline.py \
  --profile server \
  --device auto \
  --batch-size "${EVAL_BATCH_SIZE:-4}" \
  --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-96}" \
  --judge-max-new-tokens "${EVAL_JUDGE_MAX_NEW_TOKENS:-40}"

"${PYTHON_BIN}" scripts/build_metrics_comparison.py
"${PYTHON_BIN}" scripts/plot_version_metrics.py

