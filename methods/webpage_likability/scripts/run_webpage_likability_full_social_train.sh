#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-3}"
export PYTHONPATH="$ROOT/methods/webpage_likability:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-/data/miniconda3/envs/vu_cutclaw/bin/python}"

OUT="$ROOT/methods/webpage_likability/data_outputs/full_8_agent_outputs/social_train_8_agent_outputs.jsonl"
SUMMARY="$ROOT/methods/webpage_likability/data_outputs/full_8_agent_outputs/social_train_summary.json"

"$PYTHON_BIN" "$ROOT/methods/webpage_likability/scripts/run_webpage_8_agent_generation_hf.py" \
  --data-root "$ROOT/benchmarks/webpage_likability/website-aesthetics-datasets" \
  --split train \
  --limit 0 \
  --seed 7 \
  --agent-set social \
  --output "$OUT" \
  --model-path /data/llm_models/Qwen/Qwen3-VL-8B-Instruct \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3

"$PYTHON_BIN" "$ROOT/methods/webpage_likability/scripts/eval_webpage_mvp.py" \
  --input "$OUT" \
  --output "$SUMMARY"
