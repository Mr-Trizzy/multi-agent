#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-4}"
export PYTHONPATH="$ROOT/methods/content_behavior_corpus/scripts:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-/data/miniconda3/envs/vu_cutclaw/bin/python}"

OUT="$ROOT/methods/content_behavior_corpus/data_outputs/mvp_outputs/train30_cbc_likes_8_agent_outputs.jsonl"
SUMMARY="$ROOT/methods/content_behavior_corpus/data_outputs/mvp_outputs/train30_cbc_likes_summary.json"
LOG="$ROOT/methods/content_behavior_corpus/data_outputs/mvp_outputs/train30_cbc_likes.log"

"$PYTHON_BIN" "$ROOT/methods/content_behavior_corpus/scripts/run_cbc_8_agent_generation_hf.py" \
  --data-root "$ROOT/benchmarks/tweet_engagement/content-behavior-corpus" \
  --split train \
  --target likes \
  --limit 30 \
  --seed 7 \
  --agent-set cbc \
  --output "$OUT" \
  --model-path /data/llm_models/Qwen/Qwen3-VL-8B-Instruct \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3 \
  2>&1 | tee "$LOG"

"$PYTHON_BIN" "$ROOT/methods/content_behavior_corpus/scripts/eval_cbc_mvp.py" \
  --input "$OUT" \
  --output "$SUMMARY"
