#!/usr/bin/env bash
set -euo pipefail

cd /data/liangjs/multi_agent_aggregate

PY=/data/miniconda3/envs/vu_cutclaw/bin/python
MODEL=/data/llm_models/Qwen/Qwen3-VL-8B-Instruct
DATA=benchmarks/tweet_engagement/content-behavior-corpus
OUT=methods/medium_task_runs/content_behavior_corpus/data_outputs/agent_outputs

mkdir -p "$OUT"

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4} "$PY" -u methods/content_behavior_corpus/scripts/run_cbc_8_agent_generation_hf.py \
  --data-root "$DATA" \
  --split train \
  --target like_ratio \
  --limit "${TRAIN_LIMIT:-100}" \
  --seed 7 \
  --agent-set cbc \
  --output "$OUT/train100_like_ratio_outputs.jsonl" \
  --model-path "$MODEL" \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4} "$PY" -u methods/content_behavior_corpus/scripts/run_cbc_8_agent_generation_hf.py \
  --data-root "$DATA" \
  --split test \
  --target like_ratio \
  --limit "${TEST_LIMIT:-100}" \
  --seed 7 \
  --agent-set cbc \
  --output "$OUT/test100_like_ratio_outputs.jsonl" \
  --model-path "$MODEL" \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3
