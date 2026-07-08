#!/usr/bin/env bash
set -euo pipefail

cd /data/liangjs/multi_agent_aggregate

PY=/data/miniconda3/envs/vu_cutclaw/bin/python
MODEL=/data/llm_models/Qwen/Qwen3-VL-8B-Instruct
DATA=benchmarks/lambda_ad_memorability
OUT=methods/medium_task_runs/lambda_ad_memorability/data_outputs/agent_outputs

mkdir -p "$OUT"

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-3} "$PY" -u methods/lambda_ad_memorability/scripts/run_lambda_8_agent_generation_hf.py \
  --data-root "$DATA" \
  --split train \
  --limit "${TRAIN_LIMIT:-100}" \
  --seed 7 \
  --agent-set lambda \
  --output "$OUT/train100_lambda_outputs.jsonl" \
  --model-path "$MODEL" \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-3} "$PY" -u methods/lambda_ad_memorability/scripts/run_lambda_8_agent_generation_hf.py \
  --data-root "$DATA" \
  --split test \
  --limit "${TEST_LIMIT:-100}" \
  --seed 7 \
  --agent-set lambda \
  --output "$OUT/test100_lambda_outputs.jsonl" \
  --model-path "$MODEL" \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3
