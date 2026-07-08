#!/usr/bin/env bash
set -euo pipefail

cd /data/liangjs/multi_agent_aggregate

PY=/data/miniconda3/envs/vu_cutclaw/bin/python
MODEL=/data/llm_models/Qwen/Qwen3-VL-8B-Instruct
DATA=benchmarks/webpage_likability/website-aesthetics-datasets
OUT=methods/medium_task_runs/webpage_likability/data_outputs/agent_outputs

mkdir -p "$OUT"

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-3} "$PY" -u methods/webpage_likability/scripts/run_webpage_8_agent_generation_hf.py \
  --data-root "$DATA" \
  --split train \
  --limit "${TRAIN_LIMIT:-100}" \
  --seed 7 \
  --agent-set paper_social10 \
  --output "$OUT/train100_paper_social10_outputs.jsonl" \
  --model-path "$MODEL" \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-3} "$PY" -u methods/webpage_likability/scripts/run_webpage_8_agent_generation_hf.py \
  --data-root "$DATA" \
  --split test \
  --limit "${TEST_LIMIT:-100}" \
  --seed 7 \
  --agent-set paper_social10 \
  --output "$OUT/test98_paper_social10_outputs.jsonl" \
  --model-path "$MODEL" \
  --device npu:0 \
  --temperature 0.4 \
  --max-new-tokens 128 \
  --retries 3
