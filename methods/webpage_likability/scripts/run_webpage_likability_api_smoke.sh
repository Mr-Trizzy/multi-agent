#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/methods/webpage_likability:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-/data/miniconda3/envs/vu_cutclaw/bin/python}"

OUT="$ROOT/methods/webpage_likability/data_outputs/mvp_outputs/test3_social_gpt4o_api_outputs.jsonl"
SUMMARY="$ROOT/methods/webpage_likability/data_outputs/mvp_outputs/test3_social_gpt4o_api_summary.json"

"$PYTHON_BIN" "$ROOT/methods/webpage_likability/scripts/run_webpage_8_agent_generation_api.py" \
  --data-root "$ROOT/benchmarks/webpage_likability/website-aesthetics-datasets" \
  --split test \
  --limit 3 \
  --seed 7 \
  --agent-set social \
  --output "$OUT" \
  --api-base "${OPENAI_BASE_URL:-https://api.siliconflow.cn/v1}" \
  --model "${MODEL:-gpt-4o}" \
  --temperature 0.4 \
  --max-tokens 128 \
  --retries 2

"$PYTHON_BIN" "$ROOT/methods/webpage_likability/scripts/eval_webpage_mvp.py" \
  --input "$OUT" \
  --output "$SUMMARY"
