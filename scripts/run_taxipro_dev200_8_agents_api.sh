#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_BASE="${API_BASE:-http://127.0.0.1:8000/v1}"
MODEL="${MODEL:-Qwen3-VL-8B-Instruct}"

python "$ROOT/methods/multi_agent_aggregator/run_taxipro_8_agent_generation.py" \
  --data-dir "$ROOT/benchmarks/taxipro" \
  --samples "$ROOT/results/taxipro/raw_8_agent_outputs/dev200_samples.jsonl" \
  --output "$ROOT/results/taxipro/raw_8_agent_outputs/dev200_8_agent_outputs.jsonl" \
  --api-base "$API_BASE" \
  --model "$MODEL" \
  --image-count 4 \
  --temperature 0.2 \
  --max-tokens 256 \
  --retries 3
