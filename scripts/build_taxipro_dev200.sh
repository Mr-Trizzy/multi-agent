#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "$ROOT/methods/multi_agent_aggregator/build_taxipro_agent_samples.py" \
  --data-dir "$ROOT/benchmarks/taxipro" \
  --output "$ROOT/results/taxipro/raw_8_agent_outputs/dev200_samples.jsonl" \
  --split dev \
  --samples 200 \
  --history-len 8 \
  --seed 7
