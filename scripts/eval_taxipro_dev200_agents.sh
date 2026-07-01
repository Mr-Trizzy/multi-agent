#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "$ROOT/methods/multi_agent_aggregator/eval_taxipro_agent_oracle.py" \
  --input "$ROOT/results/taxipro/raw_8_agent_outputs/dev200_8_agent_outputs.jsonl" \
  --output "$ROOT/results/taxipro/raw_8_agent_outputs/dev200_oracle_summary.json"
