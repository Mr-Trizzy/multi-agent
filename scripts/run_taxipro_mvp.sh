#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "$ROOT/methods/reliability_mvp/run_taxipro_mvp.py" \
  --data-dir "$ROOT/benchmarks/taxipro" \
  --output-dir "$ROOT/results/taxipro/mvp_json/2000_driver_full_json_rerun" \
  --max-drivers 2000 \
  --epochs 8
