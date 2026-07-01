# Reliability MVP

Lightweight MVPs for checking benchmark learnability before launching expensive VLM or multi-agent experiments.

Current entry:

```bash
python methods/reliability_mvp/run_taxipro_mvp.py \
  --data-dir benchmarks/taxipro \
  --output-dir results/taxipro/mvp_json/new_run \
  --max-drivers 2000 \
  --epochs 8
```

This is a fast diagnostic, not the final method.
