# Multi-Agent Aggregate

This project studies multi-agent aggregation and reliability modeling for multimodal event forecasting.

## Directory Layout

```text
benchmarks/
  taxipro/                     TAXI-PRO JSON benchmark data
methods/
  reliability_mvp/             Lightweight reliability / EM / learnability MVPs
  multi_agent_aggregator/      Future Qwen/VLM multi-agent aggregation methods
third_party/
  MM-TPP/                      Clean copy of the official MM-TPP implementation
results/
  taxipro/                     TAXI-PRO experiment outputs
docs/
  papers/                      Relevant papers
  notes/                       Project notes and experiment interpretation
scripts/                       Stable entry scripts
```

## Current Status

- TAXI-PRO JSON data and map-patch images are available under `benchmarks/taxipro`.
- The first MVP shows TAXI-PRO is much more learnable than DanmakuTPP for reliability aggregation.
- The DanmakuTPP-heavy old workspace has been retired.

## Current MVP Result

Full 2000-driver JSON MVP:

| Split | Type Vote | Type EM | Type Linear | Type Oracle | Time Trans RMSE | Time Ridge RMSE |
|---|---:|---:|---:|---:|---:|---:|
| train | 0.4054 | 0.7728 | 0.7805 | 0.8321 | 0.3320 | 0.3302 |
| dev | 0.4054 | 0.7661 | 0.7737 | 0.8269 | 0.3381 | 0.3377 |
| test | 0.4065 | 0.7658 | 0.7729 | 0.8299 | 0.3140 | 0.3136 |

## Next Method Direction

1. Build real multi-agent predictors for TAXI-PRO.
2. Estimate per-agent reliability with EM / confusion modeling.
3. Train aggregator/router modules on agent outputs plus event context.
4. Add visual map patches after the JSON-only pipeline is stable.
