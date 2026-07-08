# Webpage Likability Aggregators

Each method lives under one of four method groups. Inside each concrete method:

- `code/`: runnable scripts. Use filenames like `mvp_*.py` and `formal_*.py`.
- `result/`: outputs and reports. Use filenames like `mvp_*.json`, `formal_*.json`, and `formal_*.md`.

No deeper subdirectories unless a method later truly needs checkpoints or large cached features.

## Method Groups

### `01_oracle`

Oracle and upper-bound analysis:

- best single persona
- oracle pick-best
- repeated-vs-real persona gap
- per-agent reliability diagnostics

Purpose: measure whether multi-agent outputs contain usable headroom before training a selector.

Current methods:

- `00_baseline_aggregation`
- `07_oracle_analysis`

### `02_math_aggregators`

Lightweight mathematical fitting over frozen agent outputs:

- mean / median / trimmed mean / confidence-weighted mean
- per-agent bias and linear calibration
- prediction-conditioned router
- cross-attention over agent scores/confidence/reasons
- semantic/image selector variants

Purpose: learn how to combine existing agent predictions without finetuning the VLM.

Current methods:

- `01_calibration`
- `03_prediction_router`
- `04_cross_attention_aggregate`
- `05_semantic_embedding_selector`

### `03_agent_modeling`

Explicit agent reliability and capability modeling:

- global agent reliability
- soft reliability weights derived from train errors
- EM-style latent true-score estimation adapted to continuous labels
- later CapBoundary-style reliability models

Purpose: model each agent as a noisy judge and estimate who is reliable under what output pattern.

Current methods:

- `02_em_reliability`

### `04_llm_finetuning`

Heavier VLM/LLM finetuning methods:

- LoRA judge over screenshot plus 8 persona judgments
- future VLM selector or label judge variants

Purpose: test whether the base VLM can learn the fusion/judging function directly.

Current methods:

- `06_vlm_lora_judge`
