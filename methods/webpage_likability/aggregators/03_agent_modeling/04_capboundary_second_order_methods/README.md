# 04 CapBoundary Second-Order Methods

CapBoundary-inspired second-order reliability methods for Webpage Likability.

These methods adapt CapBoundary's idea of modeling noisy feedback/reliability to
the current multi-agent setting:

- "feedback" is the supervised train-set observation of how each persona score
  differs from the human mean score.
- "domain" is replaced by observable output regimes, because Webpage Likability
  has no explicit subject/domain label.
- All hyperparameters are fixed or selected using train-only cross-validation.

Implemented methods:

- `bayes_domain`: Beta reliability tracking over agent/output-regime cells.
- `platt_online`: online logistic reliability calibration from agent confidence
  and output-pattern features.
- `histbin_online`: online histogram-bin reliability calibration.
- `episodic_memory`: kNN memory over output-pattern features.
- `episodic_feedback`: kNN local agent reliability from historical errors.
- `strucmem`: structured reliability memory combining global, regime, and local
  reliability signals.
- `local_reliability_router`: ridge router with local reliability features.

Deferred TODO methods:

- Active probing / clarifying questions.
- LLM self-assess / reflective judge.
