# 03 EM-Informed Router

Fuse Conditional EM reliability modeling with a prediction-conditioned router.

Idea:
- Conditional EM learns per-agent calibration, noise, and sample-level reliability weights.
- The router then uses both raw agent outputs and EM-derived reliability features to directly regress the final human score.

This is meant to combine EM's interpretable agent modeling with the router's flexible final-score fitting.
