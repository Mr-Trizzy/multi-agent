# 05 Local Bias-Corrected Router

Local residual/bias modeling for Webpage Likability.

Motivation:
- Reliability says which agent is less wrong.
- Bias modeling says how each agent is wrong: high or low, and by how much.

Implemented variants:
- `global_hard_pick`: choose the globally most reliable calibrated agent.
- `local_hard_pick`: for each sample, choose the locally most reliable agent from kNN history.
- `local_bias_corrected_hard_pick`: choose the local best agent after correcting its local residual bias.
- `local_bias_corrected_mean`: average locally bias-corrected agent scores.
- `local_bias_corrected_router`: ridge router over raw scores plus local bias/variance/corrected-score features.
