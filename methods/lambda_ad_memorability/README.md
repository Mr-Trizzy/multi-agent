# LAMBDA Ad Memorability

This benchmark predicts long-term ad memorability (`recall_score`) from
structured ad metadata and scene descriptions in the public LAMBDA dataset.

Current protocol:
- Match the Social Agents LAMBDA setting as closely as possible.
- Use the first four demographic personas (`social4`) for LAMBDA.
- Use 5-shot retrieval from the train split.
- Ask for a 0-10 recall score, then normalize to 0-1 for evaluation.
- Evaluate mean, confidence-weighted mean, best single persona, oracle pick-best,
  Pearson, Spearman, MAE, and RMSE.

Notes:
- The old local Qwen3VL-8B `lambda8` MVP path has been removed to avoid mixing it
  with the SocialAgent-aligned API experiments.
- The current few-shot retrieval is a local TF-IDF approximation unless an
  embedding API is explicitly wired in.
