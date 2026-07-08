# 06 Cluster-Conditioned Reliability

Cluster webpage screenshots first, then estimate persona-agent reliability within each visual cluster.

The first MVP uses `k=3` and top-1 cluster assignment. It reports two variants:

- `cluster_weighted_reliability`: interpretable agent weights from cluster-specific reliability and bias correction.
- `cluster_direct_ridge`: cluster-specific direct regression from agent score panels to the final human score.

The script supports CLIP embeddings when a local CLIP checkpoint is available. Otherwise it falls back to deterministic screenshot color/layout statistics, so the reliability mechanism can still be tested without downloading a new encoder.
