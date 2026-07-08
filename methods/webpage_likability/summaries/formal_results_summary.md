# Webpage Likability Formal Aggregation Results

| Method | MAE ↓ | RMSE ↓ | Pearson ↑ | Binary Acc ↑ |
|---|---:|---:|---:|---:|
| Oracle pick-best | 0.2806 | 0.4319 | 0.8981 | 0.8673 |
| Local bias router: local_bias_corrected_router | 0.4857 | 0.6417 | 0.7448 | 0.7959 |
| CapBoundary: local_reliability_router | 0.4870 | 0.6406 | 0.7470 | 0.7551 |
| EM-informed router: raw | 0.4968 | 0.6373 | 0.7497 | 0.7959 |
| Router: prediction_conditioned_ridge_router | 0.4968 | 0.6373 | 0.7497 | 0.7959 |
| Conditional EM | 0.5046 | 0.6561 | 0.7395 | 0.7551 |
| EM-informed router: raw_plus_em | 0.5140 | 0.6604 | 0.7376 | 0.7755 |
| EM-informed router: em_only | 0.5169 | 0.6723 | 0.7321 | 0.7347 |
| Conditional EM temp=2 | 0.5226 | 0.6622 | 0.7264 | 0.7449 |
| Conditional EM temp=0.5 | 0.5234 | 0.6864 | 0.7077 | 0.7449 |
| Conditional EM temp=3 | 0.5254 | 0.6714 | 0.7158 | 0.7347 |
| Local bias router: global_hard_pick | 0.5274 | 0.6517 | 0.7370 | 0.7755 |
| Local bias router: local_bias_corrected_weighted | 0.5290 | 0.6836 | 0.7027 | 0.7041 |
| Local bias router: local_bias_corrected_mean | 0.5331 | 0.6881 | 0.6980 | 0.7041 |
| Router: score_only_ridge_router | 0.5356 | 0.6741 | 0.7171 | 0.7245 |
| CapBoundary: episodic_memory | 0.5366 | 0.6928 | 0.6975 | 0.7143 |
| Best single (creative_trend_follower) | 0.5427 | 0.6844 | 0.7370 | 0.7755 |
| Pure output cross-attn direct | 0.5484 | 0.6869 | 0.7119 | 0.7755 |
| Reason+image cross-attn top3 | 0.5493 | 0.7074 | 0.7108 | 0.7551 |
| Softmax weight router seed 2 | 0.5496 | 0.7152 | 0.6988 | 0.6735 |
| Softmax weight router seed 1 | 0.5496 | 0.7153 | 0.6988 | 0.6735 |
| Softmax weight router seed 4 | 0.5496 | 0.7153 | 0.6988 | 0.6735 |
| Softmax weight router seed 5 | 0.5496 | 0.7153 | 0.6988 | 0.6735 |
| Softmax weight router seed 3 | 0.5496 | 0.7153 | 0.6987 | 0.6735 |
| Local bias router: local_bias_corrected_hard_pick | 0.5509 | 0.6839 | 0.7118 | 0.7449 |
| CapBoundary: platt_online | 0.5598 | 0.7116 | 0.6779 | 0.7449 |
| CapBoundary: bayes_domain | 0.5717 | 0.7272 | 0.6599 | 0.7347 |
| Calibration: train_reliability_weighted_linear_calibrated | 0.5757 | 0.7328 | 0.6538 | 0.7245 |
| Calibration: train_reliability_weighted_bias_calibrated | 0.5760 | 0.7360 | 0.6471 | 0.7347 |
| CapBoundary: strucmem | 0.5763 | 0.7328 | 0.6529 | 0.7347 |
| CapBoundary: histbin_online | 0.5764 | 0.7341 | 0.6522 | 0.7245 |
| CapBoundary: episodic_feedback | 0.5769 | 0.7331 | 0.6519 | 0.7245 |
| Pure output cross-attn top3 | 0.5776 | 0.7305 | 0.6753 | 0.7449 |
| Local bias router: local_hard_pick | 0.5791 | 0.7138 | 0.6762 | 0.7653 |
| Calibration: linear_calibrated_confidence_weighted | 0.5848 | 0.7446 | 0.6392 | 0.7347 |
| Calibration: linear_calibrated_mean | 0.5851 | 0.7447 | 0.6392 | 0.7347 |
| Calibration: bias_calibrated_mean | 0.5879 | 0.7503 | 0.6303 | 0.7347 |
| Calibration: bias_calibrated_confidence_weighted | 0.5881 | 0.7507 | 0.6300 | 0.7347 |
| Reliability: supervised_inverse_mse | 0.5976 | 0.7675 | 0.6602 | 0.6837 |
| Reliability: unsupervised_em_train_weights | 0.6012 | 0.7808 | 0.6226 | 0.7347 |
| Calibration: train_reliability_weighted_raw | 0.6143 | 0.7892 | 0.6471 | 0.6633 |
| Reliability: supervised_inverse_mae | 0.6143 | 0.7892 | 0.6471 | 0.6633 |
| Reliability: supervised_positive_corr | 0.6216 | 0.8001 | 0.6470 | 0.6735 |
| Trimmed mean | 0.6390 | 0.8174 | 0.6372 | 0.6939 |
| Mean | 0.6398 | 0.8229 | 0.6303 | 0.6735 |
| Calibration: raw_mean | 0.6398 | 0.8229 | 0.6303 | 0.6735 |
| Router: mean | 0.6398 | 0.8229 | 0.6303 | 0.6735 |
| Reliability: mean | 0.6398 | 0.8229 | 0.6303 | 0.6735 |
| Confidence-weighted mean | 0.6412 | 0.8248 | 0.6296 | 0.6735 |
| Median | 0.6522 | 0.8262 | 0.6170 | 0.7041 |
| Qwen3VL LoRA judge | 0.7493 | 0.9631 | 0.4531 | 0.6429 |
| Reason+image cross-attn direct | 0.8295 | 1.1088 | 0.6117 | 0.6939 |
