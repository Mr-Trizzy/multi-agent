# Webpage Likability Formal Results Sorted by Pearson

| Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ |
|---|---:|---:|---:|---:|
| Oracle pick-best | 0.8981 | 0.2806 | 0.4319 | 0.8673 |
| Router: prediction_conditioned_ridge_router | 0.7497 | 0.4968 | 0.6373 | 0.7959 |
| Conditional EM | 0.7395 | 0.5046 | 0.6561 | 0.7551 |
| Best single (creative_trend_follower) | 0.7370 | 0.5427 | 0.6844 | 0.7755 |
| Conditional EM temp=2 | 0.7264 | 0.5226 | 0.6622 | 0.7449 |
| Router: score_only_ridge_router | 0.7171 | 0.5356 | 0.6741 | 0.7245 |
| Conditional EM temp=3 | 0.7158 | 0.5254 | 0.6714 | 0.7347 |
| Conditional EM temp=0.5 | 0.7077 | 0.5234 | 0.6864 | 0.7449 |
| Softmax weight router seed 2 | 0.6988 | 0.5496 | 0.7152 | 0.6735 |
| Softmax weight router seed 4 | 0.6988 | 0.5496 | 0.7153 | 0.6735 |
| Softmax weight router seed 1 | 0.6988 | 0.5496 | 0.7153 | 0.6735 |
| Softmax weight router seed 5 | 0.6988 | 0.5496 | 0.7153 | 0.6735 |
| Softmax weight router seed 3 | 0.6987 | 0.5496 | 0.7153 | 0.6735 |
| Reliability: supervised_inverse_mse | 0.6602 | 0.5976 | 0.7675 | 0.6837 |
| Calibration: train_reliability_weighted_linear_calibrated | 0.6538 | 0.5757 | 0.7328 | 0.7245 |
| Calibration: train_reliability_weighted_bias_calibrated | 0.6471 | 0.5760 | 0.7360 | 0.7347 |
| Calibration: train_reliability_weighted_raw | 0.6471 | 0.6143 | 0.7892 | 0.6633 |
| Reliability: supervised_inverse_mae | 0.6471 | 0.6143 | 0.7892 | 0.6633 |
| Reliability: supervised_positive_corr | 0.6470 | 0.6216 | 0.8001 | 0.6735 |
| Calibration: linear_calibrated_mean | 0.6392 | 0.5851 | 0.7447 | 0.7347 |
| Calibration: linear_calibrated_confidence_weighted | 0.6392 | 0.5848 | 0.7446 | 0.7347 |
| Trimmed mean | 0.6372 | 0.6390 | 0.8174 | 0.6939 |
| Mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 |
| Calibration: raw_mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 |
| Router: mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 |
| Calibration: bias_calibrated_mean | 0.6303 | 0.5879 | 0.7503 | 0.7347 |
| Reliability: mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 |
| Calibration: bias_calibrated_confidence_weighted | 0.6300 | 0.5881 | 0.7507 | 0.7347 |
| Confidence-weighted mean | 0.6296 | 0.6412 | 0.8248 | 0.6735 |
| Reliability: unsupervised_em_train_weights | 0.6226 | 0.6012 | 0.7808 | 0.7347 |
| Median | 0.6170 | 0.6522 | 0.8262 | 0.7041 |
