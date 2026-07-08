# CBC test600 temporary 500/100 split

Input: `methods/content_behavior_corpus/data_outputs/paper_like_ratio/full_test_cbc_like_ratio_8_agent_outputs.jsonl`.

The 600 completed test outputs were shuffled with seed 7, then split into 500 pseudo-train and 100 pseudo-test samples.

| Method | Test Pearson ↑ | Test MAE ↓ | Test RMSE ↓ | Test acc_tol10 ↑ |
|---|---:|---:|---:|---:|
| oracle | 0.6300 | 0.9579 | 1.7046 | 0.9900 |
| prediction_conditioned_ridge | 0.1904 | 1.3806 | 2.0790 | 0.9900 |
| log_prediction_conditioned_ridge | 0.1797 | 1.1015 | 2.0162 | 0.9900 |
| log_value_conditioned_reliability | 0.1448 | 1.0674 | 2.0353 | 0.9900 |
| test_best_possible_single:creative_trend_follower | 0.1035 | 1.3776 | 2.0875 | 0.9900 |
| value_conditioned_reliability | 0.1021 | 1.2875 | 2.0526 | 0.9900 |
| log_score_only_ridge | 0.0999 | 1.0617 | 2.0391 | 0.9900 |
| mean_regime_agent_reliability | 0.0853 | 1.2931 | 2.0710 | 0.9900 |
| softmax_weight_router | 0.0757 | 1.4679 | 2.2443 | 0.9800 |
| calibrated_agent_mean | 0.0724 | 1.3607 | 2.0760 | 0.9900 |
| softmax_weight_router_top3 | 0.0664 | 1.4710 | 2.2247 | 0.9900 |
| test_best_possible_single:humor_entertainment_fan | 0.0620 | 2.1642 | 3.3595 | 0.9500 |
| score_only_ridge | 0.0481 | 1.3467 | 2.0982 | 0.9900 |
| log_mean_regime_agent_reliability | 0.0441 | 1.1052 | 2.0550 | 0.9900 |
| test_best_possible_single:busy_mobile_viewer | 0.0437 | 1.5081 | 2.1793 | 0.9900 |
| test_best_possible_single:visual_storytelling_evaluator | 0.0277 | 1.5845 | 2.4140 | 0.9800 |
| unsupervised_em_train_weights | 0.0193 | 1.5488 | 2.2140 | 0.9900 |
| test_best_possible_single:mainstream_viewer | 0.0175 | 2.0600 | 2.9734 | 0.9700 |
| log_mean | 0.0125 | 1.6267 | 2.2648 | 0.9900 |
| mean | 0.0029 | 1.7320 | 2.3954 | 0.9900 |
| confidence_mean | -0.0014 | 1.7366 | 2.4032 | 0.9900 |
| reliability_weighted | -0.0015 | 1.6749 | 2.3360 | 0.9900 |
| supervised_inverse_mae | -0.0015 | 1.6749 | 2.3360 | 0.9900 |
| supervised_inverse_mse | -0.0021 | 1.6740 | 2.3349 | 0.9900 |
| supervised_positive_corr | -0.0082 | 2.1575 | 2.9719 | 0.9800 |
| test_best_possible_single:fandom_community_viewer | -0.0208 | 2.4338 | 3.5756 | 0.9400 |
| test_best_possible_single:brand_safety_evaluator | -0.0489 | 1.7900 | 2.7949 | 0.9700 |
| local_bias_corrected_router | -0.0613 | 1.8948 | 3.9994 | 0.9700 |
| best_single_agent_by_train_mae:educational_value_seeker | -0.1770 | 1.3849 | 2.2637 | 0.9900 |
| test_best_possible_single:educational_value_seeker | -0.1770 | 1.3849 | 2.2637 | 0.9900 |