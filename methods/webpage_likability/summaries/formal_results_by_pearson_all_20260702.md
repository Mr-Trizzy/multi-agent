# Webpage Likability All Formal Results Sorted by Pearson

Sorted by test Pearson on the same 98-sample test split. Higher Pearson / Binary Acc is better; lower MAE / RMSE is better.

| Rank | Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ | Source |
|---:|---|---:|---:|---:|---:|---|
| 1 | Oracle pick-best | 0.8981 | 0.2806 | 0.4319 | 0.8673 | `aggregators/01_oracle/00_baseline_aggregation/result/formal_social_baselines.json` |
| 2 | EM-informed router: raw | 0.7497 | 0.4968 | 0.6373 | 0.7959 | `aggregators/03_agent_modeling/03_em_informed_router/result/formal_em_informed_router.json` |
| 3 | Router: prediction_conditioned_ridge_router | 0.7497 | 0.4968 | 0.6373 | 0.7959 | `aggregators/02_math_aggregators/03_prediction_router/result/formal_social_prediction_router.json` |
| 4 | CapBoundary: local_reliability_router | 0.7470 | 0.4870 | 0.6406 | 0.7551 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 5 | Local bias router: local_bias_corrected_router | 0.7448 | 0.4857 | 0.6417 | 0.7959 | `aggregators/03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json` |
| 6 | Conditional EM | 0.7395 | 0.5046 | 0.6561 | 0.7551 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_conditional_em.json` |
| 7 | EM-informed router: raw_plus_em | 0.7376 | 0.5140 | 0.6604 | 0.7755 | `aggregators/03_agent_modeling/03_em_informed_router/result/formal_em_informed_router.json` |
| 8 | Local bias router: global_hard_pick | 0.7370 | 0.5274 | 0.6517 | 0.7755 | `aggregators/03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json` |
| 9 | Best single (creative_trend_follower) | 0.7370 | 0.5427 | 0.6844 | 0.7755 | `aggregators/01_oracle/00_baseline_aggregation/result/formal_social_baselines.json` |
| 10 | EM-informed router: em_only | 0.7321 | 0.5169 | 0.6723 | 0.7347 | `aggregators/03_agent_modeling/03_em_informed_router/result/formal_em_informed_router.json` |
| 11 | Conditional EM temp=2 | 0.7264 | 0.5226 | 0.6622 | 0.7449 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_conditional_em_temp2.json` |
| 12 | Router: score_only_ridge_router | 0.7171 | 0.5356 | 0.6741 | 0.7245 | `aggregators/02_math_aggregators/03_prediction_router/result/formal_social_prediction_router.json` |
| 13 | Conditional EM temp=3 | 0.7158 | 0.5254 | 0.6714 | 0.7347 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_conditional_em_temp3.json` |
| 14 | Pure output cross-attn direct | 0.7119 | 0.5484 | 0.6869 | 0.7755 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_pure_numpy_cross_attention_direct.json` |
| 15 | Local bias router: local_bias_corrected_hard_pick | 0.7118 | 0.5509 | 0.6839 | 0.7449 | `aggregators/03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json` |
| 16 | Reason+image cross-attn top3 | 0.7108 | 0.5493 | 0.7074 | 0.7551 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_semantic_numpy_cross_attention_top3.json` |
| 17 | Conditional EM temp=0.5 | 0.7077 | 0.5234 | 0.6864 | 0.7449 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_conditional_em_temp0p5.json` |
| 18 | Local bias router: local_bias_corrected_weighted | 0.7027 | 0.5290 | 0.6836 | 0.7041 | `aggregators/03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json` |
| 19 | Softmax weight router seed 2 | 0.6988 | 0.5496 | 0.7152 | 0.6735 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json` |
| 20 | Softmax weight router seed 4 | 0.6988 | 0.5496 | 0.7153 | 0.6735 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json` |
| 21 | Softmax weight router seed 1 | 0.6988 | 0.5496 | 0.7153 | 0.6735 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json` |
| 22 | Softmax weight router seed 5 | 0.6988 | 0.5496 | 0.7153 | 0.6735 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json` |
| 23 | Softmax weight router seed 3 | 0.6987 | 0.5496 | 0.7153 | 0.6735 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json` |
| 24 | Local bias router: local_bias_corrected_mean | 0.6980 | 0.5331 | 0.6881 | 0.7041 | `aggregators/03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json` |
| 25 | CapBoundary: episodic_memory | 0.6975 | 0.5366 | 0.6928 | 0.7143 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 26 | CapBoundary: platt_online | 0.6779 | 0.5598 | 0.7116 | 0.7449 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 27 | Local bias router: local_hard_pick | 0.6762 | 0.5791 | 0.7138 | 0.7653 | `aggregators/03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json` |
| 28 | Pure output cross-attn top3 | 0.6753 | 0.5776 | 0.7305 | 0.7449 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_pure_numpy_cross_attention_top3.json` |
| 29 | Reliability: supervised_inverse_mse | 0.6602 | 0.5976 | 0.7675 | 0.6837 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json` |
| 30 | CapBoundary: bayes_domain | 0.6599 | 0.5717 | 0.7272 | 0.7347 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 31 | Calibration: train_reliability_weighted_linear_calibrated | 0.6538 | 0.5757 | 0.7328 | 0.7245 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 32 | CapBoundary: strucmem | 0.6529 | 0.5763 | 0.7328 | 0.7347 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 33 | CapBoundary: histbin_online | 0.6522 | 0.5764 | 0.7341 | 0.7245 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 34 | CapBoundary: episodic_feedback | 0.6519 | 0.5769 | 0.7331 | 0.7245 | `aggregators/03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json` |
| 35 | Calibration: train_reliability_weighted_bias_calibrated | 0.6471 | 0.5760 | 0.7360 | 0.7347 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 36 | Calibration: train_reliability_weighted_raw | 0.6471 | 0.6143 | 0.7892 | 0.6633 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 37 | Reliability: supervised_inverse_mae | 0.6471 | 0.6143 | 0.7892 | 0.6633 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json` |
| 38 | Reliability: supervised_positive_corr | 0.6470 | 0.6216 | 0.8001 | 0.6735 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json` |
| 39 | Calibration: linear_calibrated_mean | 0.6392 | 0.5851 | 0.7447 | 0.7347 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 40 | Calibration: linear_calibrated_confidence_weighted | 0.6392 | 0.5848 | 0.7446 | 0.7347 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 41 | Trimmed mean | 0.6372 | 0.6390 | 0.8174 | 0.6939 | `aggregators/01_oracle/00_baseline_aggregation/result/formal_social_baselines.json` |
| 42 | Mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 | `aggregators/01_oracle/00_baseline_aggregation/result/formal_social_baselines.json` |
| 43 | Calibration: raw_mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 44 | Router: mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 | `aggregators/02_math_aggregators/03_prediction_router/result/formal_social_prediction_router.json` |
| 45 | Calibration: bias_calibrated_mean | 0.6303 | 0.5879 | 0.7503 | 0.7347 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 46 | Reliability: mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json` |
| 47 | Calibration: bias_calibrated_confidence_weighted | 0.6300 | 0.5881 | 0.7507 | 0.7347 | `aggregators/02_math_aggregators/01_calibration/result/formal_social_calibration.json` |
| 48 | Confidence-weighted mean | 0.6296 | 0.6412 | 0.8248 | 0.6735 | `aggregators/01_oracle/00_baseline_aggregation/result/formal_social_baselines.json` |
| 49 | Reliability: unsupervised_em_train_weights | 0.6226 | 0.6012 | 0.7808 | 0.7347 | `aggregators/03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json` |
| 50 | Median | 0.6170 | 0.6522 | 0.8262 | 0.7041 | `aggregators/01_oracle/00_baseline_aggregation/result/formal_social_baselines.json` |
| 51 | Reason+image cross-attn direct | 0.6117 | 0.8295 | 1.1088 | 0.6939 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_semantic_numpy_cross_attention_direct.json` |
| 52 | Qwen3VL LoRA judge | 0.4531 | 0.7493 | 0.9631 | 0.6429 | `aggregators/04_llm_finetuning/06_vlm_lora_judge/result/formal_qwenvl_lora_judge.json` |
