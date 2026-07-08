# Webpage Likability MVP: test30 personas

Run:

- Model: `/data/llm_models/Qwen/Qwen3-VL-8B-Instruct`
- Environment: `/data/miniconda3/envs/vu_cutclaw`
- Device: NPU 4 through `ASCEND_RT_VISIBLE_DEVICES=4`
- Split: rating-based `test_list.csv`
- Samples: 30
- Agents: 8 real webpage-aesthetics personas

Files:

- Raw outputs: `results/webpage_likability/mvp/test30_real_8_agent_outputs.jsonl`
- Summary: `results/webpage_likability/mvp/test30_real_summary.json`
- Repeated-persona raw outputs: `results/webpage_likability/mvp/test30_repeated_8_agent_outputs.jsonl`
- Repeated-persona summary: `results/webpage_likability/mvp/test30_repeated_summary.json`
- Social-style persona raw outputs: `results/webpage_likability/mvp/test30_social_8_agent_outputs.jsonl`
- Social-style persona summary: `results/webpage_likability/mvp/test30_social_summary.json`
- API smoke outputs: `results/webpage_likability/mvp/test3_social_qwen3vl32b_api_outputs.jsonl`
- API smoke summary: `results/webpage_likability/mvp/test3_social_qwen3vl32b_api_summary.json`
- Distribution diagnostic: `experiments/mvp_checks/webpage_likability/distribution_diagnostic.json`

## Distribution Diagnostic

The official rating-based split has train and test only, no separate dev file.

| Split | N | Mean | Std | Median | English Ratio |
|---|---:|---:|---:|---:|---:|
| Train | 300 | 4.3311 | 1.0482 | 4.3967 | 0.8500 |
| Full test | 98 | 4.3435 | 0.9652 | 4.3870 | 0.8673 |
| Sampled test30 | 30 | 4.2632 | 0.8153 | 4.2921 | 0.9000 |

Train vs full test:

- Mean difference: 0.0124
- Std ratio: 0.9208
- KS statistic: 0.0483
- KS p-value: 0.9912

Train vs sampled test30:

- Mean difference: -0.0679
- Std ratio: 0.7778
- KS statistic: 0.1667
- KS p-value: 0.4000

Initial read: train and full test are very close. The sampled test30 is slightly narrower but not significantly shifted.

## Metrics: Real Personas

| Method | MAE ↓ | RMSE ↓ | Pearson ↑ | Binary Acc ↑ |
|---|---:|---:|---:|---:|
| Constant train mean | 0.6319 | 0.8045 | n/a | 0.5000 |
| Mean of 8 personas | 0.5965 | 0.7729 | 0.5156 | 0.7333 |
| Confidence-weighted mean | 0.5976 | 0.7734 | 0.5167 | 0.7333 |
| Best single persona by MAE | 0.5408 | 0.7384 | 0.5617 | 0.8333 |
| Oracle pick-best per sample | 0.3873 | 0.6065 | 0.7245 | 0.9000 |

## Metrics: Repeated Persona

| Method | MAE ↓ | RMSE ↓ | Pearson ↑ | Binary Acc ↑ |
|---|---:|---:|---:|---:|
| Repeated-persona mean | 0.6232 | 0.7672 | 0.5668 | 0.7667 |
| Repeated-persona best single | 0.6059 | 0.7273 | 0.5786 | 0.7667 |
| Repeated-persona oracle | 0.5042 | 0.6478 | 0.7016 | 0.8333 |

## Metrics: Social-Style Personas

These personas follow the Social Agents idea more closely: age, lifestyle, values, browsing habits, accessibility needs, trust/privacy concerns, and consumer preferences.

| Method | MAE ↓ | RMSE ↓ | Pearson ↑ | Binary Acc ↑ |
|---|---:|---:|---:|---:|
| Social-style persona mean | 0.6024 | 0.7325 | 0.5854 | 0.6333 |
| Social-style persona best single | 0.5196 | 0.6660 | 0.6640 | 0.7000 |
| Social-style persona oracle | 0.2271 | 0.3098 | 0.9249 | 0.8667 |

## Real vs Repeated

| Check | Real Personas | Repeated Persona |
|---|---:|---:|
| Mean MAE ↓ | 0.5965 | 0.6232 |
| Mean Pearson ↑ | 0.5156 | 0.5668 |
| Oracle MAE ↓ | 0.3873 | 0.5042 |
| Oracle Pearson ↑ | 0.7245 | 0.7016 |
| Oracle Binary Acc ↑ | 0.9000 | 0.8333 |
| Avg prediction std ↑ | 0.3029 | 0.1391 |
| Avg prediction range ↑ | 0.8200 | 0.3433 |

## Persona Style Comparison

| Method | MAE ↓ | RMSE ↓ | Pearson ↑ | Oracle Pearson ↑ | Avg Range ↑ |
|---|---:|---:|---:|---:|---:|
| Expert-style real personas | 0.5965 | 0.7729 | 0.5156 | 0.7245 | 0.8200 |
| Repeated persona | 0.6232 | 0.7672 | 0.5668 | 0.7016 | 0.3433 |
| Social-style personas | 0.6024 | 0.7325 | 0.5854 | 0.9249 | 1.6433 |

Initial read: Social-style personas produce much broader and more useful candidate scores. The deployable mean is only slightly better than expert-style mean, but the oracle gap is far larger, so selector/reliability modeling has more room.

## API Smoke

SiliconFlow did not expose `gpt-4o` through `/v1/models`; calling `gpt-4o` returned `Model does not exist`.

Available vision models include `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3-VL-32B-Instruct`, and related Qwen3-VL variants.

`Qwen/Qwen3-VL-32B-Instruct` API smoke on 3 test samples completed, but scores were too low-biased:

| Method | MAE ↓ | RMSE ↓ | Pearson ↑ |
|---|---:|---:|---:|
| API Qwen3VL-32B social mean, test3 | 1.1487 | 1.3258 | 0.6627 |
| API Qwen3VL-32B social oracle, test3 | 0.9195 | 1.0627 | 0.7627 |

This is only a smoke test, not a final result. It shows API connectivity works for available Qwen3-VL models, but `gpt-4o` is not available from this endpoint.

## Diversity

- Average valid agents: 8.0 / 8
- Average prediction standard deviation: 0.3029
- Average prediction range: 0.8200

## Initial Read

The first small batch shows real headroom:

- Mean persona prediction is better than a constant train-mean baseline.
- Oracle is much stronger than mean, so the 8 persona outputs contain useful alternatives.
- Confidence weighting does not help yet; model self-confidence is not calibrated.
- Best single persona is `ux_researcher` on this sample, but this may be unstable with only 30 samples.

Next MVP checks:

- Expand social-style persona run to all 98 test samples first.
- Then expand repeated-persona run to all 98 test samples for a fairer oracle comparison.
- Train only a tiny reliability/EM selector after confirming real persona diversity is not just sampling noise.
