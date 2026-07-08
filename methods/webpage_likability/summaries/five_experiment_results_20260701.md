# Five Aggregation Experiments on Webpage Likability

Date: 2026-07-01

Data:
- Train: `methods/webpage_likability/data_outputs/full_8_agent_outputs/social_train_8_agent_outputs.jsonl`，300 samples
- Test: `methods/webpage_likability/data_outputs/full_8_agent_outputs/social_test_8_agent_outputs.jsonl`，98 samples
- Base agent outputs: 8 social-agent predictions per sample

Reference results on the same test split:

| Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ |
|---|---:|---:|---:|---:|
| 8-agent mean | 0.6303 | 0.6398 | 0.8229 | 0.6735 |
| Best single agent: creative_trend_follower | 0.7370 | 0.5427 | 0.6844 | 0.7755 |
| Prediction-conditioned ridge router | 0.7497 | 0.4968 | 0.6373 | 0.7959 |
| Conditional EM | 0.7395 | 0.5046 | 0.6561 | 0.7551 |
| Oracle pick-best | 0.8981 | 0.2806 | 0.4319 | 0.8673 |

New experiments:

| Experiment | Input | Objective | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ | Result file |
|---|---|---|---:|---:|---:|---:|---|
| Pure output cross-attn direct | 8 agent scores/confidence/stat tokens | Direct final score | 0.7119 | 0.5484 | 0.6869 | 0.7755 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_pure_numpy_cross_attention_direct.json` |
| Pure output cross-attn top3 | 8 agent scores/confidence/stat tokens | Top-3 attention-weighted score | 0.6753 | 0.5776 | 0.7305 | 0.7449 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_pure_numpy_cross_attention_top3.json` |
| Reason+image cross-attn direct | Agent outputs + reason hash + lightweight image features | Direct final score | 0.6117 | 0.8295 | 1.1088 | 0.6939 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_semantic_numpy_cross_attention_direct.json` |
| Reason+image cross-attn top3 | Agent outputs + reason hash + lightweight image features | Top-3 attention-weighted score | 0.7108 | 0.5493 | 0.7074 | 0.7551 | `aggregators/02_math_aggregators/04_cross_attention_aggregate/result/formal_semantic_numpy_cross_attention_top3.json` |
| Qwen3VL LoRA judge | Screenshot + 8 agent scores/confidence/reasons | Direct final score regression | 0.4531 | 0.7493 | 0.9631 | 0.6429 | `aggregators/04_llm_finetuning/06_vlm_lora_judge/result/formal_qwenvl_lora_judge.json` |

Notes:
- The four cross-attention experiments are lightweight numpy implementations. The `reason+image` variant uses hashed reason features and handcrafted screenshot features, not full VLM semantic embeddings.
- The direct `reason+image` model overfits badly: train fit is very high, but test Pearson drops to 0.6117 and MAE rises to 0.8295.
- The Qwen3VL LoRA judge runs correctly through a tmux pseudo-terminal. Plain `nohup` exited silently before script logging on this NPU environment. The result is currently weak, likely because 300 regression samples are too few for directly fine-tuning an 8B VLM judge.
- Among the five new experiments, pure-output cross-attention direct is the strongest by Pearson, but it is still below the previous ridge router and the best single agent.
