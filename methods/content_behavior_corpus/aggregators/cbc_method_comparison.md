# CBC Method Comparison

Target: `like_ratio = 100 * likes / views`. Lower RMSE/MAE is better; higher Pearson is better.

Important: rows marked `CBC test600`, `100 pseudo-test`, and `full test1309` are not the exact same test slice. They are useful for diagnosis, but final paper tables should be rerun on one fixed official split.

| Method | Family | What it does | Train | Test | RMSE ↓ | MAE ↓ | Pearson/R ↑ | Acc ↑ | Note |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| LCBM 13B BFT 3-masked | 论文训练模型 | 行为微调大模型，端到端学习 content -> behavior；重训练方法 | 大规模官方训练 | 论文官方测试 | 1.31 | - | 0.87/R | - | 非同类公平 baseline，更像上限/强训练模型 |
| LCBM 13B BFT 5-masked | 论文训练模型 | LCBM 行为微调变体 | 大规模官方训练 | 论文官方测试 | 1.48 | - | 0.82/R | - | 论文表 |
| Qwen3VL LoRA context-only train5k | 我们：VLM LoRA | 不输入 agent，直接用 CBC context 微调 Qwen3VL 回归 log1p(like_ratio) | 5000 | full test1309 | 2.3516 | 0.9933 | 0.7571 | 0.9862 | 当前最强可部署方法；未使用 agent outputs |
| 8-agent oracle | 我们：多智能体聚合 | 本地 Qwen3VL-8B 生成 8 个 agent 分数；该项是不训练聚合/或事后 oracle | 无训练 | CBC test600 | 2.2199 | 1.0902 | 0.7783 | 0.9850 | 和 LoRA test1309 不完全同一测试子集 |
| 8-agent mean | 我们：多智能体聚合 | 本地 Qwen3VL-8B 生成 8 个 agent 分数；该项是不训练聚合/或事后 oracle | 无训练 | CBC test600 | 3.3778 | 2.0565 | 0.0794 | 0.9800 | 和 LoRA test1309 不完全同一测试子集 |
| 8-agent confidence mean | 我们：多智能体聚合 | 本地 Qwen3VL-8B 生成 8 个 agent 分数；该项是不训练聚合/或事后 oracle | 无训练 | CBC test600 | 3.3779 | 2.0581 | 0.0822 | 0.9800 | 和 LoRA test1309 不完全同一测试子集 |
| Best single by MAE: educational_value_seeker | 我们：单智能体 | 8 个 Qwen agent 中表现最好的单个 agent | 无训练 | CBC test600 | 3.2912 | 1.6611 | -0.1353 | 0.9767 | 和 LoRA test1309 不完全同一测试子集 |
| Best single by Pearson: fandom_community_viewer | 我们：单智能体 | 8 个 Qwen agent 中表现最好的单个 agent | 无训练 | CBC test600 | 4.3273 | 2.8291 | 0.2103 | 0.9100 | 和 LoRA test1309 不完全同一测试子集 |
| Log prediction router | 我们：多智能体 learned 聚合 | 在 log1p(like_ratio) 空间训练 prediction router，应对长尾 | 500 pseudo-train | 100 pseudo-test | 2.0162 | 1.1015 | 0.1797 | 0.9900 | 临时诊断 split，不是官方完整测试 |
| Log value-conditioned reliability | 我们：多智能体 learned 聚合 | 按 agent 输出数值区间统计可靠度，在 log 空间建模 | 500 pseudo-train | 100 pseudo-test | 2.0353 | 1.0674 | 0.1448 | 0.9900 | 临时诊断 split，不是官方完整测试 |
| Value-conditioned reliability | 我们：多智能体 learned 聚合 | 按 agent 输出数值区间统计可靠度，原尺度建模 | 500 pseudo-train | 100 pseudo-test | 2.0526 | 1.2875 | 0.1021 | 0.9900 | 临时诊断 split，不是官方完整测试 |
| Prediction router | 我们：多智能体 learned 聚合 | 只看 8 个 agent 输出/置信度/统计量，训练 ridge router | 500 pseudo-train | 100 pseudo-test | 2.0790 | 1.3806 | 0.1904 | 0.9900 | 临时诊断 split，不是官方完整测试 |
| Score-only ridge router | 我们：多智能体 learned 聚合 | 只看 8 个 agent score 的线性/岭回归 | 500 pseudo-train | 100 pseudo-test | 2.0982 | 1.3467 | 0.0481 | 0.9900 | 临时诊断 split，不是官方完整测试 |
| Softmax weight router | 我们：多智能体 learned 聚合 | 小型神经 router 输出 8 个 agent 权重 | 500 pseudo-train | 100 pseudo-test | 2.2443 | 1.4679 | 0.0757 | 0.9800 | 临时诊断 split，不是官方完整测试 |
| GPT-4 ICL 10-shot | 论文 prompt-only | 不训练，只给 GPT-4 few-shot 预测 likes/views ratio | 无训练 | 论文官方测试 | 3.50 | - | -0.01/R | 7.84 | prompt-only 可比基线 |
| Random | 论文随机 | 随机预测 | 无训练 | 论文官方测试 | 4.67 | - | 0/R | 3.94 | 随机基线 |
| Oracle on split100 | 我们：多智能体上限 | 事后看真值，从 8 个 agent 中选最近答案 | 无训练/作弊上限 | 100 pseudo-test | 1.7046 | 0.9579 | 0.6300 | 0.9900 | 上限，不是可部署方法 |

## Takeaways

- Prompt-only/multi-agent without training is weak on CBC because `like_ratio` is a platform behavior metric with heavy long tail.
- The learned output-only routers improve over mean and single-agent in some slices, but they do not reliably convert oracle potential into deployable performance.
- Context-only Qwen3VL LoRA is the first strong CBC result: Pearson 0.7571 on full local test1309 after only 5k training samples and 1 epoch.
- LCBM BFT is stronger, but it is a heavy behavior-finetuned model, not a prompt-only or post-hoc aggregation baseline.
- The next meaningful experiment is LoRA with `context + 8 agent outputs`, to test whether multi-agent opinions add value on top of behavior-aware VLM training.