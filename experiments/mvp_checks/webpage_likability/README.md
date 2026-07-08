# Webpage Likability MVP

Goal: quickly check whether persona diversity has useful oracle room on webpage aesthetics.

Initial run:

- split: rating-based test
- samples: 30 screenshots
- agents: 8 aesthetics personas
- model: local `Qwen3-VL-8B-Instruct`
- output: `results/webpage_likability/mvp/test30_real_8_agent_outputs.jsonl`
- summary: `results/webpage_likability/mvp/test30_real_summary.json`

Metrics:

- `mean_vote`: direct average of 8 persona scores.
- `confidence_weighted_mean`: score average weighted by model confidence.
- `oracle_pick_best_per_sample`: best score among the 8 personas for each sample. This is not deployable; it measures available headroom.
- `agent_metrics`: single-persona performance.
- `avg_prediction_std/range`: how different the agents are.
