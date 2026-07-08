# Webpage Likability

This directory is the self-contained workspace for the Webpage Likability benchmark.

Task:

- input: one webpage screenshot
- target: human mean aesthetics score
- scale: 1 to 7
- metrics: MAE, RMSE, Pearson, binary high/low accuracy, agent disagreement, and oracle gap

Layout:

- `data_outputs/`: reusable model/agent outputs, including full 8-agent train/test JSONL files.
- `aggregators/`: formal methods, grouped into oracle, mathematical aggregators, agent modeling, and LLM finetuning.
- `scripts/`: data generation, evaluation, and result collection scripts for this benchmark.
- `summaries/`: permanent result tables and experiment notes.

This directory exists so the Webpage Likability work does not depend on root-level `results/` or `scripts/` folders.
