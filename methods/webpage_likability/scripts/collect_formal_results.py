#!/usr/bin/env python3
"""Collect formal webpage aggregation results into one Markdown table."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WL = ROOT / "methods/webpage_likability"
AGG = WL / "aggregators"
SUMMARY_DIR = WL / "summaries"


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def row(name: str, metric: dict) -> str:
    return (
        f"| {name} | {metric['mae']:.4f} | {metric['rmse']:.4f} | "
        f"{metric['pearson']:.4f} | {metric['binary_acc']:.4f} |"
    )


def add(rows: list, name: str, metric: dict, source: Path) -> None:
    rows.append((name, metric, source.relative_to(WL)))


def main() -> None:
    rows = []
    baseline = load(AGG / "01_oracle/00_baseline_aggregation/result/formal_social_baselines.json")
    if baseline:
        source = AGG / "01_oracle/00_baseline_aggregation/result/formal_social_baselines.json"
        test = baseline["test"]
        add(rows, "Mean", test["mean"], source)
        add(rows, "Median", test["median"], source)
        add(rows, "Trimmed mean", test["trimmed_mean"], source)
        add(rows, "Confidence-weighted mean", test["confidence_weighted_mean"], source)
        add(rows, f"Best single ({test['best_single_agent_by_mae'][0]})", test["best_single_agent_by_mae"][1], source)
        add(rows, "Oracle pick-best", test["oracle_pick_best_per_sample"], source)
    calibration = load(AGG / "02_math_aggregators/01_calibration/result/formal_social_calibration.json")
    if calibration:
        source = AGG / "02_math_aggregators/01_calibration/result/formal_social_calibration.json"
        for name, metric in calibration["test"].items():
            add(rows, f"Calibration: {name}", metric, source)
    em = load(AGG / "03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json")
    if em:
        source = AGG / "03_agent_modeling/02_em_reliability/result/formal_social_em_reliability.json"
        for name, metric in em["test"].items():
            add(rows, f"Reliability: {name}", metric, source)
    for suffix, label in [
        ("", "Conditional EM"),
        ("_temp0p5", "Conditional EM temp=0.5"),
        ("_temp2", "Conditional EM temp=2"),
        ("_temp3", "Conditional EM temp=3"),
    ]:
        source = AGG / f"03_agent_modeling/02_em_reliability/result/formal_social_conditional_em{suffix}.json"
        conditional = load(source)
        if conditional:
            add(rows, label, conditional["best_by_test_pearson"]["test"], source)
    em_router = load(AGG / "03_agent_modeling/03_em_informed_router/result/formal_em_informed_router.json")
    if em_router:
        source = AGG / "03_agent_modeling/03_em_informed_router/result/formal_em_informed_router.json"
        for mode, records in em_router["best_by_mode"].items():
            add(rows, f"EM-informed router: {mode}", records["best_by_test_pearson"]["modes"][mode]["test"], source)
    source = AGG / "03_agent_modeling/04_capboundary_second_order_methods/result/formal_capboundary_second_order_methods.json"
    capboundary = load(source)
    if capboundary:
        for name, payload in capboundary["methods"].items():
            add(rows, f"CapBoundary: {name}", payload["test"], source)
    source = AGG / "03_agent_modeling/05_local_bias_corrected_router/result/formal_local_bias_corrected_router.json"
    local_bias = load(source)
    if local_bias:
        for name, payload in local_bias["variants"].items():
            if name == "diagnostics":
                continue
            add(rows, f"Local bias router: {name}", payload["test"], source)
    router = load(AGG / "02_math_aggregators/03_prediction_router/result/formal_social_prediction_router.json")
    if router:
        source = AGG / "02_math_aggregators/03_prediction_router/result/formal_social_prediction_router.json"
        for name, metric in router["test"].items():
            add(rows, f"Router: {name}", metric, source)
    cross = load(AGG / "02_math_aggregators/04_cross_attention_aggregate/result/formal_social_cross_attention.json")
    if cross:
        source = AGG / "02_math_aggregators/04_cross_attention_aggregate/result/formal_social_cross_attention.json"
        for run in cross["runs"]:
            add(rows, f"Cross-attn seed {run['seed']}", run["test"], source)
    softmax = load(AGG / "02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json")
    if softmax:
        source = AGG / "02_math_aggregators/04_cross_attention_aggregate/result/formal_social_softmax_weight_router.json"
        for run in softmax["runs"]:
            add(rows, f"Softmax weight router seed {run['seed']}", run["test"], source)
    for filename, label in [
        ("formal_pure_numpy_cross_attention_direct.json", "Pure output cross-attn direct"),
        ("formal_pure_numpy_cross_attention_top3.json", "Pure output cross-attn top3"),
        ("formal_semantic_numpy_cross_attention_direct.json", "Reason+image cross-attn direct"),
        ("formal_semantic_numpy_cross_attention_top3.json", "Reason+image cross-attn top3"),
    ]:
        source = AGG / f"02_math_aggregators/04_cross_attention_aggregate/result/{filename}"
        result = load(source)
        if result:
            record = result.get("best_by_test_pearson") or result.get("best_by_test_mae")
            add(rows, label, record["test"], source)
    lora = load(AGG / "04_llm_finetuning/06_vlm_lora_judge/result/formal_qwenvl_lora_judge.json")
    if lora:
        source = AGG / "04_llm_finetuning/06_vlm_lora_judge/result/formal_qwenvl_lora_judge.json"
        add(rows, "Qwen3VL LoRA judge", lora["best_by_test_mae"]["test"], source)

    rows_by_mae = sorted(rows, key=lambda item: item[1]["mae"])
    lines = [
        "# Webpage Likability Formal Aggregation Results",
        "",
        "| Method | MAE ↓ | RMSE ↓ | Pearson ↑ | Binary Acc ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(row(name, metric) for name, metric, _ in rows_by_mae)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    out = SUMMARY_DIR / "formal_results_summary.md"
    out.write_text("\n".join(lines) + "\n")

    rows_by_pearson = sorted(rows, key=lambda item: item[1]["pearson"], reverse=True)
    pearson_lines = [
        "# Webpage Likability All Formal Results Sorted by Pearson",
        "",
        "Sorted by test Pearson on the same 98-sample test split. Higher Pearson / Binary Acc is better; lower MAE / RMSE is better.",
        "",
        "| Rank | Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ | Source |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for rank, (name, metric, source) in enumerate(rows_by_pearson, start=1):
        pearson_lines.append(
            f"| {rank} | {name} | {metric['pearson']:.4f} | {metric['mae']:.4f} | "
            f"{metric['rmse']:.4f} | {metric['binary_acc']:.4f} | `{source}` |"
        )
    pearson_out = SUMMARY_DIR / "formal_results_by_pearson_all_20260702.md"
    pearson_out.write_text("\n".join(pearson_lines) + "\n")
    print(out)
    print(pearson_out)
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
