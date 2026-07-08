#!/usr/bin/env python3
"""Evaluate LAMBDA multi-agent recall-score outputs."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def rankdata(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg_rank
        i = j
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    return pearson(rankdata(x), rankdata(y))


def metrics(golds: list[float], preds: list[float]) -> dict:
    if not golds:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None, "spearman": None, "acc_tol_0p1": None}
    errors = [p - g for g, p in zip(golds, preds)]
    return {
        "n": len(golds),
        "mae": sum(abs(e) for e in errors) / len(errors),
        "rmse": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "pearson": pearson(golds, preds),
        "spearman": spearman(golds, preds),
        "acc_tol_0p1": sum(abs(e) <= 0.1 for e in errors) / len(errors),
    }


def load_merged(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["sample_id"]
        if sid not in rows:
            rows[sid] = {**row, "agent_outputs": []}
        rows[sid]["agent_outputs"].extend(row.get("agent_outputs", []))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = list(load_merged(args.input).values())
    by_agent_gold = defaultdict(list)
    by_agent_pred = defaultdict(list)
    mean_golds, mean_preds = [], []
    conf_golds, conf_preds = [], []
    oracle_golds, oracle_preds = [], []
    stds, ranges, valid_counts = [], [], []
    examples = []

    for row in rows:
        gold = float(row["target"]["recall_score"])
        preds = []
        weighted_num = 0.0
        weighted_den = 0.0
        for out in row.get("agent_outputs", []):
            pred = out.get("prediction", {})
            score = pred.get("score")
            if score is None:
                continue
            score = float(score)
            preds.append(score)
            by_agent_gold[out["agent_id"]].append(gold)
            by_agent_pred[out["agent_id"]].append(score)
            conf = float(pred.get("confidence") or 0.0)
            weighted_num += score * max(conf, 0.0)
            weighted_den += max(conf, 0.0)
        valid_counts.append(len(preds))
        if preds:
            avg = sum(preds) / len(preds)
            mean_golds.append(gold)
            mean_preds.append(avg)
            if weighted_den > 0:
                conf_golds.append(gold)
                conf_preds.append(weighted_num / weighted_den)
            oracle = min(preds, key=lambda p: abs(p - gold))
            oracle_golds.append(gold)
            oracle_preds.append(oracle)
            stds.append(math.sqrt(sum((p - avg) ** 2 for p in preds) / len(preds)))
            ranges.append(max(preds) - min(preds))
            if len(examples) < 8:
                examples.append({"sample_id": row["sample_id"], "gold": gold, "preds": preds, "mean": avg, "oracle": oracle})

    agent_metrics = {agent: metrics(by_agent_gold[agent], by_agent_pred[agent]) for agent in sorted(by_agent_pred)}
    summary = {
        "input": str(args.input),
        "samples": len(rows),
        "avg_valid_agents": mean(valid_counts),
        "avg_prediction_std": mean(stds),
        "avg_prediction_range": mean(ranges),
        "mean_vote": metrics(mean_golds, mean_preds),
        "confidence_weighted_mean": metrics(conf_golds, conf_preds),
        "oracle_pick_best_per_sample": metrics(oracle_golds, oracle_preds),
        "best_single_agent_by_mae": min(
            agent_metrics.items(),
            key=lambda kv: kv[1]["mae"] if kv[1]["mae"] is not None else 999,
        )
        if agent_metrics
        else None,
        "best_single_agent_by_pearson": max(
            agent_metrics.items(),
            key=lambda kv: kv[1]["pearson"] if kv[1]["pearson"] is not None else -999,
        )
        if agent_metrics
        else None,
        "agent_metrics": agent_metrics,
        "examples": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
