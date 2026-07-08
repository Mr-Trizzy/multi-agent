#!/usr/bin/env python3
"""Evaluate CBC outputs with LCBM-paper-style ratio metrics.

For `like_ratio`, the prediction target is 100 * likes / views. Accuracy follows
the common paper description used for likes/views ratio: absolute error <= 10.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def metrics(golds: list[float], preds: list[float], tolerance: float) -> dict:
    if not golds:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None, "acc_tol": None}
    errors = [p - g for g, p in zip(golds, preds)]
    return {
        "n": len(golds),
        "mae": sum(abs(e) for e in errors) / len(errors),
        "rmse": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "pearson": pearson(golds, preds),
        "acc_tol": sum(abs(e) <= tolerance for e in errors) / len(errors),
        "tolerance": tolerance,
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
    parser.add_argument("--tolerance", type=float, default=10.0)
    args = parser.parse_args()

    rows = list(load_merged(args.input).values())
    by_agent_gold = defaultdict(list)
    by_agent_pred = defaultdict(list)
    mean_golds, mean_preds = [], []
    conf_golds, conf_preds = [], []
    oracle_golds, oracle_preds = [], []
    valid_counts, ranges = [], []

    for row in rows:
        target = row.get("target", {})
        if target.get("target_name") != "like_ratio":
            raise ValueError(f"expected target_name=like_ratio, got {target.get('target_name')}")
        gold = float(target["mean_score"])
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
            conf = max(float(pred.get("confidence") or 0.0), 0.0)
            weighted_num += score * conf
            weighted_den += conf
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
            ranges.append(max(preds) - min(preds))

    agent_metrics = {
        agent: metrics(by_agent_gold[agent], by_agent_pred[agent], args.tolerance)
        for agent in sorted(by_agent_pred)
    }
    summary = {
        "input": str(args.input),
        "target": "100 * likes / views",
        "samples": len(rows),
        "avg_valid_agents": sum(valid_counts) / len(valid_counts) if valid_counts else None,
        "avg_prediction_range": sum(ranges) / len(ranges) if ranges else None,
        "mean_vote": metrics(mean_golds, mean_preds, args.tolerance),
        "confidence_weighted_mean": metrics(conf_golds, conf_preds, args.tolerance),
        "oracle_pick_best_per_sample": metrics(oracle_golds, oracle_preds, args.tolerance),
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
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
