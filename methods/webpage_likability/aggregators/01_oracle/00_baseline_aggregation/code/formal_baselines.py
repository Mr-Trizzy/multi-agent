#!/usr/bin/env python3
"""No-training aggregation baselines for webpage likability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")
from common import agent_ids, clip_scores, load_rows, matrix_from_rows, metrics, write_json


def evaluate_split(path: Path, ids: list[str]) -> dict:
    rows = load_rows(path)
    y, x, c, _ = matrix_from_rows(rows, ids)
    conf_den = np.maximum(c.sum(axis=1), 1e-8)
    conf_pred = (x * c).sum(axis=1) / conf_den
    sorted_x = np.sort(x, axis=1)
    trimmed = sorted_x[:, 1:-1].mean(axis=1) if x.shape[1] > 2 else x.mean(axis=1)

    agent_metrics = {agent_id: metrics(y, x[:, idx]) for idx, agent_id in enumerate(ids)}
    best_agent = min(agent_metrics.items(), key=lambda kv: kv[1]["mae"])
    oracle = np.asarray([row[np.argmin(np.abs(row - gold))] for row, gold in zip(x, y)])
    return {
        "samples": int(len(y)),
        "mean": metrics(y, x.mean(axis=1)),
        "median": metrics(y, np.median(x, axis=1)),
        "trimmed_mean": metrics(y, trimmed),
        "confidence_weighted_mean": metrics(y, conf_pred),
        "best_single_agent_by_mae": best_agent,
        "oracle_pick_best_per_sample": metrics(y, oracle),
        "agent_metrics": agent_metrics,
        "avg_prediction_std": float(np.mean(np.std(x, axis=1))),
        "avg_prediction_range": float(np.mean(np.max(x, axis=1) - np.min(x, axis=1))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    result = {
        "agent_ids": ids,
        "train": evaluate_split(args.train, ids),
        "test": evaluate_split(args.test, ids),
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
