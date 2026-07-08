#!/usr/bin/env python3
"""Per-agent score calibration for webpage likability."""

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


def fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    slopes, intercepts = [], []
    for col in range(x.shape[1]):
        pred = x[:, col]
        var = float(np.var(pred))
        if var < 1e-12:
            a = 0.0
        else:
            a = float(np.cov(pred, y, bias=True)[0, 1] / var)
        b = float(np.mean(y) - a * np.mean(pred))
        slopes.append(a)
        intercepts.append(b)
    return np.asarray(slopes), np.asarray(intercepts)


def fit_bias(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.mean(y[:, None] - x, axis=0)


def confidence_weighted(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    den = np.maximum(c.sum(axis=1), 1e-8)
    return (x * c).sum(axis=1) / den


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, train_c, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, test_c, _ = matrix_from_rows(load_rows(args.test), ids)

    bias = fit_bias(train_x, train_y)
    slopes, intercepts = fit_linear(train_x, train_y)
    train_bias_x = clip_scores(train_x + bias)
    test_bias_x = clip_scores(test_x + bias)
    train_linear_x = clip_scores(train_x * slopes + intercepts)
    test_linear_x = clip_scores(test_x * slopes + intercepts)

    train_agent_mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    reliability = 1.0 / np.maximum(train_agent_mae, 1e-6)
    reliability = reliability / reliability.sum()

    def eval_all(y: np.ndarray, raw_x: np.ndarray, raw_c: np.ndarray, bias_x: np.ndarray, linear_x: np.ndarray) -> dict:
        return {
            "raw_mean": metrics(y, raw_x.mean(axis=1)),
            "bias_calibrated_mean": metrics(y, bias_x.mean(axis=1)),
            "linear_calibrated_mean": metrics(y, linear_x.mean(axis=1)),
            "bias_calibrated_confidence_weighted": metrics(y, confidence_weighted(bias_x, raw_c)),
            "linear_calibrated_confidence_weighted": metrics(y, confidence_weighted(linear_x, raw_c)),
            "train_reliability_weighted_raw": metrics(y, raw_x @ reliability),
            "train_reliability_weighted_bias_calibrated": metrics(y, bias_x @ reliability),
            "train_reliability_weighted_linear_calibrated": metrics(y, linear_x @ reliability),
        }

    result = {
        "agent_ids": ids,
        "bias": {agent_id: float(value) for agent_id, value in zip(ids, bias)},
        "linear": {
            agent_id: {"slope": float(a), "intercept": float(b)}
            for agent_id, a, b in zip(ids, slopes, intercepts)
        },
        "train_reliability_weights_from_mae": {
            agent_id: float(value) for agent_id, value in zip(ids, reliability)
        },
        "train": eval_all(train_y, train_x, train_c, train_bias_x, train_linear_x),
        "test": eval_all(test_y, test_x, test_c, test_bias_x, test_linear_x),
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
