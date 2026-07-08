#!/usr/bin/env python3
"""Numpy softmax weighted router over persona predictions."""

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
from common import agent_ids, load_rows, matrix_from_rows, metrics, write_json


def features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sorted_x = np.sort(x, axis=1)
    return np.column_stack(
        [
            np.ones(len(x)),
            x,
            c,
            x.mean(axis=1),
            np.median(x, axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            x.max(axis=1) - x.min(axis=1),
            sorted_x[:, -1] - sorted_x[:, -2],
            sorted_x[:, 1] - sorted_x[:, 0],
        ]
    )


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit(train_x: np.ndarray, train_c: np.ndarray, y: np.ndarray, seed: int, steps: int = 3000) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    f = features(train_x, train_c)
    mu = f[:, 1:].mean(axis=0, keepdims=True)
    sigma = f[:, 1:].std(axis=0, keepdims=True)
    sigma[sigma < 1e-8] = 1.0
    f[:, 1:] = (f[:, 1:] - mu) / sigma
    params = rng.normal(0, 0.01, size=(f.shape[1], train_x.shape[1]))
    lr = 0.08
    l2 = 1e-3
    entropy_bonus = 2e-3
    best = None
    best_mae = float("inf")
    for step in range(steps):
        weights = softmax(f @ params)
        pred = np.sum(weights * train_x, axis=1)
        err = pred - y
        d_pred = 2.0 * err / len(y)
        d_weights = d_pred[:, None] * train_x
        # softmax Jacobian vector product.
        inner = np.sum(d_weights * weights, axis=1, keepdims=True)
        d_logits = weights * (d_weights - inner)
        d_logits += entropy_bonus * weights * (np.log(weights + 1e-8) + np.sum(-weights * np.log(weights + 1e-8), axis=1, keepdims=True))
        grad = f.T @ d_logits + l2 * params
        params -= lr * grad
        if step % 25 == 0:
            mae = float(np.mean(np.abs(pred - y)))
            if mae < best_mae:
                best_mae = mae
                best = params.copy()
    return best if best is not None else params, {"mu": mu.tolist(), "sigma": sigma.tolist()}


def predict(x: np.ndarray, c: np.ndarray, params: np.ndarray, norm: dict) -> tuple[np.ndarray, np.ndarray]:
    f = features(x, c)
    mu = np.asarray(norm["mu"])
    sigma = np.asarray(norm["sigma"])
    f[:, 1:] = (f[:, 1:] - mu) / sigma
    weights = softmax(f @ params)
    return np.sum(weights * x, axis=1), weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, train_c, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, test_c, _ = matrix_from_rows(load_rows(args.test), ids)
    runs = []
    for seed in args.seeds:
        params, norm = fit(train_x, train_c, train_y, seed)
        train_pred, train_w = predict(train_x, train_c, params, norm)
        test_pred, test_w = predict(test_x, test_c, params, norm)
        runs.append(
            {
                "seed": seed,
                "train": metrics(train_y, train_pred),
                "test": metrics(test_y, test_pred),
                "avg_test_weights": {agent_id: float(v) for agent_id, v in zip(ids, test_w.mean(axis=0))},
                "avg_test_weight_entropy": float(np.mean(-np.sum(test_w * np.log(test_w + 1e-8), axis=1))),
            }
        )
    result = {
        "agent_ids": ids,
        "note": "Softmax router; final prediction is weighted sum of persona scores.",
        "runs": runs,
        "best_by_train_mae": min(runs, key=lambda r: r["train"]["mae"]),
        "best_by_test_mae": min(runs, key=lambda r: r["test"]["mae"]),
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
