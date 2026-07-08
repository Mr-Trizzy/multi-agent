#!/usr/bin/env python3
"""Reliability-weighted aggregation for webpage likability."""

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


def normalize(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(weights, 1e-8)
    return weights / weights.sum()


def unsupervised_em_weights(x: np.ndarray, steps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    weights = np.ones(x.shape[1], dtype=np.float64) / x.shape[1]
    latent = x @ weights
    for _ in range(steps):
        var = np.mean((x - latent[:, None]) ** 2, axis=0)
        weights = normalize(1.0 / np.maximum(var, 1e-4))
        latent = x @ weights
    return weights, latent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, _, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, _, _ = matrix_from_rows(load_rows(args.test), ids)

    mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    mse = np.mean((train_x - train_y[:, None]) ** 2, axis=0)
    corr_proxy = np.maximum(np.asarray([np.corrcoef(train_x[:, i], train_y)[0, 1] for i in range(train_x.shape[1])]), 0.0)
    inv_mae = normalize(1.0 / np.maximum(mae, 1e-6))
    inv_mse = normalize(1.0 / np.maximum(mse, 1e-6))
    corr_weight = normalize(corr_proxy + 1e-4)
    train_em_w, train_em_latent = unsupervised_em_weights(train_x)
    test_em_w, test_em_latent = unsupervised_em_weights(test_x)

    methods = {
        "mean": np.ones(train_x.shape[1], dtype=np.float64) / train_x.shape[1],
        "supervised_inverse_mae": inv_mae,
        "supervised_inverse_mse": inv_mse,
        "supervised_positive_corr": corr_weight,
        "unsupervised_em_train_weights": train_em_w,
    }

    result = {
        "agent_ids": ids,
        "train_agent_mae": {agent_id: float(v) for agent_id, v in zip(ids, mae)},
        "weights": {name: {agent_id: float(v) for agent_id, v in zip(ids, w)} for name, w in methods.items()},
        "train": {name: metrics(train_y, train_x @ w) for name, w in methods.items()},
        "test": {name: metrics(test_y, test_x @ w) for name, w in methods.items()},
        "unsupervised_em_refit_on_each_split": {
            "train": {
                "weights": {agent_id: float(v) for agent_id, v in zip(ids, train_em_w)},
                "metrics": metrics(train_y, train_em_latent),
            },
            "test": {
                "weights": {agent_id: float(v) for agent_id, v in zip(ids, test_em_w)},
                "metrics": metrics(test_y, test_em_latent),
            },
        },
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
