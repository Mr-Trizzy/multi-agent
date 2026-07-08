#!/usr/bin/env python3
"""Prediction-conditioned ridge routers for webpage likability."""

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


def build_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sorted_x = np.sort(x, axis=1)
    stats = np.column_stack(
        [
            x.mean(axis=1),
            np.median(x, axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            x.max(axis=1) - x.min(axis=1),
            sorted_x[:, -1] - sorted_x[:, -2],
            sorted_x[:, 1] - sorted_x[:, 0],
            c.mean(axis=1),
            c.std(axis=1),
        ]
    )
    return np.column_stack([x, c, sorted_x, stats])


def fit_ridge(features: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sigma = features.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return coef, mu, sigma


def predict_ridge(features: np.ndarray, coef: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    return clip_scores(design @ coef)


def choose_alpha(train_f: np.ndarray, train_y: np.ndarray) -> float:
    alphas = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
    folds = 5
    idx = np.arange(len(train_y))
    best_alpha = alphas[0]
    best_mae = float("inf")
    for alpha in alphas:
        fold_maes = []
        for fold in range(folds):
            valid = idx % folds == fold
            coef, mu, sigma = fit_ridge(train_f[~valid], train_y[~valid], alpha)
            pred = predict_ridge(train_f[valid], coef, mu, sigma)
            fold_maes.append(float(np.mean(np.abs(pred - train_y[valid]))))
        score = float(np.mean(fold_maes))
        if score < best_mae:
            best_mae = score
            best_alpha = alpha
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, train_c, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, test_c, _ = matrix_from_rows(load_rows(args.test), ids)
    train_f = build_features(train_x, train_c)
    test_f = build_features(test_x, test_c)

    alpha = choose_alpha(train_f, train_y)
    coef, mu, sigma = fit_ridge(train_f, train_y, alpha)
    train_pred = predict_ridge(train_f, coef, mu, sigma)
    test_pred = predict_ridge(test_f, coef, mu, sigma)

    # Simpler router: learn only a linear combination of raw agent scores.
    score_alpha = choose_alpha(train_x, train_y)
    score_coef, score_mu, score_sigma = fit_ridge(train_x, train_y, score_alpha)
    train_score_pred = predict_ridge(train_x, score_coef, score_mu, score_sigma)
    test_score_pred = predict_ridge(test_x, score_coef, score_mu, score_sigma)

    result = {
        "agent_ids": ids,
        "feature_count": int(train_f.shape[1]),
        "ridge_alpha": float(alpha),
        "score_only_ridge_alpha": float(score_alpha),
        "train": {
            "mean": metrics(train_y, train_x.mean(axis=1)),
            "score_only_ridge_router": metrics(train_y, train_score_pred),
            "prediction_conditioned_ridge_router": metrics(train_y, train_pred),
        },
        "test": {
            "mean": metrics(test_y, test_x.mean(axis=1)),
            "score_only_ridge_router": metrics(test_y, test_score_pred),
            "prediction_conditioned_ridge_router": metrics(test_y, test_pred),
        },
        "score_only_coefficients": {
            "intercept": float(score_coef[0]),
            "standardized_agent_coefficients": {
                agent_id: float(value) for agent_id, value in zip(ids, score_coef[1:])
            },
        },
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
