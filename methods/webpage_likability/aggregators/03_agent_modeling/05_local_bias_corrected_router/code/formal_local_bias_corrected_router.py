#!/usr/bin/env python3
"""Local bias-corrected reliability routers.

Unlike reliability-only weighting, this method estimates local residual direction:

    residual_i = agent_score_i - human_score

For a query sample, retrieve similar train samples by the 8-agent output pattern,
estimate each agent's local bias/variance, correct agent scores, and either:

- hard-pick the locally most reliable corrected agent;
- average corrected scores;
- feed corrected scores and local residual features to a ridge router.
"""

from __future__ import annotations

import argparse
import itertools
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


EPS = 1e-8


def panel_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sorted_x = np.sort(x, axis=1)
    return np.column_stack(
        [
            x,
            c,
            sorted_x,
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


def standardize_fit(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = f.mean(axis=0)
    sigma = f.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return mu, sigma


def standardize_apply(f: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (f - mu) / sigma


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0))


def knn(
    memory_f: np.ndarray,
    query_f: np.ndarray,
    k: int,
    exclude_self: bool,
) -> tuple[np.ndarray, np.ndarray]:
    d = distances(query_f, memory_f)
    if exclude_self and len(memory_f) == len(query_f):
        np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, axis=1)[:, :k]
    selected = np.take_along_axis(d, idx, axis=1)
    w = 1.0 / np.maximum(selected, 1e-6)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), EPS)
    return idx, w


def per_agent_linear_calibration(x: np.ndarray, y: np.ndarray, ridge: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    k = x.shape[1]
    slopes = np.ones(k)
    intercepts = np.zeros(k)
    for j in range(k):
        design = np.column_stack([x[:, j], np.ones(len(x))])
        lhs = design.T @ design + ridge * np.eye(2)
        rhs = design.T @ y + ridge * np.asarray([1.0, 0.0])
        coef = np.linalg.solve(lhs, rhs)
        slopes[j] = coef[0]
        intercepts[j] = coef[1]
    return slopes, intercepts


def apply_calibration(x: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray) -> np.ndarray:
    return clip_scores(x * slopes[None, :] + intercepts[None, :])


def local_residual_stats(
    memory_x: np.ndarray,
    memory_c: np.ndarray,
    memory_y: np.ndarray,
    query_x: np.ndarray,
    query_c: np.ndarray,
    k: int,
    exclude_self: bool,
    shrink: float,
) -> dict:
    mem_feat = panel_features(memory_x, memory_c)
    qry_feat = panel_features(query_x, query_c)
    mu, sigma = standardize_fit(mem_feat)
    mem_z = standardize_apply(mem_feat, mu, sigma)
    qry_z = standardize_apply(qry_feat, mu, sigma)
    idx, neigh_w = knn(mem_z, qry_z, k=k, exclude_self=exclude_self)

    residual = memory_x - memory_y[:, None]
    local_bias = np.sum(residual[idx] * neigh_w[:, :, None], axis=1)
    centered = residual[idx] - local_bias[:, None, :]
    local_var = np.sum(centered * centered * neigh_w[:, :, None], axis=1)
    local_mae = np.sum(np.abs(residual[idx]) * neigh_w[:, :, None], axis=1)

    # Shrink local estimates toward global estimates to reduce variance.
    global_bias = residual.mean(axis=0)
    global_var = residual.var(axis=0)
    global_mae = np.mean(np.abs(residual), axis=0)
    eff = np.minimum(k / max(shrink, 1.0), 1.0)
    local_bias = eff * local_bias + (1.0 - eff) * global_bias[None, :]
    local_var = eff * local_var + (1.0 - eff) * global_var[None, :]
    local_mae = eff * local_mae + (1.0 - eff) * global_mae[None, :]
    corrected = clip_scores(query_x - local_bias)
    reliability = 1.0 / (np.sqrt(local_var) + local_mae + 0.10)
    reliability = reliability / np.maximum(reliability.sum(axis=1, keepdims=True), EPS)
    return {
        "bias": local_bias,
        "var": local_var,
        "mae": local_mae,
        "corrected": corrected,
        "weights": reliability,
        "neighbor_idx": idx,
    }


def fit_ridge(features: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sigma = standardize_fit(features)
    z = standardize_apply(features, mu, sigma)
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return coef, mu, sigma


def predict_ridge(features: np.ndarray, coef: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = standardize_apply(features, mu, sigma)
    design = np.column_stack([np.ones(len(z)), z])
    return clip_scores(design @ coef)


def router_features(x: np.ndarray, c: np.ndarray, stats: dict) -> np.ndarray:
    corrected = stats["corrected"]
    weights = stats["weights"]
    bias = stats["bias"]
    var = stats["var"]
    mae = stats["mae"]
    local_pred = np.sum(corrected * weights, axis=1)
    hard_idx = np.argmax(weights, axis=1)
    hard_pred = corrected[np.arange(len(x)), hard_idx]
    entropy = -np.sum(weights * np.log(weights + 1e-12), axis=1)
    summary = np.column_stack(
        [
            local_pred,
            hard_pred,
            corrected.mean(axis=1),
            corrected.std(axis=1),
            weights.max(axis=1),
            entropy,
            mae.mean(axis=1),
            mae.min(axis=1),
            mae.max(axis=1),
            var.mean(axis=1),
            var.min(axis=1),
            var.max(axis=1),
        ]
    )
    return np.column_stack([panel_features(x, c), corrected, weights, bias, var, mae, summary])


def choose_params(
    x: np.ndarray,
    c: np.ndarray,
    y: np.ndarray,
    ks: list[int],
    alphas: list[float],
    folds: int,
    shrink: float,
) -> dict:
    idx_all = np.arange(len(y))
    best = {"mae": float("inf"), "k": ks[0], "alpha": alphas[0]}
    for k, alpha in itertools.product(ks, alphas):
        fold_maes = []
        for fold in range(folds):
            valid = idx_all % folds == fold
            tr = ~valid
            k_train = min(k, int(tr.sum()) - 1)
            k_valid = min(k, int(tr.sum()))
            tr_stats = local_residual_stats(x[tr], c[tr], y[tr], x[tr], c[tr], k_train, True, shrink)
            va_stats = local_residual_stats(x[tr], c[tr], y[tr], x[valid], c[valid], k_valid, False, shrink)
            tr_f = router_features(x[tr], c[tr], tr_stats)
            va_f = router_features(x[valid], c[valid], va_stats)
            coef, mu, sigma = fit_ridge(tr_f, y[tr], alpha)
            pred = predict_ridge(va_f, coef, mu, sigma)
            fold_maes.append(float(np.mean(np.abs(pred - y[valid]))))
        mae = float(np.mean(fold_maes))
        if mae < best["mae"]:
            best = {"mae": mae, "k": k, "alpha": alpha}
    return best


def eval_variants(train_x: np.ndarray, train_c: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_c: np.ndarray, test_y: np.ndarray, k: int, alpha: float, shrink: float) -> dict:
    train_stats = local_residual_stats(train_x, train_c, train_y, train_x, train_c, min(k, len(train_y) - 1), True, shrink)
    test_stats = local_residual_stats(train_x, train_c, train_y, test_x, test_c, min(k, len(train_y)), False, shrink)
    global_mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    global_idx = int(np.argmin(global_mae))
    train_global_hard = train_x[:, global_idx]
    test_global_hard = test_x[:, global_idx]

    train_hard_idx = np.argmax(train_stats["weights"], axis=1)
    test_hard_idx = np.argmax(test_stats["weights"], axis=1)
    train_local_hard = train_x[np.arange(len(train_x)), train_hard_idx]
    test_local_hard = test_x[np.arange(len(test_x)), test_hard_idx]
    train_local_corrected_hard = train_stats["corrected"][np.arange(len(train_x)), train_hard_idx]
    test_local_corrected_hard = test_stats["corrected"][np.arange(len(test_x)), test_hard_idx]
    train_corrected_mean = train_stats["corrected"].mean(axis=1)
    test_corrected_mean = test_stats["corrected"].mean(axis=1)
    train_corrected_weighted = np.sum(train_stats["corrected"] * train_stats["weights"], axis=1)
    test_corrected_weighted = np.sum(test_stats["corrected"] * test_stats["weights"], axis=1)

    train_f = router_features(train_x, train_c, train_stats)
    test_f = router_features(test_x, test_c, test_stats)
    coef, mu, sigma = fit_ridge(train_f, train_y, alpha)
    train_router = predict_ridge(train_f, coef, mu, sigma)
    test_router = predict_ridge(test_f, coef, mu, sigma)

    return {
        "global_hard_pick": {
            "selected_agent_index": global_idx,
            "train": metrics(train_y, train_global_hard),
            "test": metrics(test_y, test_global_hard),
        },
        "local_hard_pick": {
            "train": metrics(train_y, train_local_hard),
            "test": metrics(test_y, test_local_hard),
        },
        "local_bias_corrected_hard_pick": {
            "train": metrics(train_y, train_local_corrected_hard),
            "test": metrics(test_y, test_local_corrected_hard),
        },
        "local_bias_corrected_mean": {
            "train": metrics(train_y, train_corrected_mean),
            "test": metrics(test_y, test_corrected_mean),
        },
        "local_bias_corrected_weighted": {
            "train": metrics(train_y, train_corrected_weighted),
            "test": metrics(test_y, test_corrected_weighted),
        },
        "local_bias_corrected_router": {
            "feature_count": int(train_f.shape[1]),
            "train": metrics(train_y, train_router),
            "test": metrics(test_y, test_router),
        },
        "diagnostics": {
            "avg_test_weight_entropy": float(np.mean(-np.sum(test_stats["weights"] * np.log(test_stats["weights"] + 1e-12), axis=1))),
            "avg_test_max_weight": float(np.mean(test_stats["weights"].max(axis=1))),
            "avg_abs_local_bias": float(np.mean(np.abs(test_stats["bias"]))),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40, 80])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--shrink", type=float, default=30.0)
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    train_y, train_x_raw, train_c, _ = matrix_from_rows(train_rows, ids)
    test_y, test_x_raw, test_c, _ = matrix_from_rows(test_rows, ids)
    slopes, intercepts = per_agent_linear_calibration(train_x_raw, train_y)
    train_x = apply_calibration(train_x_raw, slopes, intercepts)
    test_x = apply_calibration(test_x_raw, slopes, intercepts)

    selected = choose_params(train_x, train_c, train_y, args.ks, args.alphas, args.folds, args.shrink)
    variants = eval_variants(train_x, train_c, train_y, test_x, test_c, test_y, selected["k"], selected["alpha"], args.shrink)
    result = {
        "agent_ids": ids,
        "method": "local_bias_corrected_router",
        "note": "Local kNN residual/bias modeling; estimates how each agent over/under-scores in similar output patterns.",
        "train_samples": int(len(train_y)),
        "test_samples": int(len(test_y)),
        "selected": selected,
        "calibration": {
            "slopes": {agent_id: float(v) for agent_id, v in zip(ids, slopes)},
            "intercepts": {agent_id: float(v) for agent_id, v in zip(ids, intercepts)},
        },
        "variants": variants,
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
