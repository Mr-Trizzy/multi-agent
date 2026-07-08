#!/usr/bin/env python3
"""CapBoundary-inspired second-order reliability methods.

The original CapBoundary methods operate on online feedback streams and domains.
For Webpage Likability, we adapt them to frozen 8-agent score panels:

- train-set gold scores act as historical feedback about each persona's error;
- explicit domains are replaced by observable output regimes;
- online methods process train samples sequentially and then freeze state for test.

No test labels are used for model fitting or hyperparameter selection.
"""

from __future__ import annotations

import argparse
import itertools
import math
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


def normalize_rows(w: np.ndarray) -> np.ndarray:
    w = np.maximum(np.asarray(w, dtype=np.float64), EPS)
    return w / np.maximum(w.sum(axis=1, keepdims=True), EPS)


def weighted_sum(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return clip_scores(np.sum(scores * normalize_rows(weights), axis=1))


def sorted_stats(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sorted_x = np.sort(x, axis=1)
    return np.column_stack(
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


def panel_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.column_stack([x, c, np.sort(x, axis=1), sorted_stats(x, c)])


def standardize_fit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sigma = features.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return mu, sigma


def standardize_apply(features: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (features - mu) / sigma


def per_agent_linear_calibration(x: np.ndarray, y: np.ndarray, ridge: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    k = x.shape[1]
    slopes = np.ones(k, dtype=np.float64)
    intercepts = np.zeros(k, dtype=np.float64)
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


def relative_success(calibrated: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Agent is reliable for a sample if it is in the better half by abs error."""
    err = np.abs(calibrated - y[:, None])
    threshold = np.median(err, axis=1, keepdims=True)
    return (err <= threshold + 1e-12).astype(np.float64)


def quantile_edges(values: np.ndarray, bins: int) -> np.ndarray:
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    edges = np.quantile(values, qs)
    return np.unique(edges)


def digitize(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, values, side="right")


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


def choose_alpha_cv(features: np.ndarray, y: np.ndarray, alphas: list[float], folds: int = 5) -> float:
    idx = np.arange(len(y))
    best_alpha = alphas[0]
    best_mae = float("inf")
    for alpha in alphas:
        scores = []
        for fold in range(folds):
            valid = idx % folds == fold
            coef, mu, sigma = fit_ridge(features[~valid], y[~valid], alpha)
            pred = predict_ridge(features[valid], coef, mu, sigma)
            scores.append(float(np.mean(np.abs(pred - y[valid]))))
        mae = float(np.mean(scores))
        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha
    return best_alpha


def pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    dist2 = np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)
    return np.sqrt(dist2)


def knn_indices(
    memory_features: np.ndarray,
    query_features: np.ndarray,
    k: int,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    dist = pairwise_distances(query_features, memory_features)
    if exclude_self and len(memory_features) == len(query_features):
        np.fill_diagonal(dist, np.inf)
    idx = np.argsort(dist, axis=1)[:, :k]
    selected_dist = np.take_along_axis(dist, idx, axis=1)
    return idx, selected_dist


def invdist_weights(dist: np.ndarray) -> np.ndarray:
    w = 1.0 / np.maximum(dist, 1e-6)
    return w / np.maximum(w.sum(axis=1, keepdims=True), EPS)


def train_bayes_domain(
    x_cal: np.ndarray,
    c: np.ndarray,
    success: np.ndarray,
    score_bins: int,
    disagreement_bins: int,
    prior: float,
) -> dict:
    k = x_cal.shape[1]
    ranges = x_cal.max(axis=1) - x_cal.min(axis=1)
    score_edges = [quantile_edges(x_cal[:, j], score_bins) for j in range(k)]
    range_edges = quantile_edges(ranges, disagreement_bins)
    # alpha/beta per agent/score-bin/range-bin, initialized with symmetric prior.
    max_score_bins = score_bins
    max_range_bins = disagreement_bins
    alpha = np.ones((k, max_score_bins, max_range_bins), dtype=np.float64) * prior
    beta = np.ones_like(alpha) * prior
    global_alpha = np.ones(k, dtype=np.float64) * prior
    global_beta = np.ones(k, dtype=np.float64) * prior
    rb = digitize(ranges, range_edges)
    for i in range(len(x_cal)):
        for j in range(k):
            sb = digitize(np.asarray([x_cal[i, j]]), score_edges[j])[0]
            y = success[i, j]
            alpha[j, sb, rb[i]] += y
            beta[j, sb, rb[i]] += 1.0 - y
            global_alpha[j] += y
            global_beta[j] += 1.0 - y
    return {
        "score_edges": score_edges,
        "range_edges": range_edges,
        "alpha": alpha,
        "beta": beta,
        "global_alpha": global_alpha,
        "global_beta": global_beta,
    }


def predict_bayes_domain(model: dict, x_cal: np.ndarray) -> np.ndarray:
    k = x_cal.shape[1]
    ranges = x_cal.max(axis=1) - x_cal.min(axis=1)
    rb = digitize(ranges, model["range_edges"])
    weights = np.zeros_like(x_cal)
    global_mean = model["global_alpha"] / np.maximum(model["global_alpha"] + model["global_beta"], EPS)
    for i in range(len(x_cal)):
        for j in range(k):
            sb = digitize(np.asarray([x_cal[i, j]]), model["score_edges"][j])[0]
            a = model["alpha"][j, sb, rb[i]]
            b = model["beta"][j, sb, rb[i]]
            cell_count = a + b
            cell_mean = a / max(cell_count, EPS)
            # Smooth sparse cells back toward global agent reliability.
            shrink = min(cell_count / 20.0, 1.0)
            weights[i, j] = shrink * cell_mean + (1.0 - shrink) * global_mean[j]
    return normalize_rows(weights)


def train_platt_online(x_cal: np.ndarray, c: np.ndarray, success: np.ndarray, epochs: int, lr: float, l2: float) -> dict:
    n, k = x_cal.shape
    feats = agent_token_features(x_cal, c)
    mu = feats.reshape(-1, feats.shape[-1]).mean(axis=0)
    sigma = feats.reshape(-1, feats.shape[-1]).std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    mu[0] = 0.0
    sigma[0] = 1.0
    z = (feats - mu[None, None, :]) / sigma[None, None, :]
    w = np.zeros((k, z.shape[-1]), dtype=np.float64)
    for _ in range(epochs):
        for i in range(n):
            logits = np.sum(w * z[i], axis=1)
            pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            grad = (pred - success[i])[:, None] * z[i] + l2 * w
            w -= lr * grad
    return {"coef": w, "mu": mu, "sigma": sigma}


def agent_token_features(x_cal: np.ndarray, c: np.ndarray) -> np.ndarray:
    n, k = x_cal.shape
    mean = x_cal.mean(axis=1, keepdims=True)
    median = np.median(x_cal, axis=1, keepdims=True)
    std = x_cal.std(axis=1, keepdims=True) + 1e-6
    is_max = (x_cal == x_cal.max(axis=1, keepdims=True)).astype(np.float64)
    is_min = (x_cal == x_cal.min(axis=1, keepdims=True)).astype(np.float64)
    one_hot = np.eye(k, dtype=np.float64)[None, :, :].repeat(n, axis=0)
    scalar = np.stack(
        [
            np.ones_like(x_cal),
            x_cal,
            c,
            x_cal - mean,
            x_cal - median,
            np.abs(x_cal - median),
            (x_cal - mean) / std,
            is_max,
            is_min,
            np.repeat(x_cal.std(axis=1, keepdims=True), k, axis=1),
            np.repeat((x_cal.max(axis=1) - x_cal.min(axis=1))[:, None], k, axis=1),
        ],
        axis=2,
    )
    return np.concatenate([scalar, one_hot], axis=2)


def predict_platt(model: dict, x_cal: np.ndarray, c: np.ndarray) -> np.ndarray:
    feats = agent_token_features(x_cal, c)
    z = (feats - model["mu"][None, None, :]) / model["sigma"][None, None, :]
    logits = np.einsum("nkd,kd->nk", z, model["coef"])
    return normalize_rows(1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30))))


def train_histbin_online(c: np.ndarray, success: np.ndarray, bins: int, prior: float) -> dict:
    k = c.shape[1]
    alpha = np.ones((k, bins), dtype=np.float64) * prior
    beta = np.ones_like(alpha) * prior
    bin_idx = np.clip((c * bins).astype(int), 0, bins - 1)
    for i in range(len(c)):
        for j in range(k):
            b = bin_idx[i, j]
            y = success[i, j]
            alpha[j, b] += y
            beta[j, b] += 1.0 - y
    return {"alpha": alpha, "beta": beta, "bins": bins}


def predict_histbin(model: dict, c: np.ndarray) -> np.ndarray:
    bins = model["bins"]
    bin_idx = np.clip((c * bins).astype(int), 0, bins - 1)
    weights = np.zeros_like(c)
    means = model["alpha"] / np.maximum(model["alpha"] + model["beta"], EPS)
    for i in range(len(c)):
        for j in range(c.shape[1]):
            weights[i, j] = means[j, bin_idx[i, j]]
    return normalize_rows(weights)


def knn_direct_memory(
    train_x: np.ndarray,
    train_c: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    query_c: np.ndarray,
    k: int,
    exclude_self: bool,
) -> np.ndarray:
    train_f = panel_features(train_x, train_c)
    query_f = panel_features(query_x, query_c)
    mu, sigma = standardize_fit(train_f)
    train_z = standardize_apply(train_f, mu, sigma)
    query_z = standardize_apply(query_f, mu, sigma)
    idx, dist = knn_indices(train_z, query_z, k, exclude_self=exclude_self)
    w = invdist_weights(dist)
    return clip_scores(np.sum(train_y[idx] * w, axis=1))


def local_reliability_weights(
    memory_x_cal: np.ndarray,
    memory_c: np.ndarray,
    memory_y: np.ndarray,
    query_x_cal: np.ndarray,
    query_c: np.ndarray,
    k: int,
    exclude_self: bool,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    train_f = panel_features(memory_x_cal, memory_c)
    query_f = panel_features(query_x_cal, query_c)
    mu, sigma = standardize_fit(train_f)
    train_z = standardize_apply(train_f, mu, sigma)
    query_z = standardize_apply(query_f, mu, sigma)
    idx, dist = knn_indices(train_z, query_z, k, exclude_self=exclude_self)
    neighbor_w = invdist_weights(dist)
    abs_err = np.abs(memory_x_cal - memory_y[:, None])
    local_mae = np.sum(abs_err[idx] * neighbor_w[:, :, None], axis=1)
    weights = 1.0 / (local_mae + smoothing)
    return normalize_rows(weights), local_mae


def structured_memory_weights(
    global_weights: np.ndarray,
    bayes_weights: np.ndarray,
    local_weights: np.ndarray,
    blend: tuple[float, float, float],
) -> np.ndarray:
    g, b, l = blend
    global_matrix = np.repeat(global_weights[None, :], len(bayes_weights), axis=0)
    return normalize_rows(g * global_matrix + b * bayes_weights + l * local_weights)


def local_feature_matrix(
    memory_x: np.ndarray,
    memory_c: np.ndarray,
    memory_y: np.ndarray,
    query_x: np.ndarray,
    query_c: np.ndarray,
    k: int,
    exclude_self: bool,
    smoothing: float,
) -> np.ndarray:
    local_w, local_mae = local_reliability_weights(
        memory_x, memory_c, memory_y, query_x, query_c, k=k, exclude_self=exclude_self, smoothing=smoothing
    )
    local_pred = weighted_sum(query_x, local_w)
    entropy = -np.sum(local_w * np.log(local_w + 1e-12), axis=1)
    summary = np.column_stack(
        [
            local_pred,
            local_w.max(axis=1),
            entropy,
            local_mae.mean(axis=1),
            local_mae.min(axis=1),
            local_mae.max(axis=1),
            local_mae.max(axis=1) - local_mae.min(axis=1),
        ]
    )
    return np.column_stack([local_w, local_mae, summary])


def local_reliability_router_cv(
    train_x: np.ndarray,
    train_c: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_c: np.ndarray,
    alphas: list[float],
    ks: list[int],
    folds: int,
    smoothing: float,
) -> dict:
    idx_all = np.arange(len(train_y))
    best = {"mae": float("inf"), "k": ks[0], "alpha": alphas[0]}
    for k, alpha in itertools.product(ks, alphas):
        fold_maes = []
        for fold in range(folds):
            valid = idx_all % folds == fold
            tr = ~valid
            train_raw = panel_features(train_x[tr], train_c[tr])
            valid_raw = panel_features(train_x[valid], train_c[valid])
            tr_local = local_feature_matrix(
                train_x[tr], train_c[tr], train_y[tr], train_x[tr], train_c[tr], k=min(k, tr.sum() - 1),
                exclude_self=True, smoothing=smoothing
            )
            valid_local = local_feature_matrix(
                train_x[tr], train_c[tr], train_y[tr], train_x[valid], train_c[valid], k=min(k, tr.sum()),
                exclude_self=False, smoothing=smoothing
            )
            tr_f = np.column_stack([train_raw, tr_local])
            valid_f = np.column_stack([valid_raw, valid_local])
            coef, mu, sigma = fit_ridge(tr_f, train_y[tr], alpha)
            pred = predict_ridge(valid_f, coef, mu, sigma)
            fold_maes.append(float(np.mean(np.abs(pred - train_y[valid]))))
        mae = float(np.mean(fold_maes))
        if mae < best["mae"]:
            best = {"mae": mae, "k": k, "alpha": alpha}
    k = best["k"]
    train_local = local_feature_matrix(
        train_x, train_c, train_y, train_x, train_c, k=min(k, len(train_y) - 1),
        exclude_self=True, smoothing=smoothing
    )
    test_local = local_feature_matrix(
        train_x, train_c, train_y, test_x, test_c, k=min(k, len(train_y)),
        exclude_self=False, smoothing=smoothing
    )
    train_f = np.column_stack([panel_features(train_x, train_c), train_local])
    test_f = np.column_stack([panel_features(test_x, test_c), test_local])
    coef, mu, sigma = fit_ridge(train_f, train_y, best["alpha"])
    return {
        "k": int(k),
        "alpha": float(best["alpha"]),
        "cv_mae": float(best["mae"]),
        "train_pred": predict_ridge(train_f, coef, mu, sigma),
        "test_pred": predict_ridge(test_f, coef, mu, sigma),
        "feature_count": int(train_f.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40, 80])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    parser.add_argument("--score-bins", type=int, default=3)
    parser.add_argument("--disagreement-bins", type=int, default=3)
    parser.add_argument("--hist-bins", type=int, default=10)
    parser.add_argument("--prior", type=float, default=1.0)
    parser.add_argument("--smoothing", type=float, default=0.15)
    args = parser.parse_args()

    rows_train = load_rows(args.train)
    rows_test = load_rows(args.test)
    ids = agent_ids(rows_train + rows_test)
    train_y, train_x, train_c, _ = matrix_from_rows(rows_train, ids)
    test_y, test_x, test_c, _ = matrix_from_rows(rows_test, ids)

    slopes, intercepts = per_agent_linear_calibration(train_x, train_y)
    train_cal = apply_calibration(train_x, slopes, intercepts)
    test_cal = apply_calibration(test_x, slopes, intercepts)
    train_success = relative_success(train_cal, train_y)

    result: dict = {
        "agent_ids": ids,
        "method": "capboundary_second_order_methods",
        "adaptation_note": (
            "CapBoundary online/domain methods adapted to Webpage Likability: train labels are historical "
            "feedback; observable output regimes replace explicit domains; test labels are never used in fitting."
        ),
        "train_samples": int(len(train_y)),
        "test_samples": int(len(test_y)),
        "calibration": {
            "slopes": {agent_id: float(v) for agent_id, v in zip(ids, slopes)},
            "intercepts": {agent_id: float(v) for agent_id, v in zip(ids, intercepts)},
        },
        "methods": {},
    }

    # Bayes-Domain.
    bayes = train_bayes_domain(
        train_cal, train_c, train_success, args.score_bins, args.disagreement_bins, args.prior
    )
    train_bw = predict_bayes_domain(bayes, train_cal)
    test_bw = predict_bayes_domain(bayes, test_cal)
    result["methods"]["bayes_domain"] = {
        "description": "Beta reliability over agent x score-bin x disagreement-bin output regimes.",
        "train": metrics(train_y, weighted_sum(train_cal, train_bw)),
        "test": metrics(test_y, weighted_sum(test_cal, test_bw)),
        "avg_test_entropy": float(np.mean(-np.sum(test_bw * np.log(test_bw + 1e-12), axis=1))),
    }

    # Platt-Online.
    platt = train_platt_online(train_cal, train_c, train_success, epochs=15, lr=0.03, l2=1e-3)
    train_pw = predict_platt(platt, train_cal, train_c)
    test_pw = predict_platt(platt, test_cal, test_c)
    result["methods"]["platt_online"] = {
        "description": "Online logistic reliability calibration from confidence and output-pattern features.",
        "train": metrics(train_y, weighted_sum(train_cal, train_pw)),
        "test": metrics(test_y, weighted_sum(test_cal, test_pw)),
        "avg_test_entropy": float(np.mean(-np.sum(test_pw * np.log(test_pw + 1e-12), axis=1))),
    }

    # HistBin-Online.
    hist = train_histbin_online(train_c, train_success, bins=args.hist_bins, prior=args.prior)
    train_hw = predict_histbin(hist, train_c)
    test_hw = predict_histbin(hist, test_c)
    result["methods"]["histbin_online"] = {
        "description": "Online confidence histogram reliability calibration with per-agent bins.",
        "train": metrics(train_y, weighted_sum(train_cal, train_hw)),
        "test": metrics(test_y, weighted_sum(test_cal, test_hw)),
        "avg_test_entropy": float(np.mean(-np.sum(test_hw * np.log(test_hw + 1e-12), axis=1))),
    }

    # Episodic Memory: direct kNN target memory.
    train_epi_mem = knn_direct_memory(train_cal, train_c, train_y, train_cal, train_c, k=args.k, exclude_self=True)
    test_epi_mem = knn_direct_memory(train_cal, train_c, train_y, test_cal, test_c, k=args.k, exclude_self=False)
    result["methods"]["episodic_memory"] = {
        "description": "kNN memory over output-pattern features; predicts local target average.",
        "k": int(args.k),
        "train": metrics(train_y, train_epi_mem),
        "test": metrics(test_y, test_epi_mem),
    }

    # Episodic Feedback: kNN local agent error memory.
    train_lw, train_lmae = local_reliability_weights(
        train_cal, train_c, train_y, train_cal, train_c, k=args.k, exclude_self=True, smoothing=args.smoothing
    )
    test_lw, test_lmae = local_reliability_weights(
        train_cal, train_c, train_y, test_cal, test_c, k=args.k, exclude_self=False, smoothing=args.smoothing
    )
    result["methods"]["episodic_feedback"] = {
        "description": "kNN feedback memory; local inverse-error weights over agents.",
        "k": int(args.k),
        "train": metrics(train_y, weighted_sum(train_cal, train_lw)),
        "test": metrics(test_y, weighted_sum(test_cal, test_lw)),
        "avg_test_entropy": float(np.mean(-np.sum(test_lw * np.log(test_lw + 1e-12), axis=1))),
    }

    # StrucMem: global + regime + episodic local reliability memory.
    global_inv_mae = 1.0 / (np.mean(np.abs(train_cal - train_y[:, None]), axis=0) + args.smoothing)
    global_w = global_inv_mae / np.maximum(global_inv_mae.sum(), EPS)
    blend = (0.25, 0.25, 0.50)
    train_sw = structured_memory_weights(global_w, train_bw, train_lw, blend)
    test_sw = structured_memory_weights(global_w, test_bw, test_lw, blend)
    result["methods"]["strucmem"] = {
        "description": "Structured reliability memory: global reliability + output-regime Bayes + episodic local errors.",
        "blend_global_bayes_local": list(blend),
        "train": metrics(train_y, weighted_sum(train_cal, train_sw)),
        "test": metrics(test_y, weighted_sum(test_cal, test_sw)),
        "avg_test_entropy": float(np.mean(-np.sum(test_sw * np.log(test_sw + 1e-12), axis=1))),
    }

    # Local Reliability Router.
    router = local_reliability_router_cv(
        train_cal,
        train_c,
        train_y,
        test_cal,
        test_c,
        alphas=args.alphas,
        ks=args.ks,
        folds=5,
        smoothing=args.smoothing,
    )
    result["methods"]["local_reliability_router"] = {
        "description": "Prediction-conditioned ridge router with train-CV local reliability memory features.",
        "k": router["k"],
        "alpha": router["alpha"],
        "cv_mae": router["cv_mae"],
        "feature_count": router["feature_count"],
        "train": metrics(train_y, router["train_pred"]),
        "test": metrics(test_y, router["test_pred"]),
    }

    # Baseline anchors generated by this script for sanity checks.
    result["anchors"] = {
        "calibrated_mean": {
            "train": metrics(train_y, train_cal.mean(axis=1)),
            "test": metrics(test_y, test_cal.mean(axis=1)),
        },
        "global_inverse_mae_weighted": {
            "train": metrics(train_y, weighted_sum(train_cal, np.repeat(global_w[None, :], len(train_y), axis=0))),
            "test": metrics(test_y, weighted_sum(test_cal, np.repeat(global_w[None, :], len(test_y), axis=0))),
        },
    }

    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
