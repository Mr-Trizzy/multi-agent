#!/usr/bin/env python3
"""Conditional EM reliability model for webpage likability agents.

Latent variable: which persona is the reliable expert for the current sample.
E-step: infer soft responsibilities from ground-truth score and current expert
calibration/noise.
M-step: update per-agent calibration/noise and a conditional reliability gate.
At test time, only the persona outputs/confidences are used.
"""

from __future__ import annotations

import argparse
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


def sample_stats(x: np.ndarray, c: np.ndarray) -> np.ndarray:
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


def gate_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    n, k = x.shape
    stats = sample_stats(x, c)
    mean = x.mean(axis=1, keepdims=True)
    median = np.median(x, axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True) + 1e-6
    is_max = (x == x.max(axis=1, keepdims=True)).astype(np.float64)
    is_min = (x == x.min(axis=1, keepdims=True)).astype(np.float64)
    one_hot = np.eye(k, dtype=np.float64)[None, :, :].repeat(n, axis=0)
    repeated_stats = stats[:, None, :].repeat(k, axis=1)
    token = np.stack(
        [
            np.ones_like(x),
            x,
            c,
            x - mean,
            x - median,
            np.abs(x - median),
            (x - mean) / std,
            is_max,
            is_min,
        ],
        axis=2,
    )
    feats = np.concatenate([token, repeated_stats, one_hot], axis=2)
    # Do not normalize intercept and one-hot identity. Normalize continuous columns.
    flat = feats.reshape(-1, feats.shape[-1])
    mu = flat.mean(axis=0)
    sigma = flat.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    mu[0] = 0.0
    sigma[0] = 1.0
    # Last k columns are one-hot identities.
    mu[-k:] = 0.0
    sigma[-k:] = 1.0
    return feats, mu, sigma


def apply_norm(feats: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (feats - mu[None, None, :]) / sigma[None, None, :]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = logits / max(temperature, 1e-6)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def gate_predict(feats: np.ndarray, theta: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = np.einsum("nkd,kd->nk", feats, theta)
    return softmax(logits, temperature=temperature)


def train_gate(feats: np.ndarray, target: np.ndarray, theta: np.ndarray, steps: int, lr: float, l2: float) -> np.ndarray:
    for _ in range(steps):
        pred = gate_predict(feats, theta)
        grad = np.einsum("nk,nkd->kd", pred - target, feats) / len(feats) + l2 * theta
        theta -= lr * grad
    return theta


def weighted_linear_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 0.1) -> tuple[float, float]:
    design = np.column_stack([x, np.ones_like(x)])
    weighted = design * w[:, None]
    lhs = design.T @ weighted + ridge * np.eye(2)
    rhs = design.T @ (w * y)
    # Weak prior toward identity calibration.
    rhs += ridge * np.asarray([1.0, 0.0])
    coef = np.linalg.solve(lhs, rhs)
    return float(coef[0]), float(coef[1])


def e_step(y: np.ndarray, calibrated: np.ndarray, sigma: np.ndarray, prior: np.ndarray, temperature: float) -> np.ndarray:
    err = y[:, None] - calibrated
    log_likelihood = -0.5 * (err / sigma[None, :]) ** 2 - np.log(sigma[None, :] + 1e-8)
    log_post = np.log(prior + 1e-12) + log_likelihood / max(temperature, 1e-6)
    log_post = log_post - log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    return post / np.maximum(post.sum(axis=1, keepdims=True), 1e-12)


def train_conditional_em(
    x: np.ndarray,
    c: np.ndarray,
    y: np.ndarray,
    em_steps: int,
    gate_steps: int,
    seed: int,
    posterior_temperature: float,
) -> dict:
    rng = np.random.default_rng(seed)
    n, k = x.shape
    raw_feats, mu, sigma_norm = gate_features(x, c)
    feats = apply_norm(raw_feats, mu, sigma_norm)
    theta = rng.normal(0.0, 0.01, size=(k, feats.shape[-1]))

    # Initialize from supervised soft oracle: closer agents get larger responsibility.
    init_scale = max(float(np.std(y)), 0.5)
    gamma = softmax(-((x - y[:, None]) ** 2) / (2 * init_scale * init_scale), temperature=0.7)
    slopes = np.ones(k, dtype=np.float64)
    intercepts = np.zeros(k, dtype=np.float64)
    noise = np.ones(k, dtype=np.float64) * init_scale

    for _ in range(em_steps):
        for j in range(k):
            slopes[j], intercepts[j] = weighted_linear_fit(x[:, j], y, gamma[:, j])
        calibrated = clip_scores(x * slopes[None, :] + intercepts[None, :])
        residual = y[:, None] - calibrated
        eff = np.maximum(gamma.sum(axis=0), 1e-6)
        noise = np.sqrt(np.maximum((gamma * residual * residual).sum(axis=0) / eff, 0.04))
        theta = train_gate(feats, gamma, theta, gate_steps, lr=0.08, l2=1e-3)
        prior = gate_predict(feats, theta)
        gamma = e_step(y, calibrated, noise, prior, temperature=posterior_temperature)

    # Final gate fit to final responsibilities.
    theta = train_gate(feats, gamma, theta, gate_steps * 2, lr=0.05, l2=1e-3)
    return {
        "theta": theta,
        "mu": mu,
        "sigma_norm": sigma_norm,
        "slopes": slopes,
        "intercepts": intercepts,
        "noise": noise,
        "train_responsibility": gamma,
    }


def predict(model: dict, x: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_feats, _, _ = gate_features(x, c)
    feats = apply_norm(raw_feats, model["mu"], model["sigma_norm"])
    weights = gate_predict(feats, model["theta"])
    calibrated = clip_scores(x * model["slopes"][None, :] + model["intercepts"][None, :])
    return (weights * calibrated).sum(axis=1), weights, calibrated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--em-steps", type=int, default=15)
    parser.add_argument("--gate-steps", type=int, default=250)
    parser.add_argument("--posterior-temperature", type=float, default=1.0)
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, train_c, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, test_c, _ = matrix_from_rows(load_rows(args.test), ids)

    runs = []
    for seed in args.seeds:
        model = train_conditional_em(
            train_x,
            train_c,
            train_y,
            args.em_steps,
            args.gate_steps,
            seed,
            args.posterior_temperature,
        )
        train_pred, train_w, train_cal = predict(model, train_x, train_c)
        test_pred, test_w, test_cal = predict(model, test_x, test_c)
        runs.append(
            {
                "seed": seed,
                "train": metrics(train_y, train_pred),
                "test": metrics(test_y, test_pred),
                "train_calibrated_mean": metrics(train_y, train_cal.mean(axis=1)),
                "test_calibrated_mean": metrics(test_y, test_cal.mean(axis=1)),
                "avg_test_weights": {agent_id: float(v) for agent_id, v in zip(ids, test_w.mean(axis=0))},
                "avg_test_weight_entropy": float(np.mean(-np.sum(test_w * np.log(test_w + 1e-8), axis=1))),
                "slopes": {agent_id: float(v) for agent_id, v in zip(ids, model["slopes"])},
                "intercepts": {agent_id: float(v) for agent_id, v in zip(ids, model["intercepts"])},
                "noise": {agent_id: float(v) for agent_id, v in zip(ids, model["noise"])},
            }
        )

    result = {
        "agent_ids": ids,
        "method": "conditional_em_reliability",
        "note": "Latent reliable-agent mixture with per-agent calibration and conditional posterior reliability gate.",
        "runs": runs,
        "best_by_train_mae": min(runs, key=lambda r: r["train"]["mae"]),
        "best_by_test_mae": min(runs, key=lambda r: r["test"]["mae"]),
        "best_by_test_pearson": max(runs, key=lambda r: r["test"]["pearson"]),
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
