#!/usr/bin/env python3
"""EM-informed prediction routers for webpage likability.

This method first trains the Conditional EM reliability model, then feeds EM
outputs into a ridge router:

- raw agent scores/confidences and distribution statistics
- EM calibrated scores
- EM reliability weights
- EM weighted prediction
- EM weight entropy / max weight / top-gap
- EM per-agent noise and calibration parameters
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        AGG_ROOT = parent
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")

from common import agent_ids, clip_scores, load_rows, matrix_from_rows, metrics, write_json


def load_conditional_em_module():
    path = AGG_ROOT / "03_agent_modeling/02_em_reliability/code/formal_conditional_em.py"
    spec = importlib.util.spec_from_file_location("formal_conditional_em", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_router_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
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


def em_features(
    x: np.ndarray,
    c: np.ndarray,
    em_pred: np.ndarray,
    em_weights: np.ndarray,
    em_calibrated: np.ndarray,
    em_model: dict,
) -> np.ndarray:
    sorted_cal = np.sort(em_calibrated, axis=1)
    sorted_w = np.sort(em_weights, axis=1)
    entropy = -np.sum(em_weights * np.log(em_weights + 1e-12), axis=1)
    top_gap = sorted_w[:, -1] - sorted_w[:, -2]
    weighted_raw = np.sum(em_weights * x, axis=1)
    calibrated_mean = em_calibrated.mean(axis=1)
    calibrated_median = np.median(em_calibrated, axis=1)
    weighted_abs_dev = np.sum(em_weights * np.abs(em_calibrated - em_pred[:, None]), axis=1)
    model_global = np.concatenate(
        [
            em_model["slopes"],
            em_model["intercepts"],
            em_model["noise"],
            1.0 / (em_model["noise"] + 1e-6),
        ]
    )
    repeated_global = np.repeat(model_global[None, :], len(x), axis=0)
    summary = np.column_stack(
        [
            em_pred,
            weighted_raw,
            calibrated_mean,
            calibrated_median,
            em_calibrated.std(axis=1),
            em_calibrated.min(axis=1),
            em_calibrated.max(axis=1),
            em_calibrated.max(axis=1) - em_calibrated.min(axis=1),
            sorted_cal[:, -1] - sorted_cal[:, -2],
            sorted_cal[:, 1] - sorted_cal[:, 0],
            entropy,
            em_weights.max(axis=1),
            top_gap,
            weighted_abs_dev,
        ]
    )
    return np.column_stack([em_calibrated, em_weights, summary, repeated_global])


def build_features(
    x: np.ndarray,
    c: np.ndarray,
    em_pred: np.ndarray,
    em_weights: np.ndarray,
    em_calibrated: np.ndarray,
    em_model: dict,
    mode: str,
) -> np.ndarray:
    raw_f = raw_router_features(x, c)
    em_f = em_features(x, c, em_pred, em_weights, em_calibrated, em_model)
    if mode == "raw":
        return raw_f
    if mode == "em_only":
        return em_f
    if mode == "raw_plus_em":
        return np.column_stack([raw_f, em_f])
    raise ValueError(f"unknown feature mode: {mode}")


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


def choose_alpha(features: np.ndarray, y: np.ndarray, alphas: list[float]) -> float:
    folds = 5
    idx = np.arange(len(y))
    best_alpha = alphas[0]
    best_mae = float("inf")
    for alpha in alphas:
        fold_maes = []
        for fold in range(folds):
            valid = idx % folds == fold
            coef, mu, sigma = fit_ridge(features[~valid], y[~valid], alpha)
            pred = predict_ridge(features[valid], coef, mu, sigma)
            fold_maes.append(float(np.mean(np.abs(pred - y[valid]))))
        score = float(np.mean(fold_maes))
        if score < best_mae:
            best_mae = score
            best_alpha = alpha
    return best_alpha


def run_one(
    train_x: np.ndarray,
    train_c: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_c: np.ndarray,
    test_y: np.ndarray,
    seed: int,
    em_steps: int,
    gate_steps: int,
    posterior_temperature: float,
    alphas: list[float],
    modes: list[str],
) -> dict:
    em = load_conditional_em_module()
    em_model = em.train_conditional_em(
        train_x,
        train_c,
        train_y,
        em_steps=em_steps,
        gate_steps=gate_steps,
        seed=seed,
        posterior_temperature=posterior_temperature,
    )
    train_em_pred, train_em_w, train_em_cal = em.predict(em_model, train_x, train_c)
    test_em_pred, test_em_w, test_em_cal = em.predict(em_model, test_x, test_c)

    outputs = {
        "seed": seed,
        "em": {
            "train": metrics(train_y, train_em_pred),
            "test": metrics(test_y, test_em_pred),
            "avg_test_weight_entropy": float(np.mean(-np.sum(test_em_w * np.log(test_em_w + 1e-12), axis=1))),
            "avg_test_max_weight": float(np.mean(test_em_w.max(axis=1))),
        },
        "modes": {},
    }
    for mode in modes:
        train_f = build_features(train_x, train_c, train_em_pred, train_em_w, train_em_cal, em_model, mode)
        test_f = build_features(test_x, test_c, test_em_pred, test_em_w, test_em_cal, em_model, mode)
        alpha = choose_alpha(train_f, train_y, alphas)
        coef, mu, sigma = fit_ridge(train_f, train_y, alpha)
        train_pred = predict_ridge(train_f, coef, mu, sigma)
        test_pred = predict_ridge(test_f, coef, mu, sigma)
        outputs["modes"][mode] = {
            "feature_count": int(train_f.shape[1]),
            "alpha": float(alpha),
            "train": metrics(train_y, train_pred),
            "test": metrics(test_y, test_pred),
        }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--em-steps", type=int, default=15)
    parser.add_argument("--gate-steps", type=int, default=250)
    parser.add_argument("--posterior-temperature", type=float, default=1.0)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    parser.add_argument("--modes", nargs="+", default=["raw", "em_only", "raw_plus_em"])
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, train_c, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, test_c, _ = matrix_from_rows(load_rows(args.test), ids)

    runs = [
        run_one(
            train_x,
            train_c,
            train_y,
            test_x,
            test_c,
            test_y,
            seed=seed,
            em_steps=args.em_steps,
            gate_steps=args.gate_steps,
            posterior_temperature=args.posterior_temperature,
            alphas=args.alphas,
            modes=args.modes,
        )
        for seed in args.seeds
    ]
    best_by_mode = {}
    for mode in args.modes:
        mode_runs = [r for r in runs if mode in r["modes"]]
        best_by_mode[mode] = {
            "best_by_test_mae": min(mode_runs, key=lambda r: r["modes"][mode]["test"]["mae"]),
            "best_by_test_pearson": max(mode_runs, key=lambda r: r["modes"][mode]["test"]["pearson"]),
        }
    result = {
        "agent_ids": ids,
        "method": "em_informed_router",
        "note": "Ridge router with Conditional EM calibrated scores, weights, entropy, and per-agent noise features.",
        "runs": runs,
        "best_by_mode": best_by_mode,
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
