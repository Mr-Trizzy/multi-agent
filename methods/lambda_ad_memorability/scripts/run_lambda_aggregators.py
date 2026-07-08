#!/usr/bin/env python3
"""Aggregation methods for LAMBDA ad memorability agent outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["sample_id"]
        if sid not in rows:
            rows[sid] = {**row, "agent_outputs": []}
        rows[sid]["agent_outputs"].extend(row.get("agent_outputs", []))
    return list(rows.values())


def agent_ids(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({out["agent_id"] for row in rows for out in row.get("agent_outputs", [])})


def rankdata(values: np.ndarray) -> np.ndarray:
    order = sorted(enumerate(values.tolist()), key=lambda item: item[1])
    ranks = np.zeros(len(values), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and order[j][1] == order[i][1]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k][0]] = rank
        i = j
    return ranks


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    err = pred - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(float(np.mean(err * err)))),
        "pearson": corr(y, pred),
        "spearman": corr(rankdata(y), rankdata(pred)),
        "acc_tol_0p1": float(np.mean(np.abs(err) <= 0.1)),
    }


def score_from_out(out: dict[str, Any]) -> float | None:
    pred = out.get("prediction", {})
    score = pred.get("score")
    return None if score is None else float(score)


def conf_from_out(out: dict[str, Any]) -> float:
    try:
        return max(float(out.get("prediction", {}).get("confidence") or 0.0), 0.0)
    except Exception:
        return 0.0


def matrix_from_rows(rows: list[dict[str, Any]], ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    id_to_col = {aid: i for i, aid in enumerate(ids)}
    y, scores, confs, sample_ids = [], [], [], []
    for row in rows:
        row_scores = np.full(len(ids), np.nan, dtype=np.float64)
        row_confs = np.zeros(len(ids), dtype=np.float64)
        for out in row.get("agent_outputs", []):
            if out["agent_id"] not in id_to_col:
                continue
            score = score_from_out(out)
            if score is None:
                continue
            col = id_to_col[out["agent_id"]]
            row_scores[col] = score
            row_confs[col] = conf_from_out(out)
        if np.isfinite(row_scores).any():
            y.append(float(row["target"]["recall_score"]))
            scores.append(row_scores)
            confs.append(row_confs)
            sample_ids.append(row["sample_id"])
    x = np.vstack(scores)
    c = np.vstack(confs)
    col_means = np.nanmean(x, axis=0)
    inds = np.where(~np.isfinite(x))
    if len(inds[0]):
        x[inds] = np.take(col_means, inds[1])
    return np.asarray(y, dtype=np.float64), x, c, sample_ids


def clip(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def conf_mean(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    weight = np.maximum(c, 1e-3)
    return clip((x * weight).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-12))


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


def predict_ridge(features: np.ndarray, model: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    coef, mu, sigma = model
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    return clip(design @ coef)


def ridge_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sorted_x = np.sort(x, axis=1)
    stats = np.column_stack(
        [
            x.mean(axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            x.max(axis=1) - x.min(axis=1),
            sorted_x[:, -1] - sorted_x[:, -2] if x.shape[1] > 1 else np.zeros(len(x)),
            c.mean(axis=1),
            c.std(axis=1),
        ]
    )
    return np.column_stack([x, c, sorted_x, stats])


def choose_alpha(features: np.ndarray, y: np.ndarray) -> float:
    alphas = [0.001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    if len(y) < 10:
        return 10.0
    idx = np.arange(len(y))
    best_alpha, best_mae = alphas[0], float("inf")
    folds = min(5, len(y))
    for alpha in alphas:
        fold_mae = []
        for fold in range(folds):
            valid = idx % folds == fold
            model = fit_ridge(features[~valid], y[~valid], alpha)
            pred = predict_ridge(features[valid], model)
            fold_mae.append(float(np.mean(np.abs(pred - y[valid]))))
        mae = float(np.mean(fold_mae))
        if mae < best_mae:
            best_mae, best_alpha = mae, alpha
    return best_alpha


def reliability_weighted(train_y: np.ndarray, train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    err = train_y[:, None] - train_x
    bias = err.mean(axis=0)
    mae = np.mean(np.abs(err), axis=0)
    logits = -4.0 * mae
    logits -= logits.max()
    weights = np.exp(logits)
    weights /= weights.sum()
    train_pred = clip((train_x + bias) @ weights)
    test_pred = clip((test_x + bias) @ weights)
    return train_pred, test_pred, weights


def kmeans(x: np.ndarray, k: int, seed: int = 7, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(x)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    centers[0] = x[int(rng.integers(n))]
    dist2 = np.full(n, np.inf, dtype=np.float64)
    for i in range(1, k):
        dist2 = np.minimum(dist2, ((x - centers[i - 1]) ** 2).sum(axis=1))
        probs = dist2 / dist2.sum() if dist2.sum() > 0 else np.full(n, 1.0 / n)
        centers[i] = x[int(rng.choice(n, p=probs))]
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = d.argmin(axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cid in range(k):
            mask = labels == cid
            if mask.any():
                centers[cid] = x[mask].mean(axis=0)
    return labels, centers


def assign_clusters(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return (train - mu) / sigma, (test - mu) / sigma


def cluster_ridge(train_f: np.ndarray, train_y: np.ndarray, test_f: np.ndarray, k: int, min_cluster: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_z, test_z = standardize(train_f, test_f)
    train_labels, centers = kmeans(train_z, k)
    test_labels = assign_clusters(test_z, centers)
    global_alpha = choose_alpha(train_f, train_y)
    global_model = fit_ridge(train_f, train_y, global_alpha)
    train_pred = np.zeros(len(train_y), dtype=np.float64)
    test_pred = np.zeros(len(test_f), dtype=np.float64)
    info: dict[str, Any] = {"global_alpha": global_alpha, "clusters": {}}
    for cid in range(k):
        tr = train_labels == cid
        te = test_labels == cid
        if int(tr.sum()) >= min_cluster:
            alpha = choose_alpha(train_f[tr], train_y[tr])
            model = fit_ridge(train_f[tr], train_y[tr], alpha)
            model_name = "cluster"
        else:
            alpha = global_alpha
            model = global_model
            model_name = "global_fallback"
        if tr.any():
            train_pred[tr] = predict_ridge(train_f[tr], model)
        if te.any():
            test_pred[te] = predict_ridge(test_f[te], model)
        info["clusters"][str(cid)] = {
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
            "alpha": float(alpha),
            "model": model_name,
        }
    return train_pred, test_pred, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-cluster", type=int, default=50)
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    train_y, train_x, train_c, _ = matrix_from_rows(train_rows, ids)
    test_y, test_x, test_c, _ = matrix_from_rows(test_rows, ids)
    train_f = ridge_features(train_x, train_c)
    test_f = ridge_features(test_x, test_c)

    alpha = choose_alpha(train_f, train_y)
    ridge_model = fit_ridge(train_f, train_y, alpha)
    train_em, test_em, em_weights = reliability_weighted(train_y, train_x, test_x)
    train_methods = {
        "mean": train_x.mean(axis=1),
        "confidence_weighted_mean": conf_mean(train_x, train_c),
        "em_reliability_weighted": train_em,
        "ridge_router": predict_ridge(train_f, ridge_model),
        "oracle_pick_best": train_x[np.arange(len(train_y)), np.argmin(np.abs(train_x - train_y[:, None]), axis=1)],
    }
    test_methods = {
        "mean": test_x.mean(axis=1),
        "confidence_weighted_mean": conf_mean(test_x, test_c),
        "em_reliability_weighted": test_em,
        "ridge_router": predict_ridge(test_f, ridge_model),
        "oracle_pick_best": test_x[np.arange(len(test_y)), np.argmin(np.abs(test_x - test_y[:, None]), axis=1)],
    }
    train_agent_metrics = {aid: metrics(train_y, train_x[:, i]) for i, aid in enumerate(ids)}
    test_agent_metrics = {aid: metrics(test_y, test_x[:, i]) for i, aid in enumerate(ids)}
    best_agent = max(ids, key=lambda aid: train_agent_metrics[aid]["pearson"] or -999)
    train_methods[f"best_train_agent:{best_agent}"] = train_x[:, ids.index(best_agent)]
    test_methods[f"best_train_agent:{best_agent}"] = test_x[:, ids.index(best_agent)]

    clusters = {}
    for k in [2, 3, 4, 5]:
        tr_pred, te_pred, info = cluster_ridge(train_f, train_y, test_f, k, args.min_cluster)
        name = f"cluster_ridge_k{k}"
        train_methods[name] = tr_pred
        test_methods[name] = te_pred
        clusters[name] = info

    result = {
        "method": "lambda_aggregators",
        "train_samples": int(len(train_y)),
        "test_samples": int(len(test_y)),
        "agent_ids": ids,
        "ridge_alpha": alpha,
        "em_agent_weights": {aid: float(w) for aid, w in zip(ids, em_weights)},
        "train_agent_metrics": train_agent_metrics,
        "test_agent_metrics": test_agent_metrics,
        "clusters": clusters,
        "train": {name: metrics(train_y, pred) for name, pred in train_methods.items()},
        "test": {name: metrics(test_y, pred) for name, pred in test_methods.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    lines = [
        "# LAMBDA Aggregators",
        "",
        f"Train samples: `{len(train_y)}`, test samples: `{len(test_y)}`",
        "",
        "| Split | Method | Pearson ↑ | Spearman ↑ | MAE ↓ | RMSE ↓ | Acc@0.1 ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split in ["train", "test"]:
        for name, m in result[split].items():
            lines.append(
                f"| {split} | {name} | {m['pearson'] if m['pearson'] is not None else 'NA'} | "
                f"{m['spearman'] if m['spearman'] is not None else 'NA'} | "
                f"{m['mae']:.4f} | {m['rmse']:.4f} | {m['acc_tol_0p1']:.4f} |"
            )
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(args.output.with_suffix(".md"))
    print(json.dumps(result["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
