#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from run_pitt_video_ads_aggregators import (
    agent_ids,
    label_space,
    load_rows,
    majority_vote,
    oracle_pick,
    score,
    target,
    vectorize,
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def target_matrix(rows: list[dict[str, Any]], labels: list[str], task_kind: str) -> np.ndarray:
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y = np.zeros((len(rows), len(labels)), dtype=np.float64)
    for i, row in enumerate(rows):
        label = target(row, task_kind)
        if label in label_to_idx:
            y[i, label_to_idx[label]] = 1.0
    return y


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sigma = x.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    z = (x - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return coef, mu, sigma


def predict_ridge(x: np.ndarray, model: tuple[np.ndarray, np.ndarray, np.ndarray], labels: list[str]) -> list[str | None]:
    coef, mu, sigma = model
    z = (x - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    logits = design @ coef
    return [labels[int(i)] for i in logits.argmax(axis=1)]


def choose_alpha(x: np.ndarray, y: np.ndarray) -> float:
    alphas = [0.001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    if len(y) < 10:
        return 10.0
    idx = np.arange(len(y))
    folds = min(5, len(y))
    best_alpha, best_acc = alphas[0], -1.0
    for alpha in alphas:
        accs = []
        for fold in range(folds):
            valid = idx % folds == fold
            if len(set(y[~valid].argmax(axis=1).tolist())) < 2:
                continue
            model = fit_ridge(x[~valid], y[~valid], alpha)
            pred = np.asarray(predict_ridge(x[valid], model, [str(i) for i in range(y.shape[1])]))
            gold = np.asarray([str(i) for i in y[valid].argmax(axis=1)])
            accs.append(float(np.mean(pred == gold)))
        acc = float(np.mean(accs)) if accs else 0.0
        if acc > best_acc:
            best_alpha, best_acc = alpha, acc
    return best_alpha


def standardize_train_test(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return (train - mu) / sigma, (test - mu) / sigma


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
    return d.argmin(axis=1).astype(np.int64)


def cluster_ridge(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_y: np.ndarray,
    labels: list[str],
    task_kind: str,
    k: int,
    min_cluster: int,
    seed: int,
) -> tuple[list[str | None], list[str | None], dict[str, Any]]:
    train_z, test_z = standardize_train_test(train_x, test_x)
    train_clusters, centers = kmeans(train_z, k=k, seed=seed)
    test_clusters = assign_clusters(test_z, centers)

    global_alpha = choose_alpha(train_x, train_y)
    global_model = fit_ridge(train_x, train_y, global_alpha)
    train_pred: list[str | None] = [None] * len(train_rows)
    test_pred: list[str | None] = [None] * len(test_rows)
    info: dict[str, Any] = {"global_alpha": global_alpha, "clusters": {}}

    for cid in range(k):
        tr = train_clusters == cid
        te = test_clusters == cid
        n_train = int(tr.sum())
        if n_train >= min_cluster and len(set(train_y[tr].argmax(axis=1).tolist())) >= 2:
            alpha = choose_alpha(train_x[tr], train_y[tr])
            model = fit_ridge(train_x[tr], train_y[tr], alpha)
            model_name = "cluster_ridge"
        else:
            alpha = global_alpha
            model = global_model
            model_name = "global_fallback"
        if tr.any():
            preds = predict_ridge(train_x[tr], model, labels)
            for pos, pred in zip(np.where(tr)[0], preds):
                train_pred[int(pos)] = pred
        if te.any():
            preds = predict_ridge(test_x[te], model, labels)
            for pos, pred in zip(np.where(te)[0], preds):
                test_pred[int(pos)] = pred
        info["clusters"][str(cid)] = {
            "n_train": n_train,
            "n_test": int(te.sum()),
            "alpha": float(alpha),
            "model": model_name,
        }
    return train_pred, test_pred, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--task-kind", choices=["classification", "retrieval"], default="classification")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-cluster", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    train = load_rows(args.train)
    test = load_rows(args.test)
    ids = agent_ids(train + test)
    labels = label_space(train + test, args.task_kind)
    train_x = vectorize(train, ids, labels, args.task_kind)
    test_x = vectorize(test, ids, labels, args.task_kind)
    train_y = target_matrix(train, labels, args.task_kind)

    alpha = choose_alpha(train_x, train_y)
    global_model = fit_ridge(train_x, train_y, alpha)
    global_train = predict_ridge(train_x, global_model, labels)
    global_test = predict_ridge(test_x, global_model, labels)
    cluster_train, cluster_test, info = cluster_ridge(
        train, test, train_x, test_x, train_y, labels, args.task_kind, args.k, args.min_cluster, args.seed
    )
    result = {
        "method": "pitt_cluster_ridge_classification",
        "k": args.k,
        "min_cluster": args.min_cluster,
        "task_kind": args.task_kind,
        "n_train": len(train),
        "n_test": len(test),
        "cluster_feature": "agent prediction one-hot + confidence",
        "global_alpha": alpha,
        "cluster_info": info,
        "train": {
            "majority_vote": score(train, majority_vote(train, args.task_kind), args.task_kind),
            "global_ridge": score(train, global_train, args.task_kind),
            "cluster_ridge": score(train, cluster_train, args.task_kind),
            "oracle_pick_best": score(train, oracle_pick(train, args.task_kind), args.task_kind),
        },
        "test": {
            "majority_vote": score(test, majority_vote(test, args.task_kind), args.task_kind),
            "global_ridge": score(test, global_test, args.task_kind),
            "cluster_ridge": score(test, cluster_test, args.task_kind),
            "oracle_pick_best": score(test, oracle_pick(test, args.task_kind), args.task_kind),
        },
    }
    write_json(args.output, result)
    lines = [
        "# Pitt Video Ads Cluster Ridge Classification",
        "",
        f"K: `{args.k}`, min_cluster: `{args.min_cluster}`",
        f"Train rows: `{len(train)}`, test rows: `{len(test)}`",
        "",
        "| Split | Method | Accuracy ↑ | Valid ↑ |",
        "|---|---|---:|---:|",
    ]
    for split in ["train", "test"]:
        for name, item in result[split].items():
            lines.append(f"| {split} | {name} | {item['accuracy']:.4f} | {item['valid_rate']:.4f} |")
    lines.extend(["", "## Clusters", "", "| Cluster | Train n | Test n | Model |", "|---:|---:|---:|---|"])
    for cid, item in info["clusters"].items():
        lines.append(f"| {cid} | {item['n_train']} | {item['n_test']} | {item['model']} |")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(args.output.with_suffix(".md"))
    print(json.dumps(result["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
