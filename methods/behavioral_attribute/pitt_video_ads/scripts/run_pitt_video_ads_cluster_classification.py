#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from run_pitt_video_ads_aggregators import (
    agent_ids,
    label_space,
    load_rows,
    majority_vote,
    oracle_pick,
    prediction_router,
    score,
    target,
    vectorize,
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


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


def train_router(train_rows: list[dict[str, Any]], x_train: np.ndarray, task_kind: str) -> LogisticRegression | None:
    y_train = np.array([target(row, task_kind) for row in train_rows])
    if len(train_rows) < 5 or len(set(y_train.tolist())) < 2:
        return None
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(x_train, y_train)
    return clf


def predict_or_majority(
    clf: LogisticRegression | None,
    rows: list[dict[str, Any]],
    x: np.ndarray,
    task_kind: str,
) -> list[str | None]:
    if clf is None:
        return majority_vote(rows, task_kind)
    return [str(v) for v in clf.predict(x)]


def cluster_router(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    train_x: np.ndarray,
    test_x: np.ndarray,
    task_kind: str,
    k: int,
    min_cluster: int,
    seed: int,
) -> tuple[list[str | None], list[str | None], dict[str, Any]]:
    train_z, test_z = standardize_train_test(train_x, test_x)
    train_labels, centers = kmeans(train_z, k=k, seed=seed)
    test_labels = assign_clusters(test_z, centers)
    global_clf = train_router(train_rows, train_x, task_kind)
    train_pred: list[str | None] = [None] * len(train_rows)
    test_pred: list[str | None] = [None] * len(test_rows)
    info: dict[str, Any] = {"clusters": {}}

    for cid in range(k):
        tr_mask = train_labels == cid
        te_mask = test_labels == cid
        local_train = [row for row, keep in zip(train_rows, tr_mask) if keep]
        if int(tr_mask.sum()) >= min_cluster:
            clf = train_router(local_train, train_x[tr_mask], task_kind)
            model_name = "cluster" if clf is not None else "majority_fallback"
        else:
            clf = global_clf
            model_name = "global_fallback"
        if tr_mask.any():
            local_pred = predict_or_majority(clf, local_train, train_x[tr_mask], task_kind)
            for pos, pred in zip(np.where(tr_mask)[0], local_pred):
                train_pred[int(pos)] = pred
        if te_mask.any():
            local_test = [row for row, keep in zip(test_rows, te_mask) if keep]
            local_pred = predict_or_majority(clf, local_test, test_x[te_mask], task_kind)
            for pos, pred in zip(np.where(te_mask)[0], local_pred):
                test_pred[int(pos)] = pred
        info["clusters"][str(cid)] = {
            "n_train": int(tr_mask.sum()),
            "n_test": int(te_mask.sum()),
            "model": model_name,
            "train_label_counts": Counter(target(row, task_kind) for row in local_train),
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
    global_train = prediction_router(train, train, ids, labels, args.task_kind)
    global_test = prediction_router(train, test, ids, labels, args.task_kind)
    cluster_train, cluster_test, info = cluster_router(
        train, test, train_x, test_x, args.task_kind, args.k, args.min_cluster, args.seed
    )
    result = {
        "method": "pitt_cluster_classification_router",
        "k": args.k,
        "min_cluster": args.min_cluster,
        "task_kind": args.task_kind,
        "n_train": len(train),
        "n_test": len(test),
        "cluster_feature": "agent prediction one-hot + confidence",
        "cluster_info": info,
        "train": {
            "majority_vote": score(train, majority_vote(train, args.task_kind), args.task_kind),
            "global_prediction_router": score(train, global_train, args.task_kind),
            "cluster_prediction_router": score(train, cluster_train, args.task_kind),
            "oracle_pick_best": score(train, oracle_pick(train, args.task_kind), args.task_kind),
        },
        "test": {
            "majority_vote": score(test, majority_vote(test, args.task_kind), args.task_kind),
            "global_prediction_router": score(test, global_test, args.task_kind),
            "cluster_prediction_router": score(test, cluster_test, args.task_kind),
            "oracle_pick_best": score(test, oracle_pick(test, args.task_kind), args.task_kind),
        },
    }
    write_json(args.output, result)
    lines = [
        "# Pitt Video Ads Cluster Classification Router",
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
