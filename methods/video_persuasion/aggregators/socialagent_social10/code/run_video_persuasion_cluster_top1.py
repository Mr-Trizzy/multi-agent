#!/usr/bin/env python3
"""Cluster-conditioned top-1 routers for video persuasion outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from run_video_persuasion_top1_aggregators import (
    LABELS,
    build_features,
    load_rows,
    target_matrix,
    top1_acc,
    vote_top1,
    oracle_top1,
    best_agent_by_dev,
    fit_ridge,
    predict_ridge,
    choose_alpha,
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def standardize_train_test(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return (train - mu) / sigma, (test - mu) / sigma


def kmeans(x: np.ndarray, k: int, seed: int, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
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


def cluster_ridge_predict(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    dev_x: np.ndarray,
    test_x: np.ndarray,
    dev_y: np.ndarray,
    k: int,
    min_cluster: int,
    seed: int,
) -> tuple[list[str | None], list[str | None], dict[str, Any]]:
    dev_z, test_z = standardize_train_test(dev_x, test_x)
    dev_labels, centers = kmeans(dev_z, k=k, seed=seed)
    test_labels = assign_clusters(test_z, centers)

    global_alpha = choose_alpha(dev_x, dev_y, dev_rows)
    global_model = fit_ridge(dev_x, dev_y, global_alpha)
    dev_preds: list[str | None] = [None] * len(dev_rows)
    test_preds: list[str | None] = [None] * len(test_rows)
    info: dict[str, Any] = {"global_alpha": global_alpha, "clusters": {}}

    for cid in range(k):
        dev_mask = dev_labels == cid
        test_mask = test_labels == cid
        n_dev = int(dev_mask.sum())
        if n_dev >= min_cluster:
            alpha = choose_alpha(dev_x[dev_mask], dev_y[dev_mask], [r for r, m in zip(dev_rows, dev_mask) if m])
            model = fit_ridge(dev_x[dev_mask], dev_y[dev_mask], alpha)
            model_name = "cluster"
        else:
            alpha = global_alpha
            model = global_model
            model_name = "global_fallback"

        if dev_mask.any():
            local_preds = predict_ridge(dev_x[dev_mask], model)
            positions = np.where(dev_mask)[0]
            for pos, pred in zip(positions, local_preds):
                dev_preds[int(pos)] = pred
        if test_mask.any():
            local_preds = predict_ridge(test_x[test_mask], model)
            positions = np.where(test_mask)[0]
            for pos, pred in zip(positions, local_preds):
                test_preds[int(pos)] = pred

        info["clusters"][str(cid)] = {
            "n_dev": n_dev,
            "n_test": int(test_mask.sum()),
            "alpha": float(alpha),
            "model": model_name,
        }

    return dev_preds, test_preds, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-cluster", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    dev = load_rows(args.dev)
    test = load_rows(args.test)
    ids = sorted({out["agent_id"] for row in dev + test for out in row.get("agent_outputs", [])})
    dev_x = build_features(dev, ids)
    test_x = build_features(test, ids)
    dev_y = target_matrix(dev)

    alpha = choose_alpha(dev_x, dev_y, dev)
    global_model = fit_ridge(dev_x, dev_y, alpha)
    global_dev = predict_ridge(dev_x, global_model)
    global_test = predict_ridge(test_x, global_model)
    cluster_dev, cluster_test, cluster_info = cluster_ridge_predict(
        dev, test, dev_x, test_x, dev_y, args.k, args.min_cluster, args.seed
    )
    best_aid, best_dev, best_test = best_agent_by_dev(dev, test, ids)

    result = {
        "method": "video_persuasion_cluster_top1_router",
        "k": args.k,
        "min_cluster": args.min_cluster,
        "cluster_feature": "10-persona top1 label one-hot + vote/confidence statistics",
        "labels": LABELS,
        "agent_ids": ids,
        "global_alpha": alpha,
        "cluster_info": cluster_info,
        "metrics": {
            "dev": {
                "majority_vote_top1": top1_acc(dev, vote_top1(dev)),
                "best_agent_by_dev": {"agent_id": best_aid, **best_dev},
                "global_ridge_router": top1_acc(dev, global_dev),
                "cluster_ridge_router": top1_acc(dev, cluster_dev),
                "oracle_pick_best_top1": top1_acc(dev, oracle_top1(dev)),
            },
            "test": {
                "majority_vote_top1": top1_acc(test, vote_top1(test)),
                "best_agent_by_dev": {"agent_id": best_aid, **best_test},
                "global_ridge_router": top1_acc(test, global_test),
                "cluster_ridge_router": top1_acc(test, cluster_test),
                "oracle_pick_best_top1": top1_acc(test, oracle_top1(test)),
            },
        },
    }
    write_json(args.output, result)

    md = args.output.with_suffix(".md")
    lines = [
        "# Video Persuasion Cluster Top-1 Router",
        "",
        f"K: `{args.k}`, min_cluster: `{args.min_cluster}`",
        f"Cluster feature: `{result['cluster_feature']}`",
        "",
        "| Split | Method | Top-1 Acc ↑ |",
        "|---|---|---:|",
    ]
    for split in ["dev", "test"]:
        for name, metric in result["metrics"][split].items():
            label = name
            if "agent_id" in metric:
                label = f"{name}:{metric['agent_id']}"
            lines.append(f"| {split} | {label} | {metric['top1_accuracy']:.4f} |")
    lines.extend(["", "## Clusters", "", "| Cluster | Dev n | Test n | Model |", "|---:|---:|---:|---|"])
    for cid, info in cluster_info["clusters"].items():
        lines.append(f"| {cid} | {info['n_dev']} | {info['n_test']} | {info['model']} |")
    md.write_text("\n".join(lines) + "\n")
    print(md)
    print(json.dumps(result["metrics"]["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
