#!/usr/bin/env python3
"""Cluster-conditioned reliability aggregation for Webpage Likability.

This experiment first clusters webpage screenshots, then estimates persona
reliability inside the assigned cluster. It intentionally keeps the model small:
KMeans over image features, top-1 cluster assignment, shrinkage toward global
reliability, and ridge regression for the direct-prediction variant.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")
from common import agent_ids, clip_scores, load_rows, matrix_from_rows, metrics, write_json


def row_image_paths(rows: list[dict]) -> list[str]:
    paths = []
    for row in rows:
        paths.append(row.get("image_path") or row.get("image_ref") or "")
    return paths


def image_stats_feature(path: str, bins: int = 8) -> np.ndarray:
    """Cheap deterministic visual descriptor used when CLIP is unavailable."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    arr = np.asarray(image.resize((128, 128)), dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))
    q = np.quantile(gray.reshape(-1), [0.1, 0.25, 0.5, 0.75, 0.9])
    hist_parts = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=bins, range=(0.0, 1.0), density=True)
        hist_parts.append(hist.astype(np.float32))
    gray_hist, _ = np.histogram(gray, bins=bins, range=(0.0, 1.0), density=True)
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    edge = np.array([dx.mean(), dx.std(), dy.mean(), dy.std()], dtype=np.float32)
    layout = np.array(
        [
            math.log(max(w, 1) / max(h, 1)),
            float(w),
            float(h),
            gray.mean(),
            gray.std(),
        ],
        dtype=np.float32,
    )
    return np.concatenate([layout, means, stds, q.astype(np.float32), *hist_parts, gray_hist, edge])


def try_clip_features(paths: list[str], model_name_or_path: str, batch_size: int) -> np.ndarray | None:
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except Exception:
        return None
    try:
        processor = CLIPProcessor.from_pretrained(model_name_or_path, local_files_only=True)
        model = CLIPModel.from_pretrained(model_name_or_path, local_files_only=True)
    except Exception:
        return None
    model.eval()
    feats = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            images = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
            inputs = processor(images=images, return_tensors="pt")
            out = model.get_image_features(**inputs)
            out = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            feats.append(out.cpu().numpy().astype(np.float64))
    return np.vstack(feats)


def image_features(paths: list[str], mode: str, clip_path: str, batch_size: int) -> tuple[np.ndarray, str]:
    if mode in {"auto", "clip"}:
        feats = try_clip_features(paths, clip_path, batch_size)
        if feats is not None:
            return feats, f"clip:{clip_path}"
        if mode == "clip":
            raise RuntimeError(f"CLIP checkpoint is not available locally: {clip_path}")
    feats = np.vstack([image_stats_feature(path) for path in paths]).astype(np.float64)
    return feats, "image_stats_fallback"


def standardize_train_test(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return (train - mu) / sigma, (test - mu) / sigma, mu, sigma


def kmeans(x: np.ndarray, k: int, seed: int = 7, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(x)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    first = int(rng.integers(n))
    centers[0] = x[first]
    dist2 = np.full(n, np.inf, dtype=np.float64)
    for i in range(1, k):
        dist2 = np.minimum(dist2, ((x - centers[i - 1]) ** 2).sum(axis=1))
        probs = dist2 / dist2.sum() if dist2.sum() > 0 else np.full(n, 1 / n)
        centers[i] = x[int(rng.choice(n, p=probs))]
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = d.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = x[mask].mean(axis=0)
    return labels, centers


def assign_clusters(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1).astype(np.int64)


def panel_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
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


def choose_alpha(features: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    alphas = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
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


def reliability_stats(y: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    residual = y[:, None] - x
    bias = residual.mean(axis=0)
    mae = np.mean(np.abs(residual), axis=0)
    rmse = np.sqrt(np.mean(residual * residual, axis=0))
    var = np.var(residual, axis=0)
    return {"bias": bias, "mae": mae, "rmse": rmse, "variance": var}


def shrink(local: np.ndarray, global_value: np.ndarray, n: int, tau: float) -> np.ndarray:
    weight = n / (n + tau)
    return weight * local + (1.0 - weight) * global_value


def softmax_weight_from_mae(mae: np.ndarray, temperature: float) -> np.ndarray:
    logits = -temperature * mae
    logits = logits - logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def cluster_weighted_predict(
    x: np.ndarray,
    labels: np.ndarray,
    cluster_payload: dict[int, dict[str, np.ndarray]],
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    preds = np.zeros(len(x), dtype=np.float64)
    weights = np.zeros_like(x)
    for i, cluster_id in enumerate(labels):
        payload = cluster_payload[int(cluster_id)]
        w = softmax_weight_from_mae(payload["mae"], temperature)
        calibrated = x[i] + payload["bias"]
        weights[i] = w
        preds[i] = float(np.dot(w, calibrated))
    return clip_scores(preds), weights


def build_cluster_payloads(
    train_y: np.ndarray,
    train_x: np.ndarray,
    train_labels: np.ndarray,
    k: int,
    tau: float,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, np.ndarray], list[dict[str, Any]]]:
    global_stats = reliability_stats(train_y, train_x)
    payloads: dict[int, dict[str, np.ndarray]] = {}
    summaries = []
    for cluster_id in range(k):
        mask = train_labels == cluster_id
        n = int(mask.sum())
        if n == 0:
            payload = {name: value.copy() for name, value in global_stats.items()}
        else:
            local = reliability_stats(train_y[mask], train_x[mask])
            payload = {
                name: shrink(local[name], global_stats[name], n=n, tau=tau)
                for name in ["bias", "mae", "rmse", "variance"]
            }
        payloads[cluster_id] = payload
        summaries.append(
            {
                "cluster": cluster_id,
                "n_train": n,
                "best_agent_index_after_shrink": int(np.argmin(payload["mae"])),
                "best_agent_mae_after_shrink": float(np.min(payload["mae"])),
            }
        )
    return payloads, global_stats, summaries


def cluster_direct_ridge_predict(
    train_f: np.ndarray,
    train_y: np.ndarray,
    train_labels: np.ndarray,
    test_f: np.ndarray,
    test_labels: np.ndarray,
    k: int,
    min_cluster: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    global_alpha = choose_alpha(train_f, train_y)
    global_model = fit_ridge(train_f, train_y, global_alpha)
    train_pred = np.zeros(len(train_y), dtype=np.float64)
    test_pred = np.zeros(len(test_f), dtype=np.float64)
    cluster_info: dict[str, Any] = {"global_alpha": global_alpha, "clusters": {}}
    for cluster_id in range(k):
        tr = train_labels == cluster_id
        te = test_labels == cluster_id
        if int(tr.sum()) >= min_cluster:
            alpha = choose_alpha(train_f[tr], train_y[tr], folds=min(5, int(tr.sum())))
            model = fit_ridge(train_f[tr], train_y[tr], alpha)
            used = "cluster"
        else:
            alpha = global_alpha
            model = global_model
            used = "global_fallback"
        if tr.any():
            train_pred[tr] = predict_ridge(train_f[tr], *model)
        if te.any():
            test_pred[te] = predict_ridge(test_f[te], *model)
        cluster_info["clusters"][str(cluster_id)] = {
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
            "alpha": float(alpha),
            "model": used,
        }
    return clip_scores(train_pred), clip_scores(test_pred), cluster_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--min-cluster", type=int, default=25)
    parser.add_argument("--embedding-mode", choices=["auto", "clip", "stats"], default="auto")
    parser.add_argument("--clip-path", default="openai/clip-vit-base-patch32")
    parser.add_argument("--clip-batch-size", type=int, default=16)
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    train_y, train_x, train_c, train_sample_ids = matrix_from_rows(train_rows, ids)
    test_y, test_x, test_c, test_sample_ids = matrix_from_rows(test_rows, ids)

    train_img, feature_source = image_features(
        row_image_paths(train_rows), args.embedding_mode, args.clip_path, args.clip_batch_size
    )
    test_img, _ = image_features(row_image_paths(test_rows), "stats" if feature_source == "image_stats_fallback" else args.embedding_mode, args.clip_path, args.clip_batch_size)
    train_img_z, test_img_z, _, _ = standardize_train_test(train_img, test_img)

    train_labels, centers = kmeans(train_img_z, args.k)
    test_labels = assign_clusters(test_img_z, centers)

    payloads, global_stats, cluster_summaries = build_cluster_payloads(
        train_y, train_x, train_labels, args.k, args.tau
    )
    train_cluster_weighted, train_weights = cluster_weighted_predict(
        train_x, train_labels, payloads, args.temperature
    )
    test_cluster_weighted, test_weights = cluster_weighted_predict(
        test_x, test_labels, payloads, args.temperature
    )

    global_payload = {0: global_stats}
    train_global_weighted, _ = cluster_weighted_predict(
        train_x, np.zeros(len(train_x), dtype=np.int64), global_payload, args.temperature
    )
    test_global_weighted, _ = cluster_weighted_predict(
        test_x, np.zeros(len(test_x), dtype=np.int64), global_payload, args.temperature
    )

    train_f = panel_features(train_x, train_c)
    test_f = panel_features(test_x, test_c)
    alpha = choose_alpha(train_f, train_y)
    global_coef, global_mu, global_sigma = fit_ridge(train_f, train_y, alpha)
    train_global_ridge = predict_ridge(train_f, global_coef, global_mu, global_sigma)
    test_global_ridge = predict_ridge(test_f, global_coef, global_mu, global_sigma)
    train_cluster_direct, test_cluster_direct, direct_info = cluster_direct_ridge_predict(
        train_f,
        train_y,
        train_labels,
        test_f,
        test_labels,
        args.k,
        args.min_cluster,
    )

    result = {
        "method": "cluster_conditioned_reliability",
        "agent_ids": ids,
        "train_samples": len(train_y),
        "test_samples": len(test_y),
        "image_feature_source": feature_source,
        "k": args.k,
        "top_cluster_assignment": "top1",
        "tau": args.tau,
        "temperature": args.temperature,
        "cluster_summaries": [
            {**summary, "best_agent": ids[summary["best_agent_index_after_shrink"]]}
            for summary in cluster_summaries
        ],
        "test_cluster_counts": {
            str(i): int(np.sum(test_labels == i)) for i in range(args.k)
        },
        "global_reliability": {
            "bias": {agent_id: float(v) for agent_id, v in zip(ids, global_stats["bias"])},
            "mae": {agent_id: float(v) for agent_id, v in zip(ids, global_stats["mae"])},
            "rmse": {agent_id: float(v) for agent_id, v in zip(ids, global_stats["rmse"])},
        },
        "cluster_payloads": {
            str(cid): {
                name: {agent_id: float(v) for agent_id, v in zip(ids, payload[name])}
                for name in ["bias", "mae", "rmse", "variance"]
            }
            for cid, payload in payloads.items()
        },
        "direct_ridge_info": direct_info,
        "train": {
            "mean": metrics(train_y, train_x.mean(axis=1)),
            "global_weighted_reliability": metrics(train_y, train_global_weighted),
            "cluster_weighted_reliability": metrics(train_y, train_cluster_weighted),
            "global_direct_ridge": metrics(train_y, train_global_ridge),
            "cluster_direct_ridge": metrics(train_y, train_cluster_direct),
        },
        "test": {
            "mean": metrics(test_y, test_x.mean(axis=1)),
            "global_weighted_reliability": metrics(test_y, test_global_weighted),
            "cluster_weighted_reliability": metrics(test_y, test_cluster_weighted),
            "global_direct_ridge": metrics(test_y, test_global_ridge),
            "cluster_direct_ridge": metrics(test_y, test_cluster_direct),
        },
        "predictions_preview": [
            {
                "sample_id": sid,
                "cluster": int(cluster),
                "target": float(y),
                "mean": float(mean),
                "cluster_weighted": float(weighted),
                "cluster_direct": float(direct),
            }
            for sid, cluster, y, mean, weighted, direct in zip(
                test_sample_ids[:20],
                test_labels[:20],
                test_y[:20],
                test_x.mean(axis=1)[:20],
                test_cluster_weighted[:20],
                test_cluster_direct[:20],
            )
        ],
    }
    write_json(args.output, result)

    summary = args.output.with_suffix(".md")
    lines = [
        "# Cluster-Conditioned Reliability Result",
        "",
        f"Image feature source: `{feature_source}`",
        f"K: `{args.k}`, top assignment: `top1`, tau: `{args.tau}`, temperature: `{args.temperature}`",
        "",
        "| Split | Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Binary Acc ↑ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split in ["train", "test"]:
        for name, value in result[split].items():
            lines.append(
                f"| {split} | {name} | {value['pearson'] if value['pearson'] is not None else 'NA'} | "
                f"{value['mae']:.4f} | {value['rmse']:.4f} | {value['binary_acc']:.4f} |"
            )
    lines.extend(["", "## Clusters", "", "| Cluster | Train n | Test n | Best agent | Best MAE |", "|---:|---:|---:|---|---:|"])
    test_counts = result["test_cluster_counts"]
    for summary_item in result["cluster_summaries"]:
        cid = str(summary_item["cluster"])
        lines.append(
            f"| {cid} | {summary_item['n_train']} | {test_counts[cid]} | "
            f"{summary_item['best_agent']} | {summary_item['best_agent_mae_after_shrink']:.4f} |"
        )
    summary.write_text("\n".join(lines) + "\n")
    print(result["test"])


if __name__ == "__main__":
    main()
