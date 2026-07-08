#!/usr/bin/env python3
"""Cluster-conditioned direct ridge aggregation for CBC like-ratio outputs.

The cluster assignment is based on CBC sample context, not on ground truth:
title/description/transcripts/visual text plus simple channel/replay metadata.
Within each cluster, a direct ridge regressor maps the 8 persona predictions and
confidence statistics to the final like-ratio score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def agent_ids(rows: list[dict[str, Any]]) -> list[str]:
    ids: set[str] = set()
    for row in rows:
        for out in row.get("agent_outputs", []):
            ids.add(str(out["agent_id"]))
    return sorted(ids)


def matrix(rows: list[dict[str, Any]], ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    id_to_col = {agent_id: i for i, agent_id in enumerate(ids)}
    y, x, c, sample_ids = [], [], [], []
    for row in rows:
        scores = np.full(len(ids), np.nan, dtype=np.float64)
        confs = np.zeros(len(ids), dtype=np.float64)
        for out in row.get("agent_outputs", []):
            pred = out.get("prediction") or {}
            score = pred.get("score")
            if score is None:
                continue
            col = id_to_col[str(out["agent_id"])]
            scores[col] = float(score)
            confs[col] = max(float(pred.get("confidence") or 0.0), 0.0)
        if np.isfinite(scores).any():
            y.append(float(row["target"]["mean_score"]))
            x.append(scores)
            c.append(confs)
            sample_ids.append(str(row["sample_id"]))
    x_arr = np.vstack(x)
    means = np.nanmean(x_arr, axis=0)
    bad = np.where(~np.isfinite(x_arr))
    if len(bad[0]):
        x_arr[bad] = np.take(means, bad[1])
    return np.asarray(y, dtype=np.float64), x_arr, np.vstack(c), sample_ids


def pearson(y: np.ndarray, pred: np.ndarray) -> float | None:
    if len(y) < 2 or y.std() < 1e-12 or pred.std() < 1e-12:
        return None
    return float(np.corrcoef(y, pred)[0, 1])


def metrics(y: np.ndarray, pred: np.ndarray, tolerance: float = 10.0) -> dict[str, Any]:
    err = pred - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err * err))),
        "pearson": pearson(y, pred),
        "acc_tol10": float(np.mean(np.abs(err) <= tolerance)),
    }


def clip_score(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 100.0)


def row_text(row: dict[str, Any]) -> str:
    ctx = row.get("context") or {}
    visual = ctx.get("visual") or {}
    replay = ctx.get("replay") or {}
    fields: list[str] = [
        str(ctx.get("title") or ""),
        str(ctx.get("description") or ""),
        str(ctx.get("channel_name") or ""),
        " ".join(map(str, ctx.get("asr_snippets") or [])),
        " ".join(map(str, ctx.get("ocr_snippets") or [])),
        " ".join(map(str, visual.get("captions") or [])),
        " ".join(map(str, visual.get("actions") or [])),
        " ".join(map(str, visual.get("objects") or [])),
        f"len_bucket_{int(float(ctx.get('length_seconds') or 0) // 60)}",
        f"subs_bucket_{int(math.log10(max(float(ctx.get('channel_subscribers') or 0.0), 1.0)))}",
        f"replay_mean_{round(float(replay.get('mean_replay_score') or 0.0), 1)}",
        f"replay_peak_{round(float(replay.get('max_replay_score') or 0.0), 1)}",
    ]
    return " ".join(fields).lower()


def stable_hash(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def hashed_text_features(rows: list[dict[str, Any]], dim: int, min_df: int) -> np.ndarray:
    tokenized: list[list[str]] = []
    df: Counter[str] = Counter()
    for row in rows:
        toks = TOKEN_RE.findall(row_text(row))
        seen = set(toks)
        df.update(seen)
        tokenized.append(toks)
    feats = np.zeros((len(rows), dim), dtype=np.float64)
    n_docs = max(len(rows), 1)
    for i, toks in enumerate(tokenized):
        counts = Counter(tok for tok in toks if df[tok] >= min_df)
        total = sum(counts.values()) or 1
        for tok, cnt in counts.items():
            h = stable_hash(tok)
            col = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            feats[i, col] += sign * (cnt / total) * idf
    return feats


def numeric_context_features(rows: list[dict[str, Any]]) -> np.ndarray:
    feats = []
    for row in rows:
        ctx = row.get("context") or {}
        replay = ctx.get("replay") or {}
        visual = ctx.get("visual") or {}
        asr = ctx.get("asr_snippets") or []
        ocr = ctx.get("ocr_snippets") or []
        captions = visual.get("captions") or []
        actions = visual.get("actions") or []
        objects = visual.get("objects") or []
        title_len = len(str(ctx.get("title") or ""))
        desc_len = len(str(ctx.get("description") or ""))
        length = float(ctx.get("length_seconds") or 0.0)
        subs = float(ctx.get("channel_subscribers") or 0.0)
        feats.append(
            [
                math.log1p(max(length, 0.0)),
                math.log1p(max(subs, 0.0)),
                math.log1p(title_len),
                math.log1p(desc_len),
                math.log1p(len(asr)),
                math.log1p(len(ocr)),
                math.log1p(len(captions)),
                math.log1p(len(actions)),
                math.log1p(len(objects)),
                float(replay.get("segments") or 0.0),
                float(replay.get("mean_replay_score") or 0.0),
                float(replay.get("max_replay_score") or 0.0),
                float(replay.get("peak_start") or 0.0) / max(length, 1.0),
                float(replay.get("peak_end") or 0.0) / max(length, 1.0),
            ]
        )
    return np.asarray(feats, dtype=np.float64)


def context_features(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    hash_dim: int,
    min_df: int,
) -> tuple[np.ndarray, np.ndarray]:
    all_rows = train_rows + test_rows
    text = hashed_text_features(all_rows, hash_dim, min_df)
    nums = numeric_context_features(all_rows)
    feats = np.column_stack([text, nums])
    return feats[: len(train_rows)], feats[len(train_rows) :]


def standardize_train_test(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return (train - mu) / sigma, (test - mu) / sigma


def kmeans(x: np.ndarray, k: int, seed: int, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(x)
    if k > n:
        raise ValueError(f"k={k} cannot exceed n={n}")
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
        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = x[mask].mean(axis=0)
    return labels, centers


def assign_clusters(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1).astype(np.int64)


def panel_features(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    sx = np.sort(x, axis=1)
    stats = np.column_stack(
        [
            x.mean(axis=1),
            np.median(x, axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            x.max(axis=1) - x.min(axis=1),
            sx[:, -1] - sx[:, -2],
            sx[:, 1] - sx[:, 0],
            c.mean(axis=1),
            c.std(axis=1),
        ]
    )
    return np.column_stack([x, c, sx, stats])


def fit_ridge(features: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sigma = features.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(design.shape[1], dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return coef, mu, sigma


def predict_ridge(features: np.ndarray, coef: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (features - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    return clip_score(design @ coef)


def choose_alpha(features: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    alphas = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    folds = max(2, min(folds, len(y)))
    idx = np.arange(len(y))
    best_alpha = alphas[0]
    best_mae = float("inf")
    for alpha in alphas:
        maes = []
        for fold in range(folds):
            valid = idx % folds == fold
            if valid.sum() == 0 or (~valid).sum() == 0:
                continue
            coef, mu, sigma = fit_ridge(features[~valid], y[~valid], alpha)
            pred = predict_ridge(features[valid], coef, mu, sigma)
            maes.append(float(np.mean(np.abs(pred - y[valid]))))
        score = float(np.mean(maes))
        if score < best_mae:
            best_alpha = alpha
            best_mae = score
    return best_alpha


def cluster_direct_ridge(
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
    info: dict[str, Any] = {"global_alpha": global_alpha, "clusters": {}}
    for cid in range(k):
        tr = train_labels == cid
        te = test_labels == cid
        n_train = int(tr.sum())
        if n_train >= min_cluster:
            alpha = choose_alpha(train_f[tr], train_y[tr], folds=min(5, n_train))
            model = fit_ridge(train_f[tr], train_y[tr], alpha)
            model_name = "cluster"
        else:
            alpha = global_alpha
            model = global_model
            model_name = "global_fallback"
        if tr.any():
            train_pred[tr] = predict_ridge(train_f[tr], *model)
        if te.any():
            test_pred[te] = predict_ridge(test_f[te], *model)
        info["clusters"][str(cid)] = {
            "n_train": n_train,
            "n_test": int(te.sum()),
            "alpha": float(alpha),
            "model": model_name,
        }
    return train_pred, test_pred, info


def reliability_weighted(train_x: np.ndarray, train_y: np.ndarray, x: np.ndarray) -> np.ndarray:
    mae = np.mean(np.abs(train_x - train_y[:, None]), axis=0)
    weights = 1.0 / np.maximum(mae, 1e-6)
    weights = weights / weights.sum()
    return clip_score(x @ weights)


def oracle(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    idx = np.argmin(np.abs(x - y[:, None]), axis=1)
    return x[np.arange(len(y)), idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--min-cluster", type=int, default=40)
    parser.add_argument("--hash-dim", type=int, default=512)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    train_y, train_x, train_c, train_sample_ids = matrix(train_rows, ids)
    test_y, test_x, test_c, test_sample_ids = matrix(test_rows, ids)

    train_ctx, test_ctx = context_features(train_rows, test_rows, args.hash_dim, args.min_df)
    train_ctx_z, test_ctx_z = standardize_train_test(train_ctx, test_ctx)
    train_labels, centers = kmeans(train_ctx_z, args.k, args.seed)
    test_labels = assign_clusters(test_ctx_z, centers)

    train_panel = panel_features(train_x, train_c)
    test_panel = panel_features(test_x, test_c)
    alpha = choose_alpha(train_panel, train_y)
    global_model = fit_ridge(train_panel, train_y, alpha)
    train_global = predict_ridge(train_panel, *global_model)
    test_global = predict_ridge(test_panel, *global_model)
    train_cluster, test_cluster, cluster_info = cluster_direct_ridge(
        train_panel,
        train_y,
        train_labels,
        test_panel,
        test_labels,
        args.k,
        args.min_cluster,
    )

    result = {
        "method": "cbc_cluster_direct_ridge",
        "target": "100 * likes / views",
        "train": str(args.train),
        "test": str(args.test),
        "agent_ids": ids,
        "k": args.k,
        "min_cluster": args.min_cluster,
        "hash_dim": args.hash_dim,
        "min_df": args.min_df,
        "cluster_feature": "hashed title/description/asr/ocr/visual_text + metadata/replay stats",
        "global_ridge_alpha": float(alpha),
        "cluster_info": cluster_info,
        "train_metrics": {
            "mean": metrics(train_y, train_x.mean(axis=1)),
            "best_single_agent_by_train_mae": min(
                ((ids[j], metrics(train_y, train_x[:, j])) for j in range(len(ids))),
                key=lambda item: item[1]["mae"],
            ),
            "reliability_weighted": metrics(train_y, reliability_weighted(train_x, train_y, train_x)),
            "global_direct_ridge": metrics(train_y, train_global),
            "cluster_direct_ridge": metrics(train_y, train_cluster),
            "oracle_pick_best": metrics(train_y, oracle(train_y, train_x)),
        },
        "test_metrics": {
            "mean": metrics(test_y, test_x.mean(axis=1)),
            "best_single_agent_by_train_mae": min(
                ((ids[j], metrics(test_y, test_x[:, j]), metrics(train_y, train_x[:, j])) for j in range(len(ids))),
                key=lambda item: item[2]["mae"],
            )[:2],
            "best_single_agent_by_test_mae": min(
                ((ids[j], metrics(test_y, test_x[:, j])) for j in range(len(ids))),
                key=lambda item: item[1]["mae"],
            ),
            "reliability_weighted": metrics(test_y, reliability_weighted(train_x, train_y, test_x)),
            "global_direct_ridge": metrics(test_y, test_global),
            "cluster_direct_ridge": metrics(test_y, test_cluster),
            "oracle_pick_best": metrics(test_y, oracle(test_y, test_x)),
        },
        "cluster_counts": {
            str(cid): {
                "train": int(np.sum(train_labels == cid)),
                "test": int(np.sum(test_labels == cid)),
            }
            for cid in range(args.k)
        },
        "preview": [
            {
                "sample_id": sid,
                "cluster": int(label),
                "target": float(y),
                "mean": float(mean),
                "global_direct_ridge": float(gpred),
                "cluster_direct_ridge": float(cpred),
            }
            for sid, label, y, mean, gpred, cpred in zip(
                test_sample_ids[:30],
                test_labels[:30],
                test_y[:30],
                test_x.mean(axis=1)[:30],
                test_global[:30],
                test_cluster[:30],
            )
        ],
    }
    write_json(args.output, result)

    md_path = args.output.with_suffix(".md")
    lines = [
        "# CBC Cluster Direct Ridge",
        "",
        f"Cluster feature: `{result['cluster_feature']}`",
        f"K: `{args.k}`, min_cluster: `{args.min_cluster}`, train: `{len(train_y)}`, test: `{len(test_y)}`",
        "",
        "| Split | Method | Pearson ↑ | MAE ↓ | RMSE ↓ | Acc@10 ↑ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split_key, label in [("train_metrics", "train"), ("test_metrics", "test")]:
        for name, value in result[split_key].items():
            if isinstance(value, (list, tuple)):
                method = f"{name}:{value[0]}"
                value = value[1]
            else:
                method = name
            lines.append(
                f"| {label} | {method} | "
                f"{value['pearson'] if value['pearson'] is not None else 'NA'} | "
                f"{value['mae']:.4f} | {value['rmse']:.4f} | {value['acc_tol10']:.4f} |"
            )
    lines.extend(["", "## Cluster Counts", "", "| Cluster | Train n | Test n | Model |", "|---:|---:|---:|---|"])
    for cid, count in result["cluster_counts"].items():
        model = result["cluster_info"]["clusters"][cid]["model"]
        lines.append(f"| {cid} | {count['train']} | {count['test']} | {model} |")
    md_path.write_text("\n".join(lines) + "\n")
    print(json.dumps(result["test_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
