#!/usr/bin/env python3
"""Fast numpy cross-attention/gated aggregation variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")
from common import agent_ids, load_rows, matrix_from_rows, metrics, write_json


WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]+")


def reason_hash(text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    words = WORD_RE.findall(text.lower())
    for word in words:
        digest = hashlib.md5(word.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
    if words:
        vec /= math.sqrt(len(words))
    aux = np.asarray(
        [
            min(len(words), 80) / 80.0,
            float("clean" in text.lower()),
            float("clutter" in text.lower() or "cluttered" in text.lower()),
            float("trust" in text.lower() or "trustworthy" in text.lower()),
            float("dated" in text.lower() or "outdated" in text.lower()),
            float("modern" in text.lower()),
            float("contrast" in text.lower()),
            float("navigation" in text.lower()),
        ],
        dtype=np.float64,
    )
    return np.concatenate([vec, aux])


def image_feature(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((64, 48))
    arr = np.asarray(image).astype("float64") / 255.0
    gray = np.asarray(image.resize((16, 12)).convert("L")).astype("float64").reshape(-1) / 255.0
    hists = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=8, range=(0, 1), density=True)
        hists.append(hist.astype("float64"))
    edge = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES)).astype("float64") / 255.0
    edge_small = np.asarray(Image.fromarray((edge * 255).astype("uint8")).resize((16, 12))).astype("float64").reshape(-1) / 255.0
    meta = np.asarray([arr.mean(), arr.std(), edge.mean(), edge.std()], dtype=np.float64)
    feat = np.concatenate([gray, *hists, edge_small, meta])
    return (feat - feat.mean()) / (feat.std() + 1e-6)


def sample_stats(scores: np.ndarray, confs: np.ndarray) -> np.ndarray:
    sorted_scores = np.sort(scores, axis=1)
    return np.column_stack(
        [
            scores.mean(axis=1),
            np.median(scores, axis=1),
            scores.std(axis=1),
            scores.min(axis=1),
            scores.max(axis=1),
            scores.max(axis=1) - scores.min(axis=1),
            sorted_scores[:, -1] - sorted_scores[:, -2],
            sorted_scores[:, 1] - sorted_scores[:, 0],
            confs.mean(axis=1),
            confs.std(axis=1),
        ]
    )


def normalize_pair(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = train.reshape(-1, train.shape[-1])
    mu = flat.mean(axis=0)
    sigma = flat.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    return (train - mu) / sigma, (test - mu) / sigma


def build_features(train_rows: list[dict], test_rows: list[dict], ids: list[str], mode: str) -> dict:
    train_y, train_x, train_c, _ = matrix_from_rows(train_rows, ids)
    test_y, test_x, test_c, _ = matrix_from_rows(test_rows, ids)
    train_stats = sample_stats(train_x, train_c)
    test_stats = sample_stats(test_x, test_c)
    base_train = np.stack(
        [
            np.ones_like(train_x),
            (train_x - 4.5) / 2.5,
            train_c,
            train_x - train_x.mean(axis=1, keepdims=True),
            np.abs(train_x - np.median(train_x, axis=1, keepdims=True)),
        ],
        axis=-1,
    )
    base_test = np.stack(
        [
            np.ones_like(test_x),
            (test_x - 4.5) / 2.5,
            test_c,
            test_x - test_x.mean(axis=1, keepdims=True),
            np.abs(test_x - np.median(test_x, axis=1, keepdims=True)),
        ],
        axis=-1,
    )
    train_query = train_stats
    test_query = test_stats
    if mode == "semantic":
        id_to_col = {agent_id: idx for idx, agent_id in enumerate(ids)}
        train_reason = np.zeros((len(train_rows), len(ids), 72), dtype=np.float64)
        test_reason = np.zeros((len(test_rows), len(ids), 72), dtype=np.float64)
        for rows, arr in [(train_rows, train_reason), (test_rows, test_reason)]:
            for i, row in enumerate(rows):
                for out in row.get("agent_outputs", []):
                    pred = out.get("prediction") or {}
                    arr[i, id_to_col[out["agent_id"]]] = reason_hash(str(pred.get("reason") or ""))
        train_reason, test_reason = normalize_pair(train_reason, test_reason)
        train_img = np.stack([image_feature(r["image_path"]) for r in train_rows])
        test_img = np.stack([image_feature(r["image_path"]) for r in test_rows])
        train_img, test_img = normalize_pair(train_img[:, None, :], test_img[:, None, :])
        train_img = train_img[:, 0, :]
        test_img = test_img[:, 0, :]
        base_train = np.concatenate([base_train, train_reason], axis=-1)
        base_test = np.concatenate([base_test, test_reason], axis=-1)
        train_query = np.concatenate([train_query, train_img], axis=-1)
        test_query = np.concatenate([test_query, test_img], axis=-1)
    train_query, test_query = normalize_pair(train_query[:, None, :], test_query[:, None, :])
    train_query = train_query[:, 0, :]
    test_query = test_query[:, 0, :]
    # Cross attention: repeat query beside each agent token.
    train_qrep = np.repeat(train_query[:, None, :], len(ids), axis=1)
    test_qrep = np.repeat(test_query[:, None, :], len(ids), axis=1)
    train_token = np.concatenate([base_train, train_qrep], axis=-1)
    test_token = np.concatenate([base_test, test_qrep], axis=-1)
    train_token, test_token = normalize_pair(train_token, test_token)
    return {
        "train_y": train_y,
        "test_y": test_y,
        "train_scores": train_x,
        "test_scores": test_x,
        "train_query": train_query,
        "test_query": test_query,
        "train_token": train_token,
        "test_token": test_token,
    }


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = logits / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def predict(token: np.ndarray, scores: np.ndarray, theta: np.ndarray, objective: str, beta: np.ndarray | None = None, query: np.ndarray | None = None):
    logits = np.einsum("nkd,kd->nk", token, theta)
    weights = softmax(logits)
    base = np.sum(weights * scores, axis=1)
    if objective == "direct":
        assert beta is not None and query is not None
        pred = base + query @ beta[:-1] + beta[-1]
    else:
        pred = base
    return pred, weights


def top3_prediction(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    idx = np.argsort(-weights, axis=1)[:, :3]
    preds = []
    for s, w, ii in zip(scores, weights, idx):
        ww = w[ii]
        ww = ww / max(float(ww.sum()), 1e-12)
        preds.append(float(np.sum(s[ii] * ww)))
    return np.asarray(preds)


def train_once(feats: dict, objective: str, seed: int, steps: int, lr: float) -> dict:
    rng = np.random.default_rng(seed)
    k = feats["train_scores"].shape[1]
    d = feats["train_token"].shape[2]
    theta = rng.normal(0, 0.01, size=(k, d))
    beta = rng.normal(0, 0.01, size=(feats["train_query"].shape[1] + 1,)) if objective == "direct" else None
    y = feats["train_y"]
    n = len(y)
    best = None
    best_mae = float("inf")
    l2 = 1e-3
    for _ in range(steps):
        pred, weights = predict(feats["train_token"], feats["train_scores"], theta, objective, beta, feats["train_query"])
        err = pred - y
        dpred = 2.0 * err / n
        dweights = dpred[:, None] * feats["train_scores"]
        inner = np.sum(dweights * weights, axis=1, keepdims=True)
        dlogits = weights * (dweights - inner)
        grad_theta = np.einsum("nk,nkd->kd", dlogits, feats["train_token"]) + l2 * theta
        grad_norm = np.linalg.norm(grad_theta)
        if grad_norm > 10.0:
            grad_theta *= 10.0 / (grad_norm + 1e-12)
        theta -= lr * grad_theta
        if objective == "direct":
            grad_beta = np.concatenate([feats["train_query"].T @ dpred, [dpred.sum()]]) + l2 * beta
            beta_norm = np.linalg.norm(grad_beta)
            if beta_norm > 10.0:
                grad_beta *= 10.0 / (beta_norm + 1e-12)
            beta -= lr * grad_beta
        mae = float(np.mean(np.abs(err)))
        if mae < best_mae:
            best_mae = mae
            best = (theta.copy(), None if beta is None else beta.copy())
    theta, beta = best
    train_pred, train_w = predict(feats["train_token"], feats["train_scores"], theta, objective, beta, feats["train_query"])
    test_pred, test_w = predict(feats["test_token"], feats["test_scores"], theta, objective, beta, feats["test_query"])
    if objective == "top3":
        train_pred = top3_prediction(feats["train_scores"], train_w)
        test_pred = top3_prediction(feats["test_scores"], test_w)
    return {
        "seed": seed,
        "train": metrics(feats["train_y"], train_pred),
        "test": metrics(feats["test_y"], test_pred),
        "avg_test_weight_entropy": float(np.mean(-np.sum(test_w * np.log(test_w + 1e-8), axis=1))),
        "avg_test_weights": test_w.mean(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-mode", choices=["pure", "semantic"], required=True)
    parser.add_argument("--objective", choices=["direct", "top3"], required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    feats = build_features(train_rows, test_rows, ids, args.feature_mode)
    runs = [train_once(feats, args.objective, seed, args.steps, args.lr) for seed in args.seeds]
    result = {
        "agent_ids": ids,
        "feature_mode": args.feature_mode,
        "objective": args.objective,
        "note": "Numpy cross-attention/gate. Direct = weighted score plus query residual; top3 = top-3 attention-weighted persona score.",
        "runs": runs,
        "best_by_train_mae": min(runs, key=lambda r: r["train"]["mae"]),
        "best_by_test_mae": min(runs, key=lambda r: r["test"]["mae"]),
        "best_by_test_pearson": max(runs, key=lambda r: r["test"]["pearson"]),
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
