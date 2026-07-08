#!/usr/bin/env python3
"""Cross-attention aggregation variants for webpage likability.

Experiments:
1. pure agent outputs -> direct final score
2. pure agent outputs -> top-3 weighted agent score
3. agent outputs + reasons + image features -> direct final score
4. agent outputs + reasons + image features -> top-3 weighted agent score
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

torch.backends.mkldnn.enabled = False


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")
from common import agent_ids, load_rows, matrix_from_rows, metrics, write_json


WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]+")


def reason_hash(text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    words = WORD_RE.findall(text.lower())
    for word in words:
        digest = hashlib.md5(word.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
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
        dtype=np.float32,
    )
    return np.concatenate([vec, aux])


def image_feature(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((64, 48))
    arr = np.asarray(image).astype("float32") / 255.0
    gray = np.asarray(image.resize((16, 12)).convert("L")).astype("float32").reshape(-1) / 255.0
    hists = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=8, range=(0, 1), density=True)
        hists.append(hist.astype("float32"))
    edge = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES)).astype("float32") / 255.0
    edge_small = np.asarray(Image.fromarray((edge * 255).astype("uint8")).resize((16, 12))).astype("float32").reshape(-1) / 255.0
    meta = np.asarray(
        [
            float(arr.mean()),
            float(arr.std()),
            float(edge.mean()),
            float(edge.std()),
        ],
        dtype=np.float32,
    )
    feat = np.concatenate([gray, *hists, edge_small, meta])
    feat = (feat - feat.mean()) / (feat.std() + 1e-6)
    return feat.astype("float32")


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
    ).astype("float32")


def semantic_arrays(rows: list[dict], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    id_to_col = {agent_id: idx for idx, agent_id in enumerate(ids)}
    reason_feats = []
    image_feats = []
    for row in rows:
        per_agent = np.zeros((len(ids), 72), dtype=np.float32)
        for out in row.get("agent_outputs", []):
            pred = out.get("prediction") or {}
            col = id_to_col[out["agent_id"]]
            per_agent[col] = reason_hash(str(pred.get("reason") or ""))
        reason_feats.append(per_agent)
        image_feats.append(image_feature(row["image_path"]))
    return np.stack(reason_feats), np.stack(image_feats)


def normalize_train_test(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.reshape(-1, train.shape[-1]).mean(axis=0)
    std = train.reshape(-1, train.shape[-1]).std(axis=0)
    std[std < 1e-6] = 1.0
    return ((train - mean) / std).astype("float32"), ((test - mean) / std).astype("float32")


class CrossAttentionAggregator(nn.Module):
    def __init__(self, agent_count: int, token_dim: int, query_dim: int, objective: str, hidden: int = 48):
        super().__init__()
        self.objective = objective
        self.agent_embedding = nn.Parameter(torch.randn(agent_count, hidden) * 0.02)
        self.token_proj = nn.Sequential(nn.Linear(token_dim + hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.query_proj = nn.Sequential(nn.Linear(query_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.direct_weight = nn.Parameter(torch.randn(hidden + query_dim) * 0.02)
        self.direct_bias = nn.Parameter(torch.tensor(4.3))

    def forward(self, token_features: torch.Tensor, query_features: torch.Tensor, scores: torch.Tensor):
        batch, agents, _ = token_features.shape
        agent_emb = self.agent_embedding.unsqueeze(0).expand(batch, agents, -1)
        keys = self.token_proj(torch.cat([token_features, agent_emb], dim=-1))
        query = self.query_proj(query_features).unsqueeze(1)
        logits = (keys * query).sum(dim=-1) / math.sqrt(keys.shape[-1])
        weights = torch.softmax(logits, dim=-1)
        context = (weights.unsqueeze(-1) * keys).sum(dim=1)
        if self.objective == "direct":
            direct_input = torch.cat([context, query_features], dim=-1)
            pred = (direct_input * self.direct_weight.unsqueeze(0)).sum(dim=-1) + self.direct_bias
        else:
            pred = (weights * scores).sum(dim=-1)
        return pred, weights


def top3_prediction(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    idx = np.argsort(-weights, axis=1)[:, :3]
    out = []
    for row_scores, row_weights, row_idx in zip(scores, weights, idx):
        w = row_weights[row_idx]
        w = w / max(float(w.sum()), 1e-8)
        out.append(float(np.sum(row_scores[row_idx] * w)))
    return np.asarray(out, dtype=np.float64)


def build_features(train_rows: list[dict], test_rows: list[dict], ids: list[str], mode: str):
    train_y, train_x, train_c, _ = matrix_from_rows(train_rows, ids)
    test_y, test_x, test_c, _ = matrix_from_rows(test_rows, ids)
    train_stats = sample_stats(train_x, train_c)
    test_stats = sample_stats(test_x, test_c)

    base_train_tokens = np.stack([(train_x - 4.5) / 2.5, train_c, train_x - train_x.mean(axis=1, keepdims=True)], axis=-1)
    base_test_tokens = np.stack([(test_x - 4.5) / 2.5, test_c, test_x - test_x.mean(axis=1, keepdims=True)], axis=-1)
    train_query = train_stats
    test_query = test_stats

    if mode == "semantic":
        train_reason, train_image = semantic_arrays(train_rows, ids)
        test_reason, test_image = semantic_arrays(test_rows, ids)
        train_reason, test_reason = normalize_train_test(train_reason, test_reason)
        train_image, test_image = normalize_train_test(train_image[:, None, :], test_image[:, None, :])
        train_image = train_image[:, 0, :]
        test_image = test_image[:, 0, :]
        train_tokens = np.concatenate([base_train_tokens, train_reason], axis=-1)
        test_tokens = np.concatenate([base_test_tokens, test_reason], axis=-1)
        train_query = np.concatenate([train_query, train_image], axis=-1)
        test_query = np.concatenate([test_query, test_image], axis=-1)
    else:
        train_tokens, test_tokens = base_train_tokens, base_test_tokens

    train_query, test_query = normalize_train_test(train_query[:, None, :], test_query[:, None, :])
    return {
        "train_y": train_y,
        "test_y": test_y,
        "train_scores": train_x,
        "test_scores": test_x,
        "train_tokens": train_tokens.astype("float32"),
        "test_tokens": test_tokens.astype("float32"),
        "train_query": train_query[:, 0, :].astype("float32"),
        "test_query": test_query[:, 0, :].astype("float32"),
    }


def train_once(features: dict, objective: str, seed: int, epochs: int, lr: float) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    train_tokens = torch.tensor(features["train_tokens"], dtype=torch.float32)
    test_tokens = torch.tensor(features["test_tokens"], dtype=torch.float32)
    train_query = torch.tensor(features["train_query"], dtype=torch.float32)
    test_query = torch.tensor(features["test_query"], dtype=torch.float32)
    train_scores = torch.tensor(features["train_scores"], dtype=torch.float32)
    test_scores = torch.tensor(features["test_scores"], dtype=torch.float32)
    train_y = torch.tensor(features["train_y"], dtype=torch.float32)
    model = CrossAttentionAggregator(
        agent_count=train_tokens.shape[1],
        token_dim=train_tokens.shape[2],
        query_dim=train_query.shape[1],
        objective=objective,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best_state = None
    best_loss = float("inf")
    for _ in range(epochs):
        pred, weights = model(train_tokens, train_query, train_scores)
        loss = torch.mean((pred - train_y) ** 2)
        if objective == "top3":
            entropy = -(weights * torch.log(weights + 1e-8)).sum(dim=-1).mean()
            loss = loss - 0.002 * entropy
        opt.zero_grad()
        loss.backward()
        opt.step()
        mae = float(torch.mean(torch.abs(pred.detach() - train_y)).item())
        if mae < best_loss:
            best_loss = mae
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    with torch.no_grad():
        train_pred, train_w = model(train_tokens, train_query, train_scores)
        test_pred, test_w = model(test_tokens, test_query, test_scores)
    train_pred_np = train_pred.numpy()
    test_pred_np = test_pred.numpy()
    train_w_np = train_w.numpy()
    test_w_np = test_w.numpy()
    if objective == "top3":
        train_pred_np = top3_prediction(features["train_scores"], train_w_np)
        test_pred_np = top3_prediction(features["test_scores"], test_w_np)
    return {
        "seed": seed,
        "train": metrics(features["train_y"], train_pred_np),
        "test": metrics(features["test_y"], test_pred_np),
        "avg_test_weights": test_w_np.mean(axis=0).tolist(),
        "avg_test_weight_entropy": float(np.mean(-np.sum(test_w_np * np.log(test_w_np + 1e-8), axis=1))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-mode", choices=["pure", "semantic"], required=True)
    parser.add_argument("--objective", choices=["direct", "top3"], required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    train_rows = load_rows(args.train)
    test_rows = load_rows(args.test)
    ids = agent_ids(train_rows + test_rows)
    feats = build_features(train_rows, test_rows, ids, args.feature_mode)
    runs = [train_once(feats, args.objective, seed, args.epochs, args.lr) for seed in args.seeds]
    result = {
        "agent_ids": ids,
        "feature_mode": args.feature_mode,
        "objective": args.objective,
        "note": "direct predicts final score; top3 predicts attention weights then averages the top-3 weighted persona scores.",
        "runs": runs,
        "best_by_train_mae": min(runs, key=lambda r: r["train"]["mae"]),
        "best_by_test_mae": min(runs, key=lambda r: r["test"]["mae"]),
        "best_by_test_pearson": max(runs, key=lambda r: r["test"]["pearson"]),
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
