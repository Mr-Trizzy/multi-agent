#!/usr/bin/env python3
"""Weighted cross-attention aggregation over persona predictions."""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


for parent in Path(__file__).resolve().parents:
    if (parent / "common.py").exists():
        sys.path.append(str(parent))
        break
else:
    raise RuntimeError("Cannot locate aggregators/common.py")
from common import agent_ids, load_rows, matrix_from_rows, metrics, write_json


def build_stats(x: np.ndarray, c: np.ndarray) -> np.ndarray:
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
    ).astype("float32")


class WeightedCrossAttention(nn.Module):
    def __init__(self, agent_count: int, stat_dim: int, hidden: int = 32):
        super().__init__()
        self.agent_embedding = nn.Parameter(torch.randn(agent_count, hidden) * 0.02)
        self.token = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.query = nn.Sequential(nn.Linear(stat_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden))

    def forward(self, scores: torch.Tensor, confs: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, agents = scores.shape
        emb = self.agent_embedding.unsqueeze(0).expand(batch, agents, -1)
        score_conf = torch.stack([(scores - 4.5) / 2.0, confs], dim=-1)
        tokens = self.token(torch.cat([emb, score_conf], dim=-1))
        query = self.query(stats).unsqueeze(1)
        logits = (tokens * query).sum(dim=-1) / math.sqrt(tokens.shape[-1])
        weights = torch.softmax(logits, dim=-1)
        pred = (weights * scores).sum(dim=-1)
        return pred, weights


def train_once(train_x: np.ndarray, train_c: np.ndarray, train_y: np.ndarray, seed: int) -> WeightedCrossAttention:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    stats = build_stats(train_x, train_c)
    stat_mu = stats.mean(axis=0, keepdims=True)
    stat_sigma = stats.std(axis=0, keepdims=True)
    stat_sigma[stat_sigma < 1e-6] = 1.0
    stats = (stats - stat_mu) / stat_sigma

    model = WeightedCrossAttention(train_x.shape[1], stats.shape[1])
    model.stat_mu = torch.tensor(stat_mu, dtype=torch.float32)
    model.stat_sigma = torch.tensor(stat_sigma, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    x = torch.tensor(train_x, dtype=torch.float32)
    c = torch.tensor(train_c, dtype=torch.float32)
    s = torch.tensor(stats, dtype=torch.float32)
    y = torch.tensor(train_y, dtype=torch.float32)
    best_state = None
    best_loss = float("inf")
    for epoch in range(1200):
        pred, weights = model(x, c, s)
        entropy = -(weights * torch.log(weights + 1e-8)).sum(dim=-1).mean()
        loss = torch.mean((pred - y) ** 2) - 0.005 * entropy
        opt.zero_grad()
        loss.backward()
        opt.step()
        value = float(torch.mean(torch.abs(pred.detach() - y)).item())
        if value < best_loss:
            best_loss = value
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return model


def predict(model: WeightedCrossAttention, x: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stats = build_stats(x, c)
    stats = (stats - model.stat_mu.numpy()) / model.stat_sigma.numpy()
    with torch.no_grad():
        pred, weights = model(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(c, dtype=torch.float32),
            torch.tensor(stats, dtype=torch.float32),
        )
    return pred.numpy(), weights.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    ids = agent_ids(load_rows(args.train) + load_rows(args.test))
    train_y, train_x, train_c, _ = matrix_from_rows(load_rows(args.train), ids)
    test_y, test_x, test_c, _ = matrix_from_rows(load_rows(args.test), ids)

    runs = []
    best = None
    for seed in args.seeds:
        model = train_once(train_x, train_c, train_y, seed)
        train_pred, train_w = predict(model, train_x, train_c)
        test_pred, test_w = predict(model, test_x, test_c)
        run = {
            "seed": seed,
            "train": metrics(train_y, train_pred),
            "test": metrics(test_y, test_pred),
            "avg_test_weights": {agent_id: float(v) for agent_id, v in zip(ids, test_w.mean(axis=0))},
            "avg_test_weight_entropy": float(np.mean(-np.sum(test_w * np.log(test_w + 1e-8), axis=1))),
        }
        runs.append(run)
        if best is None or run["train"]["mae"] < best["train"]["mae"]:
            best = run

    result = {
        "agent_ids": ids,
        "note": "Final prediction is a weighted sum of the 8 persona scores.",
        "runs": runs,
        "best_by_train_mae": best,
    }
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
