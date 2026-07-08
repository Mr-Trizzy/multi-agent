#!/usr/bin/env python3
"""Shared utilities for webpage likability aggregation experiments."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_rows(path: Path) -> list[dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["sample_id"]
        if sid not in rows:
            rows[sid] = {**row, "agent_outputs": []}
        rows[sid]["agent_outputs"].extend(row.get("agent_outputs", []))
    return list(rows.values())


def agent_ids(rows: list[dict]) -> list[str]:
    ids: set[str] = set()
    for row in rows:
        for out in row.get("agent_outputs", []):
            ids.add(out["agent_id"])
    return sorted(ids)


def matrix_from_rows(rows: list[dict], ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    y = []
    scores = []
    confs = []
    sample_ids = []
    id_to_col = {agent_id: idx for idx, agent_id in enumerate(ids)}
    for row in rows:
        row_scores = np.full(len(ids), np.nan, dtype=np.float64)
        row_confs = np.zeros(len(ids), dtype=np.float64)
        for out in row.get("agent_outputs", []):
            pred = out.get("prediction") or {}
            if pred.get("score") is None:
                continue
            col = id_to_col[out["agent_id"]]
            row_scores[col] = float(pred["score"])
            row_confs[col] = max(float(pred.get("confidence") or 0.0), 0.0)
        if np.isfinite(row_scores).any():
            y.append(float(row["target"]["mean_score"]))
            scores.append(row_scores)
            confs.append(row_confs)
            sample_ids.append(row["sample_id"])
    x = np.vstack(scores)
    c = np.vstack(confs)
    y_arr = np.asarray(y, dtype=np.float64)
    col_means = np.nanmean(x, axis=0)
    inds = np.where(~np.isfinite(x))
    if len(inds[0]):
        x[inds] = np.take(col_means, inds[1])
    return y_arr, x, c, sample_ids


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2:
        return None
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.std() < 1e-12 or y_pred.std() < 1e-12:
        return None
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return {"n": 0, "mae": None, "rmse": None, "pearson": None, "binary_acc": None}
    err = y_pred - y_true
    mid = float(np.median(y_true))
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err * err))),
        "pearson": pearson(y_true, y_pred),
        "binary_acc": float(np.mean((y_pred >= mid) == (y_true >= mid))),
    }


def clip_scores(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 1.0, 9.0)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
