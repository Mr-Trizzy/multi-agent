#!/usr/bin/env python3
"""Supervised top-1 aggregators for SocialAgent video persuasion outputs."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import sys

SCRIPT_DIR = Path(__file__).resolve()
for parent in SCRIPT_DIR.parents:
    candidate = parent / "scripts" / "video_persuasion_agents.py"
    if candidate.exists():
        sys.path.append(str(parent / "scripts"))
        break
else:
    sys.path.append(str(SCRIPT_DIR.parents[3] / "scripts"))

from video_persuasion_agents import LABELS  # noqa: E402


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return []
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
    return sorted({out["agent_id"] for row in rows for out in row.get("agent_outputs", [])})


def gold_set(row: dict[str, Any]) -> set[str]:
    return set(row.get("target", {}).get("labels") or [])


def agent_label(row: dict[str, Any], agent_id: str) -> str | None:
    for out in row.get("agent_outputs", []):
        if out["agent_id"] == agent_id:
            labels = out.get("prediction", {}).get("labels") or []
            return labels[0] if labels else None
    return None


def top1_acc(rows: list[dict[str, Any]], preds: list[str | None]) -> dict[str, Any]:
    correct = [(pred in gold_set(row)) if pred else False for row, pred in zip(rows, preds)]
    return {"n": len(rows), "top1_accuracy": float(np.mean(correct)) if correct else 0.0}


def vote_top1(rows: list[dict[str, Any]]) -> list[str | None]:
    preds = []
    for row in rows:
        counter = Counter()
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if labels:
                counter[labels[0]] += 1
        preds.append(counter.most_common(1)[0][0] if counter else None)
    return preds


def oracle_top1(rows: list[dict[str, Any]]) -> list[str | None]:
    preds = []
    for row in rows:
        gold = gold_set(row)
        fallback = None
        chosen = None
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if not labels:
                continue
            fallback = fallback or labels[0]
            if labels[0] in gold:
                chosen = labels[0]
                break
        preds.append(chosen or fallback)
    return preds


def best_agent_by_dev(dev: list[dict[str, Any]], test: list[dict[str, Any]], ids: list[str]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    dev_scores = []
    for aid in ids:
        d = top1_acc(dev, [agent_label(row, aid) for row in dev])
        t = top1_acc(test, [agent_label(row, aid) for row in test])
        dev_scores.append((aid, d, t))
    best = max(dev_scores, key=lambda item: item[1]["top1_accuracy"])
    return best


def agent_reliability_weights(dev: list[dict[str, Any]], ids: list[str], alpha: float = 1.0) -> dict[str, float]:
    weights = {}
    for aid in ids:
        correct = 0
        total = 0
        for row in dev:
            pred = agent_label(row, aid)
            if pred:
                total += 1
                correct += int(pred in gold_set(row))
        weights[aid] = (correct + alpha) / (total + 2 * alpha)
    return weights


def weighted_vote(rows: list[dict[str, Any]], weights: dict[str, float]) -> list[str | None]:
    preds = []
    for row in rows:
        score = Counter()
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if labels:
                score[labels[0]] += weights.get(out["agent_id"], 0.0)
        preds.append(score.most_common(1)[0][0] if score else None)
    return preds


def label_conditioned_reliability(
    dev: list[dict[str, Any]], ids: list[str], alpha: float = 1.0
) -> dict[tuple[str, str], float]:
    correct = defaultdict(float)
    total = defaultdict(float)
    for row in dev:
        gold = gold_set(row)
        for aid in ids:
            pred = agent_label(row, aid)
            if pred:
                key = (aid, pred)
                total[key] += 1
                correct[key] += float(pred in gold)
    reliability = {}
    for aid in ids:
        for label in LABELS:
            key = (aid, label)
            reliability[key] = (correct[key] + alpha) / (total[key] + 2 * alpha)
    return reliability


def label_reliability_vote(rows: list[dict[str, Any]], reliability: dict[tuple[str, str], float]) -> list[str | None]:
    preds = []
    for row in rows:
        score = Counter()
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if labels:
                label = labels[0]
                score[label] += reliability.get((out["agent_id"], label), 0.5)
        preds.append(score.most_common(1)[0][0] if score else None)
    return preds


def build_features(rows: list[dict[str, Any]], ids: list[str]) -> np.ndarray:
    label_to_idx = {label: i for i, label in enumerate(LABELS)}
    aid_to_idx = {aid: i for i, aid in enumerate(ids)}
    feats = []
    for row in rows:
        vote = np.zeros(len(LABELS), dtype=np.float64)
        conf_vote = np.zeros(len(LABELS), dtype=np.float64)
        agent_label_onehot = np.zeros(len(ids) * len(LABELS), dtype=np.float64)
        valid = 0
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if not labels or labels[0] not in label_to_idx:
                continue
            valid += 1
            li = label_to_idx[labels[0]]
            ai = aid_to_idx[out["agent_id"]]
            conf = float(out.get("prediction", {}).get("confidence") or 0.0)
            vote[li] += 1.0
            conf_vote[li] += max(conf, 0.0)
            agent_label_onehot[ai * len(LABELS) + li] = 1.0
        if valid:
            vote = vote / valid
            conf_vote = conf_vote / max(conf_vote.sum(), 1e-8)
        entropy_values = vote[vote > 0]
        entropy = -float(np.sum(entropy_values * np.log(entropy_values + 1e-12))) if len(entropy_values) else 0.0
        stats = np.asarray([valid, vote.max() if valid else 0.0, entropy], dtype=np.float64)
        feats.append(np.concatenate([vote, conf_vote, agent_label_onehot, stats]))
    return np.vstack(feats) if feats else np.zeros((0, 2 * len(LABELS) + len(ids) * len(LABELS) + 3))


def target_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    label_to_idx = {label: i for i, label in enumerate(LABELS)}
    y = np.zeros((len(rows), len(LABELS)), dtype=np.float64)
    for i, row in enumerate(rows):
        for label in gold_set(row):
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


def predict_ridge(x: np.ndarray, model: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[str | None]:
    coef, mu, sigma = model
    z = (x - mu) / sigma
    design = np.column_stack([np.ones(len(z)), z])
    scores = design @ coef
    return [LABELS[int(i)] for i in np.argmax(scores, axis=1)]


def choose_alpha(x: np.ndarray, y: np.ndarray, dev_rows: list[dict[str, Any]]) -> float:
    alphas = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    idx = np.arange(len(dev_rows))
    folds = max(2, min(5, len(dev_rows)))
    best_alpha = alphas[0]
    best_score = -1.0
    for alpha in alphas:
        scores = []
        for fold in range(folds):
            valid = idx % folds == fold
            if valid.sum() == 0 or (~valid).sum() == 0:
                continue
            model = fit_ridge(x[~valid], y[~valid], alpha)
            preds = predict_ridge(x[valid], model)
            rows = [dev_rows[i] for i in idx[valid]]
            scores.append(top1_acc(rows, preds)["top1_accuracy"])
        score = float(np.mean(scores)) if scores else 0.0
        if score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dev = load_rows(args.dev)
    test = load_rows(args.test)
    ids = agent_ids(dev + test)

    best_aid, best_dev, best_test = best_agent_by_dev(dev, test, ids)
    agent_weights = agent_reliability_weights(dev, ids)
    label_rel = label_conditioned_reliability(dev, ids)
    dev_x = build_features(dev, ids)
    test_x = build_features(test, ids)
    dev_y = target_matrix(dev)
    alpha = choose_alpha(dev_x, dev_y, dev)
    model = fit_ridge(dev_x, dev_y, alpha)

    result = {
        "method": "video_persuasion_social10_top1_aggregators",
        "dev": str(args.dev),
        "test": str(args.test),
        "agent_ids": ids,
        "labels": LABELS,
        "ridge_alpha": alpha,
        "metrics": {
            "dev": {
                "majority_vote_top1": top1_acc(dev, vote_top1(dev)),
                "best_agent_by_dev": {"agent_id": best_aid, **best_dev},
                "agent_reliability_weighted_vote": top1_acc(dev, weighted_vote(dev, agent_weights)),
                "label_conditioned_reliability_vote": top1_acc(dev, label_reliability_vote(dev, label_rel)),
                "ridge_router": top1_acc(dev, predict_ridge(dev_x, model)),
                "oracle_pick_best_top1": top1_acc(dev, oracle_top1(dev)),
            },
            "test": {
                "majority_vote_top1": top1_acc(test, vote_top1(test)),
                "best_agent_by_dev": {"agent_id": best_aid, **best_test},
                "agent_reliability_weighted_vote": top1_acc(test, weighted_vote(test, agent_weights)),
                "label_conditioned_reliability_vote": top1_acc(test, label_reliability_vote(test, label_rel)),
                "ridge_router": top1_acc(test, predict_ridge(test_x, model)),
                "oracle_pick_best_top1": top1_acc(test, oracle_top1(test)),
            },
        },
        "agent_reliability_weights": agent_weights,
        "label_conditioned_reliability": {
            f"{aid}::{label}": value for (aid, label), value in label_rel.items()
        },
    }
    write_json(args.output, result)

    md = args.output.with_suffix(".md")
    lines = [
        "# Video Persuasion Social10 Top-1 Aggregators",
        "",
        f"Dev rows: `{len(dev)}`, test rows: `{len(test)}`, ridge alpha: `{alpha}`",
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
    md.write_text("\n".join(lines) + "\n")
    print(md)
    print(json.dumps(result["metrics"]["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
