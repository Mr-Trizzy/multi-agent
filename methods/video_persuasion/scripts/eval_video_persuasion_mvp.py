#!/usr/bin/env python3
"""Evaluate video-persuasion 8-agent outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from video_persuasion_agents import LABELS


def load_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def f1_score(true: set[str], pred: set[str]) -> float:
    if not true and not pred:
        return 1.0
    if not true or not pred:
        return 0.0
    tp = len(true & pred)
    precision = tp / max(len(pred), 1)
    recall = tp / max(len(true), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def micro_macro(rows: list[tuple[set[str], set[str]]]) -> dict:
    tp = fp = fn = 0
    per_label = {}
    for label in LABELS:
        ltp = lfp = lfn = 0
        for true, pred in rows:
            if label in true and label in pred:
                ltp += 1
            elif label not in true and label in pred:
                lfp += 1
            elif label in true and label not in pred:
                lfn += 1
        tp += ltp
        fp += lfp
        fn += lfn
        p = ltp / max(ltp + lfp, 1)
        r = ltp / max(ltp + lfn, 1)
        per_label[label] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {
        "micro_f1": 0.0 if p + r == 0 else 2 * p * r / (p + r),
        "macro_f1": float(np.mean(list(per_label.values()))),
    }


def metrics(rows: list[dict], predictions: list[set[str]]) -> dict:
    pairs = [(set(row["target"]["labels"]), pred) for row, pred in zip(rows, predictions)]
    base = micro_macro(pairs)
    base.update(
        {
            "n": len(rows),
            "sample_f1": float(np.mean([f1_score(t, p) for t, p in pairs])) if pairs else 0.0,
            "exact_match": float(np.mean([t == p for t, p in pairs])) if pairs else 0.0,
            "recall_at_3": float(np.mean([len(t & p) / max(len(t), 1) for t, p in pairs])) if pairs else 0.0,
        }
    )
    return base


def top1_accuracy(rows: list[dict], predictions: list[str | None]) -> dict:
    correct = []
    for row, pred in zip(rows, predictions):
        correct.append(pred in set(row["target"]["labels"]) if pred else False)
    return {"n": len(rows), "top1_accuracy": float(np.mean(correct)) if correct else 0.0}


def agent_top1_predictions(rows: list[dict], agent_id: str) -> list[str | None]:
    preds = []
    for row in rows:
        top = None
        for out in row.get("agent_outputs", []):
            if out["agent_id"] == agent_id:
                labels = out.get("prediction", {}).get("labels") or []
                top = labels[0] if labels else None
                break
        preds.append(top)
    return preds


def vote_top1_predictions(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        count = Counter()
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if labels:
                count[labels[0]] += 1
        preds.append(count.most_common(1)[0][0] if count else None)
    return preds


def oracle_top1_predictions(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        true = set(row["target"]["labels"])
        chosen = None
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            if labels and labels[0] in true:
                chosen = labels[0]
                break
        if chosen is None:
            for out in row.get("agent_outputs", []):
                labels = out.get("prediction", {}).get("labels") or []
                if labels:
                    chosen = labels[0]
                    break
        preds.append(chosen)
    return preds


def agent_predictions(rows: list[dict], agent_id: str) -> list[set[str]]:
    preds = []
    for row in rows:
        found = set()
        for out in row.get("agent_outputs", []):
            if out["agent_id"] == agent_id:
                found = set(out.get("prediction", {}).get("labels") or [])
                break
        preds.append(found)
    return preds


def vote_predictions(rows: list[dict], top_k: int = 3) -> list[set[str]]:
    preds = []
    for row in rows:
        count = Counter()
        for out in row.get("agent_outputs", []):
            labels = out.get("prediction", {}).get("labels") or []
            for rank, label in enumerate(labels):
                count[label] += 1.0 / (rank + 1)
        preds.append(set([label for label, _ in count.most_common(top_k)]))
    return preds


def vote_threshold_predictions(rows: list[dict], min_votes: int = 2) -> list[set[str]]:
    preds = []
    for row in rows:
        count = Counter()
        for out in row.get("agent_outputs", []):
            labels = set(out.get("prediction", {}).get("labels") or [])
            count.update(labels)
        selected = {label for label, votes in count.items() if votes >= min_votes}
        if not selected and count:
            selected = {count.most_common(1)[0][0]}
        preds.append(selected)
    return preds


def oracle_predictions(rows: list[dict]) -> list[set[str]]:
    preds = []
    for row in rows:
        true = set(row["target"]["labels"])
        best = set()
        best_f1 = -1.0
        for out in row.get("agent_outputs", []):
            pred = set(out.get("prediction", {}).get("labels") or [])
            score = f1_score(true, pred)
            if score > best_f1:
                best = pred
                best_f1 = score
        preds.append(best)
    return preds


def diversity(rows: list[dict]) -> dict:
    pair_jaccards = []
    vote_entropies = []
    for row in rows:
        preds = [set(out.get("prediction", {}).get("labels") or []) for out in row.get("agent_outputs", [])]
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                union = len(preds[i] | preds[j])
                pair_jaccards.append(len(preds[i] & preds[j]) / union if union else 1.0)
        count = Counter()
        for pred in preds:
            count.update(pred)
        values = np.array(list(count.values()), dtype=np.float64)
        if len(values):
            p = values / values.sum()
            vote_entropies.append(float(-np.sum(p * np.log(p + 1e-12))))
    return {
        "avg_pairwise_jaccard": float(np.mean(pair_jaccards)) if pair_jaccards else 0.0,
        "avg_vote_entropy": float(np.mean(vote_entropies)) if vote_entropies else 0.0,
    }


def label_dist(rows: list[dict]) -> dict[str, float]:
    c = Counter()
    for row in rows:
        c.update(row["target"]["labels"])
    total = sum(c.values()) or 1
    return {label: c[label] / total for label in LABELS}


def cosine_dist(a: dict[str, float], b: dict[str, float]) -> float:
    av = np.array([a.get(label, 0.0) for label in LABELS])
    bv = np.array([b.get(label, 0.0) for label in LABELS])
    return float(np.dot(av, bv) / max(np.linalg.norm(av) * np.linalg.norm(bv), 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dev = load_rows(args.dev)
    test = load_rows(args.test)
    agent_ids = sorted({out["agent_id"] for row in dev + test for out in row.get("agent_outputs", [])})
    rows_out = []
    for split_name, rows in [("dev", dev), ("test", test)]:
        split_result = {
            "vote_top3": metrics(rows, vote_predictions(rows, 3)),
            "vote_threshold_2": metrics(rows, vote_threshold_predictions(rows, 2)),
            "oracle_pick_best_agent": metrics(rows, oracle_predictions(rows)),
            "diversity": diversity(rows),
            "agents": {},
            "top1_official_style": {
                "vote_top1": top1_accuracy(rows, vote_top1_predictions(rows)),
                "oracle_pick_best_top1": top1_accuracy(rows, oracle_top1_predictions(rows)),
                "agents": {},
            },
        }
        for aid in agent_ids:
            split_result["agents"][aid] = metrics(rows, agent_predictions(rows, aid))
            split_result["top1_official_style"]["agents"][aid] = top1_accuracy(rows, agent_top1_predictions(rows, aid))
        best_aid, best_metric = max(split_result["agents"].items(), key=lambda kv: kv[1]["micro_f1"])
        split_result["best_single_agent"] = {"agent_id": best_aid, **best_metric}
        best_top1_aid, best_top1_metric = max(
            split_result["top1_official_style"]["agents"].items(), key=lambda kv: kv[1]["top1_accuracy"]
        )
        split_result["top1_official_style"]["best_single_agent_top1"] = {
            "agent_id": best_top1_aid,
            **best_top1_metric,
        }
        rows_out.append((split_name, split_result))
    result = {
        "dev": rows_out[0][1],
        "test": rows_out[1][1],
        "distribution": {
            "dev_label_distribution": label_dist(dev),
            "test_label_distribution": label_dist(test),
            "dev_test_label_cosine": cosine_dist(label_dist(dev), label_dist(test)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    md = args.output.with_suffix(".md")
    lines = [
        "# Video Persuasion MVP Evaluation",
        "",
        f"Dev rows: `{len(dev)}`, test rows: `{len(test)}`",
        f"Dev/test label cosine: `{result['distribution']['dev_test_label_cosine']:.4f}`",
        "",
        "| Split | Method | Micro-F1 ↑ | Macro-F1 ↑ | Sample-F1 ↑ | Exact ↑ | Recall@3 ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split in ["dev", "test"]:
        for method in ["vote_top3", "vote_threshold_2", "best_single_agent", "oracle_pick_best_agent"]:
            m = result[split][method]
            name = method if method != "best_single_agent" else f"best_single_agent:{m['agent_id']}"
            lines.append(
                f"| {split} | {name} | {m['micro_f1']:.4f} | {m['macro_f1']:.4f} | "
                f"{m['sample_f1']:.4f} | {m['exact_match']:.4f} | {m['recall_at_3']:.4f} |"
            )
        d = result[split]["diversity"]
        lines.append(
            f"| {split} | diversity avg_pairwise_jaccard={d['avg_pairwise_jaccard']:.4f} avg_vote_entropy={d['avg_vote_entropy']:.4f} |  |  |  |  |  |"
        )
    lines.extend(
        [
            "",
            "## Official-Style Top-1 Accuracy",
            "",
            "A prediction is correct if the first predicted strategy is present in the ground-truth label set.",
            "",
            "| Split | Method | Top-1 Acc ↑ |",
            "|---|---|---:|",
        ]
    )
    for split in ["dev", "test"]:
        t = result[split]["top1_official_style"]
        lines.append(f"| {split} | vote_top1 | {t['vote_top1']['top1_accuracy']:.4f} |")
        best = t["best_single_agent_top1"]
        lines.append(f"| {split} | best_single_agent:{best['agent_id']} | {best['top1_accuracy']:.4f} |")
        lines.append(f"| {split} | oracle_pick_best_top1 | {t['oracle_pick_best_top1']['top1_accuracy']:.4f} |")
    md.write_text("\n".join(lines) + "\n")
    print(md)


if __name__ == "__main__":
    main()
