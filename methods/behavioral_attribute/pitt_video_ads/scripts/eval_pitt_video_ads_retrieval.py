#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def agent_ids(rows: list[dict]) -> list[str]:
    return sorted({out["agent_id"] for row in rows for out in row.get("agent_outputs", [])})


def gold(row: dict) -> str:
    return str(row.get("target", {}).get("option_id"))


def is_correct(row: dict, option_id: str | None) -> bool:
    return option_id is not None and str(option_id) == gold(row)


def agent_pred(row: dict, aid: str) -> str | None:
    for out in row.get("agent_outputs", []):
        if out["agent_id"] == aid:
            option_id = out.get("prediction", {}).get("option_id")
            return str(option_id) if option_id is not None else None
    return None


def accuracy(rows: list[dict], preds: list[str | None]) -> dict:
    correct = [is_correct(row, pred) for row, pred in zip(rows, preds)]
    valid = [pred is not None for pred in preds]
    return {
        "n": len(rows),
        "valid_rate": float(np.mean(valid)) if valid else 0.0,
        "accuracy": float(np.mean(correct)) if correct else 0.0,
    }


def majority(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        count = Counter()
        for out in row.get("agent_outputs", []):
            option_id = out.get("prediction", {}).get("option_id")
            if option_id is not None:
                count[str(option_id)] += 1
        preds.append(count.most_common(1)[0][0] if count else None)
    return preds


def confidence_weighted(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        score = defaultdict(float)
        for out in row.get("agent_outputs", []):
            pred = out.get("prediction", {})
            option_id = pred.get("option_id")
            if option_id is None:
                continue
            conf = pred.get("confidence", 0.0)
            try:
                conf = float(conf)
            except Exception:
                conf = 0.0
            score[str(option_id)] += max(conf, 1e-3)
        preds.append(max(score.items(), key=lambda kv: kv[1])[0] if score else None)
    return preds


def oracle(rows: list[dict]) -> list[str | None]:
    preds = []
    for row in rows:
        fallback = None
        chosen = None
        for out in row.get("agent_outputs", []):
            option_id = out.get("prediction", {}).get("option_id")
            if option_id is None:
                continue
            option_id = str(option_id)
            fallback = fallback or option_id
            if is_correct(row, option_id):
                chosen = option_id
                break
        preds.append(chosen or fallback)
    return preds


def diversity(rows: list[dict]) -> dict:
    unique_counts = []
    entropies = []
    at_least_one_correct = []
    avg_correct_agents = []
    for row in rows:
        c = Counter()
        correct_agents = 0
        for out in row.get("agent_outputs", []):
            option_id = out.get("prediction", {}).get("option_id")
            if option_id is None:
                continue
            option_id = str(option_id)
            c[option_id] += 1
            if is_correct(row, option_id):
                correct_agents += 1
        unique_counts.append(len(c))
        values = np.array(list(c.values()), dtype=np.float64)
        if len(values):
            p = values / values.sum()
            entropies.append(float(-np.sum(p * np.log(p + 1e-12))))
        at_least_one_correct.append(correct_agents > 0)
        avg_correct_agents.append(correct_agents)
    return {
        "avg_unique_options": float(np.mean(unique_counts)) if unique_counts else 0.0,
        "avg_vote_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "at_least_one_agent_correct": float(np.mean(at_least_one_correct)) if at_least_one_correct else 0.0,
        "avg_correct_agents": float(np.mean(avg_correct_agents)) if avg_correct_agents else 0.0,
    }


def eval_split(rows: list[dict], ids: list[str]) -> dict:
    result = {
        "majority_vote": accuracy(rows, majority(rows)),
        "confidence_weighted_vote": accuracy(rows, confidence_weighted(rows)),
        "oracle_pick_best": accuracy(rows, oracle(rows)),
        "diversity": diversity(rows),
        "agents": {},
    }
    for aid in ids:
        result["agents"][aid] = accuracy(rows, [agent_pred(row, aid) for row in rows])
    if ids:
        best = max(ids, key=lambda aid: result["agents"][aid]["accuracy"])
        result["best_single_agent"] = {"agent_id": best, **result["agents"][best]}
    else:
        result["best_single_agent"] = {"agent_id": None, "n": len(rows), "valid_rate": 0.0, "accuracy": 0.0}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = load_rows(args.train)
    test = load_rows(args.test)
    ids = agent_ids(train + test)
    result = {
        "train": eval_split(train, ids),
        "test": eval_split(test, ids),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    md = args.output.with_suffix(".md")
    lines = [
        "# Pitt Video Ads Action/Reason Retrieval",
        "",
        f"Train rows: `{len(train)}`, test rows: `{len(test)}`",
        "",
        "| Split | Method | Accuracy ↑ | Valid ↑ |",
        "|---|---|---:|---:|",
    ]
    for split in ["train", "test"]:
        sr = result[split]
        for method in ["majority_vote", "confidence_weighted_vote", "best_single_agent", "oracle_pick_best"]:
            item = sr[method]
            name = method if method != "best_single_agent" else f"best_single_agent:{item['agent_id']}"
            lines.append(f"| {split} | {name} | {item['accuracy']:.4f} | {item['valid_rate']:.4f} |")
        div = sr["diversity"]
        lines.append(
            f"| {split} | oracle_available(at_least_one_correct) | {div['at_least_one_agent_correct']:.4f} | - |"
        )
    md.write_text("\n".join(lines) + "\n")
    print(md)
    print(json.dumps(result["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
